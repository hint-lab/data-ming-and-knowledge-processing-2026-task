"""Opt-in live verification. Uses real APIs, retains test plans and redacted evidence."""
import asyncio
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['MOCK_MODE'] = 'false'
os.environ['LLM_DISABLE'] = '0'
os.environ['LLM_PROVIDER'] = 'api'  # A failure must not silently pass as local fallback.
import httpx
from server import llm, searcher, poi_features, preferences, storage, orchestrator, assembler
from server.schemas import Skeleton, Slot

STAMP = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
OUT = ROOT / 'web/static/verification' / STAMP
OUT.mkdir(parents=True, exist_ok=True)
report = {'run': STAMP, 'time_zone': 'Asia/Shanghai', 'status': 'running', 'calls': [], 'cases': [], 'checks': [],
          'method': '真实外部调用；固定真实候选对照 + 原始生成链路 + HTTP画板操作。无模拟响应。测试输入为人工构造，地点来自高德。'}
context = 'startup'
original_send = httpx.AsyncClient.send

def save():
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (OUT.parent / 'latest.json').write_text(json.dumps({'run': STAMP}), encoding='utf-8')

async def traced_send(self, request, **kwargs):
    if request.url.host in ('127.0.0.1', 'localhost'):
        return await original_send(self, request, **kwargs)
    row = {'case': context, 'host': request.url.host, 'path': request.url.path, 'method': request.method}
    start = time.perf_counter()
    try:
        response = await original_send(self, request, **kwargs)
        row['http_status'] = response.status_code
        if not kwargs.get('stream'):
            body = response.json()
            if request.url.host == 'restapi.amap.com':
                row['request'] = {k:v for k,v in request.url.params.items() if k != 'key'}
                row['response'] = body
            else:
                payload = json.loads(request.content)
                row['request'] = {k:payload[k] for k in ('model','messages','temperature','max_tokens','chat_template_kwargs') if k in payload}
                row['response'] = {'id': body.get('id'), 'model': body.get('model'), 'usage': body.get('usage'),
                    'finish_reason': (body.get('choices') or [{}])[0].get('finish_reason'),
                    'content': (body.get('choices') or [{}])[0].get('message',{}).get('content')}
        return response
    except Exception as exc:
        row['error'] = type(exc).__name__
        raise
    finally:
        row['seconds'] = round(time.perf_counter()-start, 3)
        report['calls'].append(row)
        save()

httpx.AsyncClient.send = traced_send  # Observation only; forwards unchanged requests and responses.

def check(name, condition, detail=''):
    report['checks'].append({'name':name, 'passed':bool(condition), 'detail':detail})
    print(('PASS ' if condition else 'FAIL ') + name, flush=True)
    save()

def snapshot(pid, pool):
    p = preferences.profile(pid)
    return {'profile':p, 'ranking':preferences.rank(pool,p)}

def new_plan(name, city):
    return storage.create_plan({'name':f'真实验证 {STAMP} · {name}', 'destination':city, 'transit_preference':'walk'})

async def feedback(plan, conv, text, correction=False):
    start = len(report['calls'])
    intent = await orchestrator.parse_intent(text, [])
    calls = report['calls'][start:]
    check(context+' 在线模型真实返回', any(c.get('response',{}).get('content') and c.get('http_status') == 200 for c in calls))
    msg = storage.add_message(conv.conversation_id,'user',text)
    preferences.record_statement(plan.plan_id,msg.message_id,None if correction else conv.conversation_id,text,intent.preference_feedback)
    live_ok = any(c.get('response',{}).get('content') and c.get('http_status') == 200 for c in calls)
    storage.add_message(conv.conversation_id,'assistant',{'text':'真实验证记录：'+('在线模型返回成功。' if live_ok else '在线模型未成功返回，本次使用规则回退。')+'完整输入、画像和排序对照见顶部“验证记录”。'})
    return {'text':text,'feedback':intent.preference_feedback,'call_indices':list(range(start,len(report['calls'])))}

async def live_pool(city):
    pool = []
    async with httpx.AsyncClient(timeout=30) as client:
        for code in ('110101','140400','060100'):
            r = await client.get(searcher.AMAP_POI_URL,params={'key':searcher.AMAP_KEY,'city':city,'citylimit':'true','types':code,'offset':3,'page':1,'extensions':'base'})
            r.raise_for_status()
            data=r.json()
            if data.get('status') != '1':
                raise RuntimeError('Amap '+str(data.get('infocode')))
            for raw in data.get('pois',[]):
                poi=searcher._amap_to_poi(raw,'attraction')
                if poi and poi['poi_id'] not in {p['poi_id'] for p in pool}: pool.append(poi)
    return await poi_features.enrich(pool)

async def main():
    global context
    storage.init_db()
    check('真实模式且在线模型配置齐全',not llm.MOCK_MODE and llm._api_configured() and bool(searcher.AMAP_KEY))
    pools={}
    for city in ('杭州','上海','北京'):
        context=city+' 固定真实候选对照'
        pool=await live_pool(city)
        pools[city]=pool
        check(context+' 三类真实地点齐全',all(any(t in p['interest_tags'] for p in pool) for t in ('nature','art','shopping')))
        plan=new_plan(city+' 排序对照',city)
        conv=storage.create_conversation(plan.plan_id,'真实偏好输入与验证')
        case={'name':context,'plan_id':plan.plan_id,'pool_hash':hashlib.sha256(json.dumps(pool,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'steps':[]}
        report['cases'].append(case)
        before=snapshot(plan.plan_id,pool)
        case['steps'].append({'name':'中性基线',**before})
        texts=('我喜欢艺术，不喜欢购物。','纠正一下，我喜欢购物，不喜欢艺术。')
        for i,text in enumerate(texts):
            detail=await feedback(plan,conv,text,correction=i==1)
            snap=snapshot(plan.plan_id,pool)
            case['steps'].append({'name':'偏爱艺术' if i==0 else '纠正为购物',**detail,**snap})
            tag='art' if i==0 else 'shopping'
            check(context+' '+tag+' 排到首位',tag in snap['ranking'][0]['interest_tags'])
            check(context+' '+tag+' 权重0.09',snap['profile']['dimensions'][tag]['weight']==.09)
        check(context+' 相反画像改变第一名',case['steps'][1]['ranking'][0]['poi_id']!=case['steps'][2]['ranking'][0]['poi_id'])
        for poi in case['steps'][-1]['ranking']:
            storage.create_card({'plan_id':plan.plan_id,'type':'attraction','title':poi['title'],'lat':poi['lat'],'lng':poi['lng'],'status':'candidate',
                'source_urls':poi['source_urls'],'facts':[{'k':'验证分数','v':str(poi['profile_score'])},{'k':'偏好排序依据','v':poi['recommendation_reason']}],
                'interest_data':{'poi_id':poi['poi_id'],'typecode':poi['typecode'],'features':poi['interest_tags'],'source':poi['tag_source'],'coord_system':'gcj02'}})
        save()

    context='真实卡片行为与HTTP接口'
    plan=new_plan('行为增量与撤销','杭州')
    poi=next(p for p in pools['杭州'] if 'art' in p['interest_tags'])
    card=storage.create_card({'plan_id':plan.plan_id,'type':'attraction','title':poi['title'],'status':'candidate','source_urls':poi['source_urls'],'lat':poi['lat'],'lng':poi['lng'],
        'interest_data':{'poi_id':poi['poi_id'],'typecode':poi['typecode'],'features':poi['interest_tags'],'source':poi['tag_source'],'coord_system':'gcj02'}})
    node={'node_id':storage.new_id('node'),'card_id':card.card_id,'x':10,'y':10}
    case={'name':context,'plan_id':plan.plan_id,'steps':[]}
    report['cases'].append(case)
    async with httpx.AsyncClient(base_url='http://127.0.0.1:5045',timeout=180) as client:
        async def action(name,nodes,source,weight):
            r=await client.put(f'/api/plans/{plan.plan_id}/canvas',json={'nodes':nodes,'edges':[],'source':source})
            r.raise_for_status()
            p=(await client.get(f'/api/plans/{plan.plan_id}/preferences')).json()
            case['steps'].append({'name':name,'profile':p,'ranking':preferences.rank(pools['杭州'],p)})
            check(name,p['dimensions']['art']['weight']==weight)
            return p
        first=await action('主动添加：艺术权重0.01',[node],'canvas',.01)
        repeat=await action('重复保存不重复学习',[node],'canvas',.01)
        check('重复保存无新增事件',first['event_count']==repeat['event_count'])
        moved={**node,'y':120}
        await action('拖动不改变兴趣',[moved],'canvas',.01)
        await action('普通删除不构成负偏好',[],'canvas',.01)
        await action('同一POI重复加入不累积',[moved],'canvas',.01)
        await action('撤销加入取消学习',[],'undo',0)
        await action('重做恢复学习',[moved],'redo',.01)
        r=await client.post(f'/api/plans/{plan.plan_id}/preferences',json={'content':'不喜欢艺术'})
        r.raise_for_status()
        p=r.json()
        case['steps'].append({'name':'网页纠正接口：不喜欢艺术','profile':p,'ranking':preferences.rank(pools['杭州'],p)})
        check('HTTP纠正覆盖弱反馈',p['dimensions']['art']['weight']==-.09)
        status=(await client.get('/api/status')).json()
        check('运行中的网页服务在线模型已验证',status.get('api_verified') is True)
        report['server_status']={k:status.get(k) for k in ('mock_mode','api_verified','active_provider')}
        other=(await client.get(f"/api/plans/{report['cases'][0]['plan_id']}/preferences")).json()
        check('不同计划画像隔离',other['dimensions']['shopping']['weight']==.09)
        (await client.delete(f'/api/plans/{plan.plan_id}/preferences')).raise_for_status()
        p=(await client.get(f'/api/plans/{plan.plan_id}/preferences')).json()
        case['steps'].append({'name':'清空后恢复中性，先前事件已存入本报告','profile':p,'ranking':preferences.rank(pools['杭州'],p)})
        check('清空画像归零',p['event_count']==0 and all(d['weight']==0 for d in p['dimensions'].values()))

    for city in ('杭州','上海'):
        context=city+' 原始行程生成链路'
        plan=new_plan(city+' 实际生成链路',city)
        conv=storage.create_conversation(plan.plan_id,'生成验证')
        skeleton=Skeleton(slots=[Slot(day=1,slot_index=0,slot_type='attraction',start='09:00',end='11:00')])
        case={'name':context,'plan_id':plan.plan_id,'steps':[],'note':'真实生产函数、原始搜索池k=8、单景点骨架；不测试跨点路线。两次独立实时搜索，不作为严格因果对照。'}
        report['cases'].append(case)
        for label,text in (('中性生成',None),('偏好生成','喜欢自然，喜欢户外，不喜欢购物。')):
            if text: await feedback(plan,conv,text)
            start=len(report['calls'])
            cards,routes=await assembler.build_itinerary(plan.plan_id,skeleton,city)
            with storage._session() as session:
                card_features=[session.get(storage.CardInterest,c.card_id).model_dump() for c in cards]
            case['steps'].append({'name':label,'profile':preferences.profile(plan.plan_id),'cards':[c.model_dump(mode='json') for c in cards],'card_features':card_features,'call_indices':list(range(start,len(report['calls'])))})
            check(context+' '+label+' 真实来源卡片',bool(cards) and all(any('amap.com/place/' in u for u in c.source_urls) for c in cards))
            if text:
                check(context+' 推荐依据保存到卡片',any(any(f['k']=='偏好排序依据' for f in c.facts) for c in cards))
                check(context+' 模型补充标签真正用于选卡',any(x['source']=='llm_grounded' and x['features'] for x in card_features))
                check(context+' 画像改变生成的首选地点',bool(cards) and cards[0].title!=case['steps'][0]['cards'][0]['title'])
        check(context+' 自动生成不额外学习',preferences.profile(plan.plan_id)['event_count']==1)
        save()

    context='约束和持续反馈'
    plan=new_plan('表达边界与持续学习','北京')
    conv=storage.create_conversation(plan.plan_id,'表达边界')
    case={'name':context,'plan_id':plan.plan_id,'steps':[]}
    report['cases'].append(case)
    for text,expected in [('我喜欢艺术。',.09),('我喜欢艺术。',.2601),('美术馆太远，时间不够，今天不去。',.2601),('纠正一下，我不讨厌艺术。',0)]:
        detail=await feedback(plan,conv,text)
        snap=snapshot(plan.plan_id,pools['北京'])
        case['steps'].append({'name':text,**detail,**snap})
        check(text,snap['profile']['dimensions']['art']['weight']==expected)
    text='我对绘画很感兴趣。'
    detail=await feedback(plan,conv,text)
    snap=snapshot(plan.plan_id,pools['北京'])
    case['steps'].append({'name':'模型增量解析：'+text,**detail,**snap})
    check('表达未被简单规则命中',not preferences.explicit_feedback(text))
    check('模型有效证据使艺术权重变为0.09',snap['profile']['dimensions']['art']['weight']==.09 and any(x['tag']=='art' and x['direction']==1 for x in detail['feedback']))
    report['status']='passed' if all(c['passed'] for c in report['checks']) else 'has_failures'
    save()
    print('REPORT '+str(OUT),flush=True)

if __name__=='__main__':
    try: asyncio.run(main())
    except Exception as exc:
        report['status']='interrupted'
        report['error']=type(exc).__name__
        save()
        print('INTERRUPTED '+type(exc).__name__,flush=True)
        raise SystemExit(1)
