"""Live persistence/latency checks plus explicitly labelled isolated fault injection."""
import asyncio
import json
import os
import sys
import time
import statistics
import subprocess
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(MOCK_MODE='false',LLM_DISABLE='0',LLM_PROVIDER='api')
import httpx
from server import storage, preferences, searcher, llm, orchestrator, amap

OUT=ROOT/'web/static/stability-verification.json'
report={'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'running','checks':[],'operations':[],'timings':{},'faults':[],'scope':'仅检查连续操作、计划隔离、服务重启持久化、接口异常和响应速度。真实服务检查与隔离故障注入分开记录。'}

def save(): OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def check(name,ok,detail=None):
    report['checks'].append({'name':name,'passed':bool(ok),'detail':detail})
    print(('PASS ' if ok else 'FAIL ')+name,flush=True);save()
def timing(name,value): report['timings'].setdefault(name,[]).append(round(value*1000,3))

def live_actions():
    c=httpx.Client(base_url='http://127.0.0.1:5045',timeout=180)
    existing=json.loads((ROOT/'web/static/verification/latest.json').read_text())['run']
    real=json.loads((ROOT/f'web/static/verification/{existing}/report.json').read_text())
    poi=next(p for p in real['cases'][0]['steps'][0]['ranking'] if 'art' in p['interest_tags'])
    plan=c.post('/api/plans',json={'name':'稳定性实测｜连续操作与重启持久化','destination':'杭州'}).json()
    other=c.post('/api/plans',json={'name':'稳定性实测｜隔离临时计划','destination':'杭州'}).json()
    pid=plan['plan_id'];oid=other['plan_id'];report['plan_id']=pid
    card=storage.create_card({'plan_id':pid,'type':'attraction','title':poi['title'],'status':'candidate','lat':poi['lat'],'lng':poi['lng'],'source_urls':poi['source_urls'],
      'interest_data':{'poi_id':poi['poi_id'],'typecode':poi['typecode'],'features':poi['interest_tags'],'source':poi['tag_source'],'coord_system':'gcj02'}})
    node={'node_id':storage.new_id('node'),'card_id':card.card_id,'x':20,'y':20}
    base=f'/api/plans/{pid}'
    def act(label,nodes,source,expected):
        start=time.perf_counter();resp=c.put(base+'/canvas',json={'nodes':nodes,'edges':[],'source':source});timing('真实画板保存',time.perf_counter()-start);resp.raise_for_status()
        p=c.get(base+'/preferences').json()
        report['operations'].append({'name':label,'source':source,'weight':p['dimensions']['art']['weight'],'expected':expected,'event_count':p['event_count'],'profile':p})
        check(label,p['dimensions']['art']['weight']==expected,{'expected':expected,'actual':p['dimensions']['art']['weight']})
        return p
    act('首次加入产生弱反馈',[node],'canvas',.01)
    first=c.get(base+'/preferences').json()
    for _ in range(10): act('连续重复保存不增加权重',[node],'canvas',.01)
    check('10次重复保存不增加事件',c.get(base+'/preferences').json()['event_count']==first['event_count'])
    moved={**node,'x':200,'y':80}
    act('拖动不更新兴趣',[moved],'canvas',.01)
    act('普通移除保留先前兴趣',[],'canvas',.01)
    act('撤销移除恢复卡片，不增加兴趣',[moved],'undo',.01)
    act('重做移除不增加兴趣',[],'redo',.01)
    before_readd=c.get(base+'/preferences').json()
    act('第二次主动加入去重',[moved],'canvas',.01)
    act('撤销第二次加入应恢复加入前画像',[],'undo',before_readd['dimensions']['art']['weight'])
    act('重做第二次加入',[moved],'redo',.01)
    for _ in range(5):
        c.get(f'/api/plans/{oid}/preferences').raise_for_status();c.get(base+'/preferences').raise_for_status()
    check('多次切换计划不串画像',all(d['weight']==0 for d in c.get(f'/api/plans/{oid}/preferences').json()['dimensions'].values()))
    foreign=c.put(f'/api/plans/{oid}/canvas',json={'nodes':[node],'edges':[],'source':'canvas'})
    check('拒绝跨计划卡片',foreign.status_code==400)
    start=time.perf_counter();resp=c.post(base+'/preferences',json={'content':'纠正一下，我喜欢艺术，不喜欢购物。'});timing('真实模型纠正接口',time.perf_counter()-start);resp.raise_for_status()
    corrected=resp.json();check('真实纠正接口覆盖弱反馈',corrected['dimensions']['art']['weight']==.09 and corrected['dimensions']['shopping']['weight']==-.09)
    report['before_restart']={'profile':corrected,'canvas':c.get(base+'/canvas').json(),'cards':c.get(base+'/cards').json()}
    for _ in range(30):
        start=time.perf_counter();r=c.get(base+'/preferences');r.raise_for_status();timing('真实画像读取',time.perf_counter()-start)
    check('多次重新读取画像稳定',c.get(base+'/preferences').json()==corrected)
    c.delete(f'/api/plans/{oid}').raise_for_status()
    save();c.close()

def restart_and_check():
    with httpx.Client(base_url='http://127.0.0.1:5045',timeout=15) as c:
        base='/api/plans/'+report['plan_id']
        after={k:c.get(base+'/'+suffix).json() for k,suffix in [('profile','preferences'),('canvas','canvas'),('cards','cards')]}
        for k in after: check('服务重启后'+{'profile':'画像和事件','canvas':'画板位置','cards':'卡片状态'}[k]+'保持一致',after[k]==report['before_restart'][k])
        report['after_restart']=after

async def external_latency():
    for i in range(3):
        t=time.perf_counter();pois=await searcher._amap_search('杭州','attraction',3);timing('真实高德地点搜索',time.perf_counter()-t)
        check('真实高德搜索 '+str(i+1),bool(pois) and all(p['data_source']=='amap' for p in pois))
        t=time.perf_counter();intent=await orchestrator.parse_intent('我对绘画很感兴趣。',[]);timing('真实模型偏好解析',time.perf_counter()-t)
        check('真实模型解析 '+str(i+1),llm._api_verified and any(x['tag']=='art' for x in intent.preference_feedback))

async def faults():
    original_client=httpx.AsyncClient
    def factory(handler):
        return lambda **kw:original_client(transport=httpx.MockTransport(handler),**kw)
    request=httpx.Request('GET','https://example.invalid')
    for label,error in [('超时',httpx.ReadTimeout('injected',request=request)),('429限流',429),('500错误',500),('非JSON响应','bad_json')]:
        def handler(req):
            if isinstance(error,Exception):raise error
            if error=='bad_json':return httpx.Response(200,text='invalid JSON')
            return httpx.Response(error,json={'error':'injected'})
        t=time.perf_counter()
        with patch.object(searcher.httpx,'AsyncClient',factory(handler)):
            result=await searcher.search_pois('杭州','attraction')
        report['faults'].append({'service':'高德搜索','case':label,'method':'隔离故障注入，非线上故障','result':'返回空候选' if result==[] else '产生候选','handling_ms':round((time.perf_counter()-t)*1000,3)})
        check('注入高德'+label+'不伪造地点',result==[])
    for label,error in [('超时',httpx.ReadTimeout('injected',request=request)),('401鉴权失败',401),('429限流',429),('空回答','empty'),('截断JSON','truncated')]:
        def handler(req):
            if isinstance(error,Exception):raise error
            if isinstance(error,int):return httpx.Response(error,json={'error':'injected'})
            return httpx.Response(200,json={'choices':[{'message':{'content':'' if error=='empty' else '{"preference_feedback":['},'finish_reason':'length'}]})
        with patch.object(llm.httpx,'AsyncClient',factory(handler)),patch.object(llm,'_api_verified',False),patch.object(llm,'_api_error',None):
            t=time.perf_counter();intent=await orchestrator.parse_intent('我喜欢艺术，不喜欢购物。',[])
            verified=llm._api_verified;apierror=llm._api_error
        values={x['tag']:x['direction'] for x in intent.preference_feedback}
        report['faults'].append({'service':'模型解析','case':label,'method':'隔离故障注入，非线上故障','result':values,'api_verified':verified,'api_error':apierror,'handling_ms':round((time.perf_counter()-t)*1000,3)})
        check('注入模型'+label+'仍能规则识别明确偏好',values.get('art')==1 and values.get('shopping')==-1)
        if error=='truncated':check('截断JSON拒绝后使用有效规则反馈',values=={'art':1,'shopping':-1},{'api_verified只代表接口连接':verified,'rule_fallback':True})
    async def timeout_route(*args,**kwargs):raise httpx.ReadTimeout('injected')
    with tempfile.TemporaryDirectory() as tmp,patch.object(amap,'MEDIA_DIR',Path(tmp)),patch.object(amap,'_route_real',timeout_route):
        route=await amap.compute_route({'title':'测试起点','lat':30.23,'lng':120.15},{'title':'测试终点','lat':30.25,'lng':120.17},'walk')
        estimated=str(route.get('map_image_local','')).endswith('.svg')
    report['faults'].append({'service':'高德路线','case':'超时','method':'隔离故障注入，不写入用户计划','result':route,'estimate_explicitly_marked':bool(route.get('estimated') or route.get('data_source')=='estimate')})
    check('路线超时不把估算当成真实结果',not estimated or bool(route.get('estimated')),{'estimated_fallback':estimated,'has_explicit_flag':bool(route.get('estimated'))})

async def main():
    if '--after-restart' not in sys.argv:
        live_actions();report['status']='awaiting_restart';save();return
    report.update(json.loads(OUT.read_text(encoding='utf-8')))
    restart_and_check();await external_latency();await faults()
    report['latency_summary']={name:{'samples':len(a),'median_ms':round(statistics.median(a),2),'max_ms':max(a),'note':'小样本本机测量，不是生产SLA；故障注入耗时不是实际等待超时时长。'} for name,a in report['timings'].items()}
    report['status']='passed' if all(x['passed'] for x in report['checks']) else 'issues_found';save()
    print('FINISHED',report['status'],flush=True)

if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as exc:report['status']='interrupted';report['error']=type(exc).__name__;save();raise
