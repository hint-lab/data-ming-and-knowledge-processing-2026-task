"""Real end-to-end audit; observes production functions without replacing results."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(MOCK_MODE='false',LLM_DISABLE='0',LLM_PROVIDER='api')
import httpx
from server import llm, storage, orchestrator, planner, preferences, retriever
from server.schemas import Skeleton

OUT=ROOT/'web/static/itinerary-audit.json'
report={'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'running','cases':[],'checks':[],'calls':[],'findings':[]}
context='startup'
original_send=httpx.AsyncClient.send
original_skeleton=planner.llm_skeleton

def save(): OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def check(name,passed,detail=''):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail))
    print(('PASS ' if passed else 'FAIL ')+name,flush=True);save()

async def send(self,request,**kwargs):
    if request.url.host in ('127.0.0.1','localhost'): return await original_send(self,request,**kwargs)
    row={'case':context,'host':request.url.host,'path':request.url.path}
    start=time.perf_counter()
    try:
        response=await original_send(self,request,**kwargs)
        row['http_status']=response.status_code
        if request.url.host=='restapi.amap.com':
            row['params']={k:v for k,v in request.url.params.items() if k!='key'}
            if 'json' in response.headers.get('content-type',''): row['response']=response.json()
            else: row['content_type']=response.headers.get('content-type')
        else:
            body=response.json();item=(body.get('choices') or [{}])[0]
            row['response']={'content':item.get('message',{}).get('content'),'finish_reason':item.get('finish_reason'),'usage':body.get('usage')}
        return response
    except Exception as exc:
        row['error']=type(exc).__name__;raise
    finally:
        row['seconds']=round(time.perf_counter()-start,3);report['calls'].append(row);save()

async def skeleton(base,*args,**kwargs):
    result=await original_skeleton(base,*args,**kwargs)
    report['cases'][-1]['base_skeleton']=base.model_dump()
    report['cases'][-1]['used_skeleton']=result.model_dump()
    return result

httpx.AsyncClient.send=send
planner.llm_skeleton=skeleton

def minutes(s):
    h,m=map(int,s.split(':'));return h*60+m

async def main():
    global context
    storage.init_db()
    configs=[
      ('上海两日·艺术与老人约束','上海',2,'09:00','17:00','transit','elderly','请完整规划上海两天行程，我喜欢艺术，不喜欢购物，带老人，坐公交，每天九点到十七点，预算500元。'),
      ('杭州短时·自然与步行约束','杭州',1,'09:00','12:00','walk','elderly','请完整规划杭州一天行程，我喜欢自然和户外，带老人，只步行，只有上午九点到十二点有时间，预算200元。')]
    for name,city,days,start,end,mode,mates,prompt in configs:
        context=name
        windows=[{'day':d,'start':start,'end':end} for d in range(1,days+1)]
        plan=storage.create_plan({'name':'行程检查｜'+name,'destination':city,'day_windows':windows,'transit_preference':mode,'travel_mates':mates})
        conv=storage.create_conversation(plan.plan_id,'完整真实行程检查')
        case={'name':name,'plan_id':plan.plan_id,'prompt':prompt,'windows':windows,'events':[]}
        report['cases'].append(case);save()
        try:
            async for event in orchestrator.handle_message(plan,conv,prompt):
                case['events'].append(event)
            cards=storage.list_cards(plan.plan_id);routes=storage.list_routes(plan.plan_id)
            case['cards']=[c.model_dump(mode='json') for c in cards]
            case['routes']=[r.model_dump(mode='json') for r in routes]
            case['profile']=preferences.profile(plan.plan_id)
            check(name+' 对话完成',any(e['event']=='done' for e in case['events']))
            check(name+' 两日/一日均有地点',set(c.day for c in cards)==set(range(1,days+1)))
            check(name+' 卡片全部为高德来源',bool(cards) and all(any('amap.com/place/' in u for u in c.source_urls) for c in cards))
            slots=case.get('used_skeleton',{}).get('slots',[])
            violations=[s for s in slots if minutes(s['start'])<minutes(start) or minutes(s['end'])>minutes(end) or minutes(s['end'])<=minutes(s['start'])]
            case['outside_window']=violations
            check(name+' 骨架遵守每日时间窗',not violations,violations)
            day_load=[]
            for day in range(1,days+1):
                dc=[c for c in cards if c.day==day];ids={c.card_id for c in dc}
                dr=[r for r in routes if r.from_card_id in ids and r.to_card_id in ids]
                day_load.append({'day':day,'stay_min':sum(c.stay_minutes for c in dc),'route_min':sum(r.duration_min for r in dr),'route_km':round(sum(r.distance_km for r in dr),2),'available_min':minutes(end)-minutes(start),'max_leg_min':max((r.duration_min for r in dr),default=0),'max_leg_km':max((r.distance_km for r in dr),default=0)})
            case['day_load']=day_load
            check(name+' 停留加交通不超过可用时间',all(d['stay_min']+d['route_min']<=d['available_min'] for d in day_load),day_load)
            fallback=[r.route_id for r in routes if str(r.map_image_local or '').endswith('.svg')]
            case['estimated_route_ids']=fallback
            check(name+' 未静默使用估算路线',not fallback,{'estimated':len(fallback),'total':len(routes)})
            durations={ (s['day'],s['slot_index']):minutes(s['end'])-minutes(s['start']) for s in slots}
            mismatch=[{'title':c.title,'card_minutes':c.stay_minutes,'slot_minutes':durations.get((c.day,c.slot_index))} for c in cards if durations.get((c.day,c.slot_index))!=c.stay_minutes]
            case['duration_mismatches']=mismatch
            check(name+' 排程时长与卡片时长一致',not mismatch,mismatch)
            suggestions,facts=await orchestrator.build_suggestions(plan.plan_id)
            case['suggestions']=suggestions;case['facts']=facts
            check(name+' 体检能提示超时',not any(d['stay_min']+d['route_min']>d['available_min'] for d in day_load) or any(s['severity'] in ('warn','high') for s in suggestions))
            check(name+' 预算有真实金额可验证',bool(cards) and all(c.price_level for c in cards if c.type in ('hotel','meal')),'检查可用价格字段；分类档位也不等于报价。')
            if fallback or not cards:
                # User requested keeping only real examples in the app; retain audit evidence, not estimated-route plans.
                storage.delete_plan(plan.plan_id);retriever.delete_plan(plan.plan_id)
                case['plan_retained']=False
            else: case['plan_retained']=True
        except Exception as exc:
            case['error']=type(exc).__name__;check(name+' 完整链路无异常',False,type(exc).__name__)
            storage.delete_plan(plan.plan_id);retriever.delete_plan(plan.plan_id);case['plan_retained']=False
        save()
    context='离线结构约束检查'
    invalid={'slots':[{'day':1,'slot_index':0,'slot_type':'attraction','start':'18:00','end':'09:00'}]}
    accepted=True
    try: Skeleton.model_validate(invalid)
    except Exception: accepted=False
    check('骨架数据结构拒绝结束早于开始',not accepted)
    long=planner.build_skeleton(1,[{'day':1,'start':'09:00','end':'23:00'}],'elderly')
    check('老人每天景点数量上限实际生效',sum(s.slot_type=='attraction' for s in long.slots)<=2)
    report['status']='passed' if all(c['passed'] for c in report['checks']) else 'issues_found';save()
    print('FINISHED '+str(OUT),flush=True)

if __name__=='__main__':
    try: asyncio.run(main())
    except Exception as exc:
        report['status']='interrupted';report['error']=type(exc).__name__;save();raise
