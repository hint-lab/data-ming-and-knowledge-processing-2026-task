"""Real Amap routes; generated user settings explicitly distinguished from provider data."""
import json, os, sys, time
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(MOCK_MODE='false', LLM_DISABLE='0', LLM_PROVIDER='api')
import httpx
from server import searcher, storage

OUT=ROOT/'web/static/transport-verification.json'
r={'time':datetime.now().isoformat(),'status':'running','checks':[], 'calls':[], 'routes':[],
   'method':'地点和交通耗时来自真实高德调用；停留60分钟、时间窗和修改动作是验证输入。自动推荐是距离规则，不表示比较过实时最快交通。'}
def save(): OUT.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
def check(name,ok,detail=None):
    r['checks'].append({'name':name,'passed':bool(ok),'detail':detail});save();print(('PASS ' if ok else 'FAIL ')+name,flush=True)

with httpx.Client(timeout=100) as c:
    base='http://127.0.0.1:5045'
    def api(method,path,body=None):
        start=time.perf_counter();response=c.request(method,base+path,json=body);response.raise_for_status()
        result=response.json();r['calls'].append({'path':path,'ms':round((time.perf_counter()-start)*1000,2),'status':response.status_code})
        return result
    if '--after-restart' in sys.argv:
        r=json.loads(OUT.read_text(encoding='utf-8'))
        canvas=api('GET',f"/api/plans/{r['plan_id']}/canvas")
        check('服务重启后逐段选择与画板完全保留',canvas==r['before_restart'])
        routes=[api('GET','/api/routes/'+e['route_id']) for e in canvas['edges']]
        check('重启后手动骑行与另一段公交均保留',[x['mode'] for x in routes]==['bike','transit'])
        r['status']='passed' if all(x['passed'] for x in r['checks']) else 'issues_found';save();sys.exit(0)
    pois=[]
    for title in ['浙江美术馆','雷峰塔景区','韩美林艺术馆']:
        start=time.perf_counter()
        resp=c.get(searcher.AMAP_POI_URL,params={'key':searcher.AMAP_KEY,'city':'杭州','citylimit':'true','keywords':title,'offset':10})
        resp.raise_for_status();data=resp.json()
        raw=next(p for p in data['pois'] if p['name']==title)
        pois.append(searcher._amap_to_poi(raw,'attraction'))
        r['calls'].append({'provider':'高德地点搜索','query':title,'ms':round((time.perf_counter()-start)*1000,2),'response':raw})
    r['pois']=pois
    plan=api('POST','/api/plans',{'name':'真实示例8｜逐段交通与时间窗验证','destination':'杭州'})
    pid=r['plan_id']=plan['plan_id'];path='/api/plans/'+pid
    cards=[]
    for i,p in enumerate(pois):
        card=storage.create_card({'plan_id':pid,'title':p['title'],'type':'attraction','lat':p['lat'],'lng':p['lng'],
            'day':1,'slot_index':i,'stay_minutes':60,'source_urls':p['source_urls'],
            'interest_data':{'poi_id':p['poi_id'],'coord_system':'gcj02','features':{},'source':'amap'}})
        cards.append(card)
    nodes=[{'node_id':'transport_'+str(i),'card_id':card.card_id,'x':50,'y':40+i*280} for i,card in enumerate(cards)]
    edges=[]
    for i in range(2):
        route=api('POST','/api/routes',{'plan_id':pid,'from_card_id':cards[i].card_id,'to_card_id':cards[i+1].card_id,'mode':'auto'})
        r['routes'].append({'action':'自动推荐','route':route})
        check('第'+str(i+1)+'段取得真实高德路线',not str(route.get('map_image_local') or '').endswith('.svg') and route['duration_min']>0,route)
        edges.append({'edge_id':'transport_edge_'+str(i),'from_node_id':nodes[i]['node_id'],'to_node_id':nodes[i+1]['node_id'],'route_id':route['route_id']})
    check('初始推荐能在同一行程混合步行与公交',[x['route']['mode'] for x in r['routes']]==['walk','transit'])
    api('PUT',path+'/canvas',{'nodes':nodes,'edges':edges})
    for mode in ['drive','bike']:
        route=api('POST','/api/routes',{'plan_id':pid,'from_card_id':cards[0].card_id,'to_card_id':cards[1].card_id,'mode':mode,'user_selected':True})
        r['routes'].append({'action':'手动改为'+mode,'route':route})
        check('手动'+mode+'取得真实路线且标记已选择',route['mode']==mode and route['mode_user_confirmed'] and not str(route.get('map_image_local') or '').endswith('.svg'),route)
        edges[0]['route_id']=route['route_id'];api('PUT',path+'/canvas',{'nodes':nodes,'edges':edges})
        saved=api('GET',path+'/canvas');check('修改'+mode+'只影响第一段',saved['edges'][1]['route_id']==edges[1]['route_id'])
    total=180+r['routes'][-1]['route']['duration_min']+r['routes'][1]['route']['duration_min']
    def clock(minutes):return f'{minutes//60:02d}:{minutes%60:02d}'
    for extra,label in [(30,'有富余'),(0,'刚好放下'),(-1,'超过1分钟')]:
        api('PATCH',path,{'day_windows':[{'day':1,'start':'09:00','end':clock(540+total+extra)}]})
        result=api('POST',path+'/canvas/suggest');r.setdefault('suggestions',[]).append({'case':label,'expected_total':total,'result':result})
        check('求建议：'+label,('可放入时间窗' in result['suggestions'][0]['text']) if extra>=0 else '容量 1 分钟' in result['suggestions'][0]['text'],result)
    api('PATCH',path,{'day_windows':[{'day':1,'start':'09:00','end':'18:00'}]})
    map_data=api('GET',path+'/map');r['map']=map_data
    check('地图逐段交通与画板一致',[x['mode'] for x in map_data['segments']]==['bike','transit'])
    check('地图与建议共用已保存交通耗时',sum(s['duration_min'] for s in map_data['segments'])==total-180)
    r['before_restart']=api('GET',path+'/canvas');r['status']='awaiting_restart';save()
