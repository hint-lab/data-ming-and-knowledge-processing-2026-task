"""Build verified presentation plans first; publish deletes the backed-up old plans only after checks pass."""
import asyncio,json,os,sys,sqlite3,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(MOCK_MODE='false',LLM_PROVIDER='api',LLM_DISABLE='0')
import httpx
from server import storage,searcher,poi_features,preferences

OUT=ROOT/'data/reports/showcase-20261105.json'
r=json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {'date':'2026-11-05','plans':[],'checks':[],'calls':[]}
def save():OUT.write_text(json.dumps(r,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def check(name,value):
    r['checks'].append({'name':name,'passed':bool(value)});save()
    print(('PASS ' if value else 'FAIL ')+name,flush=True)
    if not value:raise AssertionError(name)

async def main():
    async with httpx.AsyncClient(base_url='http://127.0.0.1:5045',timeout=180) as c:
        async def api(method,path,data=None):
            start=time.perf_counter();res=await c.request(method,path,json=data);res.raise_for_status()
            r['calls'].append({'path':path,'ms':round((time.perf_counter()-start)*1000),'status':res.status_code});save()
            return res.json()
        if '--publish' in sys.argv:
            check('三个案例均已完成',len(r['plans'])==3 and all(p.get('complete') for p in r['plans']))
            check('全部检查通过',all(x['passed'] for x in r['checks']))
            for pid in r['old_plan_ids']:
                res=await c.delete('/api/plans/'+pid)
                if res.status_code not in [200,404]:res.raise_for_status()
            r['published']=True;save();print('PUBLISHED',flush=True);return
        if 'backup' not in r:
            r['old_plan_ids']=[p.plan_id for p in storage.list_plans()]
            backup=ROOT/'data/backup/before-showcase-20261105.db';backup.parent.mkdir(parents=True,exist_ok=True)
            with sqlite3.connect(storage.DB_PATH) as src,sqlite3.connect(backup) as dest:src.backup(dest)
            r['backup']=str(backup);save()
        specs=[
            {'name':'01 杭州｜偏好改变推荐','city':'杭州','titles':['浙江美术馆','韩美林艺术馆','杭州湖滨in77'],
             'planned':2,'stays':[60,60,90],'statement':'我喜欢艺术和摄影，不喜欢购物。','window':['09:00','18:00'],
             'intro':'展示重点：自然语言偏好 → 候选排序变化 → 真实购物地点插入。先看艺术偏好，再纠正为购物偏好，最后保留已确认的三站行程。'},
            {'name':'02 上海｜自然慢游与持续学习','city':'上海','titles':['上海鲁迅公园','四川北路公园','静安雕塑公园'],
             'planned':3,'stays':[75,45,60],'statement':'我喜欢自然风景和户外散步，不喜欢购物。','window':['09:00','18:00'],
             'intro':'展示重点：真实公园路线、自然偏好、加入画板后的行为学习。可以拖动卡片、修改停留时间或单段交通，然后查看偏好画像与求建议。'},
            {'name':'03 北京｜历史文化与时间窗','city':'北京','titles':['故宫博物院','景山公园','北海公园'],
             'planned':3,'stays':[150,45,75],'statement':'我喜欢历史文化和建筑，不喜欢购物。','window':['09:00','18:00'],
             'intro':'展示重点：时间窗判断与逐段交通。三站路线已连接；“求建议”按停留和交通逐项计算。场馆开放、入场口和预约请出发前向官方核实。'}]
        for spec in specs:
            previous=next((p for p in r['plans'] if p['name']==spec['name']),None)
            if previous and previous.get('complete'):continue
            if previous:
                await c.delete('/api/plans/'+previous['id']);r['plans'].remove(previous);save()
            pois=[]
            for title in spec['titles']:
                start=time.perf_counter()
                res=await c.get(searcher.AMAP_POI_URL,params={'key':searcher.AMAP_KEY,'city':spec['city'],'citylimit':'true','keywords':title,'offset':10,'extensions':'all'})
                res.raise_for_status();data=res.json()
                raw=next((x for x in data.get('pois',[]) if x['name']==title),None)
                if raw is None:raise ValueError('未找到准确地点：'+title+'；返回：'+str([x['name'] for x in data.get('pois',[])]))
                poi=searcher._amap_to_poi(raw,'attraction');assert poi
                photos=raw.get('photos') or []
                poi['image_local']=next((x['url'] for x in photos if isinstance(x.get('url'),str) and x['url'].startswith('https://')),None)
                pois.append(poi)
                r['calls'].append({'provider':'高德地点搜索','query':title,'city':spec['city'],'ms':round((time.perf_counter()-start)*1000),'response':raw});save()
            pois=await poi_features.enrich(pois)
            plan=await api('POST','/api/plans',{'name':spec['name'],'destination':spec['city'],'day_windows':[{'day':1,'start':spec['window'][0],'end':spec['window'][1]}]})
            pid=plan['plan_id'];base='/api/plans/'+pid
            row={'id':pid,'name':spec['name'],'pois':pois};r['plans'].append(row);save()
            conv=await api('POST',base+'/conversations',{'title':'案例讲解与实际操作'})
            cid=conv['conversation_id'];row['conversation_id']=cid
            storage.add_message(cid,'assistant',{'text':spec['intro']+'\n\n地点与交通来自真实高德接口；停留时长是可修改的演示规划值，不是场馆承诺。本案例已整理为可直接操作的展示行程。'})
            async def chat(text):
                start=time.perf_counter();res=await c.post('/api/conversations/'+cid+'/messages',json={'content':text});res.raise_for_status()
                check(spec['city']+'自然语言请求正常：'+text,'event: error' not in res.text)
                r['calls'].append({'provider':'应用自然语言接口（真实模型）','request':text,'ms':round((time.perf_counter()-start)*1000),'events':res.text});save()
            await chat(spec['statement'])
            before=await api('GET',base+'/preferences');row['profile_before_canvas']=before
            ranked=preferences.rank(pois,before);row['ranking_before']=[{'title':p['title'],'score':p['profile_score'],'reason':p['recommendation_reason']} for p in ranked]
            cards=[]
            for i,p in enumerate(pois[:spec['planned']]):
                card=storage.create_card({'plan_id':pid,'title':p['title'],'type':'attraction','subtitle':p['subtitle'],
                    'day':1,'slot_index':i,'stay_minutes':spec['stays'][i],'lat':p['lat'],'lng':p['lng'],
                    'image_local':p['image_local'],'source_urls':p['source_urls'],'facts':p['facts'],
                    'tips':['开放时间与预约要求以场馆官方信息为准。'],
                    'interest_data':{'poi_id':p['poi_id'],'typecode':p['typecode'],'features':p['interest_tags'],'source':p['tag_source'],'coord_system':'gcj02'}})
                cards.append(card)
            nodes=[{'node_id':storage.new_id('node'),'card_id':card.card_id,'x':60,'y':40+i*210} for i,card in enumerate(cards)]
            edges=[]
            for i in range(len(cards)-1):
                route=await api('POST','/api/routes',{'plan_id':pid,'from_card_id':cards[i].card_id,'to_card_id':cards[i+1].card_id,'mode':'auto'})
                check(spec['city']+'真实路线 '+route['from_name']+'→'+route['to_name'],not str(route.get('map_image_local') or '').endswith('.svg'))
                edges.append({'edge_id':storage.new_id('edge'),'from_node_id':nodes[i]['node_id'],'to_node_id':nodes[i+1]['node_id'],'route_id':route['route_id']})
            await api('PUT',base+'/canvas',{'nodes':nodes,'edges':edges})
            row['profile_after_canvas']=await api('GET',base+'/preferences')
            check(spec['city']+'添加行为已记录',row['profile_after_canvas']['event_count']>before['event_count'])
            storage.add_message(cid,'assistant',{'text':'已把真实地点连接成可编辑行程。点击每条连线可单独更换交通；卡片上的＋/−调整停留。下方展示当前行程地点。','card_ids':[card.card_id for card in cards]})
            if spec['city']=='杭州':
                await chat('纠正一下，我现在喜欢购物，不喜欢艺术。')
                after=await api('GET',base+'/preferences');ranked_after=preferences.rank(pois,after)
                row['ranking_after']=[{'title':p['title'],'score':p['profile_score'],'reason':p['recommendation_reason']} for p in ranked_after]
                check('同一批真实候选随偏好改变排序',ranked[0]['title']!=ranked_after[0]['title'] and ranked_after[0]['title']=='杭州湖滨in77')
                storage.add_message(cid,'assistant',{'text':'同一批真实候选的对照结果：\n艺术偏好时首选「'+ranked[0]['title']+'」；纠正为购物偏好后首选「'+ranked_after[0]['title']+'」。\n这是对相同候选实际调用项目排序函数得到的结果；原画板保留，偏好不会自动删除已有地点。'})
                await chat('推荐个购物地点增加进去')
                proposed=storage.list_messages(cid)[-1].content
                check('购物建议使用真实地点',bool(proposed.get('proposal')) and proposed['proposal'].get('data_source')=='amap')
                result=await api('POST',base+'/canvas/init')
                check('确认插入后保留原两站并增加购物地点',len(result['nodes'])==3 and all(n['card_id'] in [x['card_id'] for x in result['nodes']] for n in nodes))
                storage.add_message(cid,'assistant',{'text':'演示准备时已实际执行“一键修改”：原有两站保留，新增购物地点与相邻交通已保存。你可以继续提出新的添加要求。'})
            suggestion=await api('POST',base+'/canvas/suggest');row['suggestion']=suggestion
            check(spec['city']+'完整行程能放入时间窗',any('可放入时间窗' in x['text'] for x in suggestion['suggestions']) and all(x['severity']=='info' for x in suggestion['suggestions']))
            final_canvas=await api('GET',base+'/canvas');final_cards=await api('GET',base+'/cards')
            check(spec['city']+'画板节点全部连通',len(final_canvas['nodes'])==3 and len(final_canvas['edges'])==2)
            for edge in final_canvas['edges']:
                route=await api('GET','/api/routes/'+edge['route_id'])
                check(spec['city']+'最终路段不是估算 '+route['route_id'],not str(route.get('map_image_local') or '').endswith('.svg'))
            row['canvas']=final_canvas;row['cards']=final_cards
            storage.add_message(cid,'assistant',{'text':'当前行程检查：'+suggestion['facts']+'。\n'+suggestion['suggestions'][0]['text']+'\n\n展示操作：① 点“偏好画像”查看已学习偏好；② 到“画板”修改单段交通或停留；③ 点“求建议”查看重新计算；④ 切换地图查看地点分布。刷新或切换计划后仍保留修改。','card_ids':[n['card_id'] for n in final_canvas['nodes']]})
            row['complete']=True;save();print('COMPLETE '+spec['name'],flush=True)
        r['prepared']=True;save()

asyncio.run(main())
