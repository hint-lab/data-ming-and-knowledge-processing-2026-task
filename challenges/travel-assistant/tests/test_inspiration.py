"""Inspiration acceptance: isolated SQLite and deterministic provider fixtures."""
import asyncio
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import numpy as np
from PIL import Image
from sqlmodel import SQLModel, create_engine, select
from sqlalchemy.pool import StaticPool
from server import storage
from server import inspiration_storage as db
from server import inspiration_import as imp
from server import inspiration_recommend as rec
from server import inspiration_plan as planner
from server import inspiration_apply as applying
from server import inspiration_api as api
from server.inspiration_schemas import Settings, Extraction, Problem
from server.inspiration_cluster import cluster, independent_groups, unit, canonical
from server.main import app

def poi(pid='p1', origin='imported', **patches):
    value={'poi_id':pid,'name':'测试公园'+pid,'typecode':'110101','category':'公园','citycode':'021','adcode':'310000','address':'测试街道','lng':121.47,'lat':31.23,'coord_system':'gcj02','origin':origin,'mention_ids':[],'evidence_ids':['e1'],'objective_tags':['公园','户外','散步'],'attributed_atmospheres':[],'opening_hours_raw':None,'verified_at':db.now(),'required':False,'excluded':False,'accepted':origin!='external','stay_minutes':60,'match_level':'evidence','score':.8,'score_parts':{},'reason':'测试来源','limitations':[],'vector':[1.,0.]}
    value.update(patches);return value

def fragment(fid='f1',sid='s1',**kw):
    f={'fragment_id':fid,'source_id':sid,'mention_ids':[],'activities':['散步'],'environments':['公园'],'atmospheres':[],'pace':'slow','time_hint':'any','polarity':'positive','evidence_ids':['e1'],'evidence_quality':.9,'state':'usable'};f.update(kw);f['canonical']=canonical(f);return f

def theme(**kw):
    value={'theme_id':'t1','name':'公园散步','fragment_ids':['f1'],'centroid':[1.,0.],'medoid_fragment_id':'f1','weight':1.,'raw_weight':1.,'independent_sources':1,'importance':1,'confirmed':True,'polarity':'positive','avoid_confirmed':False,'coverage':0,'activities':['散步'],'environments':['公园'],'atmospheres':[],'query_keys':[],'unmet_reason':None};value.update(kw);return value

class FakeLegs:
    def __init__(self,minutes=10,provenance='amap'): self.minutes=minutes;self.provenance=provenance
    async def get(self,a,b,real=True):
        return {'from_poi_id':a['poi_id'],'to_poi_id':b['poi_id'],'mode':'walk','distance_m':100,'duration_min':self.minutes,'provenance':self.provenance,'polyline':[[a['lng'],a['lat']],[b['lng'],b['lat']]]}

class Algorithms(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_retries_blank_answer_and_reads_fenced_json(self):
        from server.inspiration_qwen import Qwen

        client = Qwen()
        blank = {'choices': [{'finish_reason': 'stop', 'message': {'content': '   '}}]}
        valid = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': '```json\n{"mentions":[],"fragments":[]}\n```'}}]}
        with patch.dict('os.environ', {'INSPIRATION_TEXT_BASE_URL': 'https://example.test/v1',
                                      'INSPIRATION_TEXT_MODEL': 'deepseek-flash'}), \
             patch.object(client, 'request', new=AsyncMock(side_effect=[blank, valid])) as request:
            result = await client.extract('原文没有可提取地点或体验。', Extraction)

        self.assertEqual(result.mentions, [])
        self.assertEqual(request.await_count, 2)
        for call in request.await_args_list:
            body = call.args[1]
            self.assertEqual(body['thinking'], {'type': 'disabled'})
            self.assertIn('示例输出', body['messages'][0]['content'])
        self.assertIn('上次未返回符合要求', request.await_args.args[1]['messages'][0]['content'])

    async def test_deepseek_vision_request_uses_vision_config(self):
        from server.inspiration_qwen import Qwen

        captured = []
        original = httpx.AsyncClient

        def respond(request):
            captured.append((request, json.loads(request.content)))
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
                'content': '{"mentions":[],"fragments":[]}'}}]})

        def http_client(**kwargs):
            return original(transport=httpx.MockTransport(respond), **kwargs)

        env = {'INSPIRATION_VISION_BASE_URL': 'https://vision.example.test/v1/',
               'INSPIRATION_VISION_API_KEY': 'vision-test-only'}
        image = 'data:image/jpeg;base64,dGVzdA=='
        with patch.dict('os.environ', env, clear=True), \
             patch.object(httpx, 'AsyncClient', side_effect=http_client):
            result = await Qwen().extract('提取截图内容。', Extraction, images=[image])

        self.assertEqual(result.mentions, [])
        request, body = captured[0]
        self.assertEqual(str(request.url), 'https://vision.example.test/v1/chat/completions')
        self.assertEqual(request.headers['Authorization'], 'Bearer vision-test-only')
        self.assertEqual(body['model'], 'deepseek-flash')
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertEqual(body['thinking'], {'type': 'disabled'})
        self.assertNotIn('enable_thinking', body)
        content = body['messages'][0]['content']
        self.assertEqual([block['type'] for block in content], ['text', 'image_url'])
        self.assertIn('提取截图内容。', content[0]['text'])
        self.assertEqual(content[1]['image_url'], {'url': image})

    async def test_qwen_vision_fallback_request_is_unchanged(self):
        from server.inspiration_qwen import Qwen

        original = httpx.AsyncClient
        cases = (
            ({'INSPIRATION_QWEN_BASE_URL': 'https://qwen.example.test/v1/',
              'DASHSCOPE_API_KEY': 'qwen-test-only'},
             'https://qwen.example.test/v1/chat/completions'),
            ({'INSPIRATION_QWEN_WORKSPACE_ID': 'workspace',
              'DASHSCOPE_API_KEY': 'qwen-test-only'},
             'https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions'),
        )
        for env, url in cases:
            with self.subTest(url=url):
                captured = []

                def respond(request):
                    captured.append((request, json.loads(request.content)))
                    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
                        'content': '{"mentions":[],"fragments":[]}'}}]})

                def http_client(**kwargs):
                    return original(transport=httpx.MockTransport(respond), **kwargs)

                with patch.dict('os.environ', env, clear=True), \
                     patch.object(httpx, 'AsyncClient', side_effect=http_client):
                    result = await Qwen().extract('提取截图内容。', Extraction,
                                                  images=['data:image/jpeg;base64,dGVzdA=='])

                self.assertEqual(result.mentions, [])
                request, body = captured[0]
                self.assertEqual(str(request.url), url)
                self.assertEqual(request.headers['Authorization'], 'Bearer qwen-test-only')
                self.assertEqual(body['model'], 'qwen3-vl-plus')
                self.assertFalse(body['enable_thinking'])
                self.assertNotIn('thinking', body)
                self.assertEqual([block['type'] for block in body['messages'][0]['content']],
                                 ['text', 'image_url'])

    def test_two_clusters_order_independent(self):
        fs=[fragment('a'),fragment('b'),fragment('c'),fragment('d')];vs={'a':[1,0],'b':[.99,.1],'c':[0,1],'d':[.1,.99]}
        a=cluster(fs,vs,{});b=cluster(list(reversed(fs)),vs,{})
        self.assertEqual(len(a),2);self.assertEqual([x['fragment_ids'] for x in a],[x['fragment_ids'] for x in b])

    def test_diameter_blocks_chain(self):
        gram=np.array([[1,.8,.4],[.8,1,.8],[.4,.8,1]])
        vs=np.linalg.cholesky(gram)
        result=cluster([fragment(str(i)) for i in range(3)],{str(i):v for i,v in enumerate(vs)}, {})
        self.assertEqual(sorted(len(t['fragment_ids']) for t in result),[1,2])

    def test_zero_empty_single(self):
        with self.assertRaises(ValueError): unit([0,0])
        with self.assertRaises(ValueError): unit([math.nan,1])
        self.assertEqual(cluster([],{},{}),[])
        self.assertEqual(len(cluster([fragment()],{'f1':[1,0]},{})),1)

    def test_independent_duplicates(self):
        sources=[{'source_id':str(i),'text':'同一篇老街攻略'*30} for i in range(3)]
        groups=independent_groups(sources,{})
        themes=cluster([fragment(str(i),str(i)) for i in range(3)],{str(i):[1,0] for i in range(3)},groups)
        self.assertEqual(themes[0]['independent_sources'],1)

    def test_evidence_invented_quote_rejected(self):
        b=imp.block('s1','沿公园散步','text')
        result=Extraction.model_validate({'mentions':[],'fragments':[{'mention_local_ids':[],'activity':['散步'],'environment':['公园'],'atmosphere':[],'pace':'slow','time_hint':'any','polarity':'positive','evidence':[{'block_id':b['block_id'],'quote':'不存在的引文'}]}]})
        ms,fs,es,errors=imp.materialize({'source_id':'s1'},[b],result)
        self.assertEqual(fs,[]);self.assertEqual(errors[0]['code'],'EVIDENCE_NOT_FOUND')

    def test_location_free_kept(self):
        b=imp.block('s1','喜欢在安静老街散步','text')
        result=Extraction.model_validate({'mentions':[],'fragments':[{'mention_local_ids':[],'activity':['散步'],'environment':['老街'],'atmosphere':['安静'],'pace':'slow','time_hint':'any','polarity':'positive','evidence':[{'block_id':b['block_id'],'quote':b['normalized_text']}]}]})
        _,fs,_,_=imp.materialize({'source_id':'s1'},[b],result)
        self.assertEqual(fs[0]['state'],'usable');self.assertEqual(fs[0]['mention_ids'],[])

    def test_visual_requires_confirmation(self):
        b=imp.block('s1','海边有沙滩','visual','a1','tile1')
        result=Extraction.model_validate({'mentions':[],'fragments':[{'mention_local_ids':[],'activity':[],'environment':['海边'],'atmosphere':['安静'],'pace':'unknown','time_hint':'any','polarity':'neutral','evidence':[{'block_id':b['block_id'],'quote':b['normalized_text']}]}]})
        _,fs,_,_=imp.materialize({'source_id':'s1'},[b],result)
        self.assertEqual(fs[0]['state'],'needs_confirmation');self.assertEqual(fs[0]['atmospheres'],[])

    def test_abstract_needs_detail(self):
        b=imp.block('s1','太治愈了','text')
        result=Extraction.model_validate({'mentions':[],'fragments':[{'mention_local_ids':[],'activity':[],'environment':[],'atmosphere':['浪漫'],'pace':'unknown','time_hint':'any','polarity':'positive','evidence':[{'block_id':b['block_id'],'quote':'太治愈了'}]}]})
        _,fs,_,_=imp.materialize({'source_id':'s1'},[b],result);self.assertEqual(fs[0]['state'],'needs_detail')

    def test_name_requires_literal_evidence(self):
        b=imp.block('s1','这里有古老建筑','text')
        result=Extraction.model_validate({'mentions':[{'local_id':'m1','name':'武康大楼','city_hint':None,'district_hint':None,'address_hint':None,'polarity':'positive','evidence':[{'block_id':b['block_id'],'quote':b['normalized_text']}]}],'fragments':[]})
        self.assertEqual(imp.materialize({'source_id':'s1'},[b],result)[0],[])

    def test_same_name_ambiguous(self):
        m={'raw_name':'测试公园','district_hint':None,'address_hint':None}
        selected,ranked=rec.choose(m,[poi('a',name='测试公园'),poi('b',name='测试公园')])
        self.assertIsNone(selected);self.assertEqual(len(ranked),2)

    async def test_city_mismatch_no_search(self):
        client=SimpleNamespace(search=AsyncMock())
        m={'raw_name':'西湖','city_hint':'杭州市'}
        result,ps=await rec.resolve(m,{'destination_adcode':'310000','destination_city':'上海市'},client)
        self.assertEqual(result['state'],'out_of_city');client.search.assert_not_awaited()

    def test_no_fuzzy_environment_substitution(self):
        t=theme(environments=['海边']);self.assertEqual(rec.match(t,poi()),0)
        self.assertEqual(rec.queries(theme(environments=['街区'])),[])
        self.assertEqual(rec.queries(theme(environments=[],activities=[],atmospheres=['浪漫'])),[])

    async def test_off_no_discovery(self):
        settings=Settings().model_dump();client=SimpleNamespace(search=AsyncMock());embed=SimpleNamespace(embed=AsyncMock(side_effect=lambda texts:{t:[1,0] for t in texts}))
        await rec.recommend(settings,[theme()],[poi()],[],[],{},[],client,embed)
        client.search.assert_not_awaited()

    def test_subjective_not_type_fact(self):
        p=poi(origin='external',evidence_ids=[]);t=theme(atmospheres=['安静'])
        rec.score_pois([p],[t],[],[],{},'balanced')
        self.assertEqual(p['match_level'],'category_only');self.assertIn('氛围尚未核实',p['limitations']);self.assertNotIn('安静',p['objective_tags'])

    def test_quota_free_and_mixed(self):
        s=Settings(external_policy='fill_gaps',days=2).model_dump()
        self.assertEqual(planner.quota(s,8,True),3);self.assertEqual(planner.quota(s,8,False),4)
        s['external_policy']='off';self.assertEqual(planner.quota(s,10,False),0)

    def test_opening_unknown_closed(self):
        self.assertEqual(planner.opening('闭馆'),[]);self.assertIsNone(planner.opening('节假日另行通知'))
        self.assertEqual(planner.opening('09:00-12:00;13:00-18:00'),[(540,720),(780,1080)])

    async def test_required_conflict(self):
        cfg=Settings(destination_city='上海市',destination_adcode='310000',destination_citycode='021').model_dump()
        plan=SimpleNamespace(day_windows=[{'day':1,'start':'09:00','end':'13:00'}],transit_preference='walk')
        draft=await planner.build_draft(cfg,plan,[poi('a',required=True,stay_minutes=180),poi('b',required=True,stay_minutes=180)],[], 'hash',0,leg_provider=FakeLegs())
        self.assertFalse(draft['can_apply']);self.assertEqual(draft['status'],'conflict')

    async def test_meal_replaces_break(self):
        cfg=Settings().model_dump();p=poi(objective_tags=['餐馆','吃饭'],stay_minutes=60)
        result,_,_=await planner.simulate([p],{'start':'12:00','end':'14:00'},1,cfg,FakeLegs())
        self.assertEqual(result['breaks'],[]);self.assertEqual(result['stops'][0]['end'],'13:00')

    async def test_unavailable_route_not_applied(self):
        cfg=Settings(destination_adcode='310000').model_dump();plan=SimpleNamespace(day_windows=[{'day':1,'start':'09:00','end':'18:00'}],transit_preference='walk')
        d=await planner.build_draft(cfg,plan,[poi('a',required=True),poi('b',required=True)],[],'hash',0,leg_provider=FakeLegs(None,'unavailable'))
        self.assertFalse(d['can_apply'])

    def test_duration_parser(self):
        self.assertEqual(imp.duration('1至2小时'),120);self.assertEqual(imp.duration('一小时半'),90)

class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.original=storage.engine;storage.engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan=storage.create_plan({'name':'灵感测试','destination':'上海市'});self.pid=self.plan.plan_id
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test')
        self.base=f'/api/plans/{self.pid}/inspiration';self.rev=0
        self.temp=tempfile.TemporaryDirectory();self.rootpatch=patch.object(imp,'ROOT',Path(self.temp.name));self.rootpatch.start()
        self.image_mock=AsyncMock(return_value={});self.image_patch=patch.object(api.card_images,'images_for_pois',new=self.image_mock);self.image_patch.start()
        await self.get()

    async def asyncTearDown(self):
        await self.client.aclose();storage.engine.dispose();storage.engine=self.original;self.rootpatch.stop();self.image_patch.stop();self.temp.cleanup()

    async def get(self,path=''):
        r=await self.client.get(self.base+path)
        if r.status_code==200:self.rev=r.json()['revision']
        return r

    async def write(self,path,body=None,method='POST',key=None,rev=None):
        r=await self.client.request(method,self.base+path,json=body or {},headers={'If-Match':str(self.rev if rev is None else rev),'Idempotency-Key':key or str(uuid4())})
        if r.status_code<300:self.rev=r.json()['revision']
        return r

    async def source(self,text='老街漫步'):
        r=await self.write('/sources',{'title':'测试素材','text':text,'order':0});self.assertEqual(r.status_code,201,r.text);return r.json()['data']

    async def seed_draft(self):
        with db.transaction() as s:
            st=db.ensure_state(s,self.pid);st.settings=Settings(destination_city='上海市',destination_adcode='310000',destination_citycode='021').model_dump();s.add(st)
            p=poi();db.put(s,self.pid,'poi',p,p['poi_id'])
            draft={'draft_id':'draft_test','input_revision':st.revision,'base_plan_hash':db.plan_hash(s,self.pid),'can_apply':True,'stops':[{'poi_id':'p1','day':1,'sequence':0,'start':'09:00','end':'10:00','stay_minutes':60,'required':False,'opening_status':'unknown'}],'legs':[],'warnings':[],'created_at':db.now()}
            db.put(s,self.pid,'draft',draft,'draft_test')
        return draft

    async def test_vision_capabilities_preserve_text_and_embedding_configuration(self):
        vision = {'INSPIRATION_VISION_BASE_URL': 'https://vision.example.test/v1',
                  'INSPIRATION_VISION_API_KEY': 'vision-test-only'}
        custom = {'INSPIRATION_TEXT_BASE_URL': 'https://text.example.test/v1',
                  'INSPIRATION_TEXT_API_KEY': 'text-test-only',
                  'INSPIRATION_EMBEDDING_BASE_URL': 'https://embedding.example.test/v1',
                  'INSPIRATION_EMBEDDING_API_KEY': 'embedding-test-only'}
        cases = (
            (vision, (True, False, False)),
            ({**vision, **custom}, (True, True, True)),
            ({'INSPIRATION_QWEN_BASE_URL': 'https://qwen.example.test/v1',
              'DASHSCOPE_API_KEY': 'qwen-test-only'}, (True, True, True)),
        )
        for env, expected in cases:
            with self.subTest(expected=expected), patch.dict('os.environ', env, clear=True):
                response = await self.get()
                self.assertEqual(response.status_code, 200, response.text)
                capabilities = response.json()['data']['capabilities']
                actual = tuple(capabilities[key] for key in
                               ('qwen_configured', 'text_configured', 'embedding_configured'))
                self.assertEqual(actual, expected)

    async def test_source_crud_version(self):
        src=await self.source();r=await self.write('/sources/'+src['source_id'],{'title':'更新'},'PATCH');self.assertEqual(r.status_code,200)
        r=await self.write('/sources/'+src['source_id'],{},'DELETE');self.assertEqual(r.status_code,200)
        r=await self.get();self.assertEqual(r.json()['data']['sources'],[])

    async def test_missing_revision(self):
        r=await self.client.patch(self.base+'/settings',json={'intent':'places'});self.assertEqual(r.status_code,428)

    async def test_stale_revision(self):
        await self.source();r=await self.write('/settings',{'intent':'places'},'PATCH',rev=0);self.assertEqual(r.status_code,409)

    async def test_idempotency_same_body(self):
        key=str(uuid4());body={'title':'测试','text':'原文','order':0};r=await self.write('/sources',body,key=key,rev=0)
        r2=await self.write('/sources',body,key=key,rev=0);self.assertEqual(r.json(),r2.json())
        self.assertEqual(len((await self.get()).json()['data']['sources']),1)

    async def test_idempotency_different_body(self):
        key=str(uuid4());await self.write('/sources',{'title':'A'},key=key)
        r=await self.write('/sources',{'title':'B'},key=key);self.assertEqual(r.status_code,409)

    async def test_cross_plan_read_denied(self):
        src=await self.source();other=storage.create_plan({'name':'另一个'})
        r=await self.client.get(f'/api/plans/{other.plan_id}/inspiration/sources/{src["source_id"]}/evidence');self.assertEqual(r.status_code,404)

    async def test_upload_duplicate_one_asset(self):
        src=await self.source();buf=io.BytesIO();Image.new('RGB',(50,100),'red').save(buf,format='PNG')
        headers={'Content-Type':'image/png','X-Source-Revision':src['updated_at']}
        r=await self.client.post(self.base+f'/sources/{src["source_id"]}/assets',content=buf.getvalue(),headers=headers);self.assertEqual(r.status_code,201,r.text)
        again=await self.client.post(self.base+f'/sources/{src["source_id"]}/assets',content=buf.getvalue(),headers=headers);self.assertEqual(again.status_code,200)
        self.assertEqual(again.json()['data']['duplicate_of'],r.json()['data']['asset_id'])
        folder=Path(self.temp.name)/self.pid/src['source_id']/r.json()['data']['asset_id']
        self.assertTrue(folder.exists())
        await self.get()
        with patch.object(api,'ROOT',Path(self.temp.name)):
            deleted=await self.write('/sources/'+src['source_id'],method='DELETE')
        self.assertEqual(deleted.status_code,200)
        self.assertFalse(folder.exists())

    async def test_fake_png_rejected(self):
        src=await self.source();r=await self.client.post(self.base+f'/sources/{src["source_id"]}/assets',content=b'<script>1</script>',headers={'X-Source-Revision':src['updated_at'],'Content-Type':'image/png'});self.assertEqual(r.status_code,415)

    async def test_source_limit(self):
        for i in range(20): await self.source(str(i))
        r=await self.write('/sources',{'title':'超限'});self.assertEqual(r.status_code,413)

    async def test_unknown_settings_and_bool_number(self):
        r=await self.write('/settings',{'unknown':'x'},'PATCH');self.assertEqual(r.status_code,422)
        r=await self.write('/settings',{'days':True},'PATCH');self.assertEqual(r.status_code,422)

    async def test_job_stored_cancel(self):
        src=await self.source();r=await self.write('/analyze',{'source_ids':[src['source_id']]});self.assertEqual(r.status_code,202,r.text)
        jid=r.json()['data']['job_id'];r=await self.write('/jobs/'+jid+'/cancel');self.assertEqual(r.json()['data']['status'],'cancelled')

    async def test_apply_idempotent(self):
        d=await self.seed_draft();key=str(uuid4());body={'base_plan_hash':d['base_plan_hash']};r=await self.write('/drafts/draft_test/apply',body,key=key)
        self.assertEqual(r.status_code,200,r.text);r2=await self.write('/drafts/draft_test/apply',body,key=key,rev=0);self.assertEqual(r.json(),r2.json());self.assertEqual(len(storage.list_cards(self.pid)),1)

    async def test_add_to_canvas_uses_cached_poi_photo(self):
        await self.seed_draft();self.image_mock.return_value={'p1':'/media/cards/p1.webp'}
        response=await self.write('/pois/p1/canvas');self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(storage.list_cards(self.pid)[0].image_local,'/media/cards/p1.webp')

    async def test_apply_uses_cached_poi_photo(self):
        draft=await self.seed_draft();self.image_mock.return_value={'p1':'/media/cards/p1.webp'}
        response=await self.write('/drafts/draft_test/apply',{'base_plan_hash':draft['base_plan_hash']})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(storage.list_cards(self.pid)[0].image_local,'/media/cards/p1.webp')

    async def test_apply_rejects_old_canvas_hash(self):
        d=await self.seed_draft();storage.create_card({'plan_id':self.pid,'type':'attraction','title':'新手动点'})
        r=await self.write('/drafts/draft_test/apply',{'base_plan_hash':d['base_plan_hash']});self.assertEqual(r.status_code,409);self.assertEqual(len(storage.list_cards(self.pid)),1)

    async def test_add_recommendation_to_canvas_is_independent_and_reuses_card(self):
        draft = await self.seed_draft()
        with db.transaction() as s:
            record = db.get(s, self.pid, 'p1', 'poi')
            record.payload = {**record.payload, 'origin': 'external', 'accepted': False}

        response = await self.write('/pois/p1/canvas')
        self.assertEqual(response.status_code, 200, response.text)
        added = response.json()['data']
        self.assertTrue(added['added'])
        retry = await self.write('/pois/p1/canvas')
        self.assertEqual(retry.json()['data'], {**added, 'added': False})
        candidate = (await self.get()).json()['data']['pois'][0]
        self.assertFalse(candidate['accepted'])
        self.assertEqual(candidate['canvas_node_id'], added['node_id'])
        self.assertEqual(storage.get_canvas(self.pid)['edges'], [])
        self.assertEqual(len(storage.list_cards(self.pid)), 1)

        storage.save_canvas(self.pid, [], [], event_source='canvas')
        self.assertIsNone((await self.get()).json()['data']['pois'][0]['canvas_node_id'])
        restored = (await self.write('/pois/p1/canvas')).json()['data']
        self.assertTrue(restored['added'])
        self.assertEqual(restored['card_id'], added['card_id'])

        with db.transaction() as s:
            record = db.get(s, self.pid, 'p1', 'poi')
            record.payload = {**record.payload, 'origin': 'existing', 'accepted': True}
            draft.update(input_revision=self.rev, base_plan_hash=db.plan_hash(s, self.pid))
            db.put(s, self.pid, 'draft', draft, draft['draft_id'])
        response = await self.write('/drafts/draft_test/apply', {'base_plan_hash': draft['base_plan_hash']})
        self.assertEqual(response.status_code, 200, response.text)
        application_id = response.json()['data']['application_id']
        self.assertEqual(len(storage.list_cards(self.pid)), 1)
        await self.write(f'/applications/{application_id}/undo')
        with db.transaction() as s:
            metadata = db.get(s, self.pid, added['card_id'], 'card_meta').payload
            self.assertNotIn('schedule', metadata)
        self.assertEqual(storage.get_canvas(self.pid)['nodes'][0]['node_id'], restored['node_id'])

    async def test_apply_undo(self):
        d=await self.seed_draft();r=await self.write('/drafts/draft_test/apply',{'base_plan_hash':d['base_plan_hash']});aid=r.json()['data']['application_id']
        r=await self.write('/applications/'+aid+'/undo');self.assertEqual(r.status_code,200,r.text);self.assertEqual(storage.list_cards(self.pid),[]);self.assertEqual(storage.get_canvas(self.pid)['nodes'],[])

    async def test_transaction_rolls_back(self):
        d=await self.seed_draft()
        with self.assertRaises(RuntimeError):
            with db.transaction() as s:
                applying.apply(s,self.pid,'draft_test',0,d['base_plan_hash']);raise RuntimeError('injected')
        self.assertEqual(storage.list_cards(self.pid),[])

    async def test_external_off_revalidated_at_apply(self):
        d=await self.seed_draft()
        with db.transaction() as s:
            p=db.get(s,self.pid,'p1','poi');p.payload={**p.payload,'origin':'external'};s.add(p)
        r=await self.write('/drafts/draft_test/apply',{'base_plan_hash':d['base_plan_hash']});self.assertEqual(r.status_code,409)

    async def test_required_excluded_conflict(self):
        await self.seed_draft();r=await self.write('/pois/p1',{'required':True,'excluded':True},'PATCH');self.assertEqual(r.status_code,422)

    async def test_plan_deletion_cleans_inspiration(self):
        await self.source();storage.delete_plan(self.pid)
        with storage._session() as s:self.assertEqual(db.records(s,self.pid),[])

    async def test_draft_analyzes_new_text_and_applies_to_empty_canvas(self):
        import ast
        from server import inspiration_jobs as jobs
        from server.inspiration_qwen import qwen
        source_text = '测试公园适合安静散步。\n' + '行程途中请留出充足时间。' * 155
        src=await self.source(source_text)
        with db.transaction() as s:
            st=db.ensure_state(s,self.pid);st.settings=Settings(destination_city='上海市',destination_adcode='310000',destination_citycode='021').model_dump();s.add(st)
        async def extraction(prompt,schema,images=()):
            b=ast.literal_eval(prompt.split('INPUT:\n')[-1])
            if len(b['text']) > 1000:
                raise Problem('EXTRACTION_INVALID', '返回值被截断')
            if '测试公园' not in b['text']:
                return Extraction(mentions=[], fragments=[])
            ref={'block_id':b['block_id'],'quote':'测试公园适合安静散步'}
            return Extraction.model_validate({'mentions':[{'local_id':'m','name':'测试公园','city_hint':'上海市','district_hint':None,'address_hint':None,'polarity':'positive','evidence':[ref]}],'fragments':[{'mention_local_ids':['m'],'activity':['散步'],'environment':['公园'],'atmosphere':['安静'],'pace':'slow','time_hint':'any','polarity':'positive','evidence':[ref]}]})
        async def embedding(texts):return {t:[1,0] for t in texts}
        raw={'id':'P100','name':'测试公园','location':'121.47,31.23','citycode':'021','adcode':'310000','adname':'静安区','address':'测试街道','typecode':'110101','type':'公园','business':{}}
        self.assertEqual(storage.get_canvas(self.pid)['nodes'],[])
        with patch.object(qwen,'extract',side_effect=extraction),patch.object(qwen,'embed',side_effect=embedding),patch.object(rec.amap,'search',new=AsyncMock(return_value=[raw])) as search,patch.object(rec.amap,'detail',new=AsyncMock(return_value=raw)):
            r=await self.write('/drafts',{'allow_reorder_existing':False});await jobs.run_job(r.json()['data']['job_id'])
            job=(await self.get('/jobs/'+r.json()['data']['job_id'])).json()['data']
            self.assertEqual(job['status'],'succeeded')
            state=(await self.get()).json()['data']
            self.assertEqual(len(state['themes']),1)
            self.assertEqual([(s['source_id'],s['status']) for s in state['sources']],[(src['source_id'],'ready')])
            with db.transaction() as session:
                blocks = [row.payload for row in db.records(session, self.pid, 'block', src['source_id'])]
            self.assertGreater(len(blocks), 1)
            for block in blocks:
                offset, normalized = block['offset'], block['normalized_text']
                self.assertEqual(source_text[offset:offset + len(normalized)], normalized)
            self.assertEqual(len(state['pois']),1)
            search.assert_awaited_once()
            self.assertEqual(search.await_args.args[0],'测试公园')
            draft=(await self.get('/drafts/'+job['result']['draft_id'])).json()['data'];self.assertTrue(draft['can_apply'],draft)
            r=await self.write('/drafts/'+draft['draft_id']+'/apply',{'base_plan_hash':draft['base_plan_hash']});self.assertEqual(r.status_code,200,r.text)
            cards=storage.list_cards(self.pid);self.assertEqual(cards[0].title,'测试公园');self.assertEqual(len(storage.get_canvas(self.pid)['nodes']),1)

    async def test_draft_without_places_has_no_placeholder_breaks(self):
        from server import inspiration_jobs as jobs
        with db.transaction() as s:
            st=db.ensure_state(s,self.pid)
            st.settings=Settings(destination_city='上海市',destination_adcode='310000',destination_citycode='021').model_dump()
            s.add(st)
        response=await self.write('/drafts')
        jid=response.json()['data']['job_id']
        await jobs.run_job(jid)
        job=(await self.get('/jobs/'+jid)).json()['data']
        self.assertEqual(job['status'],'partial')
        draft=(await self.get('/drafts/'+job['result']['draft_id'])).json()['data']
        self.assertEqual(draft['status'],'empty')
        self.assertEqual(draft['stops'],[])
        self.assertEqual(draft['breaks'],[])
        self.assertFalse(draft['can_apply'])
        response=await self.write('/drafts/'+draft['draft_id']+'/apply',{'base_plan_hash':draft['base_plan_hash']})
        self.assertEqual(response.json()['error']['code'],'DRAFT_EMPTY')

    async def test_location_free_breakfast_and_river_night_generate_adoptable_candidates(self):
        await self._check_location_free_breakfast_and_river_night()

    async def test_location_free_recommendation_when_embeddings_are_unavailable(self):
        await self._check_location_free_breakfast_and_river_night(embedding_unavailable=True)

    async def _check_location_free_breakfast_and_river_night(self, embedding_unavailable=False):
        import ast
        from server import inspiration_jobs as jobs
        from server.inspiration_qwen import qwen

        breakfast = '天还没亮透，巷子里先有了碗勺碰在一起的声音。油条掰开泡进咸豆浆。'
        river = '开船时天边还有一点亮，走到甲板上，两岸的窗一扇扇亮了起来。'
        sources = [await self.source(text) for text in (breakfast, river)]
        with db.transaction() as s:
            st = db.ensure_state(s, self.pid)
            st.settings = Settings(intent='experiences', destination_city='上海市',
                                   destination_adcode='310000', destination_citycode='021').model_dump()
            s.add(st)

        async def extraction(prompt, schema, images=()):
            block = ast.literal_eval(prompt.split('INPUT:\n')[-1])
            text = block['text']
            return Extraction.model_validate({'mentions': [], 'fragments': [{
                'mention_local_ids': [], 'activity': [], 'environment': [], 'atmosphere': [],
                'pace': 'slow', 'time_hint': 'morning' if '豆浆' in text else 'night',
                'polarity': 'neutral', 'evidence': [{'block_id': block['block_id'], 'quote': text}],
            }]})

        async def embedding(texts):
            if embedding_unavailable:
                raise Problem('MODEL_TEMPORARY_FAILURE', '测试语义向量服务故障', 503)
            return {t: [1, 0] for t in texts}

        raw = {'location': '121.47,31.23', 'citycode': '021', 'adcode': '310000', 'address': '测试街道'}
        cafe = dict(raw, id='B1', name='弄堂豆浆', typecode='050300', type='餐饮服务;快餐厅',
                    business={'opentime_week': '周一至周日 07:00-11:00'})
        landmark = dict(raw, id='R1', name='外滩', typecode='110200', type='风景名胜;风景名胜',
                        business={'opentime_week': '周一至周日 00:00-24:00'})
        distractor = dict(raw, id='X1', name='滨江夜景酒店', typecode='100103', type='住宿服务;宾馆酒店')
        chain = dict(raw, id='X2', name='连锁快餐', typecode='050301', type='餐饮服务;快餐厅',
                     business={'opentime_week': '周一至周日 06:00-22:00'})
        by_id = {item['id']: item for item in (cafe, landmark, distractor, chain)}

        async def run(path, body=None):
            response = await self.write(path, body)
            self.assertEqual(response.status_code, 202, response.text)
            jid = response.json()['data']['job_id']
            await jobs.run_job(jid)
            return (await self.get('/jobs/'+jid)).json()['data']

        def search_results(keyword, city, code):
            if code == '050000':
                return [chain, cafe]
            return [landmark, distractor]

        with patch.object(qwen, 'extract', side_effect=extraction), \
             patch.object(qwen, 'embed', side_effect=embedding), \
             patch.object(rec.amap, 'search', side_effect=search_results) as search, \
             patch.object(rec.amap, 'detail', side_effect=by_id.get) as detail, \
             patch.object(planner, 'Legs', return_value=FakeLegs()):
            await run('/analyze', {'source_ids': [s['source_id'] for s in sources]})
            search.assert_not_awaited()
            state = (await self.get()).json()['data']
            self.assertFalse(state['mentions'])
            self.assertEqual(len(state['themes']), 2)
            self.assertFalse(any(t['confirmed'] for t in state['themes']))

            await self.write('/settings', {'external_policy': 'fill_gaps'}, 'PATCH')
            job = await run('/drafts')
            if embedding_unavailable:
                self.assertEqual([e['code'] for e in job['errors']], ['SEMANTIC_PARTIAL'])
            unadopted = (await self.get('/drafts/'+job['result']['draft_id'])).json()['data']
            self.assertEqual(unadopted['stops'], [])
            state = (await self.get()).json()['data']
            self.assertEqual({p['poi_id'] for p in state['pois']}, {'B1', 'R1'})
            self.assertTrue(all(p['origin']=='external' and not p['accepted'] for p in state['pois']))
            self.assertTrue({('豆浆油条', '310000', '050000'), ('外滩', '310000', '')}
                            <= {call.args for call in search.await_args_list})
            self.assertEqual({call.args[0] for call in detail.await_args_list}, {'B1', 'R1'})

            for p in state['pois']:
                await self.write('/pois/'+p['poi_id'], {'accepted': True}, 'PATCH')
            job = await run('/drafts')
            draft = (await self.get('/drafts/'+job['result']['draft_id'])).json()['data']
            self.assertTrue(draft['can_apply'], draft)
            self.assertEqual({stop['poi_id'] for stop in draft['stops']}, {'B1', 'R1'})
            self.assertLess(next(stop['end'] for stop in draft['stops'] if stop['poi_id']=='B1'), '11:00')
            self.assertEqual(next(stop['end'] for stop in draft['stops'] if stop['poi_id']=='R1'), '18:00')

    async def test_job_rejects_stale_input(self):
        from server import inspiration_jobs as jobs
        src=await self.source();r=await self.write('/analyze',{'source_ids':[src['source_id']]});jid=r.json()['data']['job_id']
        await self.write('/sources/'+src['source_id'],{'text':'内容修改'},'PATCH')
        with self.assertRaises(Problem) as error:await jobs.run_job(jid)
        self.assertEqual(error.exception.code,'STALE_INPUT')

    async def test_image_extraction_cached_across_sources(self):
        import ast
        from server.inspiration_schemas import Vision
        buf=io.BytesIO();Image.new('RGB',(80,100),'white').save(buf,format='PNG')
        a=imp.process_image(buf.getvalue(),self.pid,'s1','a1');b=imp.process_image(buf.getvalue(),self.pid,'s2','a2')
        vision_calls=[]
        async def extract(prompt,schema,images=()):
            if schema is Vision:
                ids=prompt.split('依次为：')[-1].split(',');vision_calls.append(ids)
                return Vision.model_validate({'pages':[{'tile_id':i,'ocr_text':'公园散步','observations':[]} for i in ids]})
            value=ast.literal_eval(prompt.split('INPUT:\n')[-1])
            return Extraction.model_validate({'mentions':[],'fragments':[{'mention_local_ids':[],'activity':['散步'],'environment':['公园'],'atmosphere':[],'pace':'slow','time_hint':'any','polarity':'positive','evidence':[{'block_id':value['block_id'],'quote':'公园散步'}]}]})
        client=SimpleNamespace(extract=extract)
        first=await imp.extract_source({'source_id':'s1','text':''},[a],client=client)
        second=await imp.extract_source({'source_id':'s2','text':''},[b],client=client)
        self.assertEqual(len(vision_calls),1);self.assertEqual(first['fragments'][0]['state'],'usable');self.assertEqual(second['evidence'][0]['tile_id'],'a2_0')

    async def test_delete_source_invalidates_candidates(self):
        src=await self.source();await self.seed_draft();r=await self.write('/sources/'+src['source_id'],{},'DELETE');self.assertEqual(r.status_code,200)
        self.assertEqual((await self.get()).json()['data']['pois'],[])

if __name__=='__main__':unittest.main()
