"""Plan-scoped inspiration HTTP API."""
import asyncio
import copy
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from uuid import UUID
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, FileResponse
from pydantic import ValidationError
from sqlmodel import select
from . import storage
from . import card_images
from . import share_links
from . import inspiration_storage as db, inspiration_jobs as jobs, inspiration_apply as applications
from .inspiration_schemas import Problem, Settings, SourceInput, ACTIVITIES, ENVIRONMENTS, ATMOSPHERES
from .inspiration_cluster import reweight, canonical
from .inspiration_import import process_image, ROOT
from .inspiration_recommend import amap, poi, resolve

router=APIRouter(prefix='/api/plans/{plan_id}/inspiration')

def envelope(data,revision,status=200): return JSONResponse({'data':data,'revision':revision},status_code=status)

def fail(exc,revision=0):
    return JSONResponse({'error':{'code':exc.code,'message':exc.message,'details':exc.details,'retryable':exc.status==503},'revision':revision},status_code=exc.status)

def fields(body,allowed,required=()):
    if not isinstance(body,dict) or set(body)-set(allowed) or set(required)-set(body): raise Problem('INVALID_BODY','请求字段不完整或包含未知字段')

def integer(value,lo,hi):
    if type(value)!=int or not lo<=value<=hi: raise Problem('INVALID_NUMBER',f'请输入{lo}至{hi}的整数')
    return value

def boolean(value):
    if type(value)!=bool: raise Problem('INVALID_BOOLEAN','选项必须为布尔值')
    return value

def revision_check(request,state):
    header=request.headers.get('if-match')
    if header is None: raise Problem('REVISION_REQUIRED','请求缺少版本号',428)
    if header!=str(state.revision): raise Problem('REVISION_CONFLICT','资料已改变，请刷新后重试',409)

def sid_from_path(path): return path.split('/')[1] if '/' in path else ''


def links_to_items(links):
    if not isinstance(links, list) or not links:
        raise Problem('INVALID_BODY', '请先勾选要导入的链接')
    if len(links) > 20:
        raise Problem('SOURCE_LIMIT', '一次最多导入20条链接', 413)
    items = []
    seen = set()
    for row in links:
        if not isinstance(row, dict):
            raise Problem('INVALID_BODY', '链接格式不正确')
        url = str(row.get('url') or '').strip()
        item = share_links.parse_share_url(url)
        if not item:
            raise Problem('INVALID_LINK', f'只能导入抖音或小红书链接：{url[:60]}', 422)
        key = (item['platform'], item['note_id'] or item['url'])
        if key in seen:
            continue
        seen.add(key)
        title = str(row.get('title') or '').strip()
        item['title'] = share_links.clean_title(title) if title else ''
        items.append(item)
    return items


async def application_images(plan_id, path):
    if path.startswith('pois/') and path.endswith('/canvas'):
        with db.transaction() as s:
            p = db.get(s, plan_id, sid_from_path(path), 'poi').payload
        return await card_images.images_for_pois([p])
    if path.startswith('drafts/') and path.endswith('/apply'):
        with db.transaction() as s:
            draft = db.get(s, plan_id, sid_from_path(path), 'draft').payload
            pois = {r.payload['poi_id']: r.payload for r in db.records(s, plan_id, 'poi')}
        selected = [pois[stop['poi_id']] for stop in draft.get('stops', [])
                    if isinstance(stop, dict) and stop.get('poi_id') in pois]
        return await card_images.images_for_pois(selected)
    return {}


def remove_asset_files(assets):
    for asset in assets:
        folder=Path(asset['private_path']).resolve()
        # Never remove a parent directory or a path outside the image store.
        if not folder.is_relative_to(ROOT.resolve()) or folder.name!=asset['asset_id']:
            continue
        try:
            if folder.exists(): shutil.rmtree(folder)
        except OSError:
            logging.getLogger(__name__).warning('Unable to remove deleted image %s',asset['asset_id'])

@router.get('')
async def state(plan_id):
    try:
        with db.transaction() as s: data,rev=db.public_state(s,plan_id)
        vision_configured=all(os.getenv(key,'').strip() for key in ('INSPIRATION_VISION_BASE_URL','INSPIRATION_VISION_API_KEY'))
        data['capabilities']['qwen_configured']=data['capabilities']['qwen_configured'] or vision_configured
        return envelope(data,rev)
    except Problem as e: return fail(e)

@router.get('/{path:path}')
async def read(plan_id,path,request:Request):
    try:
        with db.transaction() as s:
            st=db.ensure_state(s,plan_id); rev=st.revision
            if path=='cities':
                query=request.query_params.get('q','').strip()
                if not 1<=len(query)<=40: raise Problem('INVALID_QUERY','城市名称需1至40字')
            elif path.startswith('assets/') and path.endswith('/content'):
                asset=db.get(s,plan_id,sid_from_path(path),'asset').payload
                variant=request.query_params.get('variant','full')
                if variant not in ('preview','full'): raise Problem('INVALID_VARIANT','图片版本无效')
                filename=Path(asset['private_path'])/(variant+'.jpg')
                if not filename.resolve().is_relative_to(ROOT.resolve()) or not filename.is_file(): raise Problem('NOT_FOUND','图片不存在',404)
                return FileResponse(filename,media_type='image/jpeg',headers={'Cache-Control':'private','ETag':asset['sha256']})
            elif path.startswith('sources/') and path.endswith('/evidence'):
                sid=sid_from_path(path); src=db.get(s,plan_id,sid,'source').payload
                data={'source':src}
                for k in ('evidence','mention','fragment','block','asset'):
                    vals=[dict(r.payload) for r in db.records(s,plan_id,k,sid)]
                    for v in vals: v.pop('private_path',None)
                    data[{'mention':'mentions','fragment':'fragments','block':'blocks','asset':'assets'}.get(k,k)]=vals
                return envelope(data,rev)
            elif path.startswith('pois/') and path.endswith('/evidence'):
                poi_id=sid_from_path(path)
                try: p=copy.deepcopy(db.get(s,plan_id,poi_id,'poi').payload)
                except Problem:
                    meta=next((r for r in db.records(s,plan_id,'card_meta') if r.payload['poi_id']==poi_id),None)
                    card=s.get(storage.Card,meta.payload['card_id']) if meta else None
                    if not card: raise
                    p={'poi_id':poi_id,'name':card.title,'category':card.type,'address':'','reason':'原素材已删除或重新分析；保留已应用行程。','evidence_ids':[],'limitations':['原始证据目前不可用'],'score_parts':{},'stay_minutes':card.stay_minutes}
                p.pop('vector',None)
                es=[r.payload for r in db.records(s,plan_id,'evidence') if r.entity_id in p['evidence_ids']]
                return envelope({'poi':p,'evidence':es,'limitations':p['limitations'],'score_parts':p['score_parts']},rev)
            elif path.startswith('jobs/') or path.startswith('drafts/'):
                kind='job' if path.startswith('jobs/') else 'draft'
                return envelope(db.get(s,plan_id,sid_from_path(path),kind).payload,rev)
            else: raise Problem('NOT_FOUND','接口不存在',404)
        cities=await amap.cities(query)
        with db.transaction() as s:
            st=db.ensure_state(s,plan_id)
            db.put(s,plan_id,'city_candidates',{'candidates':cities},'cities_'+plan_id)
        return envelope({'candidates':cities,'error_code':None if cities else 'CITY_REQUIRED'},rev)
    except Problem as e: return fail(e)

@router.post('/sources/{source_id}/assets')
async def upload(plan_id,source_id,request:Request):
    rev=0
    try:
        with db.transaction() as s:
            st=db.ensure_state(s,plan_id); rev=st.revision; src=db.get(s,plan_id,source_id,'source').payload
            if request.headers.get('x-source-revision')!=src['updated_at']: raise Problem('SOURCE_CHANGED','素材已改变，请重新上传',409)
        raw=bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw)>8*1024*1024: raise Problem('FILE_TOO_LARGE','单图最多8 MiB',413)
        sha=hashlib.sha256(raw).hexdigest()
        with db.transaction() as s:
            db.ensure_state(s,plan_id)
            existing=[r.payload for r in db.records(s,plan_id,'asset')]
            same=next((a for a in existing if a['source_id']==source_id and a['sha256']==sha),None)
            if same:
                result={k:v for k,v in same.items() if k!='private_path'}; result['duplicate_of']=same['asset_id']
                return envelope(result,rev,200)
        aid=storage.new_id('asset')
        asset=await asyncio.to_thread(process_image,bytes(raw),plan_id,source_id,aid)
        with db.transaction() as s:
            st=db.ensure_state(s,plan_id); source=db.get(s,plan_id,source_id,'source'); src=source.payload
            if request.headers.get('x-source-revision')!=src['updated_at']: raise Problem('SOURCE_CHANGED','素材已改变，请重新上传',409)
            existing=[r.payload for r in db.records(s,plan_id,'asset')]
            if len(existing)>=100 or sum(a['bytes'] for a in existing)+len(raw)>200*1024*1024 or sum(a['source_id']==source_id for a in existing)>=10: raise Problem('UPLOAD_LIMIT','已达到计划100张/200MiB或单篇10张上限',413)
            duplicate=next((a for a in existing if a['sha256']==sha),None)
            if duplicate: asset['duplicate_of']=duplicate['asset_id']
            asset['order']=len(src['asset_ids'])
            db.put(s,plan_id,'asset',asset,aid,source_id)
            source.payload={**src,'asset_ids':src['asset_ids']+[aid],'status':'draft'}; s.add(source)
            st.revision+=1; s.add(st); rev=st.revision
        return envelope({k:v for k,v in asset.items() if k!='private_path'},rev,201)
    except Problem as e: return fail(e,rev)

@router.api_route('/{path:path}',methods=['POST','PATCH','PUT','DELETE'])
async def write(plan_id,path,request:Request):
    rev=0
    removed_assets=[]
    try:
        raw=await request.body()
        if len(raw)>1024*1024: raise Problem('BODY_TOO_LARGE','请求过大',413)
        body=json.loads(raw) if raw else {}
        if not isinstance(body,dict): raise Problem('INVALID_BODY','请求必须为JSON对象')
        method=request.method; key=request.headers.get('idempotency-key'); operation=method+':'+path; request_hash=db.digest(body)
        if method=='POST':
            try: UUID(key or '')
            except ValueError: raise Problem('IDEMPOTENCY_REQUIRED','请求缺少有效幂等键',428)
        idem_id=db.digest([plan_id,key,operation])
        with db.transaction() as s:
            pre=db.ensure_state(s,plan_id);rev=pre.revision
            existing=s.get(db.Idempotency,idem_id) if key else None
            if existing:
                if existing.request_hash!=request_hash: raise Problem('IDEMPOTENCY_CONFLICT','相同幂等键不能提交不同内容',409)
                return JSONResponse(existing.response)
            revision_check(request,pre)
            if path.startswith('mentions/'): db.get(s,plan_id,sid_from_path(path),'mention')
        # Any remote lookup precedes the write transaction. Revision is rechecked below.
        remote=None
        if (path.startswith('mentions/') and path.endswith('/resolve')) or path=='manual-pois':
            fields(body,{'poi_id'}, {'poi_id'}); remote=await amap.detail(body['poi_id'])
        if path.startswith('mentions/') and path.endswith('/search'):
            fields(body,{'name','city_adcode'},{'name','city_adcode'})
            if not isinstance(body['name'],str) or not 1<=len(body['name'])<=80: raise Problem('INVALID_NAME','地点名称需1至80字')
            with db.transaction() as s:
                st=db.ensure_state(s,plan_id); m=dict(db.get(s,plan_id,sid_from_path(path),'mention').payload); cfg=st.settings
                if body['city_adcode']!=cfg['destination_adcode']: raise Problem('CITY_MISMATCH','搜索必须限定当前目的地城市')
            m.update(raw_name=body['name'],city_hint=cfg['destination_city']); remote=await resolve(m,cfg)
        if path=='manual-search':
            fields(body,{'name'},{'name'})
            if not isinstance(body['name'],str) or not 1<=len(body['name'])<=80: raise Problem('INVALID_NAME','地点名称需1至80字')
            with db.transaction() as s:
                cfg=db.ensure_state(s,plan_id).settings
                if not cfg['destination_adcode']: raise Problem('CITY_REQUIRED','请先确认目的地城市')
            remote=[p for raw in await amap.search(body['name'],cfg['destination_adcode']) if (p:=poi(raw,cfg,'imported'))]
        images=await application_images(plan_id,path)
        with db.transaction() as s:
            st=db.ensure_state(s,plan_id); rev=st.revision
            if key:
                idem=s.get(db.Idempotency,idem_id)
                if idem:
                    if idem.request_hash!=request_hash: raise Problem('IDEMPOTENCY_CONFLICT','相同幂等键不能提交不同内容',409)
                    return JSONResponse(idem.response)
            revision_check(request,st)
            if method=='DELETE' and path.startswith('sources/'):
                removed_assets=[dict(r.payload) for r in db.records(s,plan_id,'asset',sid_from_path(path))]
            elif method=='DELETE' and path.startswith('assets/'):
                removed_assets=[dict(db.get(s,plan_id,sid_from_path(path),'asset').payload)]
            result,status,changed=mutate(s,plan_id,path,method,body,st,remote,images)
            if changed: st.revision+=1; s.add(st)
            rev=st.revision; response={'data':result,'revision':rev}
            if key: s.add(db.Idempotency(id=idem_id,plan_id=plan_id,key=key,operation=operation,request_hash=request_hash,response=response))
        remove_asset_files(removed_assets)
        return JSONResponse(response,status_code=status)
    except Problem as e: return fail(e,rev)
    except (ValueError,TypeError,ValidationError,KeyError) as e: return fail(Problem('INVALID_BODY','字段或数据格式无效'),rev)

def mutate(s,pid,path,method,b,st,remote,images=None):
    if path=='manual-search' and method=='POST':
        if len(db.records(s,pid,'source'))>=20: raise Problem('SOURCE_LIMIT','每计划最多20篇素材',413)
        sid=storage.new_id('source');mid=storage.new_id('mention');eid=storage.new_id('evidence')
        src={'source_id':sid,'plan_id':pid,'title':'手动地点 · '+b['name'],'text':b['name'],'origin_url':None,'order':len(db.records(s,pid,'source')),'status':'ready','asset_ids':[],'independent_group_id':sid,'error_code':None,'created_at':db.now(),'updated_at':db.now()}
        db.put(s,pid,'source',src,sid)
        ev={'evidence_id':eid,'source_id':sid,'asset_id':None,'kind':'user','quote':b['name'],'start':0,'end':len(b['name']),'tile_id':None,'observation':None}
        db.put(s,pid,'evidence',ev,eid,sid)
        m={'mention_id':mid,'source_id':sid,'raw_name':b['name'],'city_hint':st.settings['destination_city'],'district_hint':None,'address_hint':None,'polarity':'positive','evidence_ids':[eid],'state':'ambiguous' if remote else 'unresolved','candidate_poi_ids':[p['poi_id'] for p in remote[:3]],'selected_poi_id':None,'user_required':False,'suggested_stay_minutes':None,'duration_evidence_ids':[]}
        db.put(s,pid,'mention',m,mid,sid)
        for p in remote[:3]:
            p.update(accepted=False,mention_ids=[mid],evidence_ids=[eid]);db.put(s,pid,'poi',p,p['poi_id'])
        return {'mention':m,'candidates':remote[:3]},200,True
    if path=='source-order' and method=='PUT':
        fields(b,{'source_ids'},{'source_ids'});sources=db.records(s,pid,'source')
        if sorted(b['source_ids'])!=sorted(r.entity_id for r in sources): raise Problem('INVALID_ORDER','必须包含全部素材且不得重复')
        for row in sources: row.payload={**row.payload,'order':b['source_ids'].index(row.entity_id)};s.add(row)
        return {'source_ids':b['source_ids']},200,True
    if path=='settings' and method=='PATCH':
        allowed={'intent','external_policy','days','pace','start_date','origin_poi_id','return_to_origin','allow_estimated_routes'}; fields(b,allowed)
        for k in ('return_to_origin','allow_estimated_routes'):
            if k in b: boolean(b[k])
        if 'days' in b: integer(b['days'],1,7)
        cfg=Settings.model_validate({**st.settings,**b}).model_dump()
        plan=s.get(storage.Plan,pid)
        if 'days' in b:
            if any((c.day or 1)>b['days'] for c in s.exec(select(storage.Card).where(storage.Card.plan_id==pid,storage.Card.status=='planned')).all()): raise Problem('DAY_HAS_CARDS','缩短天数会移除已有地点，请先整理画板')
            plan.day_windows=[w for w in plan.day_windows if w['day']<=b['days']]+[{'day':d,'start':'09:00','end':'18:00'} for d in range(len(plan.day_windows)+1,b['days']+1)]; s.add(plan)
            st.plan_snapshot={**st.plan_snapshot,'windows':plan.day_windows}
        st.settings=cfg; s.add(st); return cfg,200,True
    if path=='destination' and method=='POST':
        fields(b,{'adcode'},{'adcode'}); candidates=db.get(s,pid,'cities_'+pid,'city_candidates').payload['candidates']
        city=next((c for c in candidates if c['adcode']==b['adcode']),None)
        if not city: raise Problem('CITY_REQUIRED','请从城市查询结果中选择')
        st.settings={**st.settings,'destination_city':city['name'],'destination_adcode':city['adcode'],'destination_citycode':city['citycode']}
        plan=s.get(storage.Plan,pid); plan.destination=city['name']; s.add(plan); st.plan_snapshot={**st.plan_snapshot,'destination':city['name']}; s.add(st)
        return st.settings,200,True
    if path=='share-sources' and method=='POST':
        fields(b,{'text','links'})
        if b.get('links') is not None:
            items=links_to_items(b['links'])
        else:
            if not isinstance(b.get('text'),str): raise Problem('INVALID_BODY','请粘贴分享文本或链接')
            items=share_links.parse_share_text(b['text'])
        if not items: raise Problem('NO_SHARE_LINK','没认出抖音或小红书链接：请在 App 里点“分享 → 复制链接”，把整段文字粘进来',422)
        rows=db.records(s,pid,'source')
        if len(rows)+len(items)>20: raise Problem('SOURCE_LIMIT',f'每计划最多20篇素材，本次要加 {len(items)} 篇',413)
        order=max([row.payload.get('order') or 0 for row in rows], default=-1)+1
        created=[]
        for item in items:
            sid=storage.new_id('source')
            title=(item.get('title') or '').strip() or (item['platform_name']+'笔记')
            payload={'source_id':sid,'plan_id':pid,'title':title[:80],'text':'',
                     'origin_url':item['url'],'order':order,'status':'draft','asset_ids':[],
                     'independent_group_id':sid,'error_code':None,'created_at':db.now(),'updated_at':db.now()}
            db.put(s,pid,'source',payload,sid); created.append(payload); order+=1
        return {'sources':created,'count':len(created),'platforms':share_links.platform_summary(items),
                'hint':'已按链接建好素材，补正文或截图后点“分析素材”'},201,True
    if path=='sources' and method=='POST':
        value=SourceInput.model_validate(b).model_dump()
        if len(db.records(s,pid,'source'))>=20: raise Problem('SOURCE_LIMIT','每计划最多20篇素材',413)
        sid=storage.new_id('source'); value.update(source_id=sid,plan_id=pid,status='draft',asset_ids=[],independent_group_id=sid,error_code=None,created_at=db.now(),updated_at=db.now())
        db.put(s,pid,'source',value,sid); return value,201,True
    if path.startswith('sources/'):
        sid=sid_from_path(path); row=db.get(s,pid,sid,'source')
        if path.endswith('/asset-order') and method=='PUT':
            fields(b,{'asset_ids'},{'asset_ids'})
            if sorted(b['asset_ids'])!=sorted(row.payload['asset_ids']): raise Problem('INVALID_ORDER','必须包含本篇全部图片且不得重复')
            for i,aid in enumerate(b['asset_ids']):
                a=db.get(s,pid,aid,'asset'); a.payload={**a.payload,'order':i}; s.add(a)
            row.payload={**row.payload,'asset_ids':b['asset_ids'],'status':'draft','updated_at':db.now()}; s.add(row); return row.payload,200,True
        if method=='PATCH':
            fields(b,{'title','text','origin_url','order'})
            value=SourceInput.model_validate({k:b.get(k,row.payload[k]) for k in ('title','text','origin_url','order')}).model_dump()
            row.payload={**row.payload,**value,'updated_at':db.now(),'status':'draft' if any(k in b for k in ('text','order')) else row.payload['status']}; s.add(row); return row.payload,200,True
        if method=='DELETE':
            removed_evidence={r.entity_id for r in db.records(s,pid,'evidence',sid)}
            for meta in db.records(s,pid,'card_meta'):
                if removed_evidence&set(meta.payload.get('evidence_ids',[])):
                    meta.payload={**meta.payload,'evidence_removed':True,'evidence_ids':[i for i in meta.payload['evidence_ids'] if i not in removed_evidence]};s.add(meta)
                    card=s.get(storage.Card,meta.payload['card_id'])
                    if card: card.subtitle='原素材已删除；保留已应用行程。';s.add(card)
            for child in db.records(s,pid,source_id=sid): s.delete(child)
            s.delete(row)
            for theme in db.records(s,pid,'theme'): s.delete(theme)
            # Derived candidates must not outlive their deleted evidence.
            for p in db.records(s,pid,'poi'):
                if p.payload['origin']!='existing': s.delete(p)
            return {'deleted':True},200,True
    if path.startswith('assets/') and method=='DELETE':
        row=db.get(s,pid,sid_from_path(path),'asset'); source=db.get(s,pid,row.source_id,'source')
        source.payload={**source.payload,'asset_ids':[i for i in source.payload['asset_ids'] if i!=row.entity_id],'status':'draft','updated_at':db.now()}; s.add(source); s.delete(row); return {'deleted':True},200,True
    if path in ('analyze','recommend','drafts') and method=='POST':
        fields(b,{'source_ids'} if path=='analyze' else {'allow_reorder_existing'} if path=='drafts' else set())
        if path=='analyze':
            ids=b.get('source_ids',[])
            if not 1<=len(ids)<=20 or len(set(ids))!=len(ids): raise Problem('INVALID_SOURCES','请选择1至20篇不同素材')
            for sid in ids: db.get(s,pid,sid,'source')
        for j in db.records(s,pid,'job'):
            if j.payload['status'] in ('queued','running'): raise Problem('JOB_IN_PROGRESS','本计划已有处理任务，请等待或取消',409)
        jid=storage.new_id('job'); kind={'analyze':'analyze','recommend':'recommend','drafts':'draft'}[path]
        job={'job_id':jid,'kind':kind,'status':'queued','stage':'排队','done':0,'total':len(b.get('source_ids',[])) or 1,'input_revision':st.revision,'errors':[],'result':{},'source_ids':b.get('source_ids',[]),'allow_reorder_existing':boolean(b.get('allow_reorder_existing',False)),'attempt':0,'lease_until':0,'created_at':db.now()}
        db.put(s,pid,'job',job,jid); return job,202,False
    if path.startswith('jobs/') and path.endswith('/cancel') and method=='POST':
        fields(b,set()); row=db.get(s,pid,sid_from_path(path),'job')
        if row.payload['status'] in ('queued','running'):
            row.payload={**row.payload,'status':'cancelled'}; s.add(row);jobs.cancel(row.entity_id)
        return row.payload,200,False
    if path.startswith('themes/') and method=='PATCH':
        fields(b,{'importance','confirmed','avoid_confirmed'}); row=db.get(s,pid,sid_from_path(path),'theme')
        if 'importance' in b: integer(b['importance'],0,2)
        for key in ('confirmed','avoid_confirmed'):
            if key in b: boolean(b[key])
        if b.get('avoid_confirmed') and row.payload['polarity']!='negative': raise Problem('INVALID_THEME','只有负向主题可以确认为避开')
        row.payload={**row.payload,**b}; s.add(row); s.flush(); rows=db.records(s,pid,'theme'); themes=[copy.deepcopy(r.payload) for r in rows]; reweight(themes)
        for r,t in zip(rows,themes): r.payload=t; s.add(r)
        return row.payload,200,True
    if path.startswith('fragments/') and method=='PATCH':
        fields(b,{'activities','environments','atmospheres','pace','time_hint','state'}); row=db.get(s,pid,sid_from_path(path),'fragment'); f={**row.payload,**b}
        for key,allowed in [('activities',ACTIVITIES),('environments',ENVIRONMENTS),('atmospheres',ATMOSPHERES)]:
            if key in b and (not isinstance(b[key],list) or set(b[key])-set(allowed)): raise Problem('INVALID_TAG','请使用给定活动或环境标签')
        if f['pace'] not in ('slow','normal','fast','unknown') or f['time_hint'] not in ('morning','daytime','evening','night','any') or f['state'] not in ('usable','needs_detail','needs_confirmation','excluded'): raise Problem('INVALID_TAG','片段选项无效')
        if f['state']=='usable' and not (f['activities'] or f['environments']): raise Problem('DETAIL_REQUIRED','请补充活动或环境')
        f.update(evidence_quality=1,canonical=canonical(f)); eid=storage.new_id('evidence')
        ev={'evidence_id':eid,'source_id':row.source_id,'kind':'user','quote':f['canonical'],'asset_id':None,'start':None,'end':None,'tile_id':None,'observation':None}; db.put(s,pid,'evidence',ev,eid,row.source_id)
        f['evidence_ids']=f['evidence_ids']+[eid]; row.payload=f; s.add(row); return f,200,True
    if path.startswith('blocks/') and method=='PATCH':
        fields(b,{'normalized_text'},{'normalized_text'}); text=b['normalized_text']
        if not isinstance(text,str) or not 1<=len(text)<=6000: raise Problem('INVALID_TEXT','文本需1至6000字')
        row=db.get(s,pid,sid_from_path(path),'block'); row.payload={**row.payload,'original_text':row.payload.get('original_text',row.payload['normalized_text']),'normalized_text':text,'kind':'user'}; s.add(row)
        source=db.get(s,pid,row.source_id,'source');source.payload={**source.payload,'status':'draft'};s.add(source)
        return row.payload,200,True
    if path.startswith('mentions/'):
        row=db.get(s,pid,sid_from_path(path),'mention')
        if path.endswith('/search') and method=='POST':
            mention,candidates=remote; row.payload=mention; s.add(row)
            for p in candidates: db.put(s,pid,'poi',p,p['poi_id'])
            return {'mention':mention,'candidates':candidates},200,True
        if path.endswith('/resolve') and method=='POST':
            if b['poi_id'] not in row.payload['candidate_poi_ids']: raise Problem('INVALID_CANDIDATE','请选择已核验的候选地点')
            p=poi(remote,st.settings,'imported') if remote else None
            if not p: raise Problem('POI_UNAVAILABLE','该地点无法核验')
            p.update(mention_ids=[row.entity_id],evidence_ids=row.payload['evidence_ids'],accepted=True)
            db.put(s,pid,'poi',p,p['poi_id']); row.payload={**row.payload,'state':'resolved','selected_poi_id':p['poi_id'],'user_resolved':True}; s.add(row); return row.payload,200,True
    if path.startswith('pois/') and path.endswith('/canvas') and method=='POST':
        fields(b,set())
        result=applications.add_to_canvas(s,pid,sid_from_path(path),st.settings,image_local=(images or {}).get(sid_from_path(path)))
        return result,200,result['added']
    if path.startswith('pois/') and method=='PATCH':
        fields(b,{'accepted','required','excluded','stay_minutes'}); row=db.get(s,pid,sid_from_path(path),'poi'); p={**row.payload,**b}
        for k in ('accepted','required','excluded'):
            if k in b: boolean(b[k])
        if b.get('stay_minutes') is not None: integer(b['stay_minutes'],15,360)
        if p['required'] and (p['excluded'] or not p['accepted']): raise Problem('POI_CONFLICT','必去地点不能同时排除或未采用')
        if p['origin']=='imported' and p['accepted']:
            if not any(m.payload['selected_poi_id']==p['poi_id'] for m in db.records(s,pid,'mention')): raise Problem('POI_UNRESOLVED','请先确认同名地点')
        row.payload=p; s.add(row); return {k:v for k,v in p.items() if k!='vector'},200,True
    if path.startswith('locks/') and method=='PATCH':
        fields(b,{'locked'},{'locked'}); cid=sid_from_path(path); c=s.get(storage.Card,cid)
        if not c or c.plan_id!=pid: raise Problem('NOT_FOUND','卡片不存在',404)
        data={'card_id':cid,'locked':boolean(b['locked'])}; db.put(s,pid,'lock',data,cid); return data,200,True
    if path.startswith('drafts/') and path.endswith('/apply') and method=='POST':
        fields(b,{'base_plan_hash'},{'base_plan_hash'})
        return applications.apply(s,pid,sid_from_path(path),st.revision,b['base_plan_hash'],images=images),200,True
    if path.startswith('applications/') and path.endswith('/undo') and method=='POST':
        fields(b,set()); return applications.undo(s,pid,sid_from_path(path)),200,True
    raise Problem('NOT_FOUND','接口不存在',404)
