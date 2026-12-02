"""Leased single-worker jobs; network work never holds a write transaction."""
import asyncio
import copy
import time
from types import SimpleNamespace
from sqlmodel import select
from . import storage, mapview
from . import inspiration_storage as db
from .inspiration_schemas import Problem
from .inspiration_import import complete_experience, extract_source
from .inspiration_cluster import cluster, cluster_by_tags, independent_groups
from .inspiration_qwen import qwen
from .inspiration_recommend import resolve, recommend, TYPE_TAGS, score_pois, deduplicate
from .inspiration_plan import build_draft

_worker=None
_active={}

def cancel(jid):
    task=_active.get(jid)
    if task: task.cancel()

def existing_pois(s,pid,settings):
    nodes=s.exec(select(storage.CanvasNode).where(storage.CanvasNode.plan_id==pid)).all()
    result=[]
    for node in nodes:
        card=s.get(storage.Card,node.card_id)
        if not card or card.lat is None or card.lng is None: continue
        interest=s.get(storage.CardInterest,card.card_id)
        # Existing hand-entered cards are accepted only with coordinates and a source.
        if not card.source_urls: continue
        lat,lng=card.lat,card.lng
        if (interest.coord_system if interest else mapview.DATA_COORD)=='wgs84': lat,lng=mapview.wgs84_to_gcj02(lat,lng)
        pid_poi=(interest.poi_id if interest else None) or 'existing_'+card.card_id
        code=(interest.typecode if interest else '') or ''
        meta=s.get(db.Record,f'{pid}:card_meta:{card.card_id}')
        lock=s.get(db.Record,f'{pid}:lock:{card.card_id}')
        schedule=(meta.payload.get('schedule',{}) if meta else {})
        tags=TYPE_TAGS.get(code,[])
        if card.type=='meal': tags=['餐馆','吃饭']
        result.append({'poi_id':pid_poi,'name':card.title,'typecode':code,'category':card.type,'citycode':settings.get('destination_citycode'),'adcode':settings.get('destination_adcode'),'address':'','lng':lng,'lat':lat,'coord_system':'gcj02','origin':'existing','mention_ids':[],'evidence_ids':[],'objective_tags':tags,'attributed_atmospheres':[],'opening_hours_raw':card.opening_hours,'verified_at':db.now(),'required':True,'excluded':False,'accepted':True,'stay_minutes':node.stay_minutes_override or card.stay_minutes,'match_level':'none','score':0,'score_parts':{},'reason':'原有地点','limitations':[],'existing_card_id':card.card_id,'day':card.day or 1,'slot_index':card.slot_index or 0,'locked':lock.payload.get('locked',False) if lock else False,'locked_start':schedule.get('start')})
    return result

def update_job(jid,**patch):
    with db.transaction() as s:
        row=s.get(db.Record,jid)
        if not row or row.payload['status']=='cancelled': return False
        row.payload={**row.payload,**patch}; s.add(row)
    return True

async def heartbeat(jid):
    while True:
        await asyncio.sleep(15)
        if not update_job(jid,lease_until=time.time()+90): return

async def run_job(jid):
    with db.transaction() as s:
        job=s.get(db.Record,jid)
        if not job: return
        pid=job.plan_id; data=copy.deepcopy(job.payload); st=db.ensure_state(s,pid)
        if st.revision!=data['input_revision']: raise Problem('STALE_INPUT','输入已经改变，请重新开始',409)
        settings=copy.deepcopy(st.settings); plan=SimpleNamespace(**s.get(storage.Plan,pid).model_dump())
        records=db.records(s,pid); old={k:[copy.deepcopy(r.payload) for r in records if r.kind==k] for k in ('source','asset','block','fragment','mention','evidence','theme','poi')}
        base_hash=db.plan_hash(s,pid); existing=existing_pois(s,pid,settings)
    errors=[]; replacements={}; fragments=old['fragment']; evidence=old['evidence']; mentions=old['mention']; themes=old['theme']; pois=old['poi']; sources=old['source']
    kind=data['kind']
    target=[]
    if kind=='analyze':
        target=[src for src in sources if src['source_id'] in data['source_ids']]
    elif kind in ('draft','recommend'):
        if kind=='draft' and not settings['destination_adcode']: raise Problem('CITY_REQUIRED','请先确认目的地城市')
        target=[src for src in sources if src['status'] in ('draft','failed')]
    has_local_recommendations = any(p['origin']=='external' and p['citycode']==settings['destination_citycode'] for p in pois)
    refresh_candidates = (kind in ('analyze','recommend') or bool(target)
                          or (kind=='draft' and settings['external_policy']!='off'
                              and bool(fragments) and not has_local_recommendations))
    if target:
        for index,src in enumerate(target):
            if not update_job(jid,stage='提取地点与体验',done=index,total=len(target)): return
            assets=[a for a in old['asset'] if a['source_id']==src['source_id']]
            bundle=await extract_source(src,assets,[b for b in old['block'] if b['source_id']==src['source_id']])
            errors.extend(bundle['errors'])
            # Preserve the previous successful extraction if all blocks failed.
            if bundle['errors'] and not(bundle['fragments'] or bundle['mentions']):
                src.update(status='failed',error_code=bundle['errors'][0]['code']); replacements[src['source_id']]={'source':src}; continue
            replacements[src['source_id']]={**bundle,'source':{**src,'status':'partial' if bundle['errors'] else 'ready','error_code':bundle['errors'][0]['code'] if bundle['errors'] else None}}
            sid=src['source_id']
            fragments=[f for f in fragments if f['source_id']!=sid]+bundle['fragments']
            evidence=[e for e in evidence if e['source_id']!=sid]+bundle['evidence']
            mentions=[m for m in mentions if m['source_id']!=sid]+bundle['mentions']
        update_job(jid,stage='归纳旅行主题',done=len(target))
    if refresh_candidates:
        evidence_by_id = {e['evidence_id']: e for e in evidence}
        fragments = [complete_experience(f, evidence_by_id) for f in fragments]
        texts={src['source_id']:src['text']+'\n'+'\n'.join(b['normalized_text'] for b in replacements.get(src['source_id'],{}).get('blocks',[b for b in old['block'] if b['source_id']==src['source_id']]) if b['kind']!='visual') for src in sources}
        groups=independent_groups(sources,texts)
        vectors={}
        tag_fallback = False
        fs=[f for f in fragments if f['state']=='usable']
        for start in range(0,len(fs),10):
            batch=fs[start:start+10]
            try:
                vs=await qwen.embed([f['canonical'] for f in batch]); vectors.update({f['fragment_id']:vs[f['canonical']] for f in batch})
            except Problem:
                errors.append({'code': 'SEMANTIC_PARTIAL',
                               'message': '语义向量服务暂不可用，已使用提取到的体验标签继续匹配。',
                               'source_id': None})
                tag_fallback = True
                break
        if tag_fallback:
            themes = cluster_by_tags(fragments, groups, themes)
        else:
            themes = cluster(fragments, vectors, groups, themes)
        if settings['destination_adcode']:
            new_mentions=[]; pool={}
            for index,m in enumerate(mentions):
                if index>=40:
                    new_mentions.append(m); errors.append({'code':'POI_BUDGET_EXCEEDED','message':'本轮地点核验达到40处，请分批处理','source_id':m['source_id']}); continue
                update_job(jid,stage='核验原文地点')
                try:
                    resolved,candidates=await resolve(m,settings); new_mentions.append(resolved)
                    for p in candidates:
                        if p['poi_id'] in pool:
                            prev=pool[p['poi_id']]; p['mention_ids']=list(set(p['mention_ids']+prev['mention_ids'])); p['evidence_ids']=list(set(p['evidence_ids']+prev['evidence_ids'])); p['accepted']|=prev['accepted']
                        pool[p['poi_id']]=p
                except Problem as exc:
                    new_mentions.append(m); errors.append({'code':exc.code,'message':exc.message,'source_id':m['source_id']})
            mentions=new_mentions
            for p in existing: pool[p['poi_id']]=p
            for p in pool.values():
                linked=[f for f in fragments if set(f['mention_ids'])&set(p['mention_ids']) and f['polarity']!='negative']
                p['objective_tags']=sorted(set(p['objective_tags']+[t for f in linked for t in f['activities']+f['environments']]))
                p['attributed_atmospheres']=sorted({t for f in linked for t in f['atmospheres']})
                prior=next((o for o in old['poi'] if o['poi_id']==p['poi_id']),None)
                if prior:
                    for k in ('required','excluded','stay_minutes'): p[k]=prior[k]
                    if kind=='draft' and not prior['accepted'] and any(
                        m.get('selected_poi_id')==p['poi_id'] and m['state']=='resolved' for m in old['mention']
                    ):
                        p['accepted']=False
            update_job(jid,stage='匹配旅行体验')
            pois,themes,errs=await recommend(settings,themes,deduplicate(list(pool.values()),mentions),fragments,mentions,groups,evidence)
            errors.extend(errs)
            for p in pois:
                prior=next((o for o in old['poi'] if o['poi_id']==p['poi_id']),None)
                if prior and p['origin']=='external':
                    for k in ('accepted','required','excluded','stay_minutes'): p[k]=prior[k]
        else: pois=[]
    draft=None
    if kind=='draft':
        pool={p['poi_id']:p for p in pois if p['origin']=='existing' or p['citycode']==settings['destination_citycode']}
        for p in existing: pool[p['poi_id']]=p
        groups={src['source_id']:src.get('independent_group_id',src['source_id']) for src in sources}
        score_pois(list(pool.values()),themes,fragments,mentions,groups,settings['intent'])
        update_job(jid,stage='安排时间与交通',done=0,total=1)
        draft=await build_draft(settings,plan,list(pool.values()),themes,base_hash,data['input_revision'],data.get('allow_reorder_existing',False))
        pois=list(pool.values())
    with db.transaction() as s:
        job=s.get(db.Record,jid)
        if not job or job.payload['status']=='cancelled': return
        st=db.ensure_state(s,pid)
        if st.revision!=data['input_revision']: raise Problem('STALE_INPUT','输入已经改变，请重新分析',409)
        if refresh_candidates:
            for src in sources:
                current=s.get(db.Record,src['source_id'])
                if current:
                    current.payload={**current.payload,'independent_group_id':groups.get(src['source_id'],src['source_id'])};s.add(current)
            for sid,bundle in replacements.items():
                db.put(s,pid,'source',{**bundle['source'],'independent_group_id':groups.get(sid,sid)},sid)
                for asset in db.records(s,pid,'asset',sid):
                    asset.payload={**asset.payload,'status':'failed' if bundle['source']['status']=='failed' else 'ready','error_code':bundle['source']['error_code']};s.add(asset)
                if 'blocks' in bundle:
                    for row in db.records(s,pid,'block',sid): s.delete(row)
                    for b in bundle['blocks']: db.put(s,pid,'block',b,b['block_id'],sid)
            for kind,values,id_key in [('fragment',fragments,'fragment_id'),('mention',mentions,'mention_id'),('evidence',evidence,'evidence_id'),('theme',themes,'theme_id'),('poi',pois,'poi_id')]:
                for row in db.records(s,pid,kind): s.delete(row)
                s.flush()
                for v in values: db.put(s,pid,kind,v,v[id_key],v.get('source_id'))
        if draft is not None:
            db.put(s,pid,'draft',draft,draft['draft_id'])
            if not refresh_candidates:
                for p in pois: db.put(s,pid,'poi',p,p['poi_id'])
        stage='已完成'
        if draft is not None and not draft['can_apply']:
            stage='未排入地点' if not draft['stops'] else '草案需要调整'
        job.payload={**job.payload,'status':'partial' if errors or stage!='已完成' else 'succeeded','stage':stage,'done':job.payload['total'],'errors':errors,'result':{'draft_id':draft['draft_id']} if draft is not None else {'analyzed_source_ids':data.get('source_ids',[])}}
        s.add(job)

async def worker():
    while True:
        jid=None
        with db.transaction() as s:
            jobs=list(s.exec(select(db.Record).where(db.Record.kind=='job')).all())
            for row in jobs:
                p=row.payload
                if p['status']=='running' and p.get('lease_until',0)<time.time():
                    p={**p,'status':'queued' if p.get('attempt',0)<3 else 'failed'}; row.payload=p; s.add(row)
                if not jid and p['status']=='queued':
                    jid=row.entity_id; row.payload={**p,'status':'running','attempt':p.get('attempt',0)+1,'lease_until':time.time()+90}; s.add(row)
        if not jid: await asyncio.sleep(.5); continue
        pulse=asyncio.create_task(heartbeat(jid))
        task=asyncio.create_task(run_job(jid));_active[jid]=task
        try: await task
        except Problem as e: update_job(jid,status='failed',errors=[{'source_id':None,'code':e.code,'message':e.message}],stage='未完成')
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling(): raise
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Inspiration job failed: %s',jid)
            update_job(jid,status='failed',errors=[{'source_id':None,'code':'PROCESSING_FAILED','message':'处理失败，请重试；原素材与行程已保留'}],stage='未完成')
        finally:
            pulse.cancel();_active.pop(jid,None)

def start():
    global _worker
    if _worker is None or _worker.done(): _worker=asyncio.create_task(worker())

async def stop():
    global _worker
    if _worker:
        _worker.cancel()
        try: await _worker
        except asyncio.CancelledError: pass
        _worker=None
