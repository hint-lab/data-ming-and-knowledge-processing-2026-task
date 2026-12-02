"""Transactional document records in the existing SQLite database."""
import hashlib
import json
import time
import os
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import Column, JSON, UniqueConstraint
from sqlmodel import SQLModel, Field, select
from . import storage
from .inspiration_schemas import Settings, Problem, VERSION

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str).encode()).hexdigest()

class State(SQLModel, table=True):
    __tablename__ = 'inspiration_state'
    plan_id: str = Field(primary_key=True)
    revision: int = 0
    settings: dict = Field(default_factory=dict, sa_column=Column(JSON))
    plan_snapshot: dict = Field(default_factory=dict, sa_column=Column(JSON))

class Record(SQLModel, table=True):
    __tablename__ = 'inspiration_entities'
    entity_id: str = Field(primary_key=True)
    plan_id: str = Field(index=True)
    kind: str = Field(index=True)
    source_id: str | None = Field(default=None, index=True)
    payload: dict = Field(default_factory=dict, sa_column=Column(JSON))

class Cache(SQLModel, table=True):
    __tablename__ = 'inspiration_http_cache'
    cache_key: str = Field(primary_key=True)
    response: dict = Field(default_factory=dict, sa_column=Column(JSON))
    expires_at: float

class Vector(SQLModel, table=True):
    __tablename__ = 'inspiration_vectors'
    cache_key: str = Field(primary_key=True)
    vector: list = Field(default_factory=list, sa_column=Column(JSON))
    created_at: float = Field(default_factory=time.time)

class Idempotency(SQLModel, table=True):
    __tablename__ = 'inspiration_idempotency'
    __table_args__ = (UniqueConstraint('plan_id','key','operation'),)
    id: str = Field(primary_key=True)
    plan_id: str = Field(index=True)
    key: str
    operation: str
    request_hash: str
    response: dict = Field(default_factory=dict, sa_column=Column(JSON))

def records(s, pid, kind=None, source_id=None):
    query = select(Record).where(Record.plan_id == pid)
    if kind: query = query.where(Record.kind == kind)
    if source_id: query = query.where(Record.source_id == source_id)
    return list(s.exec(query).all())

def get(s, pid, eid, kind=None):
    row = s.get(Record, f'{pid}:{kind}:{eid}') if kind in ('poi','card_meta','route_meta','lock') else s.get(Record, eid)
    if not row or row.plan_id != pid or (kind and row.kind != kind):
        raise Problem('NOT_FOUND', '记录不存在', 404)
    return row

def put(s, pid, kind, data, eid=None, source_id=None):
    eid = eid or storage.new_id(kind)
    if kind in ('poi','card_meta','route_meta','lock'): eid=f'{pid}:{kind}:{eid}'
    row = s.get(Record, eid)
    if row and row.plan_id != pid: raise Problem('NOT_FOUND', '记录不存在', 404)
    if not row: row = Record(entity_id=eid, plan_id=pid, kind=kind, source_id=source_id)
    row.payload = data
    row.source_id = source_id
    s.add(row)
    return row

def ensure_state(s, pid):
    plan = s.get(storage.Plan, pid)
    if not plan: raise Problem('NOT_FOUND', '计划不存在', 404)
    st = s.get(State, pid)
    snap = {'destination': plan.destination, 'windows': plan.day_windows, 'transit': plan.transit_preference}
    if not st:
        settings = Settings(days=min(7, max(1, len(plan.day_windows)))).model_dump()
        st = State(plan_id=pid, settings=settings, plan_snapshot=snap)
    elif st.plan_snapshot != snap:
        cfg = dict(st.settings)
        if st.plan_snapshot.get('destination') != snap['destination']:
            cfg.update(destination_city=None, destination_adcode=None, destination_citycode=None)
        cfg['days'] = min(7, max(1, len(plan.day_windows)))
        st.settings, st.revision, st.plan_snapshot = cfg, st.revision + 1, snap
    s.add(st)
    s.flush()
    return st

@contextmanager
def transaction():
    with storage._session() as s:
        # Serialize revision checks and writes, including other SQLite connections.
        from sqlalchemy import text
        s.exec(text('BEGIN IMMEDIATE'))
        try:
            yield s
            s.commit()
        except BaseException:
            s.rollback()
            raise

def plan_hash(s, pid):
    plan = s.get(storage.Plan, pid)
    data = {'windows': plan.day_windows, 'transit': plan.transit_preference, 'destination': plan.destination}
    for model in (storage.Card, storage.RouteCard, storage.CanvasNode, storage.CanvasEdge):
        rows = s.exec(select(model).where(model.plan_id == pid)).all()
        data[model.__tablename__] = sorted([r.model_dump(mode='json') for r in rows], key=lambda d: json.dumps(d, sort_keys=True))
    return digest(data)

def cached(key):
    with storage._session() as s:
        row = s.get(Cache, key)
        return row.response if row and row.expires_at > time.time() else None

def cache(key, response, ttl):
    with transaction() as s:
        row = s.get(Cache, key) or Cache(cache_key=key, expires_at=0)
        row.response, row.expires_at = response, time.time()+ttl
        s.add(row)

def remove_plan(s, pid):
    for row in records(s, pid): s.delete(row)
    for row in s.exec(select(Idempotency).where(Idempotency.plan_id == pid)).all(): s.delete(row)
    st = s.get(State, pid)
    if st: s.delete(st)

def public_state(s, pid):
    st = ensure_state(s, pid)
    result = {'settings': st.settings, 'version': VERSION}
    result['capabilities']={'qwen_configured':bool(os.getenv('DASHSCOPE_API_KEY') and (os.getenv('INSPIRATION_QWEN_BASE_URL') or os.getenv('INSPIRATION_QWEN_WORKSPACE_ID'))),'amap_configured':bool(os.getenv('AMAP_KEY'))}
    capabilities=result['capabilities']
    for role in ('TEXT','EMBEDDING'):
        custom_base=os.getenv(f'INSPIRATION_{role}_BASE_URL','').strip()
        capabilities[role.lower()+'_configured']=bool(os.getenv(f'INSPIRATION_{role}_API_KEY','').strip()) if custom_base else capabilities['qwen_configured']
    for kind, key in [('source','sources'),('theme','themes'),('mention','mentions'),('poi','pois'),('job','jobs')]:
        vals = [dict(r.payload) for r in records(s, pid, kind)]
        for v in vals: v.pop('centroid', None); v.pop('vector', None)
        result[key] = vals
    result['sources'].sort(key=lambda v: (v['order'], v['source_id']))
    result['themes'].sort(key=lambda v: (-v['weight'], v['theme_id']))
    result['pois'].sort(key=lambda v: (-v.get('required',False),-v.get('score',0),v['poi_id']))
    if result['pois']:
        nodes = {n.card_id: n.node_id for n in s.exec(select(storage.CanvasNode).where(storage.CanvasNode.plan_id == pid))}
        nodes_by_poi = {
            i.poi_id: nodes[i.card_id]
            for i in s.exec(select(storage.CardInterest).where(storage.CardInterest.plan_id == pid))
            if i.poi_id and i.card_id in nodes
        }
        for p in result['pois']:
            p['canvas_node_id'] = nodes.get(p.get('existing_card_id')) or nodes_by_poi.get(p['poi_id'])
    drafts = records(s, pid, 'draft')
    result['latest_draft_id'] = max(drafts, key=lambda r:r.payload['created_at']).entity_id if drafts else None
    fragments = [r.payload for r in records(s,pid,'fragment')]
    result['counts'] = {'places':len(result['mentions']), 'experience_only':sum(not f['mention_ids'] for f in fragments), 'needs_detail':sum(f['state']=='needs_detail' for f in fragments)}
    return result, st.revision
