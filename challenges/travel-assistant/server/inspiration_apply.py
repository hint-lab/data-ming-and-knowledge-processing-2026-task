"""Apply/undo a reviewed draft without searching or changing its candidate set."""
from sqlmodel import select
from . import preferences, storage, verifier
from . import inspiration_storage as db
from .inspiration_schemas import Problem
from .inspiration_plan import quota, stay

MODELS=(storage.Card,storage.RouteCard,storage.CanvasNode,storage.CanvasEdge,storage.CardInterest)

def snapshot(s,pid):
    return {m.__tablename__:[r.model_dump(mode='json') for r in s.exec(select(m).where(m.plan_id==pid)).all()] for m in MODELS}

def find_place_card(s, pid, p, node_by_card):
    cards = list(s.exec(select(storage.Card).join(
        storage.CardInterest, storage.CardInterest.card_id == storage.Card.card_id,
    ).where(storage.Card.plan_id == pid, storage.CardInterest.plan_id == pid,
            storage.CardInterest.poi_id == p['poi_id']).order_by(storage.Card.created_at, storage.Card.card_id)).all())
    linked = s.get(storage.Card, p['existing_card_id']) if p.get('existing_card_id') else None
    if linked and linked.plan_id == pid:
        cards.insert(0, linked)
    return next((card for card in cards if card.card_id in node_by_card), cards[0] if cards else None)


def create_place_card(s, pid, p, day, sequence, minutes, scheduled_time=None, image_local=None):
    source = f'/api/plans/{pid}/inspiration/pois/{p["poi_id"]}/evidence'
    facts = [{'k': '来源', 'v': '补充推荐' if p['origin'] == 'external' else '来自导入'}]
    if scheduled_time:
        facts.append({'k': '安排', 'v': scheduled_time})
    payload = {
        'plan_id': pid, 'title': p['name'], 'type': 'meal' if '餐馆' in p['objective_tags'] else 'attraction',
        'subtitle': p['reason'], 'stay_minutes': minutes, 'lat': p['lat'], 'lng': p['lng'],
        'opening_hours': p.get('opening_hours_raw'), 'source_urls': [source], 'facts': facts,
        'tips': p['limitations'], 'status': 'planned', 'day': day, 'slot_index': sequence,
        'image_local': image_local,
    }
    verifier.verify_card_payload(payload)
    card = storage.Card(**payload)
    s.add(card)
    s.flush()
    s.add(storage.CardInterest(card_id=card.card_id, plan_id=pid, poi_id=p['poi_id'],
                               typecode=p['typecode'], coord_system=p.get('coord_system') or 'gcj02',
                               source='inspiration'))
    return card


def add_to_canvas(s, pid, poi_id, settings, image_local=None):
    p = db.get(s, pid, poi_id, 'poi').payload
    if p['origin'] != 'existing' and p['citycode'] != settings['destination_citycode']:
        raise Problem('CITY_MISMATCH', '地点不在目的地城市', 409)
    days = [window['day'] for window in s.get(storage.Plan, pid).day_windows] or [1]
    board = list(s.exec(select(storage.CanvasNode, storage.Card).join(
        storage.Card, storage.CanvasNode.card_id == storage.Card.card_id,
    ).where(storage.CanvasNode.plan_id == pid, storage.Card.plan_id == pid)).all())
    nodes = {c.card_id: n for n, c in board}
    card = find_place_card(s, pid, p, nodes)
    if card and card.card_id in nodes:
        return {'card_id': card.card_id, 'node_id': nodes[card.card_id].node_id, 'added': False}

    day = max((c.day for _, c in board if c.day in days), default=days[0])
    day_board = [(n, c) for n, c in board if (c.day or days[0]) == day]
    sequence = max(((c.slot_index or 0) for _, c in day_board), default=-1) + 1
    if card:
        card.day, card.slot_index, card.status = day, sequence, 'planned'
        s.add(card)
    else:
        card = create_place_card(s, pid, p, day, sequence, stay(p, settings['pace']), image_local=image_local)
    if image_local and (not card.image_local or card.image_local == '/static/placeholder.svg'):
        card.image_local = image_local
        s.add(card)
    if not s.get(db.Record, f'{pid}:card_meta:{card.card_id}'):
        db.put(s, pid, 'card_meta', {'card_id': card.card_id, 'origin': p['origin'],
                                   'poi_id': poi_id, 'evidence_ids': p['evidence_ids']}, card.card_id)

    x = min((n.x for n, _ in day_board), default=80 + (day - 1) * 380)
    y = max((n.y for n, _ in day_board), default=-300) + 340
    while any(abs(n.x - x) < 280 and abs(n.y - y) < 320 for n, _ in board):
        y += 340
    node = storage.CanvasNode(plan_id=pid, card_id=card.card_id, x=x, y=y)
    s.add(node)
    s.flush()
    preferences.canvas_events(s, pid, [], [node.model_dump()], 'canvas')
    return {'card_id': card.card_id, 'node_id': node.node_id, 'added': True}


def apply(s,pid,draft_id,revision,base_hash,images=None):
    row=db.get(s,pid,draft_id,'draft'); d=row.payload
    if not d['stops']: raise Problem('DRAFT_EMPTY','草案没有可应用的地点，请先补充或确认地点',409)
    if not d['can_apply']: raise Problem('DRAFT_CONFLICT','草案有冲突，不能应用',409)
    if d['input_revision']!=revision or d['base_plan_hash']!=base_hash or base_hash!=db.plan_hash(s,pid): raise Problem('STALE_DRAFT','行程或素材已改变，请重新生成草案',409)
    state=db.ensure_state(s,pid); cfg=state.settings
    pois={r.payload['poi_id']:r.payload for r in db.records(s,pid,'poi')}
    selected=[pois[stop['poi_id']] for stop in d['stops']]
    for p in selected:
        if not p['accepted'] or p['excluded'] or p.get('policy_excluded'): raise Problem('POI_NOT_ACCEPTED','地点未采用或已排除',409)
        if p['origin']!='existing' and p['citycode']!=cfg['destination_citycode']: raise Problem('CITY_MISMATCH','地点不在目的地城市',409)
    external=[p for p in selected if p['origin']=='external']
    has_imported=any(p['origin']!='external' and p['accepted'] and not p['excluded'] and not p.get('policy_excluded') for p in pois.values())
    if len(external)>quota(cfg,len(selected),has_imported): raise Problem('EXTERNAL_QUOTA_CONFLICT','补充地点超出配额',409)
    before=snapshot(s,pid); cards={}; card_ids=[]; route_ids=[]; metadata_before={}
    existing_nodes=list(s.exec(select(storage.CanvasNode).where(storage.CanvasNode.plan_id==pid)).all())
    node_by_card={n.card_id:n for n in existing_nodes}
    for stop,p in zip(d['stops'],selected):
        card=find_place_card(s,pid,p,node_by_card)
        if not card:
            card=create_place_card(s,pid,p,stop['day'],stop['sequence'],stop['stay_minutes'],
                                   stop['start']+'–'+stop['end'],image_local=(images or {}).get(p['poi_id']))
            card_ids.append(card.card_id)
        else:
            card.day=stop['day']; card.slot_index=stop['sequence']; card.status='planned'; card.stay_minutes=stop['stay_minutes']; s.add(card)
        image=(images or {}).get(p['poi_id'])
        if image and (not card.image_local or card.image_local=='/static/placeholder.svg'):
            card.image_local=image; s.add(card)
        cards[p['poi_id']]=card
        incoming=next((l['duration_min'] for l in d['legs'] if l['to_poi_id']==p['poi_id']),0)
        schedule={**stop,'incoming_duration_min':incoming,'day_window':s.get(storage.Plan,pid).day_windows[stop['day']-1]}
        prior=s.get(db.Record,f'{pid}:card_meta:{card.card_id}')
        if card.card_id not in card_ids:
            metadata_before[card.card_id]=prior.payload if prior else None
        origin=prior.payload['origin'] if prior and p['origin']=='existing' else p['origin']
        db.put(s,pid,'card_meta',{'card_id':card.card_id,'origin':origin,'poi_id':p['poi_id'],'evidence_ids':p['evidence_ids'],'draft_id':draft_id,'schedule':schedule},card.card_id)
        if card.card_id not in node_by_card:
            x=80+(stop['day']-1)*380; y=80+stop['sequence']*240
            while any(abs(n.x-x)<300 and abs(n.y-y)<200 for n in existing_nodes): x+=380
            node=storage.CanvasNode(plan_id=pid,card_id=card.card_id,x=x,y=y)
            s.add(node); s.flush(); existing_nodes.append(node); node_by_card[card.card_id]=node
    selected_nodes={node_by_card[c.card_id].node_id for c in cards.values()}
    for edge in s.exec(select(storage.CanvasEdge).where(storage.CanvasEdge.plan_id==pid)).all():
        if edge.from_node_id in selected_nodes and edge.to_node_id in selected_nodes: s.delete(edge)
    for leg in d['legs']:
        a,b=cards.get(leg['from_poi_id']),cards.get(leg['to_poi_id'])
        # Origin/return legs remain in the preview when the origin has no canvas card.
        if not a or not b or a.day!=b.day: continue
        route=storage.RouteCard(plan_id=pid,from_card_id=a.card_id,to_card_id=b.card_id,from_name=a.title,to_name=b.title,mode=leg['mode'],mode_user_confirmed=bool(s.get(storage.Plan,pid).transit_preference),distance_km=(leg['distance_m'] or 0)/1000,duration_min=leg['duration_min'] or 0,steps_text=['交通估算，未核实道路连通'] if leg['provenance']=='estimated' else [],source_urls=[f'/api/plans/{pid}/inspiration/drafts/{draft_id}'])
        s.add(route); s.flush(); route_ids.append(route.route_id)
        db.put(s,pid,'route_meta',leg,route.route_id)
        s.add(storage.CanvasEdge(plan_id=pid,from_node_id=node_by_card[a.card_id].node_id,to_node_id=node_by_card[b.card_id].node_id,route_id=route.route_id))
    s.flush()
    aid=storage.new_id('application')
    db.put(s,pid,'application',{'application_id':aid,'draft_id':draft_id,'before':before,'after_hash':db.plan_hash(s,pid),'card_ids':card_ids,'route_ids':route_ids,'metadata_before':metadata_before,'undone':False},aid)
    row.payload={**d,'applied_at':db.now()}; s.add(row)
    return {'draft_id':draft_id,'card_ids':card_ids,'route_ids':route_ids,'application_id':aid}

def undo(s,pid,aid):
    row=db.get(s,pid,aid,'application'); data=row.payload
    if data['undone']: return {'undone':True}
    if data['after_hash']!=db.plan_hash(s,pid): raise Problem('PLAN_CHANGED','应用后行程已被编辑，不能覆盖这些修改',409)
    for model in reversed(MODELS):
        old=data['before'][model.__tablename__]
        key=next(iter(model.model_fields))
        old_ids={v[key] for v in old}
        for obj in s.exec(select(model).where(model.plan_id==pid)).all():
            if getattr(obj,key) not in old_ids: s.delete(obj)
        s.flush()
        for value in old: s.merge(model.model_validate(value))
    for cid in data['card_ids']:
        record=s.get(db.Record,f'{pid}:card_meta:{cid}')
        if record: s.delete(record)
    for cid, prior in data.get('metadata_before', {}).items():
        if prior is not None:
            db.put(s,pid,'card_meta',prior,cid)
        elif (record := s.get(db.Record,f'{pid}:card_meta:{cid}')):
            s.delete(record)
    for rid in data['route_ids']:
        record=s.get(db.Record,f'{pid}:route_meta:{rid}')
        if record: s.delete(record)
    row.payload={**data,'undone':True}; s.add(row)
    return {'undone':True}
