"""Only named-place verification and explicitly authorized POI discovery."""
import asyncio
import math
import os
import re
import time
from collections import defaultdict
from itertools import zip_longest
import httpx
from .inspiration_schemas import Problem, ACTIVITIES, ENVIRONMENTS, DISCOVERY_SCENES
from .inspiration_cluster import cosine, canonical, normalize
from .inspiration_import import BREAKFAST_FOODS
from .inspiration_storage import digest, cached, cache, now
from .card_images import extract_photo_urls
from .inspiration_qwen import qwen
from .mock_data import haversine_km

QUERY_RULES=[
    ('美术馆','看展','美术馆','140400'),('博物馆','参观','博物馆','140100'),
    ('公园',None,'公园','110101'),('海边',None,'海滩','110208'),
    ('书店','阅读','书店',''),('咖啡馆','喝咖啡','咖啡馆','050500'),('餐馆','吃饭','餐馆','050000')]
TYPE_TAGS={'110101':['公园','户外','散步'],'110103':['公园','户外','观景'],'110208':['海边','户外','散步'],'140400':['美术馆','室内','看展'],'140100':['博物馆','室内','参观'],'110205':['老建筑','参观'],'110206':['老建筑','参观'],'110204':['历史感','参观']}
RIVER_NIGHT_LANDMARKS = {'310000': '外滩'}
EVENING_VIEW_QUERIES = {'滨江夜景', *RIVER_NIGHT_LANDMARKS.values()}
WATERFRONT_NAME = re.compile(r'外滩|滨[江河]|沿[江河]|[江河][畔边岸]|亲水|[江河]堤')
SCENE_FACILITY = re.compile(r'停车场|售票|检票|出入口|入口$|出口$|地铁站|公交站|卫生间|公厕')
WESTERN_FAST_FOOD = {'050301', '050302', '050303', '050309', '050310'}

class Amap:
    def __init__(self): self.limit=asyncio.Semaphore(2); self.lock=asyncio.Lock(); self.last=0

    async def get(self,path,params,ttl=86400):
        key=os.getenv('AMAP_KEY','').strip()
        if not key: raise Problem('MAP_CONFIG_MISSING','请配置高德Web服务AMAP_KEY',503)
        ck=digest([path,params]); hit=cached(ck)
        if hit is not None: return hit
        async with self.limit:
            for attempt in range(3):
                async with self.lock:
                    wait=max(0,self.last+1/3-time.monotonic())
                    if wait: await asyncio.sleep(wait)
                    self.last=time.monotonic()
                try:
                    async with httpx.AsyncClient(timeout=20) as client:
                        response=await client.get('https://restapi.amap.com'+path,params={**params,'key':key})
                    if response.status_code==429 or response.status_code>=500:
                        if attempt<2: await asyncio.sleep([1,3][attempt]); continue
                        raise Problem('MAP_RATE_LIMIT','高德暂时限流，请稍后重试',503)
                    if response.status_code!=200: raise Problem('MAP_UNAVAILABLE','高德接口不可用',503)
                    data=response.json()
                    if str(data.get('status'))!='1':
                        if 'QPS_HAS_EXCEEDED' in str(data.get('info', '')):
                            if attempt<2: await asyncio.sleep([1,3][attempt]); continue
                            raise Problem('MAP_RATE_LIMIT','高德暂时限流，请稍后重试',503)
                        raise Problem('MAP_UNAVAILABLE','高德拒绝请求，请检查服务权限和额度',503)
                    cache(ck,data,600 if data.get('pois')==[] else ttl)
                    return data
                except (httpx.TransportError,ValueError):
                    if attempt<2: await asyncio.sleep([1,3][attempt]); continue
                    raise Problem('MAP_UNAVAILABLE','高德连接失败，请稍后重试',503)

    async def cities(self,name):
        data=await self.get('/v3/config/district',{'keywords':name,'subdistrict':0,'extensions':'base'})
        return [{'name':v['name'],'adcode':v['adcode'],'citycode':str(v['citycode']),'level':v['level']} for v in data.get('districts',[]) if v['level']=='city' or (v['level']=='province' and v['name'] in ('北京市','上海市','天津市','重庆市'))]

    async def search(self,name,city,types=''):
        p={'keywords':name[:80],'region':city,'city_limit':'true','page_size':10,'page_num':1,'show_fields':'business,photos'}
        if types: p['types']=types
        return (await self.get('/v5/place/text',p)).get('pois',[])

    async def detail(self,pid):
        data=await self.get('/v5/place/detail',{'id':pid,'show_fields':'business,photos'})
        return next(iter(data.get('pois',[])),None)

amap=Amap()

def clean(value): return value if isinstance(value,str) else ''

def poi(raw,settings,origin='external'):
    try:
        lng,lat=map(float,raw['location'].split(','))
        if not math.isfinite(lat+lng) or not(-90<=lat<=90 and -180<=lng<=180): return None
        if clean(raw.get('citycode'))!=settings['destination_citycode']: return None
        pid=clean(raw.get('id')); name=clean(raw.get('name'))
        if not pid or not name: return None
        code=clean(raw.get('typecode')); category=clean(raw.get('type')); ts=set()
        codes=re.split('[;|]',code)
        for c in codes:
            ts.update(TYPE_TAGS.get(c,[]))
            if c.startswith('0505'): ts.update(['咖啡馆','喝咖啡'])
            elif c.startswith('05'): ts.update(['餐馆','吃饭'])
        if '书店' in category: ts.update(['书店','阅读'])
        business=raw.get('business') or {}
        hours=clean(business.get('opentime_week')) or clean(business.get('opentime_today'))
        if '餐馆' in ts:
            time_ranges = re.findall(r'(\d{2}):(\d{2})\s*[-~至—]\s*(\d{2}):(\d{2})', hours)
            minutes = [(int(h)*60+int(m), int(end_h)*60+int(end_m)) for h,m,end_h,end_m in time_ranges]
            morning_service = any(
                start<=9*60 and (end if end>=start else end+1440)>=max(6*60,start)+30
                for start,end in minutes
            )
            if '24小时' in hours or morning_service or (
                not time_ranges and not re.search(r'夜市|夜宵|宵夜|歇业|暂停营业|休息', name+' '+hours)
                and re.search('早餐|早点|早饭|'+BREAKFAST_FOODS,name)
            ):
                ts.add('早餐')
        if not SCENE_FACILITY.search(name) and any(c.startswith('11') or c in ('061001','080111') for c in codes):
            if WATERFRONT_NAME.search(name):
                ts.update(('河边','户外','散步','观景'))
            if '湿地' in name:
                ts.update(('湿地','户外','散步','观景'))
        return {'poi_id':pid,'name':name,'typecode':code,'category':category,'citycode':clean(raw.get('citycode')),'adcode':clean(raw.get('adcode')),'district':clean(raw.get('adname')),'address':clean(raw.get('address')),'lng':lng,'lat':lat,'coord_system':'gcj02','origin':origin,'mention_ids':[],'evidence_ids':[],'objective_tags':sorted(ts),'attributed_atmospheres':[],'opening_hours_raw':hours or None,'photo_urls':extract_photo_urls(raw),'verified_at':now(),'required':False,'excluded':False,'accepted':origin!='external','stay_minutes':None,'match_level':'none','score':0,'score_parts':{},'reason':'','limitations':[]}
    except (KeyError,ValueError,TypeError): return None

def norm_name(value): return ''.join(c for c in normalize(value).lower() if c.isalnum())

def levenshtein(a,b):
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        row=[i]
        for j,cb in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
        prev=row
    return prev[-1]

def name_score(mention,p):
    a,b=norm_name(mention['raw_name']),norm_name(p['name'])
    n=1-levenshtein(a,b)/max(1,len(a),len(b))
    hint=norm_name(mention.get('address_hint') or '')
    addr=norm_name(p['address'])
    ga={hint[i:i+2] for i in range(len(hint)-1)}; gb={addr[i:i+2] for i in range(len(addr)-1)}
    address=len(ga&gb)/max(1,len(ga|gb)) if hint else 0
    district=int(bool(mention.get('district_hint')) and mention['district_hint']==p.get('district'))
    return .7*n+.2*address+.1*district

def choose(mention, candidates):
    ranked=sorted(candidates,key=lambda p:(-name_score(mention,p),p['poi_id']))
    if not ranked: return None,[]
    top=ranked[0]; exact=[p for p in ranked if norm_name(p['name'])==norm_name(mention['raw_name'])]
    address=norm_name(mention.get('address_hint') or '')
    no_conflict=(not mention.get('district_hint') or mention['district_hint']==top.get('district')) and (not address or address in norm_name(top['address']))
    gap=name_score(mention,top)-name_score(mention,ranked[1]) if len(ranked)>1 else 1
    selected=top if (len(exact)==1 and top==exact[0] and no_conflict) or (name_score(mention,top)>=.85 and gap>=.12) else None
    return selected,ranked[:3]

async def resolve(mention,settings,client=amap):
    m=dict(mention)
    if not settings['destination_adcode']: return m,[]
    hint=m.get('city_hint')
    if hint and hint.removesuffix('市')!=settings['destination_city'].removesuffix('市'):
        m['state']='out_of_city'; return m,[]
    if m.get('user_resolved') and m.get('selected_poi_id'):
        raw=await client.detail(m['selected_poi_id'])
        p=poi(raw,settings,'imported') if raw else None
        if p:
            p.update(mention_ids=[m['mention_id']],evidence_ids=m['evidence_ids'],accepted=m['polarity']!='negative',suggested_stay_minutes=m.get('suggested_stay_minutes'))
            return m,[p]
    raw=await client.search(m['raw_name'],settings['destination_adcode'])
    candidates=[p for r in raw if (p:=poi(r,settings,'imported'))]
    selected,ranked=choose(m,candidates)
    suffix=m.get('address_hint') or m.get('district_hint')
    if not selected and suffix:
        raw=await client.search(m['raw_name']+' '+suffix,settings['destination_adcode'])
        additional=[p for r in raw if (p:=poi(r,settings,'imported'))]
        candidates=list({p['poi_id']:p for p in candidates+additional}.values())
        selected,ranked=choose(m,candidates)
    if selected:
        raw=await client.detail(selected['poi_id']); verified=poi(raw,settings,'imported') if raw else None
        if not verified: selected=None
        else: selected=verified
    m['state']='resolved' if selected else 'ambiguous' if ranked else 'unresolved'
    m['candidate_poi_ids']=[p['poi_id'] for p in ranked]
    m['selected_poi_id']=selected['poi_id'] if selected else None
    for p in ranked:
        p['accepted']=bool(selected and p['poi_id']==selected['poi_id'] and m['polarity']!='negative')
        p['mention_ids']=[m['mention_id']]; p['evidence_ids']=m['evidence_ids']
        p['suggested_stay_minutes']=m.get('suggested_stay_minutes')
    return m,ranked

def deduplicate(pois,mentions):
    kept=[]; aliases={}
    for p in sorted(pois,key=lambda p:p['poi_id']):
        same=next((q for q in kept if q['poi_id']==p['poi_id'] or (norm_name(q['name'])==norm_name(p['name']) and q['typecode']==p['typecode'] and q['citycode']==p['citycode'] and distance(q,p)<=.05)),None)
        if same:
            aliases[p['poi_id']]=same['poi_id']
            for key in ('mention_ids','evidence_ids'): same[key]=sorted(set(same[key]+p[key]))
            same['accepted']|=p['accepted'];same['required']|=p['required']
            same['alias_ids']=sorted(set(same.get('alias_ids',[])+[p['poi_id']]))
        else: kept.append(p)
    for m in mentions:
        m['selected_poi_id']=aliases.get(m.get('selected_poi_id'),m.get('selected_poi_id'))
        m['candidate_poi_ids']=sorted({aliases.get(i,i) for i in m.get('candidate_poi_ids',[])})
    return kept

def queries(theme,quotes='',times=(),city=''):
    env=theme.get('environments',[]); acts=theme.get('activities',[]); found=[]
    if '早餐' in acts:
        foods = re.findall(BREAKFAST_FOODS, quotes)
        if foods:
            specialty='豆浆油条' if {'豆浆','油条'}.issubset(foods) else foods[0]
            found.extend(((specialty,'050000'),('传统早点','050000')))
        else:
            found.append(('早餐','050000'))
    if '河边' in env:
        if set(times) & {'evening','night'}:
            landmark = RIVER_NIGHT_LANDMARKS.get(city)
            if landmark: found.append((landmark,''))
            found.append(('滨江夜景',''))
        else:
            found.append(('滨江步道',''))
    if '湿地' in env: found.append(('湿地公园',''))
    for e,a,k,t in QUERY_RULES:
        if e in env or (not env and a in acts): found.append((k,t))
    if '公园' in env and '植物' in quotes: found.append(('植物园','110103'))
    for word,key,code in [('寺庙','老建筑','110205'),('教堂','老建筑','110206'),('纪念馆','历史感','110204')]:
        if word in quotes and (key in env or key in theme.get('atmospheres',[])): found.append((word,code))
    return found[:2]

def matches_query(p, keyword, code, theme):
    tags = p['objective_tags']
    if code == '050000' and '早餐' in theme['activities']:
        codes = set(re.split('[;|]', p['typecode']))
        return '早餐' in tags and (keyword=='早餐' or not codes & WESTERN_FAST_FOOD)
    if code:
        codes = re.split('[;|]', p['typecode'])
        return any(c == code or (code in ('050000','050500') and c.startswith(code.rstrip('0'))) for c in codes)
    if keyword in RIVER_NIGHT_LANDMARKS.values():
        return p['name'] == keyword and '河边' in tags
    if keyword in ('滨江夜景','滨江步道'):
        return '河边' in tags
    if keyword == '湿地公园':
        return '湿地' in tags
    return '书店' in tags

def match(theme,p):
    required=set(theme['environments'])&set('海边 湖边 河边 湿地 美术馆 博物馆 书店 咖啡馆'.split())
    objective=set(p['objective_tags'])
    if required and not required&objective: return 0
    ts=set(theme['activities']+theme['environments'])
    if '早餐' in ts and '早餐' not in objective: return 0
    floor=.65 if ts & objective & DISCOVERY_SCENES else 0
    if not p.get('vector') or not theme.get('centroid'): return floor
    j=len(ts&objective)/max(1,len(ts|objective))
    return max(floor,.7*max(0,cosine(theme['centroid'],p['vector']))+.3*j)

def overlap(theme,p):
    return bool((set(theme['activities']+theme['environments'])-{'室内','户外'})&set(p['objective_tags']))

def distance(a,b): return haversine_km(a['lat'],a['lng'],b['lat'],b['lng'])

def estimate(a,b,mode='auto'):
    d=distance(a,b)
    if mode=='auto': mode='walk' if d<=1.5 else 'transit' if d<=30 else 'drive'
    speed={'walk':4.5,'bike':12,'transit':18,'drive':25}[mode]
    return math.ceil(1.35*d/speed*60+{'transit':15,'drive':8}.get(mode,0))

def score_pois(pois,themes,fragments,mentions,groups,intent):
    resolved={m['mention_id'] for m in mentions if m['state']=='resolved'}
    fs=[f for f in fragments if f['state']=='usable' and f['polarity']!='negative']
    l=sum(f['evidence_quality'] for f in fs if set(f['mention_ids'])&resolved)
    f=sum(f['evidence_quality'] for f in fs if not set(f['mention_ids'])&resolved)
    r=l/(l+f) if l+f else 1
    positive=[t for t in themes if t['weight']>0]
    alpha={'places':.25,'experiences':.75,'balanced':max(.35,min(.70,.70-.35*r))}[intent] if positive else 0
    anchors=[p for p in pois if p['origin']!='external' and p['accepted'] and not p['excluded']] or pois
    anchor=min(anchors,key=lambda p:(sum(distance(p,q) for q in anchors),p['poi_id'])) if anchors else None
    for p in pois:
        associated=[m for m in mentions if m['selected_poi_id']==p['poi_id'] and m['polarity']!='negative']
        support={groups.get(m['source_id'],m['source_id']) for m in associated}
        e=sum(t['weight']*match(t,p) for t in positive); g=min(len(support)/3,1)
        q=1 if p.get('user_confirmed_attributes') else .85 if p['evidence_ids'] else .6 if p['objective_tags'] else 0
        c=min(estimate(anchor,p)/90,1) if anchor else 0
        p['score']=alpha*e+(1-alpha)*g+.1*q-.1*c
        p['score_parts']={'E':e,'G':g,'Q':q,'C':c,'alpha':alpha}
        top=max(positive,key=lambda t:t['weight']*match(t,p)) if positive else None
        m=match(top,p) if top else 0
        p['breakfast_stop']=any('早餐' in t['activities'] and match(t,p)>=.65 for t in positive)
        p['match_level']='evidence' if m>=.65 and top and overlap(top,p) and p['evidence_ids'] else 'category_only' if m>=.45 and top and overlap(top,p) else 'none'
        p['reason']=f'来自你导入的 {len(support)} 篇素材' if support else '原有地点' if p['origin']=='existing' else f'补充推荐：地点类别为{p["category"]}'
        if top and m>=.45: p['reason']+=f'；与「{top["name"]}」的客观类别相符'
        if p['breakfast_stop']: p['reason']+='；适合作为早间用餐候选'
        p['limitations']=['氛围尚未核实'] if top and top['atmospheres'] and not p['attributed_atmospheres'] else []
        for t in themes:
            if t.get('avoid_confirmed') and (set(t['environments']+t['activities'])&set(p['objective_tags']) or set(t['atmospheres'])&set(p['attributed_atmospheres'])):
                p['policy_excluded']=True
    for t in themes:
        t['coverage']=max((match(t,p) for p in pois if p['origin']!='external' and p['accepted'] and not p['excluded'] and overlap(t,p)),default=0)
        t['unmet_reason']='氛围尚未核实' if t['atmospheres'] else ('当前地点未覆盖' if t['coverage']<.65 else None)
    return pois

def mmr(pois):
    required=sorted([p for p in pois if p['required']],key=lambda p:p['poi_id'])
    pool=[p for p in pois if not p['required']]; selected=[]
    while pool and len(selected)<30:
        def value(p):
            redundant=max((max(0,cosine(p['vector'],q['vector'])) for q in selected if p.get('vector') and q.get('vector')),default=0)
            return .8*p['score']-.2*redundant
        pick=min(pool,key=lambda p:(-value(p),-p['score'],p['poi_id']))
        selected.append(pick); pool.remove(pick)
    return required+selected

async def recommend(settings,themes,pois,fragments,mentions,groups,evidence,client=amap,embedding=qwen):
    async def vectors(items):
        if themes and not any(t['centroid'] for t in themes):
            return
        texts={p['poi_id']:canonical({'activities':[t for t in ACTIVITIES if t in p['objective_tags']],'environments':[t for t in ENVIRONMENTS if t in p['objective_tags']],'atmospheres':p['attributed_atmospheres']}) for p in items if p['objective_tags'] or p['evidence_ids']}
        if texts:
            vs=await embedding.embed(list(texts.values()))
            for p in items:
                if p['poi_id'] in texts: p['vector']=vs[texts[p['poi_id']]]
    errors=[]
    try: await vectors(pois)
    except Problem as exc: errors.append({'code':exc.code,'message':exc.message,'source_id':None})
    score_pois(pois,themes,fragments,mentions,groups,settings['intent'])
    if settings['external_policy']=='off': return pois,themes,errors
    if not settings['destination_adcode']: return pois,themes,errors
    fragment_lookup = {f['fragment_id']: f for f in fragments}
    evidence_lookup = {e['evidence_id']: e['quote'] for e in evidence}
    chosen = []
    for t in themes:
        t['query_keys'] = []
        grounded = DISCOVERY_SCENES.intersection(t['activities'] + t['environments'])
        if t['weight'] <= 0 or (not t['confirmed'] and not grounded):
            continue
        if settings['external_policy'] != 'explore' and (
            t['coverage'] >= .65 or (not grounded and t['weight'] < .2 and t['importance'] != 2)
        ):
            continue
        linked = [fragment_lookup[fid] for fid in t['fragment_ids'] if fid in fragment_lookup]
        quotes = ' '.join(evidence_lookup.get(eid, '') for f in linked for eid in f['evidence_ids'])
        qs = queries(t, quotes, [f['time_hint'] for f in linked], settings['destination_adcode'])
        if qs:
            chosen.append((t, qs))
        else:
            t['unmet_reason'] = '缺少可核验的具体检索条件'
    chosen = chosen[:3]
    external = {}
    existing = {p['poi_id'] for p in pois}
    hits = defaultdict(dict)
    for t, qs in chosen:
        t['query_keys'] = [key for key, _ in qs]
        for query_order, (keyword, code) in enumerate(qs):
            try:
                results = await client.search(keyword,settings['destination_adcode'],code)
                for rank, raw in enumerate(results):
                    p=poi(raw,settings)
                    if not p or p['poi_id'] in existing or not matches_query(p, keyword, code, t):
                        continue
                    pid = p['poi_id']
                    external.setdefault(pid, p)
                    by_theme = hits[t['theme_id']]
                    lexical_rank = 0 if keyword in p['name'] else 1
                    if lexical_rank and ('早餐' in t['activities']) and not any(
                        food in p['name'] for food in re.findall(BREAKFAST_FOODS, keyword)
                    ):
                        lexical_rank = 2
                    by_theme.setdefault(pid, []).append((query_order, lexical_rank, rank, keyword, code))
            except Problem as exc: errors.append({'code':exc.code,'message':exc.message,'source_id':None})
    new = list(external.values())[:60]
    try: await vectors(new)
    except Problem as exc:
        errors.append({'code':exc.code,'message':exc.message,'source_id':None})
    score_pois(pois+new,themes,fragments,mentions,groups,settings['intent'])
    ranked = []
    for t, _ in chosen:
        by_theme = hits[t['theme_id']]
        relevant = [p for p in new if p['poi_id'] in by_theme and not p.get('policy_excluded')
                    and match(t,p)>=.45 and overlap(t,p)]
        relevant.sort(key=lambda p: (min(by_theme[p['poi_id']])[:2], -p['score'],
                                     min(by_theme[p['poi_id']])[2], p['poi_id']))
        ranked.append([p['poi_id'] for p in relevant])
    ordered = dict.fromkeys(pid for row in zip_longest(*ranked) for pid in row if pid is not None)
    counts = defaultdict(int)
    selected = []
    for pid in list(ordered)[:6]:
        try:
            raw = await client.detail(pid)
            p = poi(raw,settings) if raw else None
        except Problem as exc:
            errors.append({'code':exc.code,'message':exc.message,'source_id':None}); continue
        if not p or p['poi_id'] != pid:
            continue
        tids = [t['theme_id'] for t, _ in chosen if counts[t['theme_id']] < 3 and any(
            matches_query(p, keyword, code, t)
            for _, _, _, keyword, code in hits[t['theme_id']].get(pid, [])
        )]
        if tids:
            p['discovery_theme_ids'] = tids
            if any(keyword in EVENING_VIEW_QUERIES for tid in tids
                   for _, _, _, keyword, _ in hits[tid][pid]):
                p['evening_view'] = True
            if p['objective_tags'] == external[pid]['objective_tags'] and 'vector' in external[pid]:
                p['vector'] = external[pid]['vector']
            selected.append(p)
            for tid in tids:
                counts[tid] += 1
    changed = [p for p in selected if 'vector' not in p]
    try: await vectors(changed)
    except Problem as exc:
        errors.append({'code':exc.code,'message':exc.message,'source_id':None})
    score_pois(pois+selected,themes,fragments,mentions,groups,settings['intent'])
    selected = [p for p in selected if p['match_level']!='none' and not p.get('policy_excluded')]
    for t, _ in chosen:
        if any(t['theme_id'] in p['discovery_theme_ids'] for p in selected):
            if not t['atmospheres']: t['unmet_reason'] = '已找到匹配候选，采用后可安排'
        else:
            t['unmet_reason'] = '没有找到可核验的匹配地点'
    return pois+selected,themes,errors
