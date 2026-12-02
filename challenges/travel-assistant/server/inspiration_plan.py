"""Bounded insertion scheduling; drafts are side-effect free."""
import math
import re
import time
import asyncio
from datetime import date, timedelta
from . import amap as routes, storage
from .inspiration_schemas import Problem
from .inspiration_storage import now, digest, cache, cached
from .inspiration_recommend import distance, estimate, match, mmr, amap as poi_provider

def minute(value):
    if not re.fullmatch(r'\d{2}:\d{2}',value): raise Problem('INVALID_WINDOW','请使用HH:mm时间格式')
    h,m=map(int,value.split(':'))
    if h>23 or m>59: raise Problem('INVALID_WINDOW','时间超出24小时制范围')
    return h*60+m

def hm(value): return f'{value//60:02d}:{value%60:02d}'

def stay(p,pace):
    if p.get('stay_minutes') is not None: return int(p['stay_minutes'])
    if p.get('suggested_stay_minutes'):
        v=p['suggested_stay_minutes']
        if not 15<=v<=360: raise Problem('STAY_CONFIRMATION_REQUIRED',f'{p["name"]}的原文停留时长需要手动确认')
        return v
    ts=set(p['objective_tags'])
    base=45 if p.get('breakfast_stop') else 120 if ts&{'美术馆','博物馆'} else 90 if ts&{'公园','海边'} else 60 if ts&{'老建筑','街区','餐馆'} else 45 if ts&{'书店','咖啡馆'} else 90
    return math.ceil(base*{'slow':1.25,'normal':1,'fast':.85}[pace]/5)*5

def opening(raw,day_date=None):
    if not raw: return None
    if any(w in raw for w in ('预约','节假日','另行','暂停')): return None
    if raw.strip() in ('闭馆','休息','暂停营业'): return []
    raw=raw.replace('周一至周日','')
    if '周' in raw:
        if not day_date: return None
        weekday=day_date.weekday()
        if '周一至周五' in raw and weekday>4: return []
        elif '周一至周五' not in raw:
            days={i for i,w in enumerate('一二三四五六日') if '周'+w in raw}
            if not days: return None
            if weekday not in days: return []
    if '24小时' in raw: return [(0,1440)]
    pairs=re.findall(r'(\d{2}:\d{2})\s*[-~至—]\s*(\d{2}:\d{2})',raw)
    if not pairs: return None
    result=[]
    try:
        for a,b in pairs:
            x=minute(a); y=1440 if b=='24:00' else minute(b)
            result.extend([(x,y)] if y>x else [(0,y),(x,1440)])
    except Problem: return None
    return sorted(result)

class Legs:
    def __init__(self,settings,mode): self.settings=settings; self.mode=mode or 'auto'; self.calls=0; self.memo={}

    async def get(self,a,b,real=True):
        mode=self.mode
        if mode=='auto': mode='walk' if distance(a,b)<=1.5 else 'transit' if distance(a,b)<=30 else 'drive'
        key=(a['poi_id'],b['poi_id'],mode,self.settings.get('start_date'))
        base={'from_poi_id':a['poi_id'],'to_poi_id':b['poi_id'],'mode':mode,'distance_m':round(distance(a,b)*1350),'duration_min':estimate(a,b,mode),'provenance':'estimated','polyline':[[a['lng'],a['lat']],[b['lng'],b['lat']]]}
        if not real: return base
        if key in self.memo: return self.memo[key]
        cache_type = 'inspiration_transit_parts' if mode == 'transit' else 'inspiration_route'
        ck=digest([cache_type,key]); hit=cached(ck)
        if hit: self.memo[key]=hit; return hit
        if self.calls>=120: raise Problem('ROUTE_BUDGET_EXCEEDED','路线请求达到120次上限',503)
        self.calls+=1
        async with poi_provider.limit:
            async with poi_provider.lock:
                wait=max(0,poi_provider.last+1/3-time.monotonic())
                if wait: await asyncio.sleep(wait)
                poi_provider.last=time.monotonic()
            result=await routes.compute_route({**a,'title':a['name'],'city':self.settings['destination_city']},{**b,'title':b['name'],'city':self.settings['destination_city']},mode,strict=True)
        if result.get('provenance')=='amap':
            base.update(distance_m=round(result['distance_km']*1000),duration_min=result['duration_min'],provenance='amap',polyline=result.get('polyline',[]))
            if mode == 'transit':
                base['polyline_parts'] = result.get('polyline_parts', [])
            cache(ck,base,1800)
        elif not self.settings['allow_estimated_routes']:
            base.update(duration_min=None,distance_m=None,provenance='unavailable',polyline=[])
        self.memo[key]=base
        return base

async def simulate(sequence,window,day,settings,legs,real=True,origin=None,prefer_evening=False):
    begin,end=minute(window['start']),minute(window['end'])
    if end<=begin: raise Problem('INVALID_WINDOW','每日结束时间必须晚于开始时间')
    breaks=[]
    for lo,hi,label in [(720,840,'用餐/休息'),(1080,1200,'晚餐/休息')]:
        a,b=max(begin,lo),min(end,hi)
        if b-a>=45: breaks.append({'day':day,'start':hm(a),'end':hm(a+45),'label':label})
    stops=[]; result_legs=[]; clock=begin; total=0; wait=0; warnings=[]; prev=origin
    current_date=date.fromisoformat(settings['start_date'])+timedelta(days=day-1) if settings.get('start_date') else None
    for index,p in enumerate(sequence):
        if prev and prev['poi_id']!=p['poi_id']:
            leg=await legs.get(prev,p,real)
            if leg['duration_min'] is None: return None,'交通未核实',None
            result_legs.append(leg); clock+=leg['duration_min']+10; total+=leg['duration_min']
        length=stay(p,settings['pace']); hours=opening(p.get('opening_hours_raw'),current_date)
        if hours==[]: return None,'营业时间不允许',None
        unknown=hours is None
        if unknown: warnings.append(p['name']+'：营业/预约需确认')
        intervals=hours if hours is not None else [(begin,end)]
        chosen=None; chosen_breaks=breaks
        for lo,hi in intervals:
            start=max(clock,lo,begin)
            if prefer_evening and p.get('evening_view') and not p.get('locked_start') and min(hi,end)>=17*60:
                closing=min(hi,end)
                preferred=min(18*60,closing-length)
                for pause in breaks:
                    pause_start,pause_end=minute(pause['start']),minute(pause['end'])
                    if preferred<pause_end and preferred+length>pause_start:
                        preferred=pause_end if pause_end+length<=closing else pause_start-length
                start=max(start,preferred)
            remaining=list(breaks)
            if '餐馆' in p['objective_tags'] and not p.get('breakfast_stop'):
                meal=next((b for b in remaining if start<=minute(b['start'])+120 and minute(b['start'])+120>=clock),None)
                if meal:
                    start=max(start,minute(meal['start'])); remaining.remove(meal)
                else:
                    continue
            for b in remaining:
                if start<minute(b['end']) and start+length>minute(b['start']): start=minute(b['end'])
            locked=p.get('locked_start')
            if locked:
                lock=minute(locked)
                if start>lock: continue
                start=lock
            stop_end=min(hi,end,11*60) if p.get('breakfast_stop') else min(hi,end)
            if start+length<=stop_end: chosen=start; chosen_breaks=remaining; break
        if chosen is None: return None,'超出时间窗或闭馆',max(0,clock+length-end)
        wait+=chosen-clock; clock=chosen+length; breaks=chosen_breaks
        if p.get('evening_view') and clock<=17*60:
            warnings.append(p['name']+'：当前时段偏早，可延长当天时间窗以便观赏夜景')
        stops.append({'poi_id':p['poi_id'],'name':p['name'],'day':day,'sequence':index,'start':hm(chosen),'end':hm(clock),'stay_minutes':length,'required':p['required'],'opening_status':'unknown' if unknown else 'verified'})
        prev=p
    if settings.get('return_to_origin') and origin and prev and prev['poi_id']!=origin['poi_id']:
        leg=await legs.get(prev,origin,real)
        if leg['duration_min'] is None: return None,'回程未核实',None
        result_legs.append(leg); clock+=leg['duration_min']+10; total+=leg['duration_min']
    if clock>end: return None,'回程超出时间窗',clock-end
    return {'stops':stops,'legs':result_legs,'breaks':breaks,'warnings':warnings,'travel':total,'wait':wait},None,None

def quota(settings,total,has_imported):
    if settings['external_policy']=='off': return 0
    if not has_imported: return min(2*settings['days'],6)
    ratio,maximum=(.3,4) if settings['external_policy']=='fill_gaps' else (.5,6)
    return min(math.ceil(ratio*total),maximum)

async def build_draft(settings,plan,pois,themes,base_hash,revision,allow_reorder=False,leg_provider=None):
    windows=plan.day_windows
    if not 1<=len(windows)<=7: raise Problem('DAY_LIMIT','灵感行程支持1至7天')
    if [w['day'] for w in windows]!=list(range(1,len(windows)+1)): raise Problem('INVALID_WINDOW','日期必须从第1天连续排列')
    if not settings['destination_adcode']: raise Problem('CITY_REQUIRED','请先确认目的地城市')
    available=[dict(p) for p in pois if p['accepted'] and not p['excluded'] and not p.get('policy_excluded') and (p['origin']!='external' or settings['external_policy']!='off')]
    if allow_reorder:
        for p in available:
            if not p.get('locked'): p.pop('locked_start',None)
    sequences={w['day']:[] for w in windows}; by_id={p['poi_id']:p for p in available}
    origin=by_id.get(settings.get('origin_poi_id'))
    if settings.get('origin_poi_id') and not origin: raise Problem('INVALID_ORIGIN','出发点未核验或不属于当前候选')
    locked=[p for p in available if p.get('existing_card_id') and (not allow_reorder or p.get('locked'))]
    for p in sorted(locked,key=lambda p:(p.get('day',1),p.get('slot_index',0),p['poi_id'])):
        if p.get('day',1) not in sequences: raise Problem('INVALID_WINDOW','现有地点的日期超出当前窗口')
        sequences[p.get('day',1)].append(p)
    pool=[p for p in mmr(available) if p not in locked and p!=origin]
    pool.sort(key=lambda p:(not p['required'],sum(b-a for a,b in (opening(p.get('opening_hours_raw')) or [(0,1440)])) if p['required'] else 0))
    legs=leg_provider or Legs(settings,plan.transit_preference)
    cap={'slow':3,'normal':4,'fast':5}[settings['pace']]
    unscheduled=[]; warnings=[]; conflict=False
    async def evaluate(day,seq,real,prefer_evening=False):
        return await simulate(seq,windows[day-1],day,settings,legs,real,origin,prefer_evening)
    for p in pool:
        attempts=[]
        for day,seq in sequences.items():
            if len(seq)>=cap: continue
            for position in range(len(seq)+1):
                trial=seq[:position]+[p]+seq[position:]
                sim,reason,over=await evaluate(day,trial,False)
                if sim:
                    old,_,_=await evaluate(day,seq,False)
                    delta=sim['travel']-(old['travel'] if old else 0)
                    covered={t['theme_id'] for t in themes if any(match(t,q)>=.65 for ss in sequences.values() for q in ss)}
                    coverage=sum(t['weight'] for t in themes if t['theme_id'] not in covered and match(t,p)>=.65)
                    gain=p['score']+.2*coverage-.1*min(delta/90,1)
                    attempts.append((delta if p['required'] else -gain,sim['wait'],day,position,trial,gain))
        chosen=None
        for _,__,day,pos,trial,gain in sorted(attempts,key=lambda a:a[:4]):
            if not p['required'] and gain<=0: continue
            try: sim,reason,over=await evaluate(day,trial,True)
            except Problem as e:
                warnings.append(e.message); break
            if sim: chosen=(day,trial); break
        if chosen: sequences[chosen[0]]=chosen[1]
        else:
            unscheduled.append({'poi_id':p['poi_id'],'name':p['name'],'reason':'当前时间窗、交通或请求预算放不下'})
            if p['required']: conflict=True
    # Actual-count quota is checked after insertion; required external stops cannot bypass it.
    has_imported=any(p['origin']!='external' for p in available)
    while True:
        all_p=[p for ss in sequences.values() for p in ss]; external=[p for p in all_p if p['origin']=='external']
        if len(external)<=quota(settings,len(all_p),has_imported): break
        removable=[p for p in external if not p['required']]
        if not removable: conflict=True; warnings.append('必去地点与补充推荐配额冲突'); break
        p=min(removable,key=lambda p:(p['score'],p['poi_id']))
        for seq in sequences.values():
            if p in seq: seq.remove(p)
        unscheduled.append({'poi_id':p['poi_id'],'name':p['name'],'reason':'超出外部推荐配额'})
    accepted=0; evaluations=0
    for day,seq in sequences.items():
        improved=True
        while improved and accepted<50 and evaluations<200:
            improved=False
            try: current,_,_=await evaluate(day,seq,True)
            except Problem: break
            if not current: break
            for i in range(len(seq)-1):
                for j in range(i+1,len(seq)):
                    if any(p in locked for p in seq[i:j+1]): continue
                    evaluations+=1
                    trial=seq[:i]+list(reversed(seq[i:j+1]))+seq[j+1:]
                    try: sim,_,_=await evaluate(day,trial,True)
                    except Problem: sim=None
                    if sim and current['travel']-sim['travel']>=1:
                        seq[:]=trial; accepted+=1; improved=True; break
                    if evaluations>=200: break
                if improved or evaluations>=200: break
    draft={'draft_id':storage.new_id('draft'),'created_at':now(),'input_revision':revision,'base_plan_hash':base_hash,'algorithm_version':'inspiration-v1','allow_reorder_existing':allow_reorder,'stops':[],'legs':[],'breaks':[],'unscheduled':unscheduled,'unmet_themes':[],'warnings':warnings,'can_apply':False,'status':'partial'}
    for day,seq in sequences.items():
        try: sim,reason,_=await evaluate(day,seq,True)
        except Problem as e: sim=None; reason=e.message
        if not sim:
            if seq: conflict=True; draft['warnings'].append(reason)
            continue
        if any(p.get('evening_view') for p in seq):
            try:
                evening,_,_=await evaluate(day,seq,True,prefer_evening=True)
            except Problem:
                evening=None
            if evening: sim=evening
        for key in ('stops','legs','breaks','warnings'): draft[key].extend(sim[key])
    selected={s['poi_id'] for s in draft['stops']}
    if any(p['required'] and p['poi_id'] not in selected for p in available if p!=origin): conflict=True
    for t in themes:
        if t['weight'] and not any(match(t,by_id[i])>=.65 for i in selected): draft['unmet_themes'].append({'theme_id':t['theme_id'],'reason':'当前行程未覆盖该体验'})
    if any(l['provenance']=='estimated' for l in draft['legs']): draft['warnings'].append('部分交通为估算，未核实道路连通')
    draft['warnings']=list(dict.fromkeys(draft['warnings']))
    if not draft['stops']:
        draft['breaks']=[]
    draft['can_apply']=bool(draft['stops']) and not conflict
    if conflict:
        draft['status']='conflict'
    elif not draft['stops']:
        draft['status']='empty'
    elif not unscheduled and not draft['unmet_themes']:
        draft['status']='feasible'
    return draft
