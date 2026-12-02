"""Deterministic complete-diameter guarded average-link clustering."""
import heapq
import unicodedata
import numpy as np
from .inspiration_schemas import ACTIVITIES, ALIASES, ATMOSPHERES, DISCOVERY_SCENES, ENVIRONMENTS
from .inspiration_storage import digest

def normalize(text):
    return unicodedata.normalize('NFKC', text).replace('\r\n','\n').replace('\r','\n').strip()

def tags(values, allowed):
    mapped = {ALIASES.get(normalize(v), normalize(v)) for v in values}
    return [v for v in allowed if v in mapped]

def canonical(f):
    return '；'.join(f'{label}：{",".join(f.get(key,[])) or "未明确"}' for label,key in [('活动','activities'),('环境','environments'),('氛围','atmospheres')]) + f'；节奏：{f.get("pace","unknown")}；时间：{f.get("time_hint","any")}'

def unit(v, dimensions=None):
    x = np.asarray(v,dtype=np.float64)
    if x.ndim != 1 or (dimensions and len(x)!=dimensions) or not np.isfinite(x).all() or np.linalg.norm(x)<=1e-12:
        raise ValueError('无效语义向量')
    return x/np.linalg.norm(x)

def cosine(a,b):
    return float(np.clip(np.dot(unit(a),unit(b)),-1,1))

def cluster_by_tags(fragments, source_groups, previous):
    vectors = {}
    for f in fragments:
        if f['state'] != 'usable' or not (f['activities'] or f['environments']):
            continue
        vectors[f['fragment_id']] = [
            (2 if label in DISCOVERY_SCENES else weight) if label in f[key] else 0
            for key, labels, weight in (
                ('activities', ACTIVITIES, 1), ('environments', ENVIRONMENTS, 1),
                ('atmospheres', ATMOSPHERES, .5),
            )
            for label in labels
        ]
    themes = cluster(fragments, vectors, source_groups, previous)
    for theme in themes:
        # The local tag space cannot be compared with provider POI embeddings.
        theme['centroid'] = []
    return themes

def cluster(fragments, vectors, source_groups, previous=()):
    themes=[]
    for negative in (False,True):
        fs=sorted([f for f in fragments if f['state']=='usable' and f['fragment_id'] in vectors and (f['polarity']=='negative')==negative],key=lambda f:f['fragment_id'])
        if not fs: continue
        mat=np.stack([unit(vectors[f['fragment_id']]) for f in fs])
        distances=np.clip(1-mat@mat.T,0,2); np.fill_diagonal(distances,0)
        scenes=[DISCOVERY_SCENES.intersection(f['activities']+f['environments']) for f in fs]
        groups={i:[i] for i in range(len(fs))}; heap=[]; avg={}; diam={}
        def pair(a,b): return tuple(sorted((a,b)))
        for i in groups:
            for j in range(i+1,len(fs)):
                if scenes[i] and scenes[j] and scenes[i].isdisjoint(scenes[j]):
                    distances[i,j]=distances[j,i]=2
                avg[i,j]=diam[i,j]=float(distances[i,j]); heapq.heappush(heap,(avg[i,j],i,j))
        serial=len(fs)
        while heap:
            d,a,b=heapq.heappop(heap)
            if a not in groups or b not in groups: continue
            if d>0.28+1e-9: break
            if diam[pair(a,b)]>0.45+1e-9: continue
            ga,gb=groups.pop(a),groups.pop(b); new=serial; serial+=1
            for c,gc in groups.items():
                avg[c,new]=(len(ga)*avg[pair(a,c)]+len(gb)*avg[pair(b,c)])/(len(ga)+len(gb))
                diam[c,new]=max(diam[pair(a,c)],diam[pair(b,c)])
                heapq.heappush(heap,(avg[c,new],c,new))
            groups[new]=ga+gb
        for members in groups.values():
            members.sort(); group=[fs[i] for i in members]; ids=sorted(f['fragment_id'] for f in group)
            medoid=min(members,key=lambda i:(float(distances[i,members].mean()),fs[i]['fragment_id']))
            center=unit(sum(mat[i]*fs[i]['evidence_quality'] for i in members)).tolist()
            support={}
            for f in group:
                sid=source_groups.get(f['source_id'],f['source_id'])
                support[sid]=max(support.get(sid,0),f['evidence_quality']*(0.5 if f['polarity']=='neutral' else 1))
            def top(key):
                scores={}
                for f in group:
                    for t in f[key]: scores[t]=scores.get(t,0)+f['evidence_quality']
                return min(scores,key=lambda t:(-scores[t],t)) if scores else ''
            atmosphere=top('atmospheres')
            all_atm={t for f in group for t in f['atmospheres']}
            if {'安静','热闹'}<=all_atm: atmosphere=''
            activity_name='早餐' if any('早餐' in f['activities'] for f in group) else top('activities')
            scene_name=activity_name if activity_name=='早餐' else top('environments')+activity_name
            name=(scene_name+(' · '+atmosphere if atmosphere else ''))[:16]
            raw=sum(support.values())*(1+0.15*min(len(support)-1,3))
            theme={'theme_id':'theme_'+digest(ids)[:24],'name':name or fs[medoid]['canonical'][:16],'fragment_ids':ids,'centroid':center,'medoid_fragment_id':fs[medoid]['fragment_id'],'independent_sources':len(support),'raw_weight':raw,'weight':0,'importance':1,'confirmed':False,'polarity':'negative' if negative else 'positive','avoid_confirmed':False,'query_keys':[],'coverage':0,'unmet_reason':None,'activities':sorted({t for f in group for t in f['activities']}),'environments':sorted({t for f in group for t in f['environments']}),'atmospheres':sorted(all_atm)}
            old=sorted(previous,key=lambda t:t['theme_id'])
            best=None; best_j=0.8-1e-9
            for t in old:
                j=len(set(ids)&set(t['fragment_ids']))/max(1,len(set(ids)|set(t['fragment_ids'])))
                if j>best_j: best,best_j=t,j
            if best:
                for k in ('importance','confirmed','avoid_confirmed'): theme[k]=best.get(k,theme[k])
            themes.append(theme)
    reweight(themes)
    return sorted(themes,key=lambda t:(-t['weight'],t['theme_id']))

def reweight(themes):
    total=sum(t['raw_weight']*t['importance'] for t in themes if t['polarity']=='positive')
    for t in themes: t['weight']=t['raw_weight']*t['importance']/total if total and t['polarity']=='positive' else 0

def independent_groups(sources, texts):
    def grams(t):
        t=''.join(c for c in normalize(t) if c.isalnum())
        return t,{t[i:i+5] for i in range(max(0,len(t)-4))}
    gs={s['source_id']:grams(texts.get(s['source_id'],s['text'])) for s in sources}
    groups=[]; mapping={}
    def same(a,b):
        ta,ga=gs[a]; tb,gb=gs[b]
        if not ta or not tb: return False
        return ta==tb or (min(len(ta),len(tb))>=100 and len(ga&gb)/max(1,len(ga|gb))>=0.85)
    for sid in sorted(gs):
        group=next((g for g in groups if all(same(sid,j) for j in g)),None)
        if group is None: group=[]; groups.append(group)
        group.append(sid); mapping[sid]=group[0]
    return mapping
