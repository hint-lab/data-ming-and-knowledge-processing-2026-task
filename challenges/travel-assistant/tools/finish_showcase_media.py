import asyncio,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import httpx
from server import storage
OUT=ROOT/'data/reports/showcase-20261105.json'

async def main():
    r=json.loads(OUT.read_text(encoding='utf-8'))
    raw={call['response']['name']:call['response'] for call in r['calls'] if call.get('provider')=='高德地点搜索'}
    folder=ROOT/'data/media/showcase';folder.mkdir(parents=True,exist_ok=True)
    r['photos']=[]
    async with httpx.AsyncClient(timeout=25,follow_redirects=True) as c:
        for plan in r['plans']:
            for card in storage.list_cards(plan['id']):
                photos=raw.get(card.title,{}).get('photos',[])
                saved=False
                for photo in photos:
                    url=photo.get('url','')
                    if not url.startswith(('http://','https://')):continue
                    try:
                        res=await c.get(url);res.raise_for_status()
                        content_type=res.headers.get('content-type','').split(';')[0]
                        if content_type not in ['image/jpeg','image/png','image/webp']:continue
                        suffix={'image/jpeg':'.jpg','image/png':'.png','image/webp':'.webp'}[content_type]
                        name=card.card_id+suffix;(folder/name).write_bytes(res.content)
                        storage.update_card(card.card_id,{'image_local':'/media/showcase/'+name})
                        r['photos'].append({'card_id':card.card_id,'title':card.title,'source':url,'local':'/media/showcase/'+name,'bytes':len(res.content)})
                        print('PHOTO '+card.title,flush=True);saved=True;break
                    except httpx.HTTPError:continue
                if not saved:storage.update_card(card.card_id,{'image_local':None});print('NO PHOTO '+card.title,flush=True)
    r['checks'].append({'name':'九个展示地点均取得真实来源照片','passed':len(r['photos'])==9})
    for plan in r['plans']:plan['cards']=[card.model_dump(mode='json') for card in storage.list_cards(plan['id'])]
    OUT.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')

asyncio.run(main())
