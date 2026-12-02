import asyncio,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(MOCK_MODE='false',LLM_PROVIDER='api',LLM_DISABLE='0')
from server import modifications,storage

async def main():
    pid=json.loads((ROOT/'web/static/transport-verification.json').read_text(encoding='utf-8'))['plan_id']
    plan=storage.get_plan(pid)
    before=storage.get_canvas(pid)
    result,text=await modifications.propose(plan,'推荐个购物地点增加进去')
    record={'request':'推荐个购物地点增加进去','plan_id':pid,'response':text,'success':bool(result),'canvas_unchanged':storage.get_canvas(pid)==before}
    if result:
        card,proposal=result
        with storage._session() as s:
            interest=s.get(storage.CardInterest,card.card_id)
            record['interest']=interest.model_dump(mode='json') if interest else None
        record['card']=card.model_dump(mode='json');record['proposal']=proposal
        # Test candidate remains reviewable, but does not alter the user's canvas.
        record['checks']={'shopping_type':str(record['interest']['typecode']).startswith('06'),
                          'real_poi':bool(record['interest']['poi_id']),
                          'no_demo_claim':'演示数据' not in text,
                          'canvas_unchanged':record['canvas_unchanged']}
        with storage._session() as s:
            interest=s.get(storage.CardInterest,card.card_id)
            if interest:s.delete(interest)
            s.delete(s.get(storage.Card,card.card_id));s.commit()
    (ROOT/'data/reports/shopping-insertion-fix.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False,indent=2))

asyncio.run(main())
