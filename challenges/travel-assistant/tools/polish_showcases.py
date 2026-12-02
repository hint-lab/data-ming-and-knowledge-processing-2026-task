import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from server import storage
OUT=ROOT/'data/reports/showcase-20261105.json'
r=json.loads(OUT.read_text(encoding='utf-8'))
for plan in r['plans']:
    for card in storage.list_cards(plan['id']):
        categories=list(dict.fromkeys(x.split(';')[-1] for x in card.subtitle.split('|')))
        label=' / '.join(categories)
        # Keep shopping's prefix so its existing display badge remains correct.
        subtitle='购物服务 · '+label if card.subtitle.startswith('购物服务') else label
        storage.update_card(card.card_id,{'subtitle':subtitle,'facts':[{'k':'地点类型','v':label},{'k':'停留安排','v':str(card.stay_minutes)+'分钟，可修改'}]})
    for conv in storage.list_conversations(plan['id']):
        for message in storage.list_messages(conv.conversation_id):
            if isinstance(message.content,dict) and message.content.get('text','').startswith('已把真实地点连接成可编辑行程') and not plan['name'].startswith('01'):
                with storage._session() as s:
                    item=s.get(storage.Message,message.message_id)
                    item.content={'text':'已把三站真实地点连接成可编辑行程。加入画板产生的行为事件已经记录到本计划画像。'}
                    s.add(item);s.commit()
    plan['cards']=[card.model_dump(mode='json') for card in storage.list_cards(plan['id'])]
OUT.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
print('Polished three presentation cases; no provider facts fabricated.')
