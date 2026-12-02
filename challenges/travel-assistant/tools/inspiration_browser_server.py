"""Isolated UI acceptance server. Never points at the user's travel.db."""
import ast
import io
import os
import sys
import tempfile
from pathlib import Path
from fastapi import Response
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['LLM_DISABLE']='1'
os.environ['MOCK_MODE']='true'
os.environ['MAP_ROUTE_ENABLED']='false'
from sqlmodel import create_engine
from server import storage
from server import inspiration_storage as db
from server.inspiration_schemas import Extraction, Vision, Settings
from server.inspiration_qwen import qwen
from server.inspiration_recommend import amap
from server import inspiration_import
from server import card_images
from server import retriever
from server import searcher
from server import amap as route_amap
from server import candidates, scheduler, search_budget, intake_semantics
from tests.semantic_fixtures import legacy_semantic

temp=tempfile.TemporaryDirectory(prefix='inspiration-ui-')
storage.DATA_DIR=Path(temp.name)
storage.DB_PATH=storage.DATA_DIR/'travel.db'
storage.engine=create_engine('sqlite:///'+str(storage.DB_PATH),connect_args={'check_same_thread':False})
inspiration_import.ROOT=storage.DATA_DIR/'assets'
card_images.MEDIA_DIR=storage.DATA_DIR/'media'
route_amap.MEDIA_DIR=storage.DATA_DIR/'media'/'route_maps'
retriever.CHROMA_DIR=storage.DATA_DIR/'chroma'
search_budget.BUDGET_PATH=storage.DATA_DIR/'search_budget.json'
candidates.CACHE_DIR=storage.DATA_DIR/'candidates'
storage.init_db()
plan=storage.create_plan({'name':'旅行灵感界面验收（测试夹具）','destination':'上海市','day_windows':[{'day':1,'start':'09:00','end':'18:00'}]})
for index,(title,text) in enumerate([('老街的一点慢时光','测试公园适合散步，慢下来看看路边的树。'),('一整天的自然灵感','在公园散步，感受自然。'),('沿街发现小角落','喜欢安静的街区和有历史感的建筑。'),('下一个周末的收藏','在美术馆看展，逛一逛独立书店。'),('想保留的旅行感受','想在海边观景，看傍晚的光线。')]):
    sid=storage.new_id('source')
    with db.transaction() as s:
        db.ensure_state(s,plan.plan_id)
        db.put(s,plan.plan_id,'source',{'source_id':sid,'plan_id':plan.plan_id,'title':title,'text':text,'origin_url':None,'order':index,'status':'draft','asset_ids':[],'independent_group_id':sid,'error_code':None,'created_at':db.now(),'updated_at':db.now()},sid)

async def extract(prompt,schema,images=()):
    if schema is Vision:
        ids=prompt.split('依次为：')[-1].split(',')
        return Vision.model_validate({'pages':[{'tile_id':i,'ocr_text':'测试公园适合散步','observations':[]} for i in ids]})
    data=ast.literal_eval(prompt.split('INPUT:\n')[-1]); ref={'block_id':data['block_id'],'quote':data['text']}
    mentions=[{'local_id':'m1','name':'测试公园','city_hint':'上海市','district_hint':None,'address_hint':None,'polarity':'positive','evidence':[ref]}] if '测试公园' in data['text'] else []
    return Extraction.model_validate({'mentions':mentions,'fragments':[{'mention_local_ids':['m1'] if mentions else [],'activity':['散步'],'environment':['公园'],'atmosphere':[],'pace':'slow','time_hint':'any','polarity':'positive','evidence':[ref]}]})
async def embed(texts):return {t:[1.]+[0.]*1023 for t in texts}
async def cities(name):return [{'name':'上海市','adcode':'310000','citycode':'021','level':'province'}]
RAW={'id':'TEST_PARK','name':'测试公园','location':'121.47,31.23','citycode':'021','adcode':'310000','adname':'静安区','typecode':'110101','type':'公园','address':'测试街道','business':{},'photos':[{'title':'测试照片','url':'http://127.0.0.1:5058/api/test-photo'}]}
async def search(*args,**kwargs):return [RAW]
async def detail(*args,**kwargs):return RAW
qwen.extract=extract;qwen.embed=embed;amap.cities=cities;amap.search=search;amap.detail=detail
original_planning_search=searcher.search_pois_result
generation_mode={'value':'','nearby_index':0}
async def planning_search(destination,poi_type,**kwargs):
    if generation_mode['value'] and destination=='海口' and poi_type=='meal':
        return {'pois':[],'failures':[]}
    if '海南' not in destination:
        return await original_planning_search(destination,poi_type,**kwargs)
    rows=[]
    for index in range(10 if poi_type=='attraction' else 8 if poi_type=='meal' else 4):
        title='天域度假酒店二区大堂' if poi_type=='hotel' and index==0 else f'海南演示{poi_type}{index}'
        if poi_type=='hotel' and index==1:title='海南演示全季酒店1'
        if poi_type=='attraction' and index==0:title='海南演示水上乐园0'
        if poi_type=='meal' and index==0:title='海南演示海鲜餐厅0'
        if poi_type=='meal' and index==1:title='海南演示琼菜老味坊1'
        rows.append({'poi_id':f'hainan-{poi_type}-{index}','title':title,'type':poi_type,'city':'海南',
            'typecode':'080501' if poi_type=='attraction' and index==0 else '050119' if poi_type=='meal' and index==0 else {'attraction':'110000','meal':'050100','hotel':'100100'}[poi_type],
            'lat':18.2+index*.0005,'lng':109.5+index*.0005,'stay_minutes':60,
            'brand':'全季' if poi_type=='hotel' and index==1 else None,
            'hotel_stars':[4] if poi_type=='hotel' and index==1 else [],
            'facts':[{'k':'数据','v':'隔离演示数据'}],'tips':[],'source_urls':['https://example.test/hainan'],
            'photo_urls':[]})
    return {'pois':rows,'failures':[]}
searcher.search_pois_result=planning_search
async def planning_gather(destination,skeleton,**kwargs):
    pool={}
    for kind in ('attraction','meal','hotel'):
        result=await planning_search(destination,kind)
        rows=result['pois']
        if generation_mode['value']:
            rows=[]
            city='三亚' if kind=='meal' else '海口'
            for index in range(9 if kind=='attraction' else 3 if kind=='meal' else 6):
                rows.append({'poi_id':f'repair-{city}-{kind}-{index}','title':f'{city}修复{kind}{index}','type':kind,'city':city,
                    'typecode':{'attraction':'110000','meal':'050100','hotel':'100100'}[kind],
                    'lat':20.0+index*.0001 if city=='海口' else 18.3,'lng':110.3+index*.0001 if city=='海口' else 109.7,
                    'stay_minutes':60,'facts':[{'k':'数据','v':'隔离修复数据'}],'tips':[],
                    'source_urls':['https://example.test/repair'],'photo_urls':[]})
        pool[kind]=[dict(poi,cid=f'{kind[0].upper()}{index+1:02d}') for index,poi in enumerate(rows)]
    counts={kind:len(rows) for kind,rows in pool.items()}
    return {'candidates':pool,'meta':{'destination':destination,'targets':candidates.target_counts(skeleton),
        'counts':counts,'slots':candidates.slot_counts(skeleton),'queries':{},'failures':[]}}
async def planning_schedule(skeleton,pool,**kwargs):
    return {'selection':{},'meta':{'source':'fallback','from_model':0,'dropped':0,'prompt_chars':0,'slots':len(skeleton.slots)}}
candidates.gather=planning_gather
scheduler.schedule=planning_schedule
intake_semantics.analyze=legacy_semantic
async def planning_meals_around(destination,lat,lng,**kwargs):
    if destination=='杭州' and not generation_mode['value']:
        suffix=f'{lat:.4f}-{lng:.4f}'
        return {'pois':[{'poi_id':f'compose-meal-{suffix}','title':f'杭州顺路餐厅{suffix}','type':'meal','city':'杭州',
            'typecode':'050100','lat':lat+.0001,'lng':lng+.0001,'stay_minutes':60,
            'facts':[{'k':'数据','v':'隔离组合编排数据'}],'tips':[],'source_urls':['https://example.test/compose-meal'],
            'photo_urls':[]}],'failures':[]}
    if generation_mode['value']!='nearby':
        return {'pois':[],'failures':[]}
    generation_mode['nearby_index']+=1
    index=generation_mode['nearby_index']
    return {'pois':[{'poi_id':f'nearby-meal-{index}','title':f'海口近邻餐厅{index}','type':'meal','city':'海口',
        'typecode':'050100','lat':lat+.0001,'lng':lng+.0001,'stay_minutes':60,
        'facts':[{'k':'数据','v':'隔离周边补搜'}],'tips':[],'source_urls':['https://example.test/nearby'],
        'photo_urls':[]}],'failures':[]}
searcher.search_meals_around=planning_meals_around
searcher.web_search_enabled=lambda:True
async def opinions(place,city='',limit=20):
    return [{'title':place+'值得去吗','url':'https://www.zhihu.com/question/fixture','site':'知乎',
        'snippet':place+'景色确实很美，值得一去；不过节假日排队很久，人太多。','date':'2026-05-01','query':'fixture'},
        {'title':place+'避雷帖','url':'https://www.mafengwo.cn/i/fixture.html','site':'马蜂窝',
        'snippet':place+'人山人海，体验一般；门票免费但周边停车贵，厕所很脏。','date':'2026-04-01','query':'fixture'},
        {'title':place+'游记','url':'https://you.ctrip.com/note/fixture.html','site':'携程',
        'snippet':place+'的夜景很出片，适合拍日落；带上长焦镜头更稳。','date':'','query':'fixture'}]
searcher.place_opinions=opinions
async def platform_links(queries,limit=12):
    return [{'platform':'xiaohongshu','platform_name':'小红书','url':'https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55',
             'note_id':'65f0aa11bb22cc33dd44ee55','title':'测试公园拍照机位','snippet':'公园散步拍照','query':queries[0]},
            {'platform':'douyin','platform_name':'抖音','url':'https://v.douyin.com/iRNBho6u/','note_id':'iRNBho6u',
             'title':'测试公园短视频','snippet':'短视频机位','query':queries[-1]}]
searcher.find_platform_links=platform_links
async def platform_notes(platform,query,count=6):
    place=query.split()[1] if len(query.split())>1 else '测试公园'
    return [{'platform':platform,'platform_name':'小红书' if platform=='xiaohongshu' else '抖音',
             'url':'https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55' if platform=='xiaohongshu' else 'https://www.douyin.com/video/7300000000000000001',
             'note_id':'65f0aa11bb22cc33dd44ee55' if platform=='xiaohongshu' else '7300000000000000001',
             'title':place+'拍照机位','snippet':place+'拍照','query':query}]
searcher.find_platform_notes=platform_notes
from server import main
main.BACKUP_DIR=storage.DATA_DIR/'backup'
app=main.app
@app.post('/api/test-generation-mode')
def set_generation_mode(body:dict):
    generation_mode['value']=body.get('mode','')
    generation_mode['nearby_index']=0
    return {'ok':True}
image_buffer=io.BytesIO()
Image.new('RGB',(640,400),(113,145,103)).save(image_buffer,format='PNG')
PHOTO_BYTES=image_buffer.getvalue()
@app.get('/api/test-photo')
def test_photo():return Response(PHOTO_BYTES,media_type='image/png')
import uvicorn
if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=5058,log_level='warning')
