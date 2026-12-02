"""Contracts for the evidence-grounded inspiration pipeline."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

VERSION = 'inspiration-v1'
ACTIVITIES = '散步 摄影 看展 参观 阅读 喝咖啡 吃饭 早餐 购物 骑行 徒步 观景 休息'.split()
ENVIRONMENTS = '海边 湖边 河边 公园 湿地 山林 老建筑 街区 美术馆 博物馆 书店 咖啡馆 餐馆 市场 室内 户外'.split()
ATMOSPHERES = '安静 热闹 松弛 浪漫 历史感 文艺 自然 精致'.split()
DISCOVERY_SCENES = frozenset(('早餐', '河边', '湿地'))
ALIASES = dict(pair.split(':') for pair in ('漫步:散步 闲逛:散步 慢慢走:散步 拍照:摄影 出片:摄影 艺术展:看展 展览:看展 打卡参观:参观 看书:阅读 咖啡:喝咖啡 咖啡小憩:喝咖啡 美食:吃饭 品尝:吃饭 骑车:骑行 登山:徒步 爬山:徒步 看日落:观景 看风景:观景 放空:休息 歇脚:休息 海岸:海边 沙滩:海边 滨江:河边 江边:河边 滨河:河边 湖畔:湖边 森林:山林 历史建筑:老建筑 洋房:老建筑 老街:街区 街道:街区 艺术馆:美术馆 独立书店:书店 咖啡店:咖啡馆 小吃店:餐馆 饭店:餐馆 市集:市场 宁静:安静 清静:安静 繁华:热闹 放松:松弛 悠闲:松弛 复古:历史感').split())

class Problem(Exception):
    def __init__(self, code, message, status=422, details=None):
        self.code, self.message, self.status, self.details = code, message, status, details
        super().__init__(message)

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

class Settings(Strict):
    intent: Literal['places','experiences','balanced'] = 'balanced'
    external_policy: Literal['off','fill_gaps','explore'] = 'off'
    destination_city: str | None = None
    destination_adcode: str | None = None
    destination_citycode: str | None = None
    days: int = Field(1, ge=1, le=7)
    pace: Literal['slow','normal','fast'] = 'normal'
    start_date: str | None = None
    origin_poi_id: str | None = None
    return_to_origin: bool = False
    allow_estimated_routes: bool = False

    @field_validator('start_date')
    @classmethod
    def date_valid(cls, value):
        if value:
            from datetime import date
            date.fromisoformat(value)
        return value

class SourceInput(Strict):
    title: str = Field(min_length=1, max_length=80)
    text: str = Field('', max_length=20000)
    origin_url: str | None = None
    order: int = Field(0, ge=0, le=100)

    @field_validator('origin_url')
    @classmethod
    def url_valid(cls, value):
        from urllib.parse import urlsplit
        if value and (urlsplit(value).scheme not in ('http','https') or not urlsplit(value).netloc):
            raise ValueError('来源链接必须是 http/https 地址')
        return value or None

class Ref(Strict):
    block_id: str
    quote: str = Field(min_length=1, max_length=6000)

class MentionInput(Strict):
    local_id: str
    name: str = Field(min_length=1, max_length=80)
    city_hint: str | None = None
    district_hint: str | None = None
    address_hint: str | None = None
    polarity: Literal['positive','negative','neutral']
    evidence: list[Ref]
    stay_text: str | None = None
    stay_evidence: list[Ref] = Field(default_factory=list)

class FragmentInput(Strict):
    mention_local_ids: list[str]
    activity: list[str]
    environment: list[str]
    atmosphere: list[str]
    pace: Literal['slow','normal','fast','unknown']
    time_hint: Literal['morning','daytime','evening','night','any']
    polarity: Literal['positive','negative','neutral']
    evidence: list[Ref]

class Extraction(Strict):
    mentions: list[MentionInput] = Field(max_length=40)
    fragments: list[FragmentInput] = Field(max_length=40)

class Observation(Strict):
    text: str = Field(max_length=2000)
    activities: list[str]
    environments: list[str]
    atmospheres: list[str]

class Page(Strict):
    tile_id: str
    ocr_text: str = Field(max_length=20000)
    observations: list[Observation] = Field(max_length=20)

class Vision(Strict):
    pages: list[Page] = Field(max_length=4)
