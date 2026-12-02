"""Hard-coded mock data for MOCK_MODE (design doc §9)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

# Demo-only annotations, never presented as Amap classification or live facts.
DEMO_INTERESTS = {
    "西湖断桥": {"nature": 1}, "灵隐寺": {"architecture": 1},
    "雷峰塔": {"architecture": 1}, "河坊街": {"shopping": 1},
    "西溪国家湿地公园": {"nature": 1, "outdoors": 1},
    "龙井村": {"nature": 1}, "杭州宋城": {"entertainment": 1},
    "太子湾公园": {"nature": 1, "outdoors": 1},
    "西湖游船（演示）": {"entertainment": 1, "outdoors": 1},
    "湖畔桨板体验（演示）": {"entertainment": 1, "outdoors": 1},
    "运河文化体验（演示）": {"entertainment": 1},
    "城市骑行体验（演示）": {"entertainment": 1, "outdoors": 1},
    "成都演示景点·锦里片区": {"shopping": 1},
    "成都演示景点·武侯祠片区": {"history": 1},
    "成都演示景点·宽窄巷子片区": {"architecture": 1},
    "成都演示景点·杜甫草堂片区": {"history": 1},
    "成都演示景点·人民公园片区": {"nature": 1, "outdoors": 1},
    "成都演示景点·春熙路片区": {"shopping": 1},
}

# 硬编码杭州 POI 库（真实地标与明确标注的虚构演示活动，仅用于 MOCK）
MOCK_POIS: List[Dict[str, Any]] = [
    {
        "city": "杭州", "title": "杭州站", "type": "station", "lat": 30.246, "lng": 120.169,
        "subtitle": "演示交通枢纽，仅用于组合编排测试", "stay_minutes": 15,
        "facts": [{"k": "数据", "v": "演示数据，非实时车站信息"}], "tips": [],
        "source_urls": ["https://example.com/hangzhou-station"],
    },
    {
        "city": "杭州",
        "title": "湖滨慢时光咖啡馆（演示）", "type": "meal", "category": "coffee",
        "lat": 30.254, "lng": 120.158, "subtitle": "虚构演示咖啡馆，仅用于测试行程调整",
        "stay_minutes": 45, "opening_hours": "09:00-20:00", "price_level": "中等",
        "facts": [{"k": "数据", "v": "演示数据，非真实商户"}, {"k": "示例人均", "v": "35元"}],
        "tips": [], "source_urls": ["https://example.com/demo-coffee"],
    },
    {
        "city": "杭州",
        "title": "西湖断桥", "type": "attraction", "lat": 30.259, "lng": 120.148,
        "subtitle": "白蛇传传说起点，西湖经典打卡地",
        "stay_minutes": 60, "opening_hours": "全天开放", "price_level": "免费",
        "facts": [{"k": "评分", "v": "4.6/5"}, {"k": "门票", "v": "免费"}, {"k": "建议游玩", "v": "60分钟"}],
        "tips": ["清晨人少适合拍照", "断桥残雪是西湖十景之一"],
        "source_urls": ["https://example.com/duanqiao"],
    },
    {
        "city": "杭州",
        "title": "知味观(湖滨店)", "type": "meal", "lat": 30.253, "lng": 120.160,
        "subtitle": "百年老字号杭帮菜",
        "stay_minutes": 75, "opening_hours": "10:00-21:00", "price_level": "中等",
        "facts": [{"k": "人均", "v": "60元"}, {"k": "评分", "v": "4.4/5"}, {"k": "招牌", "v": "猫耳朵、西湖醋鱼"}],
        "tips": ["湖滨店排队较多，建议错峰", "点心类适合早餐"],
        "source_urls": ["https://example.com/zhiweiguan"],
    },
    {
        "city": "杭州",
        "title": "西湖国宾馆", "type": "hotel", "lat": 30.240, "lng": 120.130,
        "subtitle": "西湖畔园林式国宾级酒店",
        "stay_minutes": 0, "opening_hours": "全天", "price_level": "高档",
        "facts": [{"k": "档次", "v": "高档"}, {"k": "评分", "v": "4.8/5"}],
        "tips": ["紧邻杨公堤，环境幽静"],
        "source_urls": ["https://example.com/hotel"],
    },
    {
        "city": "杭州",
        "title": "灵隐寺", "type": "attraction", "lat": 30.241, "lng": 120.097,
        "subtitle": "千年古刹，飞来峰造像",
        "stay_minutes": 150, "opening_hours": "06:30-18:00", "price_level": "门票45元（含飞来峰）",
        "facts": [{"k": "评分", "v": "4.7/5"}, {"k": "门票", "v": "45元"}, {"k": "建议游玩", "v": "150分钟"}],
        "tips": ["需先购飞来峰门票", "早上去人少清净"],
        "source_urls": ["https://example.com/lingyinsi"],
    },
    {
        "city": "杭州",
        "title": "楼外楼(孤山路店)", "type": "meal", "lat": 30.254, "lng": 120.139,
        "subtitle": "西湖边百年杭帮菜名店",
        "stay_minutes": 90, "opening_hours": "10:30-20:30", "price_level": "偏贵",
        "facts": [{"k": "人均", "v": "150元"}, {"k": "评分", "v": "4.3/5"}, {"k": "招牌", "v": "东坡肉、叫花鸡"}],
        "tips": ["靠窗位可看西湖，需早到或预约"],
        "source_urls": ["https://example.com/louwailou"],
    },
    {
        "city": "杭州",
        "title": "雷峰塔", "type": "attraction", "lat": 30.217, "lng": 120.149,
        "subtitle": "白娘子传说地，可俯瞰西湖",
        "stay_minutes": 90, "opening_hours": "08:00-19:00", "price_level": "门票40元",
        "facts": [{"k": "评分", "v": "4.5/5"}, {"k": "门票", "v": "40元"}, {"k": "建议游玩", "v": "90分钟"}],
        "tips": ["傍晚登塔看夕照最美"],
        "source_urls": ["https://example.com/leifengta"],
    },
    {
        "city": "杭州",
        "title": "河坊街", "type": "attraction", "lat": 30.243, "lng": 120.170,
        "subtitle": "南宋古街，小吃与老字号聚集",
        "stay_minutes": 100, "opening_hours": "全天", "price_level": "免费",
        "facts": [{"k": "评分", "v": "4.4/5"}, {"k": "门票", "v": "免费"}, {"k": "建议游玩", "v": "100分钟"}],
        "tips": ["晚上更热闹", "定胜糕、龙须糖值得尝"],
        "source_urls": ["https://example.com/hefangjie"],
    },
    {
        "city": "杭州",
        "title": "西溪国家湿地公园", "type": "attraction", "lat": 30.270, "lng": 120.063,
        "subtitle": "城市湿地，摇橹船体验",
        "stay_minutes": 180, "opening_hours": "08:00-17:30", "price_level": "门票80元",
        "facts": [{"k": "评分", "v": "4.6/5"}, {"k": "门票", "v": "80元"}, {"k": "建议游玩", "v": "180分钟"}],
        "tips": ["非诚勿扰取景地", "建议坐电瓶船+步行结合"],
        "source_urls": ["https://example.com/xixi"],
    },
    {
        "city": "杭州",
        "title": "龙井村", "type": "attraction", "lat": 30.223, "lng": 120.113,
        "subtitle": "狮峰龙井原产地，茶园风光",
        "stay_minutes": 120, "opening_hours": "全天", "price_level": "免费（品茶另计）",
        "facts": [{"k": "评分", "v": "4.5/5"}, {"k": "门票", "v": "免费"}, {"k": "建议游玩", "v": "120分钟"}],
        "tips": ["春季采茶季最佳", "可现场品茶买茶"],
        "source_urls": ["https://example.com/longjing"],
    },
    {
        "city": "杭州",
        "title": "杭州宋城", "type": "attraction", "lat": 30.186, "lng": 120.117,
        "subtitle": "宋文化主题公园，《宋城千古情》演出",
        "stay_minutes": 240, "opening_hours": "10:00-21:00", "price_level": "门票+演出310元起",
        "facts": [{"k": "评分", "v": "4.6/5"}, {"k": "门票", "v": "310元起"}, {"k": "建议游玩", "v": "240分钟"}],
        "tips": ["千古情演出场次固定，注意时间", "适合带娃家庭"],
        "source_urls": ["https://example.com/songcheng"],
    },
    {
        "city": "杭州",
        "title": "太子湾公园", "type": "attraction", "lat": 30.228, "lng": 120.135,
        "subtitle": "春季郁金香与樱花胜地",
        "stay_minutes": 80, "opening_hours": "06:00-18:00", "price_level": "免费",
        "facts": [{"k": "评分", "v": "4.5/5"}, {"k": "门票", "v": "免费"}, {"k": "建议游玩", "v": "80分钟"}],
        "tips": ["3-4月花期人流极大"],
        "source_urls": ["https://example.com/taiziwan"],
    },
    {
        "city": "杭州",
        "title": "外婆家(西湖天地店)", "type": "meal", "lat": 30.242, "lng": 120.156,
        "subtitle": "高性价比新派杭帮菜",
        "stay_minutes": 70, "opening_hours": "10:30-21:00", "price_level": "便宜",
        "facts": [{"k": "人均", "v": "55元"}, {"k": "评分", "v": "4.3/5"}, {"k": "招牌", "v": "茶香鸡、麻婆豆腐"}],
        "tips": ["饭点排队久，可提前取号"],
        "source_urls": ["https://example.com/waipojia"],
    },
    {
        "city": "杭州",
        "title": "新白鹿餐厅(西湖银泰店)", "type": "meal", "lat": 30.246, "lng": 120.168,
        "subtitle": "本地人常去的平价杭帮菜",
        "stay_minutes": 70, "opening_hours": "10:30-20:30", "price_level": "便宜",
        "facts": [{"k": "人均", "v": "50元"}, {"k": "评分", "v": "4.4/5"}, {"k": "招牌", "v": "蛋黄鸡翅、酸菜鱼"}],
        "tips": ["蛋黄鸡翅几乎桌桌必点"],
        "source_urls": ["https://example.com/xinbailu"],
    },
    {
        "city": "杭州",
        "title": "亚朵酒店(西湖湖滨店)", "type": "hotel", "lat": 30.251, "lng": 120.163,
        "subtitle": "湖滨商圈舒适型酒店",
        "stay_minutes": 0, "opening_hours": "全天", "price_level": "中档",
        "facts": [{"k": "档次", "v": "中档"}, {"k": "评分", "v": "4.7/5"}],
        "tips": ["步行到西湖约10分钟"],
        "source_urls": ["https://example.com/atour"],
    },
    {"city": "杭州", "title": "西湖游船（演示）", "type": "attraction", "category": "activity",
     "lat": 30.247, "lng": 120.145, "subtitle": "虚构水上活动，仅用于测试玩乐偏好",
     "stay_minutes": 75, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示活动，非实时商户"}],
     "tips": ["仅用于界面与排程测试"], "source_urls": ["https://example.com/demo-lake-activity"]},
    {"city": "杭州", "title": "湖畔桨板体验（演示）", "type": "attraction", "category": "activity",
     "lat": 30.236, "lng": 120.151, "subtitle": "虚构水上活动，仅用于测试玩乐偏好",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示活动，非实时商户"}],
     "tips": ["仅用于界面与排程测试"], "source_urls": ["https://example.com/demo-paddle-activity"]},
    {"city": "杭州", "title": "运河文化体验（演示）", "type": "attraction", "category": "activity",
     "lat": 30.250, "lng": 120.165, "subtitle": "虚构体验活动，仅用于测试玩乐偏好",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示活动，非实时商户"}],
     "tips": ["仅用于界面与排程测试"], "source_urls": ["https://example.com/demo-canal-activity"]},
    {"city": "杭州", "title": "城市骑行体验（演示）", "type": "attraction", "category": "activity",
     "lat": 30.222, "lng": 120.145, "subtitle": "虚构骑行活动，仅用于测试玩乐偏好",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示活动，非实时商户"}],
     "tips": ["仅用于界面与排程测试"], "source_urls": ["https://example.com/demo-cycling-activity"]},
    # 成都演示数据：仅用于离线流程测试，不代表实时商户/营业信息。
    {"city": "成都", "title": "成都演示景点·锦里片区", "type": "attraction", "category": "culture",
     "lat": 30.646, "lng": 104.052, "subtitle": "成都本地演示点位；非实时景区数据",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["出行前请核实开放时间与门票"], "source_urls": ["https://example.com/demo-chengdu-jinli"]},
    {"city": "成都", "title": "成都演示景点·武侯祠片区", "type": "attraction", "category": "culture",
     "lat": 30.642, "lng": 104.055, "subtitle": "成都本地演示点位；非实时景区数据",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["出行前请核实开放时间与门票"], "source_urls": ["https://example.com/demo-chengdu-wuhou"]},
    {"city": "成都", "title": "成都演示景点·宽窄巷子片区", "type": "attraction", "category": "culture",
     "lat": 30.666, "lng": 104.053, "subtitle": "成都本地演示点位；非实时景区数据",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["出行前请核实开放时间与门票"], "source_urls": ["https://example.com/demo-chengdu-kuanzhai"]},
    {"city": "成都", "title": "成都演示景点·杜甫草堂片区", "type": "attraction", "category": "culture",
     "lat": 30.663, "lng": 104.028, "subtitle": "成都本地演示点位；非实时景区数据",
     "stay_minutes": 100, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["出行前请核实开放时间与门票"], "source_urls": ["https://example.com/demo-chengdu-dufu"]},
    {"city": "成都", "title": "成都演示景点·人民公园片区", "type": "attraction", "category": "park",
     "lat": 30.657, "lng": 104.055, "subtitle": "成都本地演示点位；非实时景区数据",
     "stay_minutes": 60, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["出行前请核实开放时间与门票"], "source_urls": ["https://example.com/demo-chengdu-park"]},
    {"city": "成都", "title": "成都演示景点·春熙路片区", "type": "attraction", "category": "citywalk",
     "lat": 30.657, "lng": 104.082, "subtitle": "成都本地演示点位；非实时商圈数据",
     "stay_minutes": 90, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "本地演示数据，非实时信息"}],
     "tips": ["具体店铺、营业时间与价格请自行核实"], "source_urls": ["https://example.com/demo-chengdu-chunxi"]},
    {"city": "成都", "title": "成都演示餐饮点（虚构）", "type": "meal", "category": "demo",
     "lat": 30.657, "lng": 104.065, "subtitle": "虚构演示餐饮点，仅用于测试行程流程",
     "stay_minutes": 60, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示数据，非真实商户"}],
     "tips": ["请勿据此导航或消费"], "source_urls": ["https://example.com/demo-chengdu-meal"]},
    {"city": "成都", "title": "成都演示住宿点（虚构）", "type": "hotel", "category": "demo",
     "lat": 30.657, "lng": 104.065, "subtitle": "虚构演示住宿点，仅用于测试行程流程",
     "stay_minutes": 0, "price_level": "待核实", "facts": [{"k": "数据类型", "v": "虚构演示数据，非真实酒店"}],
     "tips": ["请勿据此预订或导航"], "source_urls": ["https://example.com/demo-chengdu-hotel"]},

]

# §9 指定的手工路线对（优先于估算）
MOCK_ROUTES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("西湖国宾馆", "西湖断桥"): {"distance_km": 1.5, "duration_min": 18, "mode": "walk"},
    ("西湖断桥", "知味观(湖滨店)"): {"distance_km": 1.3, "duration_min": 16, "mode": "walk"},
    ("灵隐寺", "龙井村"): {"distance_km": 4.2, "duration_min": 55, "mode": "transit"},
    ("河坊街", "雷峰塔"): {"distance_km": 3.0, "duration_min": 36, "mode": "walk"},
}

# 不同交通方式的近似速度(km/h)与固定开销(分钟)
MODE_SPEED: Dict[str, Tuple[float, int]] = {
    "walk": (4.5, 2),
    "bike": (12.0, 2),
    "transit": (16.0, 10),
    "drive": (24.0, 6),
}

MODE_ICON: Dict[str, str] = {"walk": "🚶", "bike": "🚲", "transit": "🚌", "drive": "🚗"}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a)) * 1.25  # 非直线系数


def search_mock_pois(poi_type: str, budget: str = "moderate", k: int = 6) -> List[Dict[str, Any]]:
    """按类型返回候选 POI。budget 影响 meal/hotel 的排序优先级。"""
    pool = [dict(p) for p in MOCK_POIS if p["type"] == poi_type and p.get("category") != "coffee"]
    if poi_type == "hotel":
        order = {"cheap": ["中档", "高档"], "moderate": ["中档", "高档"], "expensive": ["高档", "中档"]}
        pref = order.get(budget, ["中档", "高档"])
        pool.sort(key=lambda p: pref.index(p["price_level"]) if p["price_level"] in pref else 9)
    if poi_type == "meal":
        order = {"cheap": ["便宜", "中等", "偏贵"], "moderate": ["中等", "便宜", "偏贵"], "expensive": ["偏贵", "中等", "便宜"]}
        pref = order.get(budget, ["中等", "便宜", "偏贵"])
        pool.sort(key=lambda p: pref.index(p["price_level"]) if p["price_level"] in pref else 9)
    return pool[:k]


def mock_route(from_poi: Dict[str, Any], to_poi: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Mock 路线：优先查手工表，否则按 haversine 估算。"""
    key = (from_poi["title"], to_poi["title"])
    if key in MOCK_ROUTES:
        base = dict(MOCK_ROUTES[key])
        speed, overhead = MODE_SPEED[mode]
        if mode == base["mode"]:
            return base
        distance = base["distance_km"]
        return {
            "distance_km": distance,
            "duration_min": max(3, round(distance / speed * 60 + overhead)),
            "mode": mode,
        }
    lat1, lng1 = from_poi.get("lat") or 30.25, from_poi.get("lng") or 120.15
    lat2, lng2 = to_poi.get("lat") or 30.25, to_poi.get("lng") or 120.15
    distance = round(haversine_km(lat1, lng1, lat2, lng2), 2)
    speed, overhead = MODE_SPEED[mode]
    duration = max(3, round(distance / speed * 60 + overhead))
    icon = MODE_ICON.get(mode, "🚶")
    steps = [
        f"从「{from_poi['title']}」出发",
        f"{icon} 沿城市道路向目的地方向前进约 {distance} 公里",
        f"预计 {duration} 分钟后到达「{to_poi['title']}」",
    ]
    return {"distance_km": distance, "duration_min": duration, "mode": mode, "steps_text": steps}
