"""Shared vocabulary for user preferences and POI features."""
LABELS = {
    "nature": "自然", "history": "历史", "art": "艺术", "architecture": "建筑",
    "food": "美食", "shopping": "购物", "entertainment": "娱乐",
    "photography": "摄影", "outdoors": "户外",
}
KEYWORDS = {
    "nature": ("自然", "风景", "公园", "湿地", "海滩", "山水", "植物园", "森林"),
    "history": ("历史", "古迹", "考古", "纪念馆", "文物"),
    "art": ("艺术", "美术", "画展", "绘画", "雕塑", "音乐"),
    "architecture": ("建筑", "寺庙", "教堂", "古城", "古镇", "古建"),
    "food": ("美食", "小吃", "餐厅", "本地菜", "餐饮", "咖啡"),
    "shopping": ("购物", "商业街", "商场", "步行街"),
    "entertainment": ("娱乐", "游乐", "好玩", "玩儿", "玩耍", "水上", "水世界", "潜水", "冲浪", "游船", "乐园", "电影", "游戏", "夜生活", "演艺", "演出", "剧场", "千古情", "体验馆", "漂流", "滑道"),
    "photography": ("摄影", "拍照", "拍摄"),
    "outdoors": ("户外", "徒步", "登山", "爬山", "露营"),
}


def text_tags(text):
    return [tag for tag, words in KEYWORDS.items() if any(word in text for word in words)]
