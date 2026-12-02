import re
from collections import Counter
from typing import Any, Dict, Iterable, List


CITY_NAMES = (
    "海口", "三亚", "杭州", "上海", "北京", "成都", "重庆", "西安", "南京", "厦门", "青岛", "长沙",
    "广州", "深圳", "昆明", "大理", "武汉", "宁波", "无锡", "扬州", "丽江", "桂林", "珠海", "苏州",
    "哈尔滨", "拉萨", "西宁", "贵阳", "福州", "天津", "郑州", "合肥", "南昌", "太原", "香港", "澳门",
)
_BROAD_DESTINATIONS = {"海南", "内蒙古", "新疆", "西藏", "广西", "宁夏", "青海"}


def normalize_city(value: Any) -> str:
    text = str(value or "").strip()
    return text[:-1] if text.endswith("市") else text


def single_stop(city: str, days: int) -> List[Dict[str, Any]]:
    return [{"city": normalize_city(city), "start_day": 1, "end_day": days}] if normalize_city(city) else []


def _segments(parts, days: int) -> List[Dict[str, Any]]:
    result = []
    cursor = 1
    for city, length in parts:
        length = int(length)
        if length < 1 or cursor > days:
            return []
        end = min(days, cursor + length - 1)
        result.append({"city": normalize_city(city), "start_day": cursor, "end_day": end})
        cursor = end + 1
    return result if cursor == days + 1 else []


def parse_stops(text: str, days: int, current_city: str = "") -> List[Dict[str, Any]]:
    names = "|".join(CITY_NAMES)
    matches = list(re.finditer(rf"({names})[^0-9]{{0,5}}(\d+)\s*(天|晚)", text))
    if len(matches) >= 2:
        parts = [(match.group(1), int(match.group(2))) for match in matches]
        total = sum(length for _, length in parts)
        if total == days:
            return _segments(parts, days)
        if total == days - 1 and all(match.group(3) == "晚" for match in matches):
            parts[-1] = (parts[-1][0], parts[-1][1] + 1)
            return _segments(parts, days)
    transfer = re.search(rf"第\s*(\d+)\s*天[^。；，,]{{0,15}}?(?:换城|转场|前往|去)(?:往|到)?\s*({names})", text)
    if transfer and current_city:
        start = int(transfer.group(1))
        if 1 < start <= days:
            return _segments([(current_city, start - 1), (transfer.group(2), days - start + 1)], days)
    return []


def stops_from_cards(cards: Iterable[Any], days: int) -> List[Dict[str, Any]]:
    by_day = {}
    for card in cards:
        city = normalize_city(getattr(card, "city", None))
        if not city:
            city = next((name for name in CITY_NAMES if name in card.title), "")
        if city:
            by_day.setdefault(card.day or 1, Counter())[city] += 1
    if not by_day:
        return []
    parts = []
    previous, length = None, 0
    for day in range(1, days + 1):
        city = by_day.get(day, Counter()).most_common(1)[0][0] if by_day.get(day) else previous
        if not city:
            return []
        if city != previous and previous is not None:
            parts.append((previous, length))
            length = 0
        previous = city
        length += 1
    if previous:
        parts.append((previous, length))
    return _segments(parts, days)


def resolve_stops(plan, days: int, text: str, cards: Iterable[Any], destination: str = "") -> List[Dict[str, Any]]:
    cards = list(cards)
    existing = stops_from_cards(cards, days)
    current_city = existing[0]["city"] if existing else normalize_city(destination or plan.destination)
    explicit = parse_stops(text, days, current_city)
    if explicit:
        return explicit
    saved = plan.base_stops or []
    if saved and min(int(stop["start_day"]) for stop in saved) == 1 and max(int(stop["end_day"]) for stop in saved) == days:
        return sorted(saved, key=lambda stop: stop["start_day"])
    destination = normalize_city(destination or plan.destination)
    if destination and destination not in _BROAD_DESTINATIONS:
        return single_stop(destination, days)
    if existing:
        return existing
    return []


def city_for_day(stops: List[Dict[str, Any]], day: int) -> str:
    for stop in stops:
        if int(stop["start_day"]) <= day <= int(stop["end_day"]):
            return normalize_city(stop["city"])
    return ""


def choose_base_from_pool(pool: List[Dict[str, Any]], days: int, activity_words: List[str]) -> List[Dict[str, Any]]:
    groups = {}
    for poi in pool:
        city = normalize_city(poi.get("city"))
        if city:
            groups.setdefault(city, []).append(poi)
    if not groups:
        return []
    def score(item):
        city, pois = item
        matches = sum(any(word in str(poi.get("title", "")) + str(poi.get("poi_type", "")) for word in activity_words) for poi in pois)
        return (-matches, -len(pois), city)
    return single_stop(sorted(groups.items(), key=score)[0][0], days)


def activity_hints(requirements: Dict[str, Any], interests: List[str]) -> List[str]:
    hints = []
    activities = requirements.get("activity_preferences") or []
    if activities:
        hints.extend(["水上乐园", "潜水", "冲浪", "游船"])
    ratio = requirements.get("activity_ratio")
    if isinstance(ratio, (int, float)) and ratio >= 0.6:
        hints.extend(["游乐园", "主题乐园", "体验活动", "水上活动"])
    for interest in interests:
        mapped = {
            "好玩的项目": "游乐园", "玩乐": "游乐园", "游乐体验": "体验活动", "玩水": "水上活动",
            "海滨活动": "海滩", "自然风景": "自然风景", "本地特色美食": "本地菜", "美食": "美食",
        }.get(interest, interest)
        hints.append(mapped)
    return list(dict.fromkeys(word for word in hints if word and word not in (requirements.get("negative_interests") or [])))[:4]


LODGING_FACILITY_TERMS = (
    "大堂", "前台", "接待中心", "接待处", "礼宾部", "礼宾服务", "总台", "办理入住", "入住办理", "登记处",
)


def lodging_excluded(poi: Dict[str, Any], requirements: Dict[str, Any]) -> bool:
    title = str(poi.get("title") or "")
    terms = [*LODGING_FACILITY_TERMS, *(requirements.get("excluded_hotel_terms") or [])]
    return any(term in title for term in terms)


def lodging_nights(card) -> int:
    if getattr(card, "type", None) != "hotel":
        return 0
    if not getattr(card, "day", None):
        return 1
    return max(1, int(getattr(card, "end_day", None) or card.day + 1) - card.day)


def lodging_requirement_status(poi: Any, requirements: Dict[str, Any]) -> str:
    def value(key: str, default: Any = None) -> Any:
        return poi.get(key, default) if isinstance(poi, dict) else getattr(poi, key, default)

    from .budgeting import HOTEL_BRANDS

    brands = set(requirements.get("hotel_brands") or [])
    chain_required = bool(requirements.get("hotel_chain") or brands)
    minimum = requirements.get("hotel_star_min")
    maximum = requirements.get("hotel_star_max") or minimum
    star_required = minimum is not None
    if not chain_required and not star_required:
        return "not_required"
    title = str(value("title", ""))
    facts = value("facts") or []
    brand = str(value("brand") or "")
    if not brand:
        brand = next((name for name in HOTEL_BRANDS if name in title), "")
    if not brand:
        brand = next((
            name for fact in facts if fact.get("k") == "品牌线索"
            for name in HOTEL_BRANDS if name in str(fact.get("v", ""))
        ), "")
    star_numbers = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
    clues = set(value("hotel_stars") or [])
    star_texts = [str(value("poi_type") or value("subtitle") or "")]
    star_texts.extend(str(fact.get("v", "")) for fact in facts if fact.get("k") == "星级线索")
    for text in star_texts:
        for raw in re.findall(r"([1-5一二三四五])\s*星", text):
            clues.add(int(raw) if raw.isdigit() else star_numbers[raw])
    brand_match = bool(brand and ((brands and brand in brands) or (not brands and requirements.get("hotel_chain"))))
    wanted = set(range(int(minimum), int(maximum) + 1)) if star_required else set()
    star_match = bool(clues & wanted)
    if brand_match or star_match:
        return "match"
    relevant_evidence = (chain_required and brand) or (star_required and clues)
    return "mismatch" if relevant_evidence else "unknown"


def lodging_preference_penalty(poi: Dict[str, Any], requirements: Dict[str, Any]) -> float:
    penalty = 0.0
    brand = str(poi.get("brand") or "")
    brands = set(requirements.get("hotel_brands") or [])
    if brands and brand not in brands:
        penalty += 24.0
    elif requirements.get("hotel_chain") and not brand:
        penalty += 30.0
    minimum = requirements.get("hotel_star_min")
    maximum = requirements.get("hotel_star_max") or minimum
    if minimum is not None:
        clues = set(poi.get("hotel_stars") or [])
        wanted = set(range(int(minimum), int(maximum) + 1))
        if clues and not clues & wanted:
            penalty += 36.0
        elif not clues:
            penalty += 12.0
    nightly_min = requirements.get("hotel_per_night_min")
    nightly_max = requirements.get("hotel_per_night_max") or nightly_min
    cost = poi.get("cost")
    if nightly_min is not None and isinstance(cost, (int, float)):
        if cost < nightly_min or cost > nightly_max:
            penalty += 20.0
    return penalty


def positive_food_preferences(requirements: Dict[str, Any]) -> List[str]:
    return [
        str(value) for value in requirements.get("food_preferences") or []
        if str(value).strip() and not str(value).startswith(("不吃", "不要", "忌"))
    ]


def meal_matches_preference(poi: Any, preference: str) -> bool:
    def value(key: str, default: Any = None) -> Any:
        return poi.get(key, default) if isinstance(poi, dict) else getattr(poi, key, default)

    facts = value("facts") or []
    text = " ".join([
        str(value("title", "")), str(value("poi_type") or value("subtitle") or ""),
        " ".join(str(fact.get("v", "")) for fact in facts),
    ]).casefold()
    aliases = {
        "海鲜": ("海鲜", "水产", "海味", "渔港", "龙虾", "鲍鱼"),
        "本地特色": ("本地菜", "当地特色", "地方菜", "琼菜", "海南菜", "海南人家", "椰子鸡", "文昌鸡", "加积鸭", "东山羊", "和乐蟹", "清补凉", "抱罗粉", "陵水酸粉", "老字号"),
        "本地特色美食": ("本地菜", "当地特色", "地方菜", "琼菜", "海南菜", "海南人家", "椰子鸡", "文昌鸡", "加积鸭", "东山羊", "和乐蟹", "清补凉", "抱罗粉", "陵水酸粉", "老字号"),
        "本地菜": ("本地菜", "当地特色", "地方菜", "琼菜", "海南菜", "海南人家", "椰子鸡", "文昌鸡", "加积鸭", "东山羊", "和乐蟹", "清补凉", "抱罗粉", "陵水酸粉", "老字号"),
        "日料": ("日料", "日本料理", "寿司", "刺身"),
        "西餐": ("西餐", "牛排", "意大利", "法式", "美式"),
        "小吃甜品": ("小吃", "甜品", "糖水", "清补凉", "糕点"),
        "火锅": ("火锅", "涮肉", "涮涮"),
        "烧烤": ("烧烤", "烤肉", "烤串"),
        "素食": ("素食", "斋菜", "斋饭"),
        "清真": ("清真",),
    }
    words = aliases.get(preference, (preference,))
    return any(word.casefold() in text for word in words if word)


def missing_food_preferences(cards: Iterable[Any], requirements: Dict[str, Any]) -> List[str]:
    meals = [card for card in cards if (card.get("type") if isinstance(card, dict) else getattr(card, "type", None)) == "meal"]
    return [
        preference for preference in positive_food_preferences(requirements)
        if not any(meal_matches_preference(meal, preference) for meal in meals)
    ]


def has_entertainment_evidence(poi: Any) -> bool:
    def value(key: str, default: Any = None) -> Any:
        return poi.get(key, default) if isinstance(poi, dict) else getattr(poi, key, default)

    tags = value("interest_tags") or value("demo_interest_tags") or {}
    if float(tags.get("entertainment", 0) or 0) > 0:
        return True
    from . import interests

    facts = value("facts") or []
    text = " ".join([
        str(value("title", "")), str(value("poi_type") or value("subtitle") or ""),
        " ".join(str(fact.get("v", "")) for fact in facts),
    ])
    return "entertainment" in interests.text_tags(text)


def activity_preference_score(poi: Dict[str, Any], requirements: Dict[str, Any]) -> float:
    ratio = requirements.get("activity_ratio")
    if ratio is None:
        return 0.0
    tags = poi.get("interest_tags") or poi.get("demo_interest_tags") or {}
    if not tags:
        from . import interests
        tags = {tag: 1.0 for tag in interests.text_tags(
            str(poi.get("title", "")) + str(poi.get("poi_type", "")) + str(poi.get("subtitle", "")))}
    entertainment = float(tags.get("entertainment", 0) or 0)
    scenery = max(float(tags.get(tag, 0) or 0) for tag in ("nature", "photography"))
    return float(ratio) * entertainment + (1 - float(ratio)) * scenery
