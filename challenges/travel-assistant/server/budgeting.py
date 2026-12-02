import math
import re
from typing import Any, Dict, Iterable, List, Optional

from . import storage


HOTEL_BRANDS = (
    "汉庭", "全季", "桔子", "漫心", "星程", "海友", "你好酒店", "维也纳", "锦江之星",
    "白玉兰", "丽枫", "希岸", "喆啡", "如家", "莫泰", "云上四季", "亚朵", "希尔顿",
    "洲际", "假日酒店", "皇冠假日", "万豪", "万丽", "威斯汀", "喜来登", "凯悦", "君悦",
)
_PRICE_KEY = re.compile(r"人均|门票|房价|价格|参考价")


def quality_from_text(text: str, existing: Dict[str, Any] | None = None) -> Dict[str, Any]:
    result = dict(existing or {})
    if "连锁" in text and any(word in text for word in ("住", "酒店", "连锁")):
        result["hotel_chain"] = True
    if any(word in text for word in ("靠谱", "大牌")) and any(word in text for word in ("吃", "餐", "美食", "海鲜")):
        result["reliable_food"] = True
    limit = re.search(r"(?:每段|单程|景点之间|路途|距离)[^。；，,]{0,12}?(\d+(?:\.\d+)?)\s*(?:公里|km)", text, re.I)
    if limit:
        result["max_leg_km"] = min(500.0, max(1.0, float(limit.group(1))))
    meal_limit = re.search(r"(?:餐饮|餐厅|吃饭|午餐|晚餐)[^。；\n]{0,20}?(?:不超过|以内|控制在|最远)\s*(\d+(?:\.\d+)?)\s*(?:公里|km)", text, re.I)
    if meal_limit:
        result["meal_max_distance_km"] = min(50.0, max(1.0, float(meal_limit.group(1))))
    transfer_days = [int(match.group(1)) for match in re.finditer(
        r"第\s*(\d+)\s*天[^。；，,]{0,12}(?:换城|转场|前往|去)", text)]
    if transfer_days:
        result["transfer_days"] = sorted(set(transfer_days))
    if re.search(r"没那么喜欢|不太喜欢|不是很喜欢|不喜欢", text) and any(word in text for word in ("风景", "名胜")):
        result["negative_interests"] = sorted(set(result.get("negative_interests") or []) | {"自然风景"})
    if any(word in text for word in ("好玩", "喜欢玩儿", "喜欢玩", "游乐项目", "水上活动")):
        result["activity_preferences"] = ["游乐体验"]
    negative_lodging = any(word in text for word in ("不要", "不喜欢", "别住", "别推荐", "别安排", "不搞", "不方便", "怎么搞", "换掉"))
    if negative_lodging:
        groups = [
            ("青年旅舍", ("青年旅舍", "青年旅社", "青旅")),
            ("招待所", ("招待所",)),
            ("驿站", ("驿站",)),
        ]
        excluded = set(result.get("excluded_hotel_terms") or [])
        for canonical, terms in groups:
            if any(term in text for term in terms):
                excluded.update(terms)
                excluded.add(canonical)
        if excluded:
            result["excluded_hotel_terms"] = sorted(excluded)
    meal = re.search(r"人均\s*每餐\s*(\d+)\s*(?:~|～|-|至|到)\s*(\d+)", text)
    if meal:
        result["meal_per_person_min"], result["meal_per_person_max"] = sorted(
            (int(meal.group(1)), int(meal.group(2))))
    else:
        meal = re.search(r"人均\s*每餐\s*(\d+)", text)
        if meal:
            result["meal_per_person_min"] = result["meal_per_person_max"] = int(meal.group(1))
    if any(word in text for word in ("酒店", "住宿", "晚上住", "住的")):
        star_numbers = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
        stars = [
            int(value) if value.isdigit() else star_numbers[value]
            for value in re.findall(r"([1-5一二三四五])\s*星(?:级)?", text)
        ]
        if stars:
            result["hotel_star_min"], result["hotel_star_max"] = min(stars), max(stars)
        brands = [brand for brand in HOTEL_BRANDS if brand in text]
        if brands:
            result["hotel_brands"] = brands
    ratio = re.search(r"(?:游乐|玩乐|玩儿|娱乐|体验)[^。；\n]{0,20}?(\d+(?:\.\d+)?)\s*(成|%|％)", text)
    if ratio:
        value = float(ratio.group(1))
        result["activity_ratio"] = min(1.0, max(0.0, value / 10 if ratio.group(2) == "成" else value / 100))
    return result


def allocation(amount: int, days: int, party_size: Optional[int]) -> Dict[str, Any]:
    days = max(1, min(int(days), 30))
    nights = max(1, days - 1)
    categories = {
        "住宿": round(amount * 0.35),
        "餐饮": round(amount * 0.25),
        "门票与活动": round(amount * 0.12),
        "当地交通": round(amount * 0.13),
    }
    categories["机动余量"] = amount - sum(categories.values())
    policy = {
        "amount": amount,
        "days": days,
        "party_size": party_size,
        "currency": "CNY",
        "kind": "planning_caps",
        "categories": categories,
        "hotel_per_room_night": None,
        "meal_per_person": None,
        "rooms_assumed": None,
        "nights_budgeted": nights,
        "estimate_status": "party_unknown" if party_size is None else "ready",
    }
    if party_size is not None:
        party_size = max(1, min(int(party_size), 20))
        rooms = max(1, math.ceil(party_size / 2))
        policy.update(
            party_size=party_size,
            hotel_per_room_night=categories["住宿"] // (rooms * nights),
            meal_per_person=categories["餐饮"] // (days * 2 * party_size),
            rooms_assumed=rooms,
        )
    return policy


def apply_interest_feedback(plan: storage.Plan, updates) -> storage.Plan:
    updates = list(updates or [])
    if not updates:
        return plan
    quality = dict(plan.quality_preferences or {})
    current = list(quality.get("interests") or [])
    negative = set(quality.get("negative_interests") or [])
    activities = list(quality.get("activity_preferences") or [])
    changed = False
    for item in updates:
        label, direction = item.get("label"), item.get("direction")
        if not label or direction not in (-1, 0, 1):
            continue
        before = (list(current), set(negative), list(activities))
        if direction < 0:
            current = [value for value in current if value != label]
            negative.add(label)
            if label == "游乐体验":
                activities = []
        elif direction > 0:
            negative.discard(label)
            if label not in current:
                current.append(label)
            if label == "游乐体验":
                activities = ["游乐体验"]
        else:
            current = [value for value in current if value != label]
            negative.discard(label)
            if label == "游乐体验":
                activities = []
        changed = changed or before != (current, negative, activities)
    if not changed:
        return plan
    quality["interests"] = current
    quality["negative_interests"] = sorted(negative)
    if activities:
        quality["activity_preferences"] = activities
    else:
        quality.pop("activity_preferences", None)
    saved = storage.update_plan(plan.plan_id, {"quality_preferences": quality})
    plan.quality_preferences = quality
    return saved or plan


def save_requirements(plan: storage.Plan, intent, text: str, persist: bool = True) -> storage.Plan:
    explicit = set(intent.explicit_fields or [])
    party_size = intent.party_size if "party_size" in explicit else plan.party_size
    amount = plan.budget_amount
    days = intent.days if "days" in explicit and intent.days else len(plan.day_windows) or 1
    quality = quality_from_text(text, plan.quality_preferences)
    if "budget_amount" in explicit and intent.budget_amount is not None:
        if intent.budget_scope == "per_person":
            quality["per_person_budget"] = intent.budget_amount
            quality["budget_scope"] = "per_person"
            amount = intent.budget_amount * party_size if party_size is not None else None
        else:
            quality.pop("per_person_budget", None)
            quality["budget_scope"] = "total"
            amount = intent.budget_amount
    for field in (
        "meal_per_person_min", "meal_per_person_max", "hotel_star_min", "hotel_star_max",
        "hotel_chain", "activity_ratio", "activity_ratio_source", "hotel_per_night_min", "hotel_per_night_max",
    ):
        value = getattr(intent, field, None)
        if value is not None:
            quality[field] = value
    if intent.hotel_brands:
        quality["hotel_brands"] = list(dict.fromkeys(
            (quality.get("hotel_brands") or []) + intent.hotel_brands))
    if intent.food_preferences:
        quality["food_preferences"] = list(dict.fromkeys(
            (quality.get("food_preferences") or []) + intent.food_preferences))
    negative = set(quality.get("negative_interests") or [])
    retained = [interest for interest in quality.get("interests") or [] if interest not in negative]
    if intent.interests:
        quality["interests"] = list(dict.fromkeys(retained + [interest for interest in intent.interests if interest not in negative]))
    else:
        quality["interests"] = retained
    patch = {
        "budget_amount": amount,
        "party_size": party_size,
        "quality_preferences": quality,
        "budget_policy": allocation(amount, days, party_size) if amount else {},
    }
    if not persist:
        return plan.model_copy(update=patch)
    saved = storage.update_plan(plan.plan_id, patch)
    plan.budget_amount = amount
    plan.party_size = party_size
    plan.quality_preferences = quality
    plan.budget_policy = patch["budget_policy"]
    return saved or plan


def price_coverage(cards: Iterable[storage.Card], party_size: Optional[int] = None) -> Dict[str, Any]:
    priced: List[str] = []
    tiered: List[str] = []
    unknown: List[str] = []
    low = high = 0
    rooms = max(1, math.ceil(party_size / 2)) if party_size is not None else None
    ranges = {
        "meal": {"便宜": (20, 50), "中等": (50, 120), "偏贵": (120, 300)},
        "hotel": {"中档": (200, 500), "高档": (500, 1500)},
    }
    for card in cards:
        if any(_PRICE_KEY.search(str(fact.get("k", ""))) and str(fact.get("v", "")).strip() for fact in card.facts):
            priced.append(card.title)
        elif card.price_level and card.price_level not in {"待核实", "未知"}:
            tiered.append(card.title)
            unit = ranges.get(card.type, {}).get(card.price_level)
            if unit and party_size is not None:
                from .travel_bases import lodging_nights
                multiplier = party_size if card.type == "meal" else rooms * lodging_nights(card)
                low += unit[0] * multiplier
                high += unit[1] * multiplier
        else:
            unknown.append(card.title)
    return {"priced": priced, "tiered": tiered, "unknown": unknown, "tier_estimate": (low, high),
            "estimate_status": "party_unknown" if party_size is None else "ready"}


def describe(plan: storage.Plan, cards: Iterable[storage.Card] = ()) -> str:
    policy = plan.budget_policy or {}
    quality = plan.quality_preferences or {}
    if not policy:
        base = "尚未保存可计算的总预算。可以告诉我总人数、总预算或人均预算；价格未知时会单独标注。"
        if quality.get("per_person_budget"):
            base += f"已记录人均预算 ¥{quality['per_person_budget']}，但人数未知，暂不换算总预算。"
    else:
        category = policy["categories"]
        party = f"{policy['party_size']} 人" if policy.get("party_size") is not None else "人数未知"
        base = (
            f"已按{party}、{policy['days']} 天、总预算 ¥{policy['amount']} 保存控制额度："
            f"住宿 ¥{category['住宿']}、餐饮 ¥{category['餐饮']}、门票与活动 ¥{category['门票与活动']}、"
            f"当地交通 ¥{category['当地交通']}、机动 ¥{category['机动余量']}。"
        )
        if policy.get("party_size") is None:
            base += "人数尚未确认，房间数、每间每晚和每人每餐的暂定估算均未计算。"
        else:
            base += "人数已确认；分类额度只用于总预算控制，不代表每餐或每晚的消费目标。"
    if quality.get("meal_per_person_min") is not None:
        low = quality["meal_per_person_min"]
        high = quality.get("meal_per_person_max") or low
        base += f"你提出的餐饮消费区间是每人每餐 ¥{low}～{high}，与总预算分类额度分开记录。"
    if quality.get("hotel_per_night_min") is not None:
        low = quality["hotel_per_night_min"]
        high = quality.get("hotel_per_night_max") or low
        base += f"你提出的酒店每晚预算是 ¥{low}～{high}，与总预算和餐饮区间分开记录。"
    if quality.get("hotel_star_min") is not None:
        low = quality["hotel_star_min"]
        high = quality.get("hotel_star_max") or low
        base += f"住宿偏好为 {low}～{high} 星；商户实际星级需要来源资料核验。"
    if quality.get("activity_ratio") is not None:
        activity = round(quality["activity_ratio"] * 100)
        source = "（定性估算）" if quality.get("activity_ratio_source") == "qualitative" else ""
        if quality.get("activity_ratio_source") == "assistant_default":
            source = "（助手建议）"
        base += f"玩法偏好按游乐体验 {activity}%、看风景 {100 - activity}% 用于候选排序{source}。"
    if quality.get("hotel_chain"):
        base += "住宿优先有明确品牌证据的连锁酒店；未识别到品牌的会标为未知。"
    if quality.get("reliable_food"):
        base += "餐饮会按实际分类与来源筛选，不凭店名承诺‘大牌’或评分。"
    coverage = price_coverage(cards, plan.party_size)
    base += (
        f"当前 {len(coverage['priced'])} 张卡有来源价格字段，{len(coverage['tiered'])} 张只有档位，"
        f"{len(coverage['unknown'])} 张价格未知。"
    )
    if coverage["tier_estimate"][1]:
        base += (f"仅按档位估算的项目合计约 ¥{coverage['tier_estimate'][0]}～{coverage['tier_estimate'][1]}"
                 f"（餐饮按 {plan.party_size} 人，酒店按 {max(1, math.ceil(plan.party_size / 2))} 间；不含未知项）。")
    elif plan.party_size is None and coverage["tiered"]:
        base += "人数未知，需按人数或房间数换算的档位合计暂不计算。"
    base += "额度和档位区间都不是商户报价，未把不同口径的参考价强行相加，也不承诺预算一定足够。"
    return base
