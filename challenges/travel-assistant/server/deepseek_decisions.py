from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import llm, preferences


_QUERY_KINDS = ("attraction", "meal", "hotel")
_ACTION_HINTS = {"chat", "refine", "repair", "adjust_budget", "compose_day"}


@dataclass
class FeedbackAnalysis:
    available: bool = False
    read_only: bool = False
    action_hint: Optional[str] = None
    interest_updates: List[Dict[str, Any]] = field(default_factory=list)
    preference_feedback: List[Dict[str, Any]] = field(default_factory=list)
    response_focus: str = ""


def _valid_queries(raw: Any, per_kind: int) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    if not isinstance(raw, dict):
        return result
    for kind in _QUERY_KINDS:
        values = raw.get(kind)
        if not isinstance(values, list):
            continue
        queries = []
        for value in values:
            if not isinstance(value, str):
                continue
            value = " ".join(value.strip().split())
            if not value or len(value) > 60 or "http" in value or "\n" in value:
                continue
            if value not in queries:
                queries.append(value)
        if queries:
            result[kind] = queries[:per_kind]
    return result


def _card_payload(card: Any) -> Dict[str, Any]:
    def get(key: str, default: Any = None) -> Any:
        return card.get(key, default) if isinstance(card, dict) else getattr(card, key, default)

    return {
        "title": get("title", ""), "type": get("type", ""), "day": get("day"),
        "subtitle": get("subtitle", ""), "poi_type": get("poi_type", ""),
        "brand": get("brand"), "hotel_stars": get("hotel_stars") or [],
        "facts": get("facts") or [],
    }


async def search_queries(
    destination: str,
    targets: Dict[str, int],
    requirements: Dict[str, Any],
    interests: List[str],
    food_preferences: List[str],
) -> Optional[Dict[str, List[str]]]:
    if not llm.llm_ready():
        return None
    payload = {
        "destination": destination,
        "targets": targets,
        "requirements": requirements,
        "interests": interests,
        "food_preferences": food_preferences,
    }
    prompt = (
        "你是旅行地点检索规划器。根据用户完整偏好，为高德POI搜索设计查询，不生成具体行程。"
        "每类同时给出通用召回词和偏好定向词；游乐为主时必须包含游乐园、主题乐园、体验活动或水上活动等真实可检索类别。"
        "酒店要区分连锁品牌和四/五星，用户说‘或’时两组查询都要保留。"
        "只输出类别、活动、菜系或已知品牌，不编造具体商户、景点、地址、评分。"
        '输出JSON：{"queries":{"attraction":["景点"],"meal":["餐厅"],"hotel":["酒店"]}}。'
        "每类最多5个查询，每个不超过30字。输入："
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=1400)
        data = llm.extract_json(raw)
        queries = _valid_queries((data or {}).get("queries"), 5) if isinstance(data, dict) else {}
        return queries or None
    except Exception:
        return None


async def choose_base(
    destination: str,
    pool: Dict[str, List[Dict[str, Any]]],
    days: int,
    requirements: Dict[str, Any],
    activity_hints: List[str],
) -> List[Dict[str, Any]]:
    if not llm.llm_ready():
        return []
    from . import travel_bases

    groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for kind, items in pool.items():
        for item in items:
            city = travel_bases.normalize_city(item.get("city"))
            if city:
                groups.setdefault(city, {}).setdefault(kind, []).append(item)
    if len(groups) < 2:
        return []
    payload = {
        "destination": destination, "days": days, "requirements": requirements,
        "activity_hints": activity_hints,
        "cities": {
            city: {
                kind: [{
                    "title": item.get("title"), "poi_type": item.get("poi_type"),
                    "brand": item.get("brand"), "hotel_stars": item.get("hotel_stars") or [],
                } for item in items[:12]]
                for kind, items in kinds.items()
            }
            for city, kinds in groups.items()
        },
    }
    prompt = (
        "你是旅行住宿基地选择器。目的地是省级或大范围区域时，从真实候选城市中选一个最适合整趟行程的基地。"
        "综合比较游乐/体验候选、餐饮覆盖、酒店品牌或星级证据和活动区域，不能只看评分或景点数量。"
        "优先选择同时有匹配玩法、足量餐饮和合格住宿的城市；不得选择清单外城市，不得编造候选。"
        '只输出JSON：{"city":"候选城市","reason":"简短原因"}。输入：'
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=700)
        data = llm.extract_json(raw)
        city = travel_bases.normalize_city((data or {}).get("city")) if isinstance(data, dict) else ""
        return travel_bases.single_stop(city, days) if city in groups else []
    except Exception:
        return []


async def review_itinerary(
    plan: Any,
    cards: List[Any],
    quality: Dict[str, Any],
    requirements_text: str = "",
) -> Dict[str, Any]:
    reviewed = dict(quality)
    reviewed["reasons"] = list(quality.get("reasons") or [])
    if not llm.llm_ready():
        reviewed["deepseek_review"] = {"status": "unavailable"}
        return reviewed
    payload = {
        "requirements_text": requirements_text[-6000:],
        "quality_preferences": getattr(plan, "quality_preferences", {}) or {},
        "code_reasons": reviewed["reasons"],
        "cards": [_card_payload(card) for card in cards],
    }
    prompt = (
        "你是旅行结果偏好复核员。只复核用户偏好是否在真实候选上兑现，不重新计算路线、距离或首尾日约束。"
        "逐张检查酒店和景点：连锁品牌或四/五星是或关系；没有品牌/星级证据就是未核验，不能当作满足。"
        "名称或供应方资料里的品牌线索（如汉庭、全季）已经满足连锁品牌筛选项，‘待核实’不等于不满足，不得再额外要求星级或大牌证明。"
        "游乐体验占主导时，博物馆、公园、古迹不能在没有游乐卡的情况下冒充游乐偏好已兑现；比例用于排序，不机械换算槽位。"
        "一张游乐园/水上乐园加一张公园可以接受，不要求70%的槽位都是游乐，不要因仍有风景卡追加违规。"
        "千古情、演艺、实景演出、剧场、主题体验馆、漂流等也属于娱乐体验，不要只认名称里带游乐园或水上乐园。"
        "餐饮可按名称和分类判断类型适配，同一家餐厅可同时满足海鲜和本地特色，不得仅因缺少额外证明或为每个偏好没各找一家而否决。"
        "代码已有违规不得撤销，也不要重复评论代码已经指出的缺餐或首尾日问题。你可以追加有依据的偏好违规，并给出用于补搜的类别查询。"
        '输出JSON：{"pass":true,"violations":[{"code":"hotel_preference|activity_preference|meal_preference|other_preference","message":"具体原因"}],'
        '"search_queries":{"attraction":[],"meal":[],"hotel":[]},"summary":"简短结论"}。'
        "最多4条违规，每类最多3个补搜词，不得生成清单外地点。输入："
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=1800)
        data = llm.extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError("invalid review")
        from . import travel_bases

        requirements = getattr(plan, "quality_preferences", {}) or {}
        hotels = [card for card in cards if _card_payload(card)["type"] == "hotel"]
        hotel_required = bool(
            requirements.get("hotel_chain") or requirements.get("hotel_brands")
            or requirements.get("hotel_star_min") is not None
        )
        hotel_ok = not hotel_required or bool(hotels) and all(
            travel_bases.lodging_requirement_status(card, requirements) in {"match", "not_required"}
            for card in hotels
        )
        ratio = requirements.get("activity_ratio")
        activity_ok = not isinstance(ratio, (int, float)) or ratio < 0.6 or any(
            travel_bases.has_entertainment_evidence(card)
            for card in cards if _card_payload(card)["type"] == "attraction"
        )
        meal_ok = not travel_bases.missing_food_preferences(cards, requirements)
        hard_activity = bool(re.search(r"只要|仅玩|全部.{0,6}游乐|必须.{0,6}游乐", requirements_text))
        violations = []
        ignored = 0
        for item in (data.get("violations") or [])[:4]:
            if not isinstance(item, dict) or item.get("code") not in {
                "hotel_preference", "activity_preference", "meal_preference", "other_preference",
            }:
                continue
            if item["code"] == "hotel_preference" and hotel_ok:
                ignored += 1
                continue
            if item["code"] == "activity_preference" and activity_ok and not hard_activity:
                ignored += 1
                continue
            if item["code"] == "meal_preference" and meal_ok:
                ignored += 1
                continue
            message = str(item.get("message") or "").strip()[:240]
            if message:
                violations.append({"code": item["code"], "message": message})
        if data.get("pass") is False and not violations and not ignored:
            violations = [{"code": "other_preference", "message": "DeepSeek 复核认为结果未满足已确认偏好"}]
        for item in violations:
            reviewed["reasons"].append("DeepSeek 偏好复核：" + item["message"])
        reviewed["reasons"] = list(dict.fromkeys(reviewed["reasons"]))
        reviewed["can_apply"] = not reviewed["reasons"]
        reviewed["preference_queries"] = _valid_queries(data.get("search_queries"), 3)
        reviewed["deepseek_review"] = {
            "status": "completed", "model_pass": not violations,
            "violations": violations, "ignored_contradictory_violations": ignored,
            "summary": str(data.get("summary") or "")[:400],
        }
        return reviewed
    except Exception:
        reviewed["deepseek_review"] = {"status": "unavailable"}
        return reviewed


async def analyze_feedback(
    user_text: str,
    history: List[Dict[str, str]],
    cards: List[Any],
) -> FeedbackAnalysis:
    if not llm.llm_ready():
        return FeedbackAnalysis()
    from .intake_semantics import _INTEREST_ALIASES, _INTERESTS

    dialogue = [
        {"role": item.get("role", "user"), "content": str(item.get("content", ""))[:700]}
        for item in history[-5:]
    ]
    payload = {
        "current_user": user_text,
        "dialogue": dialogue,
        "active_cards": [_card_payload(card) for card in cards],
    }
    prompt = (
        "你是旅行对话的反馈与行动分析器。判断当前话的质疑/抱怨极性、兴趣好恶和建议动作。"
        "被批评、质疑或不想要的地点绝不是正向兴趣；同一句里的‘喜欢玩’可以单独作为正向游乐偏好。"
        "兴趣更新必须引用当前用户原文作为evidence，不得从历史复制。"
        "没有明确更换、重筛、生成、找餐厅、检索或排序等修改指令时 read_only=true、action_hint=chat；只更新偏好，不声称已经换卡。"
        "有明确修改时再建议refine/repair/adjust_budget；明确要求找餐厅、按起终点串联或重排现有地点时建议compose_day。"
        '输出JSON：{"read_only":true,"action_hint":"chat|refine|repair|adjust_budget|compose_day",'
        '"interest_updates":[{"label":"历史文化|自然风景|游乐体验|本地特色美食|拍照打卡|亲子活动|购物|徒步登山|海滨活动|夜间活动|美食|看风景","direction":-1,"evidence":"当前原文"}],'
        '"preference_feedback":[{"tag":"nature|history|art|architecture|food|shopping|entertainment|photography|outdoors","direction":-1,"evidence":"当前原文"}],'
        '"response_focus":"回应重点，不声称已执行"}。输入：'
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=1500)
        data = llm.extract_json(raw)
        if not isinstance(data, dict):
            return FeedbackAnalysis()
        updates = []
        read_only = data.get("read_only") is True
        for item in (data.get("interest_updates") or [])[:10]:
            if not isinstance(item, dict):
                continue
            label = _INTEREST_ALIASES.get(item.get("label"), item.get("label"))
            direction = item.get("direction")
            evidence = item.get("evidence")
            if label not in _INTERESTS and label != "本地特色美食":
                continue
            if type(direction) is not int or direction not in (-1, 0, 1):
                continue
            if not isinstance(evidence, str) or not evidence.strip() or evidence.strip() not in user_text:
                continue
            evidence = evidence.strip()
            if read_only and direction > 0 and not re.search(r"喜欢|偏爱|爱逛|爱玩|想玩|感兴趣|好玩", evidence):
                continue
            updates.append({"label": label, "direction": direction, "evidence": evidence})
        action_hint = data.get("action_hint") if data.get("action_hint") in _ACTION_HINTS else None
        return FeedbackAnalysis(
            available=True,
            read_only=read_only,
            action_hint=action_hint,
            interest_updates=updates,
            preference_feedback=preferences.validated_feedback(user_text, data.get("preference_feedback") or []),
            response_focus=str(data.get("response_focus") or "")[:400],
        )
    except Exception:
        return FeedbackAnalysis()
