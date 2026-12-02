from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Dict, List

from .planning_rules import apply_day_constraints, day_constraint_labels
from .schemas import Intent


_SCALAR_FIELDS = (
    "destination", "days", "party_size", "travel_mates", "budget_amount", "budget_level",
    "transit_preference", "notes", "meal_per_person_min", "meal_per_person_max",
    "hotel_star_min", "hotel_star_max", "hotel_chain", "activity_ratio", "activity_ratio_source",
    "hotel_per_night_min", "hotel_per_night_max",
)
_LIST_FIELDS = ("food_preferences", "interests", "hotel_brands")
_QUALITY_FIELDS = {
    "meal_per_person_min", "meal_per_person_max", "hotel_star_min", "hotel_star_max",
    "hotel_chain", "activity_ratio", "activity_ratio_source", "hotel_per_night_min", "hotel_per_night_max",
}


def is_confirmation(text: str) -> bool:
    compact = re.sub(r"[\s，。！!、,.]", "", text)
    if not compact or "？" in text or "?" in text:
        return False
    if any(word in compact for word in ("不确认", "不准确", "先别生成", "不要生成", "暂不生成", "取消生成", "先等等")):
        return False
    if "确认需求" in compact or "按默认生成" in compact:
        return True
    affirmations = {
        "准确", "对", "对的", "对呀", "对没错", "对就是这样", "是的", "是", "就是这样", "就这样", "没问题",
        "可以", "可以的", "行", "好的", "好", "嗯", "嗯嗯", "确认", "我确认", "同意", "都对",
    }
    if compact in affirmations:
        return True
    return bool(re.fullmatch(
        r"(?:确认|可以|没问题|好的|好|行|对|准确)(?:就)?(?:开始)?(?:生成|规划)(?:行程)?(?:吧)?",
        compact,
    ))


def _present(value: Any) -> bool:
    return value is not None and value != "" and value != []


def merge_with_sources(state: Dict[str, Any], current: Intent, plan):
    saved = dict(state.get("intent") or {})
    sources = deepcopy(state.get("field_sources") or {})
    current_explicit = set(current.explicit_fields or [])
    if not current_explicit:
        current_explicit = {
            field for field in (*_SCALAR_FIELDS, *_LIST_FIELDS)
            if _present(getattr(current, field, None))
        }
    merged: Dict[str, Any] = {}
    for field in _SCALAR_FIELDS:
        current_value = getattr(current, field, None)
        if field in current_explicit and _present(current_value):
            value = current_value
            sources[field] = {"source": "current_explicit"}
        elif _present(saved.get(field)):
            value = saved[field]
            sources.setdefault(field, {"source": "historical"})
        else:
            value = None
            if field == "destination":
                value = plan.destination or None
            elif field == "days":
                value = len(plan.day_windows) or None
            elif field in {"party_size", "travel_mates", "budget_amount", "budget_level", "transit_preference"}:
                value = getattr(plan, field, None)
            elif field in _QUALITY_FIELDS:
                value = (plan.quality_preferences or {}).get(field)
            if _present(value):
                sources.setdefault(field, {"source": "historical"})
        merged[field] = value
    for field in _LIST_FIELDS:
        current_values = list(getattr(current, field, None) or [])
        saved_values = list(saved.get(field) or [])
        values = list(dict.fromkeys([*saved_values, *current_values]))
        if not values and field in {"food_preferences", "interests"}:
            values = list((plan.quality_preferences or {}).get(field) or [])
        merged[field] = values
        if current_values and field in current_explicit:
            sources[field] = {"source": "current_explicit"}
        elif values:
            sources.setdefault(field, {"source": "historical"})
    if "budget_amount" in current_explicit and _present(current.budget_amount):
        merged["budget_scope"] = current.budget_scope or "total"
        sources["budget_scope"] = {"source": "current_explicit"}
    else:
        merged["budget_scope"] = saved.get("budget_scope") or (plan.quality_preferences or {}).get("budget_scope")
        if merged["budget_scope"]:
            sources.setdefault("budget_scope", {"source": "historical"})
    merged["wants_itinerary"] = True
    merged["asks_advice"] = current.asks_advice
    merged["preference_feedback"] = current.preference_feedback
    merged["action_hint"] = current.action_hint
    merged["explicit_fields"] = list(dict.fromkeys([
        *(state.get("intent", {}).get("explicit_fields") or []), *(current.explicit_fields or []),
    ]))
    return Intent.model_validate(merged), sources


def merge_intent(state: Dict[str, Any], current: Intent, plan) -> Intent:
    return merge_with_sources(state, current, plan)[0]


def pending_state(
    state: Dict[str, Any], intent: Intent, user_text: str, field_sources=None, current_fields=None,
) -> Dict[str, Any]:
    texts = [*(state.get("user_texts") or []), user_text.strip()]
    sources = deepcopy(field_sources if field_sources is not None else state.get("field_sources") or {})
    current_fields = set(current_fields if current_fields is not None else intent.explicit_fields)
    for field in current_fields:
        if sources.get(field, {}).get("source") == "current_explicit":
            sources[field].setdefault("evidence", user_text.strip())
    result = {
        "version": 3,
        "status": "pending",
        "awaiting_confirmation": True,
        "user_texts": texts[-20:],
        "intent": intent.model_dump(mode="json"),
        "field_sources": sources,
        "semantic_source": "deepseek",
    }
    if state.get("budget_conflict"):
        result["budget_conflict"] = deepcopy(state["budget_conflict"])
    if "pending_choices" in state:
        result["pending_choices"] = deepcopy(state["pending_choices"])
    return result


def apply_budget_candidates(intent: Intent, state: Dict[str, Any], candidates):
    conflict = deepcopy(state.get("budget_conflict"))
    sources = deepcopy(state.get("field_sources") or {})
    values = intent.model_dump()
    for candidate in candidates or []:
        relation = candidate["relation"]
        if relation in {"dispute", "unclear"}:
            continue
        amount, scope = candidate["amount"], candidate["scope"]
        if relation == "correction":
            values.update(budget_amount=amount, budget_scope=scope)
            conflict = None
            sources["budget_amount"] = {"source": "current_explicit", "evidence": candidate["evidence"]}
            sources["budget_scope"] = {"source": "current_explicit", "evidence": candidate["evidence"]}
            continue
        if conflict:
            existing = {(item["amount"], item["scope"]) for item in conflict.get("candidates", [])}
            if (amount, scope) not in existing:
                conflict["candidates"].append({
                    "amount": amount, "scope": scope, "evidence": candidate["evidence"], "source": "current_explicit",
                })
            continue
        if values.get("budget_amount") is None:
            values.update(budget_amount=amount, budget_scope=scope)
            sources["budget_amount"] = {"source": "current_explicit", "evidence": candidate["evidence"]}
            sources["budget_scope"] = {"source": "current_explicit", "evidence": candidate["evidence"]}
            continue
        if values.get("budget_amount") == amount and values.get("budget_scope") == scope:
            continue
        previous_evidence = (sources.get("budget_amount") or {}).get("evidence", "此前确认")
        conflict = {
            "field": "budget_amount",
            "candidates": [
                {"amount": values["budget_amount"], "scope": values.get("budget_scope") or "total",
                 "evidence": previous_evidence, "source": (sources.get("budget_amount") or {}).get("source", "historical")},
                {"amount": amount, "scope": scope, "evidence": candidate["evidence"], "source": "current_explicit"},
            ],
        }
        values.update(budget_amount=None, budget_scope=None)
        sources["budget_amount"] = {"source": "disputed"}
        sources["budget_scope"] = {"source": "disputed"}
    if values.get("budget_amount") is not None:
        values["explicit_fields"] = list(dict.fromkeys([
            *values.get("explicit_fields", []), "budget_amount", "budget_scope",
        ]))
    state["field_sources"] = sources
    if conflict:
        state["budget_conflict"] = conflict
    else:
        state.pop("budget_conflict", None)
    return Intent.model_validate(values), state


def can_generate(intent: Intent, state: Dict[str, Any]) -> bool:
    return bool(
        intent.destination and intent.days and not state.get("budget_conflict")
        and not state.get("pending_choices")
    )


def questions(intent: Intent, state: Dict[str, Any] | None = None) -> List[str]:
    conflict = (state or {}).get("budget_conflict")
    if conflict:
        choices = "、".join(
            f"{'人均' if item['scope'] == 'per_person' else '总预算'} ¥{item['amount']}"
            for item in conflict.get("candidates", [])
        )
        return ["预算记录存在冲突，请明确这次以哪一个为准：" + choices + "。"]
    result = []
    for choice in (state or {}).get("pending_choices") or []:
        question = str(choice.get("question") or "").strip()
        if question:
            result.append(question[:240])
    if not intent.destination:
        result.append("准备去哪个目的地？")
    if not intent.days:
        result.append("一共玩几天？")
    if intent.party_size is None:
        result.append("几位出行？人数只用于需要换算的估算，也可以保持未知。")
    if len(result) < 3 and intent.meal_per_person_min is None:
        result.append("餐饮想按什么标准？可以说每人每餐大致区间，以及想吃的类型。")
    if len(result) < 3 and intent.hotel_star_min is None and not intent.hotel_chain and not intent.hotel_brands and intent.hotel_per_night_min is None:
        result.append("住宿更看重什么？比如连锁品牌、星级或每晚预算，位置会默认结合行程顺路选择。")
    if len(result) < 3 and intent.activity_ratio is None:
        result.append("玩法更偏游乐体验还是看风景？可以说大致比例，例如游乐 7 成、看风景 3 成。")
    return result[:3]


def summary(intent: Intent, texts: List[str], state: Dict[str, Any] | None = None) -> str:
    days = intent.days or 0
    constrained_windows = apply_day_constraints(
        [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, days + 1)], texts, days,
    ) if days else []
    lines = [
        f"目的地：{intent.destination or '待确认'}",
        f"天数：{intent.days if intent.days else '待确认'}",
        f"人数：{intent.party_size if intent.party_size is not None else '未知，暂不估算房间数和人均费用'}",
    ]
    if intent.travel_mates:
        labels = {"solo": "独自出行", "couple": "两人同行", "family_with_kids": "带娃", "elderly": "陪长辈"}
        lines.append("同行：" + labels.get(intent.travel_mates, intent.travel_mates))
    conflict = (state or {}).get("budget_conflict")
    if conflict:
        choices = "；".join(
            f"{'人均' if item['scope'] == 'per_person' else '总预算'} ¥{item['amount']}（原话：{item['evidence']}）"
            for item in conflict.get("candidates", [])
        )
        lines.append("预算：待解决冲突 → " + choices)
    elif intent.budget_amount:
        budget_kind = "人均预算" if intent.budget_scope == "per_person" else "总预算"
        lines.append(f"{budget_kind}：约 ¥{intent.budget_amount}")
    food = list(intent.food_preferences or [])
    if intent.meal_per_person_min is not None:
        low, high = intent.meal_per_person_min, intent.meal_per_person_max or intent.meal_per_person_min
        food.insert(0, f"每人每餐 ¥{low}～{high}" if low != high else f"每人每餐约 ¥{low}")
    if food:
        lines.append("餐饮：" + "、".join(food))
    hotel = []
    if intent.hotel_chain:
        hotel.append("连锁/知名品牌")
    if intent.hotel_brands:
        hotel.extend(intent.hotel_brands)
    if intent.hotel_star_min is not None:
        low, high = intent.hotel_star_min, intent.hotel_star_max or intent.hotel_star_min
        hotel.append(f"{low}～{high} 星" if low != high else f"{low} 星")
    if intent.hotel_per_night_min is not None:
        low, high = intent.hotel_per_night_min, intent.hotel_per_night_max or intent.hotel_per_night_min
        hotel.append(f"每晚 ¥{low}～{high}" if low != high else f"每晚约 ¥{low}")
    if hotel:
        lines.append("住宿偏好：" + "、".join(hotel) + "（实际品牌与星级以资料核验为准）")
    if intent.activity_ratio is not None:
        activity = round(intent.activity_ratio * 100)
        source = "（根据“游乐为主”等定性表达估算）" if intent.activity_ratio_source == "qualitative" else ""
        if intent.activity_ratio_source == "assistant_default":
            source = "（助手建议，可修改）"
        lines.append(f"玩法比例：游乐体验约 {activity}%，看风景约 {100 - activity}%{source}")
    constraints = day_constraint_labels(constrained_windows)
    if constraints:
        lines.append("首尾日要求：" + "；".join(constraints))
    return "\n".join(lines)


def reply(intent: Intent, state: Dict[str, Any]) -> str:
    prompts = questions(intent, state)
    if state.get("budget_conflict"):
        numbered = prompts[0]
        instruction = "请先明确这次采用的预算；冲突解决前不会生成，其他已记录偏好无需重填。"
    elif prompts:
        numbered = "\n".join(f"{index}. {question}" for index, question in enumerate(prompts, 1))
        if state.get("pending_choices"):
            instruction = "请先完成上述选择，也可以明确说由你推荐；完成后才能确认生成。"
        else:
            instruction = "可以按你的习惯自由补充，也可以点“确认并生成”；未知项会继续保持未知。"
    else:
        numbered = "以上需求是否准确？"
        instruction = "回复“准确”“可以”或点“确认并生成”都会开始；需要调整时直接说。"
    return (
        "我先和你确认需求，这一步不会生成卡片、路线或画板节点。\n"
        "需求摘要：\n" + summary(intent, state.get("user_texts") or [], state) + "\n"
        + numbered + "\n" + instruction
    )


def conversational_fallback(user_text: str, intent: Intent, state: Dict[str, Any]) -> str:
    if any(word in user_text for word in ("固定", "写死", "范式", "口令", "一定要回复", "自由一点")):
        return (
            "不一定用固定说法，正常聊天就可以。你觉得需求没问题时，说“准确”“对”或点下方按钮都行；"
            "还想改哪里，也直接讲。确认前我不会生成或改动卡片。"
            + ("\n还可以补充：\n" + "\n".join(questions(intent, state)) if questions(intent, state) else "")
        )
    if "为什么" in user_text or "为啥" in user_text or "咋" in user_text or "怎么" in user_text:
        return (
            "你可以继续说，不需要先想格式。我会把事实核对和聊天分开：这里只讨论，不动行程；"
            "等你明确确认后才生成。\n当前还差的信息：\n"
            + ("\n".join(questions(intent, state)) or "没有必需项，确认后即可生成。")
        )
    return reply(intent, state)


def confirm_state(state: Dict[str, Any], intent: Intent) -> Dict[str, Any]:
    if state.get("budget_conflict"):
        return state
    sources = deepcopy(state.get("field_sources") or {})
    for field, value in intent.model_dump().items():
        if _present(value) and field not in {"explicit_fields", "action_hint"}:
            previous_source = sources.get(field, {}).get("source")
            sources[field] = {
                **sources.get(field, {}),
                "source": "assistant_default" if previous_source == "assistant_default" else "confirmed",
            }
    return {
        **state, "version": 3, "status": "confirmed", "awaiting_confirmation": False,
        "intent": intent.model_dump(mode="json"), "field_sources": sources,
    }


def confirmed_intent(state: Dict[str, Any], current: Intent, plan) -> Intent:
    return merge_intent(state, current, plan)
