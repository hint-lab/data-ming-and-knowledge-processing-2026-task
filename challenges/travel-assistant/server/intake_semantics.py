from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import llm
from .schemas import Intent


_UPDATE_FIELDS = {
    "destination", "days", "party_size", "travel_mates", "budget_level", "transit_preference",
    "food_preferences", "interests", "meal_per_person_min", "meal_per_person_max",
    "hotel_star_min", "hotel_star_max", "hotel_chain", "hotel_brands",
    "hotel_per_night_min", "hotel_per_night_max", "activity_ratio", "activity_ratio_source", "notes",
}
_INT_FIELDS = {
    "days", "party_size", "meal_per_person_min", "meal_per_person_max", "hotel_star_min",
    "hotel_star_max", "hotel_per_night_min", "hotel_per_night_max",
}
_LIST_FIELDS = {"food_preferences", "interests", "hotel_brands"}
_INTERESTS = {
    "美食", "自然风景", "拍照打卡", "历史文化", "亲子活动", "购物", "徒步登山", "夜间活动",
    "海滨活动", "游乐体验", "看风景",
}
_INTEREST_ALIASES = {
    "entertainment": "游乐体验", "游乐": "游乐体验", "玩乐": "游乐体验", "娱乐": "游乐体验",
    "风景": "自然风景", "看风景": "自然风景", "本地菜": "本地特色美食",
}
_PROMPT = """你是旅行需求确认阶段的 DeepSeek 语义录入与对话决策助手。只输出 JSON，不要 Markdown。
你的任务是根据当前回答更新结构化需求、判断确认范围，并跟踪用户要求你提供选项但尚未完成的选择。
当前用户回答：__TEXT__
此前用户回答（仅供理解，不得直接当作本轮更新）：__PREVIOUS__
最近完整对话（包含助手已经给出的选项，不得当作用户事实）：__DIALOGUE__
当前已确认状态：__STATE__

输出结构：
{
 "updates": {"destination":null,"days":null,"party_size":null,"travel_mates":null,"budget_level":null,"transit_preference":null,"food_preferences":[],"interests":[],"meal_per_person_min":null,"meal_per_person_max":null,"hotel_star_min":null,"hotel_star_max":null,"hotel_chain":null,"hotel_brands":[],"hotel_per_night_min":null,"hotel_per_night_max":null,"activity_ratio":null,"activity_ratio_source":null,"notes":null},
 "evidence": {"字段名":"当前回答中逐字连续的原话"},
 "budget_candidates":[{"amount":0,"scope":"total|per_person","relation":"new|same|correction|dispute|unclear","evidence":"当前原话"}],
 "confirmation":"confirm|accept_defaults|chat|reject",
 "confirmation_scope":"none|field|all",
 "default_fields":["activity_ratio"],
 "pending_choices":[{"field":"food_preferences","options":["本地特色","海鲜"],"question":"餐饮类型想选哪些？"}]
}

规则：
1. updates 只写当前回答明确提供的新值、明确更正或明确委托助手决定的值；没有更新就保持 null/空数组。不得从历史猜测本轮更新。
2. 每个更新字段必须在 evidence 中给出当前回答的逐字片段。不要把日期序号当总天数，不要把“1 人均每餐”当 1 人。
3. 总预算/人均总预算只能放 budget_candidates，不得放 updates。每餐和每晚金额有自己的字段，不得当总预算。区间写 min/max，不能取一个端点。
4. relation：首次或另一个新值=new；重复已有值=same；明确无歧义地要求替换旧预算=correction；否定、质疑某个金额=dispute；无法确定语义=unclear。两个不同总预算并存时只报候选，由程序标记冲突。
5. “游乐为主/更多游乐”可给 activity_ratio=0.7、activity_ratio_source=qualitative；明确比例时 source=explicit；用户委托你决定玩法时可建议0.7、source=assistant_default，并把activity_ratio放进default_fields。interests 使用受控中文标签。
6. 酒店四五星只写 hotel_star_min/max，不得因此修改 budget_level。每晚预算写 hotel_per_night_min/max。
7. “准确/对/可以/确认并生成”=confirm且confirmation_scope=all；“其他都可以/全部按默认”=accept_defaults且scope=all；质疑、抱怨、补充问题=chat且scope=none；明确取消=reject。
8. “玩法按照你说的/餐饮你决定”只委托对应字段：confirmation_scope=field，不能据此确认整份需求；把对应字段放进default_fields。委托餐饮时可从已经列出的选项中给food_preferences建议，source由程序记为助手默认。
9. 用户要求“列出类型让我选”时，把对应字段放入pending_choices并给出选项和自然问题。每轮都输出当前仍未解决的完整pending_choices；用户已经选择、明确委托你决定或明确放弃该字段时，从列表移除。没有待选项输出空数组。
10. 不要计算人均或总预算，不要替用户解决预算冲突。pending_choices最多3项、每项最多8个选项，问题不超过80字。

语义示例（只说明如何拆分，不得照抄到其他输入）：
- “住宿要大牌连锁，4星或五星，每晚预算300~2000”应提取 hotel_chain=true、hotel_star_min=4、hotel_star_max=5、hotel_per_night_min=300、hotel_per_night_max=2000；hotel_chain 的证据是“大牌连锁”，不产生总预算候选。
- “谁和你说人均300了，我不是一开始就和你说总预算600吗？”同时包含否定和新主张，应输出两个候选：{amount:300,scope:per_person,relation:dispute,evidence:人均300}，以及 {amount:600,scope:total,relation:new,evidence:总预算600}。dispute 只用于被否定的人均300，不用于新主张的总预算600。"""


@dataclass
class IntakeAnalysis:
    intent: Intent
    confirmation: str = "chat"
    budget_candidates: List[Dict[str, Any]] = field(default_factory=list)
    available: bool = True
    error: Optional[str] = None
    confirmation_scope: str = ""
    default_fields: List[str] = field(default_factory=list)
    pending_choices: Optional[List[Dict[str, Any]]] = None


def _evidence_ok(evidence: Any, text: str) -> bool:
    return isinstance(evidence, str) and bool(evidence.strip()) and evidence.strip() in text


def _validated_updates(raw: Any, evidence: Any, text: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    evidence = evidence if isinstance(evidence, dict) else {}
    result = {}
    for field, value in raw.items():
        if field not in _UPDATE_FIELDS or value is None or value == "" or value == []:
            continue
        if not _evidence_ok(evidence.get(field), text):
            continue
        if field in _INT_FIELDS:
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                continue
        elif field in _LIST_FIELDS:
            if not isinstance(value, list):
                continue
            value = list(dict.fromkeys(str(item).strip()[:60] for item in value if str(item).strip()))[:10]
        elif field == "activity_ratio":
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                continue
        elif field == "activity_ratio_source":
            if value not in {"explicit", "qualitative", "assistant_default"}:
                continue
        elif field == "hotel_chain":
            if not isinstance(value, bool):
                continue
        elif field in {"travel_mates", "budget_level", "transit_preference"}:
            allowed = {
                "travel_mates": {"solo", "couple", "family_with_kids", "elderly"},
                "budget_level": {"cheap", "moderate", "expensive"},
                "transit_preference": {"walk", "transit", "drive", "bike"},
            }[field]
            if value not in allowed:
                continue
        elif not isinstance(value, str):
            continue
        if field == "interests":
            value = list(dict.fromkeys(_INTEREST_ALIASES.get(item, item) for item in value))
            value = [item for item in value if item in _INTERESTS or item == "本地特色美食"]
        result[field] = value
    for low, high in (("meal_per_person_min", "meal_per_person_max"), ("hotel_per_night_min", "hotel_per_night_max")):
        if low in result and high in result and result[low] > result[high]:
            result[low], result[high] = result[high], result[low]
    if "activity_ratio" in result and "activity_ratio_source" not in result:
        result["activity_ratio_source"] = "explicit"
    return result


def _validated_budget(raw: Any, text: str) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    result = []
    for item in raw[:6]:
        if not isinstance(item, dict) or not _evidence_ok(item.get("evidence"), text):
            continue
        amount = item.get("amount")
        scope = item.get("scope")
        relation = item.get("relation")
        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
            continue
        if scope not in {"total", "per_person"} or relation not in {"new", "same", "correction", "dispute", "unclear"}:
            continue
        result.append({
            "amount": amount, "scope": scope, "relation": relation,
            "evidence": item["evidence"].strip(),
        })
    return result


def _validated_choices(raw: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(raw, list):
        return None
    result = []
    allowed = {"food_preferences", "activity_ratio", "hotel_brands"}
    for item in raw[:3]:
        if not isinstance(item, dict) or item.get("field") not in allowed:
            continue
        options = []
        for value in (item.get("options") or [])[:8]:
            if isinstance(value, str) and value.strip():
                options.append(value.strip()[:40])
        question = " ".join(str(item.get("question") or "").strip().split())[:160]
        result.append({
            "field": item["field"], "options": list(dict.fromkeys(options)),
            "question": question or "这一项希望怎么选？",
        })
    return result


async def analyze(user_text: str, state: Dict[str, Any], history: Optional[List[Dict[str, str]]] = None) -> IntakeAnalysis:
    if not llm.llm_ready():
        return IntakeAnalysis(Intent(), available=False, error="DeepSeek 语义录入不可用")
    previous = list((state.get("user_texts") or [])[-8:])
    known = {
        "intent": state.get("intent") or {},
        "budget_conflict": state.get("budget_conflict"),
        "pending_choices": state.get("pending_choices") or [],
    }
    dialogue = [
        {"role": item.get("role", "user"), "content": str(item.get("content", ""))[:800]}
        for item in (history or [])[-6:]
    ]
    prompt = _PROMPT.replace("__TEXT__", user_text[:4000])
    prompt = prompt.replace("__PREVIOUS__", json.dumps(previous, ensure_ascii=False))
    prompt = prompt.replace("__DIALOGUE__", json.dumps(dialogue, ensure_ascii=False))
    prompt = prompt.replace("__STATE__", json.dumps(known, ensure_ascii=False))
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=2200)
        data = llm.extract_json(raw)
        if not isinstance(data, dict):
            return IntakeAnalysis(Intent(), available=False, error="DeepSeek 未返回有效的语义录入 JSON")
        updates = _validated_updates(data.get("updates"), data.get("evidence"), user_text)
        default_fields = [
            field for field in (data.get("default_fields") or [])
            if field in {"activity_ratio", "food_preferences", "interests"} and field in updates
        ]
        if updates.get("activity_ratio_source") == "assistant_default" and "activity_ratio" in updates:
            default_fields.append("activity_ratio")
        default_fields = list(dict.fromkeys(default_fields))
        if "activity_ratio" in default_fields:
            updates["activity_ratio_source"] = "assistant_default"
        confirmation = data.get("confirmation") if data.get("confirmation") in {"confirm", "accept_defaults", "chat", "reject"} else "chat"
        confirmation_scope = data.get("confirmation_scope") if data.get("confirmation_scope") in {"none", "field", "all"} else ""
        candidates = _validated_budget(data.get("budget_candidates"), user_text)
        intent = Intent.model_validate({**updates, "explicit_fields": list(updates)})
        return IntakeAnalysis(
            intent, confirmation, candidates, confirmation_scope=confirmation_scope,
            default_fields=default_fields, pending_choices=_validated_choices(data.get("pending_choices")),
        )
    except Exception as exc:
        return IntakeAnalysis(Intent(), available=False, error=f"DeepSeek 语义录入失败：{type(exc).__name__}")
