"""Conversation orchestrator (design doc §7 pipeline, Tasks 5/6/10/11).

handle_message() is an async generator yielding SSE events:
  meta / stage / intake / preview / token / cards / routes / canvas / suggestions / done / error
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, AsyncGenerator, Dict, List, Optional

from . import amap, assembler, budgeting, candidates, conversation_actions, day_composer, deepseek_decisions, intake_semantics, intent_provenance, itinerary_quality, itinerary_versions, interests, llm, planner, planning_intake, planning_rules, preferences, retriever, scheduler, storage, travel_bases
from .canvas_order import order_day_nodes
from .schemas import Intent, Suggestion

SYSTEM_PROMPT = (
    "你是一个本地旅游攻略助手，帮用户规划多日行程。用自然、真诚的中文先回应用户的问题和感受，不要套固定模板。"
    "行程事实由程序给出，你的表达不能触发任何修改。"
    "不要编造具体店名、评分、价格、营业时间——这些只来自系统提供的卡片数据。"
)

_INTENT_PROMPT = """你是旅行对话语义分析器。只输出一个 JSON 对象，不要 Markdown。
字段：{"action_hint":"chat|generate|optimize_route|refine|repair|add|remove|adjust_budget|restore","wants_itinerary":bool,"asks_advice":bool,"destination":str|null,"days":int|null,"party_size":int|null,"travel_mates":"solo|couple|family_with_kids|elderly"|null,"food_preferences":[str],"interests":[str],"budget_amount":int|null,"budget_scope":"total|per_person"|null,"budget_level":"cheap|moderate|expensive"|null,"transit_preference":"walk|transit|drive|bike"|null,"meal_per_person_min":int|null,"meal_per_person_max":int|null,"hotel_star_min":int|null,"hotel_star_max":int|null,"hotel_chain":bool|null,"hotel_brands":[str],"activity_ratio":number|null,"notes":str|null}
规则：只分析当前用户消息，不得从历史复制目的地、天数、人数、预算或偏好；当前没有明确写出就填 null 或空数组。
action_hint 只表示语义建议，程序还会做安全校验。疑问、抱怨、质疑、要求改变说话方式都是 chat，除非同一句有明确修改指令；模糊地说喜欢什么不是 refine。
“第一天/第二天”是日期序号，不是总天数；“1 人均每餐”不是 1 人。人均每餐 50~300 提取 meal_per_person_min=50、max=300，不是总预算。
酒店品牌/连锁和星级是筛选偏好，不能编造商户实际星级。游乐体验占 7 成提取 activity_ratio=0.7。
预算金额仅当当前消息明确提及具体金额时填写；只有明确写人均/每人预算时 budget_scope=per_person，否则为 total。
交通方式：步行=walk，公共交通/地铁/公交=transit，自驾/开车=drive，骑行/自行车=bike。
当前用户消息：__TEXT__
最近对话（仅帮助理解语义，绝不能用来补全字段）：__HISTORY__"""

_DAY_RE = re.compile(r"(?<!第)(\d+)\s*天")
_NIGHT_RE = re.compile(r"(?<!第)(\d+)\s*晚(?!上)")
_PEOPLE_RE = re.compile(r"(\d+)\s*(?:人(?!均)|个)")
_BUDGET_RE = re.compile(r"(?:预算|人均|每人|总共|总预算|花费控制在)\s*(?:约|大概|不超过|控制在)?\s*(\d+(?:\.\d+)?)\s*(万|千|元|块)?")
_CHINESE_NUMBERS = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _number_match(pattern: re.Pattern, text: str, default_unit: str = "") -> Optional[int]:
    match = pattern.search(text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _regex_intent(text: str) -> Dict[str, Any]:
    """Deterministic extraction fallback; also acts as a safety net for LLM JSON."""
    def has(kw: List[str]) -> bool:
        return any(k in text for k in kw)

    days = _number_match(_DAY_RE, text)
    nights = _number_match(_NIGHT_RE, text)
    if days is None:
        for numeral, number in _CHINESE_NUMBERS.items():
            if re.search(rf"(?<!第){numeral}\s*天", text):
                days = number
                break
    if days is None and nights is not None:
        days = nights + 1
    if days is None and has(["一个礼拜", "一礼拜", "一周", "一星期"]):
        days = 7
    if days is None and has(["周末", "双休日"]):
        days = 2

    party = _number_match(_PEOPLE_RE, text)
    if party is None:
        for numeral, number in _CHINESE_NUMBERS.items():
            if re.search(rf"{numeral}\s*(?:个人|人同行|位|口人)", text):
                party = number
                break
        if party is None and has(["两个人", "两人", "情侣", "夫妻"]):
            party = 2
        elif party is None and has(["一个人", "独自", " solo "]):
            party = 1

    mates = None
    if has(["孩子", "带娃", "小孩", "亲子"]):
        mates = "family_with_kids"
    elif has(["老人", "长辈", "爸妈同行"]):
        mates = "elderly"
    elif has(["一个人", "独自", "solo"]):
        mates = "solo"
    elif has(["情侣", "夫妻"]):
        mates = "couple"

    foods: List[str] = []
    for words, label in [
        (["本地菜", "当地特色", "地方菜", "杭帮菜", "特色菜", "地道美食"], "本地特色美食"),
        (["不吃香菜", "不要香菜", "忌香菜"], "不吃香菜"),
        (["素食", "吃素", "纯素"], "素食"),
        (["清真"], "清真"), (["海鲜过敏", "不吃海鲜"], "不吃海鲜"),
        (["海鲜"], "海鲜"), (["不吃辣", "不能吃辣"], "不吃辣"),
    ]:
        if has(words): foods.append(label)
    if "不吃海鲜" in foods:
        foods = [food for food in foods if food != "海鲜"]

    interests: List[str] = []
    for words, label in [
        (["美食", "吃吃吃", "小吃", "餐厅", "美食街"], "美食"),
        (["风景", "自然风光", "山水", "湖景", "看海"], "自然风景"),
        (["拍照", "摄影", "出片", "网红打卡"], "拍照打卡"),
        (["历史", "古迹", "古建筑", "文化", "博物馆"], "历史文化"),
        (["亲子", "游乐园", "带娃"], "亲子活动"),
        (["购物", "逛街", "商场"], "购物"),
        (["徒步", "登山", "爬山"], "徒步登山"),
        (["夜景", "夜生活", "酒吧"], "夜间活动"),
        (["海滩", "沙滩", "潜水", "玩水", "水上活动"], "海滨活动"),
    ]:
        if has(words): interests.append(label)

    dest = None
    cities = ["哈尔滨", "呼伦贝尔", "乌鲁木齐", "拉萨", "西宁", "贵阳", "桂林", "珠海", "海口", "三亚", "泉州", "福州", "天津", "郑州", "合肥", "南昌", "太原", "石家庄", "杭州", "苏州", "上海", "北京", "成都", "重庆", "西安", "南京", "厦门", "青岛", "长沙", "广州", "深圳", "昆明", "大理", "武汉", "宁波", "无锡", "扬州", "丽江", "腾冲", "香港", "澳门", "台北", "海南", "内蒙古", "新疆", "西藏", "广西", "宁夏", "青海"]
    for city in cities:
        if city in text:
            dest = city
            break

    budget_amount = None
    if match := _BUDGET_RE.search(text):
        try:
            amount = float(match.group(1))
            unit = match.group(2) or ""
            budget_amount = int(amount * (10000 if unit == "万" else 1000 if unit == "千" else 1))
        except (TypeError, ValueError):
            pass
    if budget_amount is None:
        match = re.search(r"预算[^0-9。；，,]{0,6}([一二两三四五六七八九])万([一二三四五六七八九])?", text)
        if match:
            budget_amount = _CHINESE_NUMBERS[match.group(1)] * 10000 + (_CHINESE_NUMBERS[match.group(2)] * 1000 if match.group(2) else 0)
    budget_level = None
    if has(["穷游", "省钱", "平价", "经济型", "低预算", "便宜"]):
        budget_level = "cheap"
    elif has(["豪华", "奢华", "高端", "五星级"]):
        budget_level = "expensive"
    elif has(["舒适", "品质游", "中等预算"]):
        budget_level = "moderate"

    transit = None
    if has(["非自驾", "不自驾", "公共交通", "地铁", "公交"]): transit = "transit"
    elif has(["自驾", "开车", "租车"]): transit = "drive"
    elif has(["骑行", "自行车"]): transit = "bike"
    elif has(["步行", "走路", "徒步逛"]): transit = "walk"

    meal_min = meal_max = None
    meal = re.search(r"人均\s*每餐\s*(\d+)\s*(?:~|～|-|至|到)\s*(\d+)", text)
    if meal:
        meal_min, meal_max = sorted((int(meal.group(1)), int(meal.group(2))))
    else:
        meal = re.search(r"人均\s*每餐\s*(\d+)", text)
        if meal:
            meal_min = meal_max = int(meal.group(1))
    hotel_context = any(word in text for word in ("酒店", "住宿", "晚上住", "住的"))
    stars = [
        int(value) if value.isdigit() else _CHINESE_NUMBERS[value]
        for value in re.findall(r"([1-5一二三四五])\s*星(?:级)?", text)
    ] if hotel_context else []
    hotel_star_min = min(stars) if stars else None
    hotel_star_max = max(stars) if stars else None
    hotel_chain = True if hotel_context and any(word in text for word in ("连锁", "大牌", "知名品牌")) else None
    hotel_brands = [brand for brand in budgeting.HOTEL_BRANDS if brand in text]
    activity_ratio = None
    ratio = re.search(r"(?:游乐|玩乐|玩儿|娱乐|体验)[^。；\n]{0,20}?(\d+(?:\.\d+)?)\s*(成|%|％)", text)
    if ratio:
        value = float(ratio.group(1))
        activity_ratio = min(1.0, max(0.0, value / 10 if ratio.group(2) == "成" else value / 100))

    itinerary_words = ["规划", "攻略", "行程", "安排", "想去", "帮我做", "做一份", "去玩", "旅游", "旅行", "出游", "路线", "去哪玩", "怎么玩", "玩几天", "推荐个行程", "周末"]
    advice_words = ["合理", "建议", "来得及", "赶不赶", "会不会太紧", "太赶", "合适吗", "怎么样"]
    explicit_trip = has(["想去", "准备去", "打算去", "计划去", "要去", "去一趟", "去旅游"])
    wants = has(itinerary_words) or bool(dest and (days or nights)) or bool(dest and interests and explicit_trip)
    asks_advice = has(advice_words) and not has(["帮我规划", "做攻略", "生成行程"])
    return {
        "wants_itinerary": wants, "asks_advice": asks_advice,
        "destination": dest, "days": days, "party_size": party,
        "travel_mates": mates, "food_preferences": foods, "interests": interests,
        "budget_amount": budget_amount, "budget_level": budget_level,
        "transit_preference": transit, "notes": None, "action_hint": None,
        "explicit_fields": [], "budget_scope": None,
        "meal_per_person_min": meal_min, "meal_per_person_max": meal_max,
        "hotel_star_min": hotel_star_min, "hotel_star_max": hotel_star_max,
        "hotel_chain": hotel_chain, "hotel_brands": hotel_brands, "activity_ratio": activity_ratio,
    }


async def parse_intent(text: str, history: List[Dict[str, str]]) -> Intent:
    base = _regex_intent(text)
    data: Optional[Dict[str, Any]] = None
    if llm.llm_ready():
        try:
            history_text = "\n".join(f"{m.get('role', 'user')}: {str(m.get('content', ''))[:300]}" for m in history[-4:])
            prompt = _INTENT_PROMPT.replace("__TEXT__", text[:3000]).replace("__HISTORY__", history_text or "（无）")
            prompt += (
                "\n额外输出preference_feedback数组，仅提取当前用户本人明确表达的兴趣好恶，不从历史推断。"
                f"tag只能是{list(interests.LABELS)}，direction为1(喜欢)、-1(不喜欢)、0(纠正为中性)，"
                "evidence必须逐字引用当前输入。格式例如："
                '{"tag":"art","direction":1,"evidence":"我喜欢艺术"}。'
                "去过、太远、时间不够、天气、预算、天数、同行人是约束，不是兴趣。未知返回空数组。"
            )
            raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=700)
            parsed = llm.extract_json(raw)
            data = intent_provenance.sanitize_model_data(text, base, parsed) if isinstance(parsed, dict) else None
        except Exception:
            data = None

    merged = dict(base)
    merged["preference_feedback"] = preferences.validated_feedback(text, (data or {}).get("preference_feedback", []))
    if data:
        # Merge conservatively: explicit regex signals cannot be erased by a model
        # returning false/null, while richer LLM extractions are retained.
        for key, value in data.items():
            if key not in merged or value is None or value == "":
                continue
            if key == "preference_feedback":
                continue
            if key in {"food_preferences", "interests", "hotel_brands"}:
                merged[key] = list(dict.fromkeys([*(merged.get(key) or []), *(value if isinstance(value, list) else [])]))
            elif key in {"days", "party_size", "budget_amount", "meal_per_person_min", "meal_per_person_max", "hotel_star_min", "hotel_star_max"}:
                if merged.get(key) is None and isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    merged[key] = value
            elif key == "activity_ratio":
                if merged.get(key) is None and isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
                    merged[key] = value
            elif key == "hotel_chain" and merged.get(key) is None and isinstance(value, bool):
                merged[key] = value
            elif key == "action_hint" and value in {"chat", "generate", "optimize_route", "refine", "repair", "add", "remove", "adjust_budget", "restore"}:
                merged[key] = value
            elif key == "budget_scope" and value in {"total", "per_person"}:
                merged[key] = value
            elif key == "wants_itinerary":
                merged[key] = bool(merged.get(key)) or bool(value)
            elif key == "asks_advice":
                merged[key] = bool(merged.get(key)) or bool(value)
            elif key == "travel_mates":
                if merged.get(key) is None and value in {"solo", "couple", "family_with_kids", "elderly"}:
                    merged[key] = value
            elif key == "budget_level" and merged.get(key) is None and value in {"cheap", "moderate", "expensive"}:
                merged[key] = value
            elif key == "transit_preference" and merged.get(key) is None and value in {"walk", "transit", "drive", "bike"}:
                merged[key] = value
            elif isinstance(value, str) and value.strip():
                if key == "destination" and merged.get(key):
                    continue
                merged[key] = value.strip()[:300]
    # Bound user/model input before it reaches planning code.
    if isinstance(merged.get("days"), int): merged["days"] = min(max(merged["days"], 1), 14)
    if isinstance(merged.get("party_size"), int): merged["party_size"] = min(max(merged["party_size"], 1), 20)
    for key in ("food_preferences", "interests", "hotel_brands"):
        merged[key] = list(dict.fromkeys(str(x).strip()[:60] for x in merged.get(key, []) if str(x).strip()))[:10]
    try:
        intent = Intent.model_validate(merged)
    except Exception:
        intent = Intent.model_validate(base)
    return intent_provenance.with_provenance(text, intent, base, data)


def _short_history(conv_id: str, limit: int = 6) -> List[Dict[str, str]]:
    msgs = storage.list_messages(conv_id)
    out: List[Dict[str, str]] = []
    for m in msgs[-limit:]:
        content = m.content if isinstance(m.content, str) else (m.content or {}).get("text", "")
        if content:
            out.append({"role": m.role, "content": str(content)[:400]})
    return out


def _chat_fallback_prompt(user_text: str, context: str, history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    sys = SYSTEM_PROMPT + (
        "当前卡片和计划状态是判断现状的唯一事实源。用户提到的被抱怨地点只是用户说法，必须先对照当前卡片；"
        "不得把当前没有的地点说成我们刚安排的，也不要机械认错。若当前行程已经符合偏好，应明确指出并展示实际卡片，"
        "不要重复道歉或提议不必要的替换；若确有不符合，再承认并提出局部预览。"
    )
    if context:
        sys += "\n以下是检索到的用户偏好与历史（可参考，勿编造）：\n" + context
    return [{"role": "system", "content": sys}, *history, {"role": "user", "content": user_text}]


def _is_full_itinerary_request(text: str) -> bool:
    """Return True when the user explicitly asks for a fresh/full itinerary.

    This check must run before keyword-based local modification routing: full-trip
    prompts often contain words such as “添加” or “替换” in their requirements.
    """
    markers = (
        "从零开始", "重新生成", "重新规划", "重新制定", "新建行程", "新建完整",
        "完整行程", "整份行程", "完整攻略", "全新行程", "全新的", "从头规划",
        "创建一份", "制定一份", "生成一份", "生成整份", "完整的行程",
    )
    return any(marker in text for marker in markers)


def _active_cards(plan_id: str) -> List[storage.Card]:
    canvas = storage.get_canvas(plan_id)
    cards = {card.card_id: card for card in storage.list_cards(plan_id, include_archived=True)}
    return [cards[node["card_id"]] for node in canvas["nodes"] if node["card_id"] in cards]


def _poi_ids_for_cards(cards) -> List[str]:
    ids = {card.card_id for card in cards}
    if not ids:
        return []
    from sqlmodel import select
    with storage._session() as session:
        return [value for value in session.exec(select(storage.CardInterest.poi_id).where(
            storage.CardInterest.card_id.in_(ids), storage.CardInterest.poi_id.is_not(None))).all() if value]


def _current_exclusions(plan_id: str, text: str, target_types=None) -> List[str]:
    cards = _active_cards(plan_id)
    if target_types:
        selected = [card for card in cards if card.type in set(target_types)]
    else:
        wants_hotel = any(word in text for word in ("酒店", "住宿", "住"))
        wants_meal = any(word in text for word in ("餐", "吃", "美食"))
        selected = [card for card in cards if (wants_hotel or wants_meal) and (
            (wants_hotel and card.type == "hotel") or (wants_meal and card.type == "meal"))] or cards
    return _poi_ids_for_cards(selected)


def _plan_with_requirements(plan: storage.Plan) -> storage.Plan:
    texts = [m.content for conv in storage.list_conversations(plan.plan_id)
             for m in storage.list_messages(conv.conversation_id) if m.role == "user" and isinstance(m.content, str)]
    windows = planning_rules.apply_day_constraints(plan.day_windows, texts, len(plan.day_windows))
    return plan.model_copy(update={"day_windows": windows}) if windows != plan.day_windows else plan


def _latest_generation_failure(plan_id: str, conversation_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conversations = storage.list_conversations(plan_id)
    messages = [
        message for conv in conversations if not conversation_id or conv.conversation_id == conversation_id
        for message in storage.list_messages(conv.conversation_id)
    ]
    for message in sorted(messages, key=lambda item: item.created_at, reverse=True):
        if message.role != "assistant" or not isinstance(message.content, dict):
            continue
        content = message.content
        if content.get("generation_failure"):
            return content["generation_failure"]
        preview = content.get("itinerary_preview")
        if not preview:
            continue
        quality = preview.get("quality") or {}
        if content.get("applied") or quality.get("can_apply"):
            return None
        if not content.get("superseded") and quality.get("can_apply") is False:
            return {
                "quality": quality, "missing_slots": preview.get("missing_slots") or [],
                "attempts": preview.get("attempts") or 1, "repairs": preview.get("repairs") or [],
            }
    return None


def _pending_preview_message(conversation_id: str) -> Optional[storage.Message]:
    for message in reversed(storage.list_messages(conversation_id)):
        if message.role != "assistant" or not isinstance(message.content, dict):
            continue
        preview = message.content.get("itinerary_preview")
        if preview and not message.content.get("applied") and not message.content.get("superseded"):
            return message
    return None


def _has_ordered_itinerary(plan_id: str) -> bool:
    canvas = storage.get_canvas(plan_id)
    if not canvas["nodes"] or not canvas["edges"]:
        return False
    cards = _active_cards(plan_id)
    return bool(cards) and all(card.day is not None and card.slot_index is not None for card in cards)


def _plan_state(plan: storage.Plan, action=None) -> str:
    from . import modifications
    active = _active_cards(plan.plan_id)
    review_plan = _plan_with_requirements(plan)
    review = itinerary_quality.requirement_differences(review_plan, active)
    pending_preview = any(
        isinstance(m.content, dict) and m.content.get("itinerary_preview")
        and (m.content["itinerary_preview"].get("quality") or {}).get("can_apply", True)
        and not m.content.get("applied") and not m.content.get("superseded")
        for conv in storage.list_conversations(plan.plan_id) for m in storage.list_messages(conv.conversation_id)
    )
    days = []
    for day in range(1, len(plan.day_windows) + 1):
        attraction = sum((card.day or 1) == day and card.type == "attraction" for card in active)
        meal = sum((card.day or 1) == day and card.type == "meal" for card in active)
        hotel = sum(card.type == "hotel" and (card.day or 1) <= day < (card.end_day or card.day + 1) for card in active)
        days.append(f"第{day}天[景点{attraction}/餐饮{meal}/住宿覆盖{hotel}]")
    lodging = [f"{card.title}（{card.city or '城市未知'}，第{card.day}至{(card.end_day or card.day + 1) - 1}天，{travel_bases.lodging_nights(card)}晚）"
               for card in active if card.type == "hotel"]
    card_details = "；".join(
        f"{card.title}[{card.type}；{card.facts or []}]" for card in active[:30]
    )
    missing = itinerary_quality.deficits(review_plan, active)
    metrics = itinerary_quality.metrics(review_plan, active, itinerary_quality.active_routes(plan.plan_id))
    stops = plan.base_stops or travel_bases.stops_from_cards(active, len(plan.day_windows))
    party = f"{plan.party_size}人" if plan.party_size is not None else "未知"
    requirements = review["requirements"]
    differences = review["differences"]
    difference_text = differences if differences else (["无，已按实际卡片逐项满足"] if requirements else ["无原始首尾日要求可核对"])
    restorable = itinerary_versions.latest_restorable(plan.plan_id)
    restore_text = (
        f"版本{restorable.content.get('version')}的前一画板可生成恢复预览"
        if restorable else "无可恢复历史画板"
    )
    failure = _latest_generation_failure(plan.plan_id)
    failure_text = ""
    if failure:
        quality = failure.get("quality") or {}
        failure_text = (
            f"最近失败试排：共{failure.get('attempts') or 1}轮，阻塞原因={(quality.get('reasons') or [])}；"
            f"缺失槽位={failure.get('missing_slots') or []}。失败试排没有写入画板，不能把它当成可确认预览。"
        )
    return (
        "系统能力：可以普通聊天，也可以按明确要求生成、局部修复、优化路线、替换、添加或删除行程。已有行程的生成/优化/替换必须先预览，用户确认后才写画板；局部添加通过一键修改确认。"
        "不得声称自己不能换地点或新建卡片，不得把建议说成已执行，必须按下面的每日覆盖和确定性差异解释现状。"
        f"当前计划：{plan.name}（名称仅作展示），目的地{plan.destination or '未设置'}，结构化天数={len(plan.day_windows)}天（以此为准），人数{party}，同行关系{plan.travel_mates or '未确认'}，"
        f"画板实际有{len(active)}个节点；画板结构={'已有顺序和连线' if _has_ordered_itinerary(plan.plan_id) else '无序卡片集合'}；"
        f"待确认局部建议={'有' if modifications.pending(plan.plan_id) else '无'}；"
        f"待确认整份预览={'有' if pending_preview else '无'}。当前版本={itinerary_versions.next_version(plan.plan_id) - 1}；{restore_text}。"
        f"住宿基地={stops or '未明确'}。每日覆盖={'；'.join(days)}。"
        f"原始首尾日要求={requirements or '未明确'}。首尾日实际差异={difference_text}。"
        f"住宿明细={lodging or '无'}。当前卡片与事实={card_details or '无'}。缺失槽位={missing or '无'}。"
        f"当前实际连线={metrics['distance_km']}公里/{metrics['duration_min']}分钟。"
        f"总预算={plan.budget_amount or '未设置'}，品质要求={plan.quality_preferences}。"
        f"上一轮已分类动作={action.details if action else '无'}。" + failure_text
    )


def _preview_card_out(card: storage.Card, row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **_card_out(card), "interest_data": row.get("interest_data") or {},
        "source_card_id": row.get("_source_card_id"),
    }


def _summary_text(intent: Intent, cards: List[storage.Card], routes: List[storage.RouteCard], plan_name: str,
                  report: Optional[Dict[str, Any]] = None, plan: Optional[storage.Plan] = None) -> str:
    """Code-generated summary: numbers come only from DB values (防幻觉 #4)."""
    if not cards:
        return "这轮没有生成新的卡片。"
    by_day: Dict[int, List[storage.Card]] = {}
    for c in cards:
        by_day.setdefault(c.day or 0, []).append(c)
    lines = [f"行程摘要（计划名称：{plan_name}）：{len(cards)} 张卡片、{len(routes)} 条路线。"]
    if plan and plan.budget_policy:
        lines.append(budgeting.describe(plan, cards))
    elif intent.budget_amount:
        lines.append(f"已识别预算约 ¥{intent.budget_amount}，但尚未形成额度分配。")
    if intent.interests:
        lines.append("已按这些兴趣尝试筛选景点：" + "、".join(intent.interests))
    if intent.food_preferences:
        lines.append("饮食偏好：" + "、".join(intent.food_preferences))
    if report and report.get("base_stops"):
        lines.append("住宿基地：" + " → ".join(
            f"{stop['city']}（第{stop['start_day']}～{stop['end_day']}天）" for stop in report["base_stops"]))
    if plan:
        review = itinerary_quality.requirement_differences(plan, cards)
        if review["requirements"]:
            if review["differences"]:
                lines.append("首尾日要求与实际有差异：" + "；".join(review["differences"]))
            else:
                lines.append("首尾日要求已按实际卡片逐项执行：" + "；".join(review["requirements"]))
    hotels = [card for card in cards if card.type == "hotel"]
    if hotels:
        lines.append("连续住宿：" + "；".join(
            f"{card.title}（{card.city or '城市未知'}，第{card.day}～{(card.end_day or card.day + 1) - 1}天，{travel_bases.lodging_nights(card)}晚）"
            for card in hotels))
    failures = (report or {}).get("search_failures", [])
    if any(failure.get("fatal") for failure in failures):
        lines.append("部分必需地点搜索失败，本预览不能确认应用；请稍后重试，当前画板不会因此被覆盖。")
    elif failures:
        lines.append("部分关键词查询失败，已保留基础检索或缓存候选，并在预览质量检查中单独标记。")
    for day in sorted(by_day):
        names = " → ".join(c.title for c in sorted(by_day[day], key=lambda x: x.slot_index or 0))
        lines.append(f"第 {day} 天：{names}")
    if routes:
        total_min = sum(r.duration_min for r in routes)
        lines.append(f"路上合计约 {total_min} 分钟（{sum(r.distance_km for r in routes):.1f} 公里）。")
    if report and report.get("missing_slots"):
        lines.append("行程尚不完整，以下槽位没有合格候选：" + "；".join(
            f"第{item['day']}天{item['start']} {item['type']}" + (f"（{item['reason']}）" if item.get("reason") else "")
            for item in report["missing_slots"]) + "。没有静默跳过，请缩小目的地或补充候选。")
    for warning in (report or {}).get("warnings", []):
        lines.append("注意：" + warning)
    return "\n".join(lines)


async def _natural_fact_reply(user_text: str, facts: str, fallback: str, guidance: str) -> str:
    if not llm.llm_ready():
        return fallback
    prompt = (
        "你是自然、真诚的旅行规划对话助手。直接回应当前用户，不要套固定模板，不要重复说教。"
        "所有行程、预算、偏好和画板事实只能来自提供的事实，不得新增商户、价格、星级或执行结果。"
        "语言可以组织，但不能改变事实，也不能声称已经执行没有发生的写入。"
        + guidance
        + "\n程序核对的事实：\n" + facts
    )
    try:
        raw = await llm.chat([
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text},
        ], temperature=0.6, max_tokens=700)
        text = llm.strip_think(raw).strip()
        return text or fallback
    except Exception:
        return fallback


async def _natural_intake_tone(user_text: str) -> str:
    if not llm.llm_ready():
        return ""
    try:
        raw = await llm.chat([
            {"role": "system", "content": (
                "你是旅行需求确认对话助手。只写一段不超过80字的自然回应，先理解用户情绪。"
                "不要输出数字、金额、列表或问题，不要总结需求，不要声称已更正或已生成。"
            )},
            {"role": "user", "content": user_text},
        ], temperature=0.5, max_tokens=140)
        text = llm.strip_think(raw).strip()
        if not text or len(text) > 240 or re.search(r"\d|[？?]|已更正|已生成|已创建", text):
            return ""
        return text
    except Exception:
        return ""


async def handle_message(plan: storage.Plan, conv: storage.Conversation, user_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    """Main chat pipeline. Yields {"event": name, "data": payload} dicts."""
    if conv.title == "新对话":
        conv = storage.rename_conversation(conv.conversation_id, user_text) or conv
    user_msg = storage.add_message(conv.conversation_id, "user", user_text)
    retriever.index("message", user_msg.message_id, plan.plan_id, f"用户说：{user_text}", {"role": "user"})

    history = _short_history(conv.conversation_id)
    pending_preview = _pending_preview_message(conv.conversation_id) if planning_intake.is_confirmation(user_text) else None
    if pending_preview:
        decision = conversation_actions.ActionDecision("apply_preview", "用户确认应用当前真实预览")
        storage.record_action(plan.plan_id, conv.conversation_id, decision.action, decision.reason,
                              user_message_id=user_msg.message_id, intent=Intent().model_dump())
        yield {"event": "meta", "data": {"intent": Intent().model_dump(), "action": decision.action,
                "action_reason": decision.reason, "recall": []}}
        yield {"event": "stage", "data": {"stage": "apply", "text": "正在复核并应用已生成的预览…"}}
        try:
            applied = itinerary_versions.apply(plan.plan_id, pending_preview.message_id)
        except ValueError as exc:
            text = f"预览没有应用：{exc}本轮没有修改画板或计划。"
            msg = storage.add_message(conv.conversation_id, "assistant", {
                "text": text, "action": "apply_preview", "apply_error": str(exc),
            })
            for tok in _stream_tokens(text):
                yield {"event": "token", "data": tok}
            yield {"event": "done", "data": {"message_id": msg.message_id}}
            return
        text = (f"已确认并应用预览：画板现有 {len(applied['canvas']['nodes'])} 个节点，"
                f"保存 {len(applied['routes'])} 条路线。原预览已标记为已应用，不会重复写入。")
        msg = storage.add_message(conv.conversation_id, "assistant", {
            "text": text, "action": "apply_preview", "applied_preview_id": pending_preview.message_id,
        })
        yield {"event": "cards", "data": applied["cards"]}
        yield {"event": "routes", "data": applied["routes"]}
        yield {"event": "canvas", "data": applied["canvas"]}
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return
    recalled = retriever.query(user_text, plan_id=plan.plan_id, k=4)
    context = retriever.format_context(recalled)

    intent = await parse_intent(user_text, history)
    regex_base = _regex_intent(user_text)
    current_model_data = intent_provenance.sanitize_model_data(user_text, regex_base, intent.model_dump())
    intent = intent_provenance.with_provenance(user_text, intent, regex_base, current_model_data)
    has_itinerary = bool(storage.get_canvas(plan.plan_id)["nodes"])
    feedback = await deepseek_decisions.analyze_feedback(
        user_text, history, _active_cards(plan.plan_id),
    ) if has_itinerary else deepseek_decisions.FeedbackAnalysis()
    if feedback.available:
        positive_interests = list(dict.fromkeys(
            item["label"] for item in feedback.interest_updates if item["direction"] > 0
        ))
        explicit_fields = [field for field in (intent.explicit_fields or []) if field != "interests"]
        if positive_interests:
            explicit_fields.append("interests")
        action_hint = "chat" if feedback.read_only else feedback.action_hint or intent.action_hint
        intent = intent.model_copy(update={
            "interests": positive_interests, "explicit_fields": explicit_fields,
            "action_hint": action_hint,
            "preference_feedback": preferences.validated_feedback(
                user_text, [*intent.preference_feedback, *feedback.preference_feedback],
            ),
        })
        plan = budgeting.apply_interest_feedback(plan, feedback.interest_updates)
    preference_changes = preferences.record_statement(plan.plan_id, user_msg.message_id,
        conv.conversation_id, user_text, intent.preference_feedback)

    failed_generation = _latest_generation_failure(plan.plan_id, conv.conversation_id)
    intake_state = dict(conv.intake_state or {})
    decision = conversation_actions.classify(
        user_text, intent, has_itinerary, len(plan.day_windows),
        has_failed_generation=bool(failed_generation),
    )
    continuing_failed_generation = (
        bool(failed_generation) and decision.action == "generate"
        and decision.reason == "用户明确要求继续修复最近失败试排，沿用已确认需求"
        and intake_state.get("status") == "confirmed"
    )
    requirements_text = user_text
    pending_compose = intake_state.get("pending_compose") or {}
    if pending_compose.get("text") and decision.action == "chat" and (
        planning_intake.is_confirmation(user_text) or re.search(r"检索|搜索|找|顺路|串|排序|餐厅", user_text)
    ):
        decision = conversation_actions.ActionDecision("compose_day", "继续此前未完成的组合编排", ("meal",), (1,))
        requirements_text = pending_compose["text"] + "\n" + user_text
    if continuing_failed_generation:
        requirements_text = "\n".join(intake_state.get("user_texts") or [user_text])
        intent = planning_intake.confirmed_intent(intake_state, intent, plan)
    needs_intake = intake_state.get("status") == "pending" or (
        decision.action == "generate" and not has_itinerary and intake_state.get("status") != "confirmed")
    if needs_intake:
        awaiting_confirmation = bool(
            intake_state.get("awaiting_confirmation")
            or (intake_state.get("status") == "pending" and intake_state.get("user_texts"))
        )
        analysis = await intake_semantics.analyze(user_text, intake_state, history)
        intent = analysis.intent
        if "activity_ratio" in analysis.default_fields and intent.activity_ratio is not None:
            intent = intent.model_copy(update={"activity_ratio_source": "assistant_default"})
        intake_new_fields = set(intent.explicit_fields or [])
        intent, field_sources = planning_intake.merge_with_sources(intake_state, intent, plan)
        for field in analysis.default_fields:
            if field in field_sources:
                field_sources[field] = {**field_sources[field], "source": "assistant_default"}
        working_state = {**intake_state, "field_sources": field_sources}
        if analysis.pending_choices is not None:
            working_state["pending_choices"] = analysis.pending_choices
        intent, working_state = planning_intake.apply_budget_candidates(
            intent, working_state, analysis.budget_candidates)
        current_fields = set(intake_new_fields) | {
            "budget_amount" for candidate in analysis.budget_candidates
            if candidate["relation"] not in {"dispute", "unclear"}
        }
        intake_state = planning_intake.pending_state(
            working_state, intent, user_text, working_state.get("field_sources"), current_fields)
        intake_state["semantic_source"] = "deepseek" if analysis.available else "unavailable"
        can_generate = analysis.available and planning_intake.can_generate(intent, intake_state)
        global_confirmation = analysis.confirmation in {"confirm", "accept_defaults"} and (
            not analysis.confirmation_scope or analysis.confirmation_scope == "all"
        )
        confirmed = awaiting_confirmation and global_confirmation and can_generate
        if not confirmed:
            reason = analysis.error or (
                "预算冲突未解决，禁止生成行程" if intake_state.get("budget_conflict")
                else "需求仍待确认或补充，禁止写入行程"
            )
            decision = conversation_actions.ActionDecision("intake", reason)
            storage.save_intake_state(conv.conversation_id, intake_state)
            conv.intake_state = intake_state
        else:
            intake_state = planning_intake.confirm_state(intake_state, intent)
            storage.save_intake_state(conv.conversation_id, intake_state)
            conv.intake_state = intake_state
            requirements_text = "\n".join(intake_state.get("user_texts") or [user_text])
            decision = conversation_actions.ActionDecision("generate", "用户已明确确认需求，可以生成行程")
    previous_action = storage.latest_action(plan.plan_id)
    storage.record_action(plan.plan_id, conv.conversation_id, decision.action, decision.reason,
                          user_message_id=user_msg.message_id, intent=intent.model_dump())
    yield {"event": "meta", "data": {"intent": intent.model_dump(), "action": decision.action,
            "action_reason": decision.reason, "recall": [r["text"][:80] for r in recalled]}}

    if decision.action == "intake":
        fallback = planning_intake.conversational_fallback(user_text, intent, intake_state)
        facts = planning_intake.reply(intent, intake_state)
        if analysis.error:
            text = analysis.error + "；本轮没有新增或修改需求，也未生成行程。\n" + facts
        else:
            tone = await _natural_intake_tone(user_text)
            if intake_new_fields or analysis.budget_candidates or intake_state.get("budget_conflict"):
                text = (tone + "\n" if tone else "") + facts
            else:
                text = tone or fallback
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        msg = storage.add_message(conv.conversation_id, "assistant", {
            "text": text, "action": "intake", "intake_status": "pending", "intake_actions": True,
            "intake_can_generate": can_generate, "intake_block_reason": decision.reason})
        yield {"event": "intake", "data": {
            "status": "pending", "active": True, "can_generate": can_generate,
            "block_reason": decision.reason,
        }}
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    # 记忆偏好（如"不吃香菜"）也存为 preference，跨计划可检索
    if intent.food_preferences:
        retriever.index("preference", f"pref_{user_msg.message_id}", plan.plan_id,
                        f"用户饮食偏好：{'、'.join(intent.food_preferences)}")

    if decision.action == "adjust_budget":
        plan = budgeting.save_requirements(plan, intent, requirements_text)
        facts = budgeting.describe(plan, _active_cards(plan.plan_id))
        fallback = facts + "预算和筛选标准已保存，画板没有改变。若要换酒店或餐厅，请明确说“重筛吃住”；我会先给替换预览，确认后才更新。"
        text = await _natural_fact_reply(
            user_text, facts, fallback,
            "只保存了预算或偏好，画板没有改变。先回应用户对价格或对话方式的反馈，再简洁说明新偏好；"
            "总额分类额度不是每餐目标，商户价格与星级未知时不得承诺。",
        )
        if "画板" not in text or "没有" not in text:
            text += "\n本次只保存预算和筛选标准，画板没有改变。"
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        msg = storage.add_message(conv.conversation_id, "assistant", {"text": text, "action": decision.action})
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if decision.action == "remove":
        text = "删除需要指定画板中的卡片，可用卡片右上角红叉移除；本次没有改动其他卡片或路线。"
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        msg = storage.add_message(conv.conversation_id, "assistant", {"text": text, "action": decision.action})
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if decision.action == "add":
        from . import modifications
        proposed, text = await modifications.propose(plan, user_text)
        content = {"text": text}
        if proposed:
            card, proposal = proposed
            content.update({"card_ids": [card.card_id], "proposal": proposal, "modification": True})
            yield {"event": "cards", "data": [_card_out(card)]}
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        msg = storage.add_message(conv.conversation_id, "assistant", content)
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if decision.action == "restore":
        source = itinerary_versions.latest_restorable(plan.plan_id, decision.target_days)
        if source is None:
            text = "没有找到包含对应日期的可恢复历史版本，当前画板没有改变。"
            msg = storage.add_message(conv.conversation_id, "assistant", {"text": text, "action": "restore"})
        else:
            msg, preview = itinerary_versions.propose_restore(
                plan.plan_id, source.message_id, decision.target_days)
            text = msg.content["text"]
            yield {"event": "preview", "data": preview}
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if decision.action == "compose_day":
        async for event in _handle_compose_day(
            plan, conv, decision, requirements_text, intake_state,
        ):
            yield event
        return

    if decision.action in {"generate", "optimize_route", "refine", "repair"} and (intent.destination or plan.destination):
        base_plan = plan
        plan = budgeting.save_requirements(base_plan, intent, requirements_text, persist=not has_itinerary)
        explicit = set(intent.explicit_fields or [])
        destination = intent.destination if "destination" in explicit else plan.destination
        days = (len(base_plan.day_windows) if has_itinerary and decision.action != "generate"
                else intent.days if "days" in explicit and intent.days else len(plan.day_windows) or 2)
        mates = intent.travel_mates if "travel_mates" in explicit else plan.travel_mates
        day_windows = plan.day_windows[:days] if len(plan.day_windows) >= days else _expand_windows(plan.day_windows, days)
        day_windows = planning_rules.apply_day_constraints(day_windows, requirements_text, days)
        plan_patch = {}
        if has_itinerary:
            for key in ("budget_amount", "party_size", "quality_preferences", "budget_policy"):
                if getattr(plan, key) != getattr(base_plan, key):
                    plan_patch[key] = getattr(plan, key)
        if "destination" in explicit and intent.destination and intent.destination != plan.destination:
            plan_patch["destination"] = intent.destination
        if "budget_level" in explicit and intent.budget_level and intent.budget_level != plan.budget_level:
            plan_patch["budget_level"] = intent.budget_level
        if "transit_preference" in explicit and intent.transit_preference and intent.transit_preference != plan.transit_preference:
            plan_patch["transit_preference"] = intent.transit_preference
        if mates != plan.travel_mates:
            plan_patch["travel_mates"] = mates
        if day_windows != plan.day_windows:
            plan_patch["day_windows"] = day_windows
        if plan_patch and not has_itinerary:
            storage.update_plan(plan.plan_id, plan_patch)
            for key, value in plan_patch.items():
                setattr(plan, key, value)

        base_skeleton = planner.build_skeleton(days, day_windows, mates)
        skeleton = await planner.llm_skeleton(base_skeleton, mates, intent.food_preferences, day_windows)

        transit = (intent.transit_preference if "transit_preference" in explicit else plan.transit_preference) or "auto"
        current_cards = _active_cards(plan.plan_id)
        stops = travel_bases.resolve_stops(plan, days, requirements_text, current_cards, destination)
        if stops and stops != plan.base_stops:
            plan_patch["base_stops"] = stops
            if not has_itinerary:
                storage.update_plan(plan.plan_id, {"base_stops": stops})
                plan.base_stops = stops
        excluded = _current_exclusions(plan.plan_id, user_text, decision.target_types) if decision.exclude_current else []
        target_card_ids = None
        scope = None
        if decision.action in {"refine", "repair"}:
            target_card_ids = set()
            if decision.action == "refine" or decision.exclude_current:
                target_card_ids = {
                    card.card_id for card in current_cards
                    if conversation_actions.card_matches_scope(
                        card, decision.target_types, decision.target_days)
                }
            if decision.action == "repair":
                rejected = [
                    card for card in current_cards
                    if card.type == "hotel"
                    and (not decision.target_days or (card.day or 1) in decision.target_days)
                    and travel_bases.lodging_excluded({"title": card.title}, plan.quality_preferences)
                ]
                target_card_ids.update(card.card_id for card in rejected)
                excluded = list(dict.fromkeys([*excluded, *_poi_ids_for_cards(rejected)]))
        if decision.action in {"refine", "repair", "optimize_route"}:
            preserve_ids = conversation_actions.preserve_card_ids(current_cards, decision, target_card_ids)
            preserved_by_id = {card.card_id: card.title for card in current_cards}
            scope = {
                "action": decision.action,
                "target_types": list(decision.target_types),
                "target_days": list(decision.target_days),
                "days_before": len(base_plan.day_windows),
                "preserve_cards": [
                    {"card_id": card_id, "title": preserved_by_id[card_id]} for card_id in preserve_ids
                ],
            }
        candidate_pool = None
        candidate_selection = None
        candidate_meta = {}
        scheduler_meta = {}
        if decision.action == "generate":
            targets = candidates.target_counts(skeleton)
            yield {"event": "stage", "data": {"stage": "search", "counts": targets,
                "text": f"正在搜索 {destination}：景点约 {targets.get('attraction', 0)} 个、"
                        f"餐厅约 {targets.get('meal', 0)} 家、住宿约 {targets.get('hotel', 0)} 家…"}}
            gathered = await candidates.gather(
                destination, skeleton, budget_level=intent.budget_level or plan.budget_level,
                interests=intent.interests, food_preferences=intent.food_preferences,
                requirements=plan.quality_preferences, plan_id=plan.plan_id)
            candidate_pool, candidate_meta = gathered["candidates"], gathered["meta"]
            yield {"event": "stage", "data": {"stage": "searched", "counts": candidate_meta["counts"],
                "text": "已搜到 " + candidates.summary_text(candidate_meta) + "，交给模型排程…"}}
            scheduled = await scheduler.schedule(
                skeleton, candidate_pool, destination=destination, days=days,
                mates_label=mates or "未确认", budget_label=intent.budget_level or plan.budget_level,
                transit_label=transit, interests=intent.interests,
                food_preferences=intent.food_preferences, day_windows=day_windows,
                requirements=plan.quality_preferences)
            candidate_selection, scheduler_meta = scheduled["selection"], scheduled["meta"]
            yield {"event": "stage", "data": {"stage": "scheduled", "counts": candidate_meta["counts"],
                "text": f"模型给出 {scheduler_meta['from_model']} 个候选编号，正在逐槽校验和补位…"}}
        cards, routes, report = await assembler.build_itinerary(
            plan.plan_id, skeleton, destination,
            budget=intent.budget_level or plan.budget_level, transit_mode=transit,
            food_preferences=intent.food_preferences or (plan.quality_preferences.get("food_preferences", []) if plan.quality_preferences else []),
            interests=intent.interests or plan.quality_preferences.get("interests", []), requirements=plan.quality_preferences,
            exclude_poi_ids=excluded, route_optimize=decision.action == "optimize_route",
            persist=False, details=True, base_stops=stops,
            existing_cards=current_cards if decision.action != "generate" else [],
            target_types=decision.target_types, target_days=decision.target_days, target_card_ids=target_card_ids,
            pool=candidate_pool, selection=candidate_selection,
        )
        report["candidate_meta"] = candidate_meta
        report["scheduler_meta"] = scheduler_meta
        report.setdefault("search_failures", []).extend(candidate_meta.get("failures", []))
        if report.get("base_stops") and report["base_stops"] != plan.base_stops:
            plan_patch["base_stops"] = report["base_stops"]
            if not has_itinerary:
                storage.update_plan(plan.plan_id, {"base_stops": report["base_stops"]})
                plan.base_stops = report["base_stops"]

        stops = list(report.get("base_stops") or stops)
        summary_plan = plan.model_copy(update=plan_patch) if plan_patch else plan
        text = _summary_text(intent, cards, routes, plan.name, report=report, plan=summary_plan)
        from . import modifications
        preview_cards = [_preview_card_out(card, row) for card, row in zip(cards, report["rows"])]
        preview_routes = [_route_out(route) for route in routes]
        version = itinerary_versions.next_version(plan.plan_id)
        diff = itinerary_versions.change_summary(plan.plan_id, preview_cards)
        quality = itinerary_quality.evaluate(
            summary_plan, cards, routes, report.get("search_failures", []),
            scope=scope, preview_cards=preview_cards,
        )
        quality = await deepseek_decisions.review_itinerary(
            summary_plan, cards, quality, requirements_text,
        )
        attempts = 1
        repair_history = []
        if decision.action == "generate" and candidate_pool is not None:
            candidates.reindex(candidate_pool)
            candidate_meta["counts"] = {kind: len(rows) for kind, rows in candidate_pool.items()}
            candidate_meta["base_top_ups"] = report.get("top_ups") or []
        while decision.action == "generate" and not quality["can_apply"] and attempts < 3:
            extended = await candidates.extend_missing_meals(
                skeleton, report.get("missing_slots") or [], report.get("rows") or [], candidate_pool,
                requirements=plan.quality_preferences, base_stops=report.get("base_stops") or stops,
                preference_queries=(quality.get("preference_queries") or {}).get("meal")
                or plan.quality_preferences.get("food_preferences") or intent.food_preferences,
                exclude_poi_ids=excluded,
                previous_queries=[query for repair in repair_history for query in repair.get("queries") or []],
            )
            preference_queries = quality.get("preference_queries") or {}
            needs_preference_repair = bool(preference_queries) or any(
                "品牌和星级" in reason or "没有任何游乐" in reason or "DeepSeek 偏好复核" in reason
                for reason in quality.get("reasons") or []
            )
            if needs_preference_repair and not preference_queries:
                planned, _ = await candidates.query_plan(
                    destination, candidates.target_counts(skeleton), plan.quality_preferences,
                    intent.interests, intent.food_preferences,
                )
                preference_queries = {
                    kind: values[1:] for kind, values in planned.items() if kind in {"attraction", "hotel"}
                }
            preference_extended = {"added": 0, "queries": [], "failures": []}
            if needs_preference_repair:
                preference_extended = await candidates.extend_preference_candidates(
                    candidate_pool, report.get("base_stops") or stops, preference_queries,
                    exclude_poi_ids=excluded,
                    previous_queries=[query for repair in repair_history for query in repair.get("queries") or []],
                )
            extended = {
                "added": extended["added"] + preference_extended["added"],
                "queries": [*(extended.get("queries") or []), *(preference_extended.get("queries") or [])],
                "failures": [*(extended.get("failures") or []), *(preference_extended.get("failures") or [])],
                "meal_added": extended["added"], "preference_added": preference_extended["added"],
            }
            repair_history.append(extended)
            candidate_meta.setdefault("failures", []).extend(extended.get("failures") or [])
            if not extended["added"]:
                break
            attempts += 1
            candidate_meta["counts"] = {kind: len(rows) for kind, rows in candidate_pool.items()}
            yield {"event": "stage", "data": {"stage": "repair", "counts": candidate_meta["counts"],
                "text": f"已补充 {extended['added']} 个餐饮或偏好候选，正在进行第 {attempts} 轮排程和质量复检…"}}
            scheduled = await scheduler.schedule(
                skeleton, candidate_pool, destination=destination, days=days,
                mates_label=mates or "未确认", budget_label=intent.budget_level or plan.budget_level,
                transit_label=transit, interests=intent.interests,
                food_preferences=intent.food_preferences, day_windows=day_windows,
                requirements=plan.quality_preferences)
            candidate_selection, scheduler_meta = scheduled["selection"], scheduled["meta"]
            cards, routes, report = await assembler.build_itinerary(
                plan.plan_id, skeleton, destination,
                budget=intent.budget_level or plan.budget_level, transit_mode=transit,
                food_preferences=intent.food_preferences or (plan.quality_preferences.get("food_preferences", []) if plan.quality_preferences else []),
                interests=intent.interests or plan.quality_preferences.get("interests", []), requirements=plan.quality_preferences,
                exclude_poi_ids=excluded, route_optimize=False,
                persist=False, details=True, base_stops=stops,
                existing_cards=[], target_types=decision.target_types, target_days=decision.target_days,
                target_card_ids=target_card_ids, pool=candidate_pool, selection=candidate_selection,
            )
            candidates.reindex(candidate_pool)
            candidate_meta["counts"] = {kind: len(rows) for kind, rows in candidate_pool.items()}
            report["candidate_meta"] = candidate_meta
            report["scheduler_meta"] = scheduler_meta
            report.setdefault("search_failures", []).extend(candidate_meta.get("failures", []))
            if report.get("base_stops") and report["base_stops"] != plan.base_stops:
                plan_patch["base_stops"] = report["base_stops"]
                if not has_itinerary:
                    storage.update_plan(plan.plan_id, {"base_stops": report["base_stops"]})
                    plan.base_stops = report["base_stops"]
            stops = list(report.get("base_stops") or stops)
            summary_plan = plan.model_copy(update=plan_patch) if plan_patch else plan
            text = _summary_text(intent, cards, routes, plan.name, report=report, plan=summary_plan)
            preview_cards = [_preview_card_out(card, row) for card, row in zip(cards, report["rows"])]
            preview_routes = [_route_out(route) for route in routes]
            diff = itinerary_versions.change_summary(plan.plan_id, preview_cards)
            quality = itinerary_quality.evaluate(
                summary_plan, cards, routes, report.get("search_failures", []),
                scope=scope, preview_cards=preview_cards,
            )
            quality = await deepseek_decisions.review_itinerary(
                summary_plan, cards, quality, requirements_text,
            )
        candidate_meta["attempts"] = attempts
        candidate_meta["repairs"] = repair_history
        changes = "；".join(f"{label}：{'、'.join(diff[key]) or '无'}"
                            for key, label in (("keep", "保留"), ("add", "新增"), ("remove", "移除/替换")))
        comparison = (f"质量对比：缺失 {quality['old']['missing']}→{quality['new']['missing']}，"
                      f"距离 {quality['old']['distance_km']}→{quality['new']['distance_km']} 公里，"
                      f"交通 {quality['old']['duration_min']}→{quality['new']['duration_min']} 分钟。")
        if not quality["can_apply"]:
            missing_slots = report.get("missing_slots") or []
            repair_queries = [query for repair in repair_history for query in repair.get("queries") or []]
            options = ["重新检索并修复"]
            if any(item.get("type") == "meal" for item in missing_slots):
                options.append("明确授权调整餐饮距离或指定餐厅")
            if destination in travel_bases._BROAD_DESTINATIONS:
                options.append("明确选择具体城市")
            failure = {
                "quality": quality, "missing_slots": missing_slots, "attempts": attempts,
                "repairs": repair_history, "base_top_ups": candidate_meta.get("base_top_ups") or [],
                "action": decision.action, "scope": scope, "plan_patch": plan_patch,
                "search_failures": report.get("search_failures") or [], "options": options,
            }
            reason_text = "；".join(quality["reasons"]) or "当前候选仍不足以满足约束"
            text = f"后台已完成 {attempts} 轮试排"
            if repair_queries:
                text += f"，并进行了 {len(repair_queries)} 次定向补搜"
            text += "，但仍未通过质量检查。\n当前阻塞：" + reason_text + "。"
            if missing_slots:
                kind_labels = {"meal": "餐饮", "attraction": "景点", "hotel": "住宿"}
                labels = [
                    f"第{item['day']}天{item.get('start', '')}{kind_labels.get(item.get('type'), item.get('type'))}"
                    for item in missing_slots
                ]
                text += "\n仍需补齐：" + "、".join(labels) + "。"
            text += (
                "\n因此没有展示半成品，也没有创建卡片、路线或画板节点。" if not has_itinerary else
                "\n因此没有展示半成品，当前画板和计划配置均未改变。"
            )
            text += "\n你可以" + "、".join(options) + "；我不会擅自放宽城市、距离或首尾日约束。"
            msg = storage.add_message(conv.conversation_id, "assistant", {
                "text": text, "action": decision.action, "version": version,
                "generation_failure": failure,
            })
            itinerary_versions.supersede_previews(plan.plan_id, msg.message_id)
            for tok in _stream_tokens(text):
                yield {"event": "token", "data": tok}
            yield {"event": "done", "data": {"message_id": msg.message_id}}
            return

        if has_itinerary:
            prefix = "以下是行程预览，尚未改变当前画板。确认后才会替换并归档不再使用的旧卡。"
            text = prefix + "\n" + comparison + "\n" + changes + "\n" + text
            content = {"text": text, "action": decision.action, "version": version,
                       "itinerary_preview": {"base": modifications.signature(storage.get_canvas(plan.plan_id)),
                                             "plan_base": itinerary_versions.plan_signature(base_plan), "plan_patch": plan_patch,
                                             "diff": diff, "quality": quality, "scope": scope, "search_failures": report.get("search_failures", []),
                                             "missing_slots": report.get("missing_slots") or [], "attempts": attempts,
                                             "repairs": repair_history, "cards": preview_cards, "routes": preview_routes}}
            msg = storage.add_message(conv.conversation_id, "assistant", content)
            itinerary_versions.supersede_previews(plan.plan_id, msg.message_id)
            yield {"event": "preview", "data": {"message_id": msg.message_id, "cards": preview_cards,
                    "routes": preview_routes, "version": version, "diff": diff, "quality": quality}}
            for tok in _stream_tokens(text):
                yield {"event": "token", "data": tok}
            yield {"event": "done", "data": {"message_id": msg.message_id}}
            return

        content = {"text": text, "action": decision.action, "version": version,
                   "itinerary_preview": {"base": modifications.signature(storage.get_canvas(plan.plan_id)),
                                         "plan_base": itinerary_versions.plan_signature(storage.get_plan(plan.plan_id)),
                                         "plan_patch": {}, "diff": diff, "quality": quality,
                                         "scope": scope, "search_failures": report.get("search_failures", []),
                                         "missing_slots": report.get("missing_slots") or [], "attempts": attempts,
                                         "repairs": repair_history, "cards": preview_cards, "routes": preview_routes}}
        msg = storage.add_message(conv.conversation_id, "assistant", content)
        itinerary_versions.supersede_previews(plan.plan_id, msg.message_id)
        applied = itinerary_versions.apply(plan.plan_id, msg.message_id)
        yield {"event": "cards", "data": applied["cards"]}
        yield {"event": "routes", "data": applied["routes"]}
        yield {"event": "canvas", "data": applied["canvas"]}
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        retriever.index("message", msg.message_id, plan.plan_id, f"助手说：{text[:200]}", {"role": "assistant"})
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if intent.asks_advice:
        suggestions, facts = await build_suggestions(plan.plan_id)
        yield {"event": "suggestions", "data": suggestions}
        text = "我基于画板上每个节点的停留时长和已连接路线耗时做了体检，建议见上方卡片。"
        if facts:
            text += f"（{facts}）"
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        msg = storage.add_message(conv.conversation_id, "assistant",
                                  {"text": text, "suggestions": suggestions})
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    if preference_changes and not feedback.available:
        text = "已更新本计划偏好：" + "、".join(
            f"{interests.LABELS[tag]}（{'优先' if value > 0 else '降低优先级' if value < 0 else '清除好恶判断'}）"
            for tag, value in preference_changes.items()) + "。下次生成行程时用于候选排序；现有行程保持不变。"
        yield {"event": "token", "data": text}
        msg = storage.add_message(conv.conversation_id, "assistant", {"text": text})
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    # plain chat with RAG context, streamed
    chat_context = ("本轮只是普通聊天，没有执行地点检索、生成预览或修改画板；不得声称这些动作正在或已经发生。\n"
                    + _plan_state(plan, previous_action) + ("\n" + context if context else ""))
    if feedback.response_focus:
        chat_context += "\n本轮反馈分析的回应重点（不是新增事实）：" + feedback.response_focus
    messages = _chat_fallback_prompt(user_text, chat_context, history)
    full = []
    try:
        if llm.llm_ready():
            async for delta in llm.chat_stream(messages, temperature=0.7, max_tokens=800):
                full.append(delta)
                yield {"event": "token", "data": delta}
        else:
            raise llm.LLMUnavailableError("mock")
    except Exception:
        text = llm.MockLLM.chat(messages, 0.7)
        for tok in _stream_tokens(text):
            full.append(tok)
            yield {"event": "token", "data": tok}
    answer = llm.strip_think("".join(full))
    if conversation_actions.has_unbacked_execution_claim(answer):
        answer = ("本轮没有执行地点检索，也没有生成预览或修改画板。请直接说明要保留的景点、需要补的餐次和往返地点；"
                  "满足组合编排条件时，系统会先给出真实预览，只有确认后才会写入。")
    msg = storage.add_message(conv.conversation_id, "assistant", {"text": answer})
    retriever.index("message", msg.message_id, plan.plan_id, f"助手说：{answer[:200]}", {"role": "assistant"})
    yield {"event": "done", "data": {"message_id": msg.message_id}}


async def _handle_compose_day(plan: storage.Plan, conv: storage.Conversation,
                              decision: conversation_actions.ActionDecision, requirements_text: str,
                              intake_state: Dict[str, Any]) -> AsyncGenerator[Dict[str, Any], None]:
    from . import modifications

    base_plan = plan
    current_cards = _active_cards(plan.plan_id)
    yield {"event": "stage", "data": {"stage": "compose", "text": "正在核验往返地点、比较三个景点的顺序并检索两餐…"}}
    try:
        composed = await day_composer.compose_day(plan, requirements_text, current_cards)
    except day_composer.ComposeError as exc:
        pending_state = {**intake_state, "pending_compose": {"text": requirements_text}}
        storage.save_intake_state(conv.conversation_id, pending_state)
        conv.intake_state = pending_state
        text = f"无法生成组合预览：{exc}。本轮没有新增卡片、路线或画板节点，也没有修改计划。"
        msg = storage.add_message(conv.conversation_id, "assistant", {
            "text": text, "action": decision.action, "compose_pending": True,
        })
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    cards, routes, report = composed["cards"], composed["routes"], composed["report"]
    scope = report["scope"]
    preview_cards = [_preview_card_out(card, row) for card, row in zip(cards, report["rows"])]
    anchor = report["anchor"]
    preview_cards.append({
        **_card_out(anchor), "is_anchor": True, "interest_data": report["anchor_interest"],
        "source_card_id": None,
    })
    preview_routes = [_route_out(route) for route in routes]
    summary_plan = base_plan.model_copy(update=report["plan_patch"])
    quality = itinerary_quality.evaluate(
        summary_plan, cards, routes, report.get("search_failures", []),
        scope=scope, preview_cards=preview_cards,
    )
    quality["timing"] = report["timing"]
    version = itinerary_versions.next_version(plan.plan_id)
    if not quality["can_apply"]:
        pending_state = {**intake_state, "pending_compose": {"text": requirements_text}}
        storage.save_intake_state(conv.conversation_id, pending_state)
        conv.intake_state = pending_state
        reason_text = "；".join(quality["reasons"]) or "当前候选不满足组合约束"
        text = ("已完成车站、餐厅和 6 段路线核验，但未通过组合质量检查。\n当前阻塞：" + reason_text
                + "。因此没有展示半成品，当前画板和计划配置均未改变。")
        msg = storage.add_message(conv.conversation_id, "assistant", {
            "text": text, "action": decision.action, "version": version,
            "generation_failure": {
                "quality": quality, "missing_slots": report.get("missing_slots") or [],
                "attempts": 1, "repairs": [], "action": decision.action, "scope": scope,
                "plan_patch": report["plan_patch"], "search_failures": report.get("search_failures") or [],
                "options": ["缩短景点停留或延长时间窗", "指定近邻餐厅后重新检索"],
            },
        })
        itinerary_versions.supersede_previews(plan.plan_id, msg.message_id)
        for tok in _stream_tokens(text):
            yield {"event": "token", "data": tok}
        yield {"event": "done", "data": {"message_id": msg.message_id}}
        return

    pending_state = dict(intake_state)
    pending_state.pop("pending_compose", None)
    storage.save_intake_state(conv.conversation_id, pending_state)
    conv.intake_state = pending_state
    diff = itinerary_versions.change_summary(plan.plan_id, preview_cards)
    timing = report["timing"]
    ordered = sorted(cards, key=lambda card: card.slot_index or 0)
    sequence = " → ".join([report["anchor"].title, *(card.title for card in ordered), report["anchor"].title])
    text = ("已核验往返地点并生成真实一日游预览，尚未改变当前画板。\n" + sequence
            + f"\n共 3 个原景点、2 家餐厅和 6 段路线；停留 {timing['stay_minutes']} 分钟，"
              f"交通 {timing['travel_minutes']} 分钟，预计 {timing['end']} 返回。"
              "确认后才会更新画板，确认前不会新增或替换卡片。")
    preview = {
        "base": modifications.signature(storage.get_canvas(plan.plan_id)),
        "plan_base": itinerary_versions.plan_signature(base_plan), "plan_patch": report["plan_patch"],
        "diff": diff, "quality": quality, "scope": scope,
        "search_failures": report.get("search_failures") or [],
        "missing_slots": report.get("missing_slots") or [], "attempts": 1, "repairs": [],
        "cards": preview_cards, "routes": preview_routes,
        "compose": {"timing": timing, "order_alternatives": report["order_alternatives"]},
    }
    content = {"text": text, "action": decision.action, "version": version, "itinerary_preview": preview}
    msg = storage.add_message(conv.conversation_id, "assistant", content)
    itinerary_versions.supersede_previews(plan.plan_id, msg.message_id)
    yield {"event": "preview", "data": {
        "message_id": msg.message_id, "cards": preview_cards, "routes": preview_routes,
        "version": version, "diff": diff, "quality": quality, "compose": preview["compose"],
    }}
    for tok in _stream_tokens(text):
        yield {"event": "token", "data": tok}
    yield {"event": "done", "data": {"message_id": msg.message_id}}


def _stream_tokens(text: str, step: int = 8) -> List[str]:
    return [text[i:i + step] for i in range(0, len(text), step)]


def _expand_windows(existing: List[Dict], days: int) -> List[Dict]:
    base = existing[-1] if existing else {"day": 1, "start": "09:00", "end": "20:00"}
    return [{"day": d, "start": base.get("start", "09:00"), "end": base.get("end", "20:00")} for d in range(1, days + 1)]


# ------------------------------------------------------------ canvas mode A
def canvas_init(plan_id: str, latest_cards=None) -> Dict[str, Any]:
    """Layout all planned cards onto the canvas grouped by day and connect
    consecutive same-day cards with routes (design doc mode A)."""
    cards = latest_cards
    if cards is None:
        all_cards = storage.list_cards(plan_id)
        messages = [m for conv in storage.list_conversations(plan_id)
                    for m in storage.list_messages(conv.conversation_id)
                    if m.role == "assistant" and isinstance(m.content, dict)
                    and m.content.get("card_ids")]
        if messages:
            latest = max(messages, key=lambda m: m.created_at)
            ids = set(latest.content["card_ids"])
            if latest.content.get("modification"):
                cards = [c for c in all_cards if c.status == "planned" or c.card_id in ids]
                for c in cards:
                    if c.card_id in ids and c.status == "candidate":
                        storage.update_card(c.card_id, {"status": "planned"})
                        c.status = "planned"
            else:
                cards = [c for c in all_cards if c.card_id in ids]
        else:
            cards = [c for c in all_cards if c.status == "planned"]
    # Initialization is a full reset to the latest generated itinerary.
    nodes, edges = [], []
    by_day: Dict[int, List[storage.Card]] = {}
    for c in cards:
        by_day.setdefault(c.day or 1, []).append(c)
    for day in sorted(by_day):
        for i, c in enumerate(sorted(by_day[day], key=lambda c: c.slot_index or 0)):
            nodes.append({"node_id": storage.new_id("node"), "card_id": c.card_id,
                          "x": (day - 1) * 340.0 + 40, "y": i * 340.0 + 40,
                          "stay_minutes_override": None})

    # ensure edges between consecutive same-day cards (reuse existing routes)
    node_by_card = {n["card_id"]: n for n in nodes}
    existing_pairs = {(e["from_node_id"], e["to_node_id"]) for e in edges}
    by_day: Dict[int, List[storage.Card]] = {}
    for c in cards:
        by_day.setdefault(c.day or 1, []).append(c)
    for day in sorted(by_day):
        day_cards = sorted(by_day[day], key=lambda c: c.slot_index or 0)
        for a, b in zip(day_cards, day_cards[1:]):
            na, nb = node_by_card.get(a.card_id), node_by_card.get(b.card_id)
            if not na or not nb:
                continue
            if (na["node_id"], nb["node_id"]) in existing_pairs:
                continue
            plan = storage.get_plan(plan_id)
            mode = (plan.transit_preference if plan else None) or amap.recommended_mode({"lat": a.lat, "lng": a.lng}, {"lat": b.lat, "lng": b.lng})
            route = storage.find_route(plan_id, a.card_id, b.card_id, mode)
            if not route:
                route = _make_route_sync(plan_id, a, b, mode)
            if route:
                edges.append({"edge_id": storage.new_id("edge"), "from_node_id": na["node_id"],
                              "to_node_id": nb["node_id"], "route_id": route.route_id})
    return storage.save_canvas(plan_id, nodes, edges)


def _make_route_sync(plan_id: str, a: storage.Card, b: storage.Card, mode: str) -> Optional[storage.RouteCard]:
    """Sync wrapper for amap.compute_route inside canvas_init (fast mock path
    is sync-safe; real HTTP path is awaited in async contexts elsewhere)."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    try:
        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(asyncio.run, amap.compute_route({"title": a.title, "lat": a.lat, "lng": a.lng, "city": storage.get_plan(plan_id).destination},
                                                                {"title": b.title, "lat": b.lat, "lng": b.lng}, mode))
                info = fut.result(timeout=30)
        else:
            info = asyncio.run(amap.compute_route({"title": a.title, "lat": a.lat, "lng": a.lng, "city": storage.get_plan(plan_id).destination},
                                                  {"title": b.title, "lat": b.lat, "lng": b.lng}, mode))
    except Exception:
        return None
    return storage.create_route({
        "plan_id": plan_id, "from_card_id": a.card_id, "to_card_id": b.card_id,
        "from_name": a.title, "to_name": b.title, "mode": mode, "mode_user_confirmed": bool(storage.get_plan(plan_id).transit_preference),
        "distance_km": info.get("distance_km", 0), "duration_min": info.get("duration_min", 0),
        "map_image_local": info.get("map_image_local"), "steps_text": info.get("steps_text") or [],
        "source_urls": info.get("source_urls") or ["https://www.amap.com/"],
    })


# --------------------------------------------------------------- mode B
async def build_suggestions(plan_id: str) -> tuple:
    """Advice mode B: sum saved stay+route minutes by code, delegate
    no feasibility judgment to a language model."""
    canvas = storage.get_canvas(plan_id)
    if not canvas["nodes"]:
        return [], ""
    cards = {c.card_id: c for c in storage.list_cards(plan_id)}
    routes = {r.route_id: r for r in storage.list_routes(plan_id)}
    plan = storage.get_plan(plan_id)
    windows = {int(w.get("day", 1)): w for w in (plan.day_windows if plan else [])}
    groups = {}
    for node in canvas["nodes"]:
        card = cards.get(node["card_id"])
        if card:
            groups.setdefault(card.day or 1, []).append(node)
    suggestions, facts = [], []
    for day, nodes in sorted(groups.items()):
        ordered = order_day_nodes(nodes, canvas["edges"], cards)
        stay = sum(int(n.get("stay_minutes_override") or cards[n["card_id"]].stay_minutes) for n, _ in ordered)
        travel, missing, estimates = 0, 0, 0
        for i, (_, edge) in enumerate(ordered):
            if not i:
                continue
            route = routes.get(edge["route_id"]) if edge else None
            if route is None:
                missing += 1
            else:
                travel += int(route.duration_min)
                estimates += str(route.map_image_local or "").endswith(".svg")
        window = windows.get(day, {"start": "09:00", "end": "20:00"})
        cap = _minutes(window["end"]) - _minutes(window["start"])
        total = stay + travel
        facts.append(f"第{day}天：停留{stay}分钟+已连接交通{travel}分钟=已知{total}分钟，可用窗口{cap}分钟"
                     + (f"，缺少{missing}段交通" if missing else ""))
        if cap <= 0:
            suggestions.append({"severity": "warn", "text": f"第 {day} 天的时间窗无效，请把结束时间设置在开始时间之后。"})
        elif total > cap:
            suggestions.append({"severity": "high" if total-cap > 90 else "warn",
                "text": f"第 {day} 天已知总时长 {total} 分钟（停留 {stay} + 交通 {travel}），超过时间窗 {cap} 分钟的容量 {total-cap} 分钟。"})
        elif not missing:
            finish = _minutes(window["start"]) + total
            suggestions.append({"severity": "info", "text": f"第 {day} 天可放入时间窗：共 {total} 分钟 / 可用 {cap} 分钟，剩余 {cap-total} 分钟；预计 {finish//60:02d}:{finish%60:02d} 结束。"})
        if missing:
            suggestions.append({"severity": "warn", "text": f"第 {day} 天缺少 {missing} 段顺序路线；目前仅统计已知耗时，不能确认完整行程是否放得下。"})
        if estimates:
            suggestions.append({"severity": "warn", "text": f"第 {day} 天有 {estimates} 段路线使用估算耗时，出发前请核实交通时间。"})
    # Feasibility is arithmetic, not an LLM opinion; avoid contradictory warnings.
    return [Suggestion.model_validate(s).model_dump() for s in suggestions], "；".join(facts)


def _minutes(hm: str) -> int:
    h, m = str(hm).split(":")
    return int(h) * 60 + int(m)


# ------------------------------------------------------------- serializers
def _card_out(c: storage.Card) -> Dict[str, Any]:
    from .inspiration_storage import Record
    with storage._session() as session:
        meta = session.get(Record, f'{c.plan_id}:card_meta:{c.card_id}')
        inspiration = meta.payload if meta else None
    return {
        "inspiration": inspiration, "is_anchor": itinerary_quality.is_anchor_card(c),
        "card_id": c.card_id, "plan_id": c.plan_id, "type": c.type, "title": c.title,
        "subtitle": c.subtitle, "city": c.city, "stay_minutes": c.stay_minutes, "image_local": c.image_local,
        "lat": c.lat, "lng": c.lng, "price_level": c.price_level, "opening_hours": c.opening_hours,
        "facts": c.facts, "tips": c.tips, "links": c.links, "source_urls": c.source_urls,
        "status": c.status, "day": c.day, "end_day": c.end_day, "slot_index": c.slot_index,
    }


def _route_out(r: storage.RouteCard) -> Dict[str, Any]:
    from .inspiration_storage import Record
    with storage._session() as session:
        meta = session.get(Record, f'{r.plan_id}:route_meta:{r.route_id}')
    return {
        "provenance": meta.payload.get('provenance') if meta else None,
        "route_id": r.route_id, "plan_id": r.plan_id, "from_card_id": r.from_card_id,
        "to_card_id": r.to_card_id, "from_name": r.from_name, "to_name": r.to_name,
        "mode": r.mode, "mode_user_confirmed": r.mode_user_confirmed,
        "distance_km": r.distance_km, "duration_min": r.duration_min,
        "map_image_local": r.map_image_local, "steps_text": r.steps_text,
        "source_urls": r.source_urls,
    }
