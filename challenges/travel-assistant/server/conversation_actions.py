import re
from dataclasses import dataclass, field

from .schemas import Intent


@dataclass(frozen=True)
class ActionDecision:
    action: str
    reason: str
    target_types: tuple = field(default_factory=tuple)
    target_days: tuple = field(default_factory=tuple)
    exclude_current: bool = False


_QUESTION_WORDS = ("为什么", "为啥", "为何", "能不能", "你是不是", "怎么回事", "凭什么")
_COMPLAINT_WORDS = (
    "差太多", "数据都不对", "数据不对", "一点也不", "你咋", "你怎么", "你说", "你应该",
    "都去掉了", "只剩", "没有玩的", "不好", "不满意", "不合理", "靠谱吗", "居然", "不符合",
)
_MUTATION_RE = re.compile(
    r"重新|从头|从零|生成|制定|创建|优化|调整|改成|换掉|换成|换一|换些|换批|替换|补齐|补卡|"
    r"补行程|补住宿|修补|重筛|添加|增加|删除|移除|恢复|还原|推荐一些|推荐点"
)
_CONTINUE_REPAIR_RE = re.compile(
    r"继续[^。！？\n]{0,12}(?:改进|修复|优化|完善)|"
    r"(?:改进|修复|优化|完善)[^。！？\n]{0,12}过关|"
    r"后台[^。！？\n]{0,16}(?:改进|修复|优化|完善)|"
    r"(?:别|不要)[^。！？\n]{0,8}半成品"
)
_DAY_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _days(text: str, total_days: int):
    if any(word in text for word in ("最后两天", "后两天")) and total_days >= 2:
        return (total_days - 1, total_days)
    match = re.search(r"第\s*(\d+|[一二两三四五六七八九十])\s*天", text)
    if not match:
        return ()
    value = match.group(1)
    return (int(value) if value.isdigit() else _DAY_NUMBERS[value],)


def _types(text: str):
    result = []
    if any(word in text for word in ("酒店", "住宿", "住的", "青旅", "青年旅舍", "青年旅社", "招待所", "宾馆")):
        result.append("hotel")
    if any(word in text for word in ("餐", "吃", "美食", "海鲜")):
        result.append("meal")
    if any(word in text for word in ("景点", "玩的", "玩乐", "好玩", "项目", "风景", "名胜")):
        result.append("attraction")
    return tuple(result)


def card_matches_scope(card, target_types=(), target_days=(), target_card_ids=None) -> bool:
    if target_card_ids is not None:
        return card.card_id in set(target_card_ids)
    if not target_types and not target_days:
        return False
    return (
        (not target_types or card.type in set(target_types))
        and (not target_days or (card.day or 1) in set(target_days))
    )


def preserve_card_ids(cards, decision: ActionDecision, target_card_ids=None):
    if decision.action in {"optimize_route", "compose_day"}:
        return [card.card_id for card in cards]
    if decision.action not in {"refine", "repair"}:
        return []
    return [
        card.card_id for card in cards
        if not card_matches_scope(card, decision.target_types, decision.target_days, target_card_ids)
    ]


def classify(text: str, intent: Intent, has_itinerary: bool, total_days: int = 0,
             has_failed_generation: bool = False) -> ActionDecision:
    new_trip_fields = {
        "destination", "days", "party_size", "travel_mates", "budget_amount", "food_preferences",
        "interests", "meal_per_person_min", "meal_per_person_max", "hotel_star_min", "hotel_star_max",
        "hotel_chain", "hotel_brands", "activity_ratio",
    }
    continue_repair = has_failed_generation and not new_trip_fields.intersection(intent.explicit_fields or []) and (
        bool(_CONTINUE_REPAIR_RE.search(text))
        or (intent.action_hint in {"generate", "repair", "refine"} and bool(_MUTATION_RE.search(text)))
    )
    if continue_repair:
        return ActionDecision("generate", "用户明确要求继续修复最近失败试排，沿用已确认需求")
    status_question = "怎么" in text and any(word in text for word in ("没", "只剩", "不方便"))
    read_only = (
        status_question
        or any(word in text for word in _QUESTION_WORDS)
        or (any(word in text for word in _COMPLAINT_WORDS) and not _MUTATION_RE.search(text))
    )
    full_request = any(word in text for word in ("从零开始", "重新生成", "重新规划", "重新制定", "新建行程", "新建完整", "完整行程", "整份行程", "完整攻略", "全新行程", "全新的", "从头规划", "创建一份", "制定一份", "生成一份", "生成整份", "完整的行程"))
    first_trip = not has_itinerary and any(word in text for word in ("想去", "准备去", "打算去", "旅游", "旅行", "出游", "玩一个", "玩几天"))
    safe_preference_update = bool(set(intent.explicit_fields or []) & {
        "budget_amount", "food_preferences", "meal_per_person_min", "meal_per_person_max",
        "hotel_star_min", "hotel_star_max", "hotel_chain", "hotel_brands", "activity_ratio",
    })
    if read_only and not safe_preference_update:
        return ActionDecision("chat", "当前消息是在询问、质疑或反馈问题，没有明确修改指令，不改变行程")
    meal_search = any(word in text for word in ("餐厅", "餐饮", "午餐", "晚餐", "吃饭", "美食")) and any(
        word in text for word in ("找", "检索", "搜索", "筛选", "推荐", "补齐")
    )
    route_composition = any(word in text for word in ("串起来", "串联", "排序", "没有顺序", "出发点", "结束点", "起终点", "顺路排"))
    if has_itinerary and (meal_search or route_composition):
        return ActionDecision("compose_day", "明确要求保留地点、补充餐饮并按起终点组合顺路行程", ("meal",), (1,))
    model_read_only = intent.action_hint == "chat" and not _MUTATION_RE.search(text)
    if model_read_only and not safe_preference_update and not full_request and not first_trip:
        return ActionDecision("chat", "模型语义判断为只读聊天，确定性规则未发现明确修改指令")
    if full_request or first_trip or (intent.wants_itinerary and not has_itinerary and intent.action_hint != "chat"):
        return ActionDecision("generate", "当前消息明确要求完整行程")

    explicit = intent.explicit_fields or []
    preference_fields = {
        "food_preferences", "interests", "meal_per_person_min", "meal_per_person_max",
        "hotel_star_min", "hotel_star_max", "hotel_chain", "hotel_brands", "activity_ratio",
    }
    has_budget_or_preference = bool(preference_fields & set(explicit)) or any(
        getattr(intent, field, None) is not None
        for field in ("budget_amount", "meal_per_person_min", "hotel_star_min", "activity_ratio")
    ) or bool(intent.food_preferences or intent.hotel_brands)
    budget_words = "预算" in text and any(word in text for word in ("调整", "改成", "控制", "一万", "两万", "三万", "元", "万"))
    quality_words = any(word in text for word in ("连锁", "大牌", "靠谱", "星级", "本地菜")) and any(
        word in text for word in ("吃", "住", "餐", "酒店", "玩")
    )
    if budget_words or quality_words or safe_preference_update or (intent.action_hint == "adjust_budget" and has_budget_or_preference):
        return ActionDecision("adjust_budget", "只保存预算或吃住玩偏好，不直接修改行程")

    if has_itinerary and (intent.action_hint == "restore" or re.search(r"恢复|还原", text)):
        if re.search(r"恢复|还原", text):
            return ActionDecision("restore", "明确恢复历史版本，先生成恢复预览", target_days=_days(text, total_days))

    if intent.action_hint == "chat" and not _MUTATION_RE.search(text):
        return ActionDecision("chat", "模型语义判断为只读聊天，确定性规则未发现明确修改指令")

    if has_itinerary and (
        any(word in text for word in ("近一点", "路途太", "距离太", "优化路线", "缩短路程", "少绕路", "太绕"))
        or (intent.action_hint == "optimize_route" and _MUTATION_RE.search(text))
    ):
        return ActionDecision("optimize_route", "保留全部地点，仅优化日内顺序")

    target_types = _types(text)
    target_days = _days(text, total_days)
    explicit_refine = any(word in text for word in ("推荐一些好玩", "推荐点好玩"))
    if has_itinerary and (
        explicit_refine
        or (intent.action_hint == "refine" and _MUTATION_RE.search(text) and (target_types or target_days))
    ):
        return ActionDecision(
            "refine", "只更新明确范围内的槽位，其他日期、类型和卡片保留",
            target_types or (("attraction",) if explicit_refine else ()), target_days, True,
        )
    if has_itinerary and intent.destination and intent.wants_itinerary and any(word in text for word in ("想去", "准备去", "打算去")):
        return ActionDecision("generate", "新的完整旅行需要先预览再确认")

    repair_words = any(word in text for word in ("补齐", "补卡", "补行程", "补住宿", "修补", "替换", "换掉", "换一些", "换一批", "重筛", "不要青旅", "不要青年", "不要招待所"))
    if has_itinerary and (
        repair_words
        or (intent.action_hint == "repair" and _MUTATION_RE.search(text) and (target_types or target_days))
    ):
        return ActionDecision(
            "repair", "只修复指定类型、日期、卡片或缺失槽位", target_types, target_days,
            any(word in text for word in ("换掉", "换一", "换一些", "换一批", "重筛", "替换")),
        )
    if has_itinerary and any(word in text for word in ("删除", "移除")):
        return ActionDecision("remove", "明确删除请求")
    if any(word in text for word in ("加一个", "加个", "添加", "增加")):
        return ActionDecision("add", "明确的局部添加请求")
    if intent.action_hint in {"generate", "refine", "repair", "optimize_route"}:
        return ActionDecision("chat", "语义建议缺少可安全执行的明确范围，先确认而不写入")
    if has_itinerary and intent.wants_itinerary:
        return ActionDecision("chat", "已有行程但未明确整份重建或修复范围，先确认而不覆盖")
    return ActionDecision("chat", "没有可安全执行的行程写入动作")


def has_unbacked_execution_claim(text: str) -> bool:
    claim = re.compile(
        r"正在[^。！？\n]{0,20}(?:检索|搜索|生成|排程)|"
        r"我(?:现在|这就|接下来|接着|马上)[^。！？\n]{0,20}(?:检索|搜索|生成|排程)|"
        r"(?:先看|给你看|这份)[^。！？\n]{0,12}预览|"
        r"(?:确认后|拿到后|找到后)[^。！？\n]{0,30}(?:补进|写入|写进|串好|生成)|"
        r"(?:已|已经)(?:补进|写入|写进|生成)[^。！？\n]{0,20}(?:画板|卡片|路线|预览)"
    )
    for sentence in re.split(r"(?<=[。！？\n])", text or ""):
        if re.search(r"没有|并未|未生成|未执行|不能|不会|无法|暂不|未能|只是|仅是", sentence):
            continue
        if claim.search(sentence):
            return True
    return False
