from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple


DEFAULT_MEAL_MAX_DISTANCE_KM = 5.0
_DAY_NUMBERS = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
    "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12, "十三": 13, "十四": 14,
}
_DAY_RE = re.compile(r"第\s*(?P<day>\d{1,2}|十一|十二|十三|十四|[一二两三四五六七八九十])\s*天")


def _day_number(value: str) -> int:
    return int(value) if value.isdigit() else _DAY_NUMBERS[value]


def extract_day_constraints(text: str, total_days: int | None = None) -> Dict[int, Dict[str, bool]]:
    mentions = [(match.start(), match.end(), _day_number(match.group("day"))) for match in _DAY_RE.finditer(text)]
    if match := re.search(r"首日", text):
        mentions.append((match.start(), match.end(), 1))
    if total_days and (match := re.search(r"最后一天|返程日", text)):
        mentions.append((match.start(), match.end(), total_days))
    result: Dict[int, Dict[str, bool]] = {}
    for _, end, day in sorted(mentions):
        if day < 1 or day > min(total_days or 30, 30):
            continue
        trailing = text[end:end + 30]
        next_day = _DAY_RE.search(trailing)
        if next_day:
            trailing = trailing[:next_day.start()]
        trailing = re.split(r"[。；\n]", trailing, maxsplit=1)[0]
        constraints = result.setdefault(day, {})
        if re.match(r"^[^。；\n]{0,14}(?:只|仅)(?:安排)?(?:晚上|夜间|晚间)?(?:住宿|住酒店|住一晚)", trailing):
            constraints["lodging_only"] = True
        if re.match(r"^[^。；\n]{0,18}午(?:饭|餐)后(?:就)?(?:返程|回程|离开|结束|去机场|去车站)", trailing):
            constraints["end_after_lunch"] = True
        if re.match(r"^[^。；\n]{0,18}晚(?:饭|餐)后(?:就)?(?:返程|回程|离开|结束|去机场|去车站)", trailing):
            constraints["end_after_dinner"] = True
    return {day: value for day, value in result.items() if value}


def apply_day_constraints(
    windows: Sequence[Dict[str, Any]], texts: str | Iterable[str], total_days: int | None = None,
) -> List[Dict[str, Any]]:
    source = [texts] if isinstance(texts, str) else list(texts)
    days = total_days or len(windows)
    merged: Dict[int, Dict[str, bool]] = {}
    for text in source:
        for day, constraints in extract_day_constraints(text, days).items():
            merged.setdefault(day, {}).update(constraints)
    result = []
    for raw in windows:
        window = dict(raw)
        constraints = merged.get(int(window["day"]), {})
        for key in ("lodging_only", "end_after_lunch", "end_after_dinner"):
            if constraints.get(key):
                window[key] = True
        result.append(window)
    return result


def day_constraint_labels(windows: Sequence[Dict[str, Any]]) -> List[str]:
    labels = []
    for window in windows:
        day = int(window.get("day", 0))
        if window.get("lodging_only"):
            labels.append(f"第{day}天只住宿")
        if window.get("end_after_lunch"):
            labels.append(f"第{day}天午饭后返程")
        if window.get("end_after_dinner"):
            labels.append(f"第{day}天晚饭后返程")
    return labels


def minute(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def meal_anchor_slots(slots: Sequence[Any], meal_slot: Any) -> Tuple[List[Any], str]:
    meal_start = minute(meal_slot.start)
    attractions = [slot for slot in slots if slot.slot_type == "attraction" and minute(slot.start) < meal_start]
    if meal_start < 15 * 60:
        return attractions, "上午"
    prior_meals = [slot for slot in slots if slot.slot_type == "meal" and minute(slot.start) < meal_start]
    boundary = max((minute(slot.end) for slot in prior_meals), default=0)
    return [slot for slot in attractions if minute(slot.start) >= boundary], "下午"


def meal_max_distance(requirements: Dict[str, Any] | None) -> float:
    try:
        value = float((requirements or {}).get("meal_max_distance_km", DEFAULT_MEAL_MAX_DISTANCE_KM))
    except (TypeError, ValueError):
        return DEFAULT_MEAL_MAX_DISTANCE_KM
    return min(50.0, max(1.0, value))
