"""Skeleton generation (design doc Step 3).

The skeleton is deterministic code (times/types only, no POI names — 防幻觉 #1).
An optional LLM pass (temperature 0.1) can slightly adapt slot ordering, but its
output is strictly validated against the same shape; any violation falls back
to the rule-based skeleton.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import llm
from .schemas import Skeleton, Slot

# 亲子：更短的单个景点时长、偏好公园型；老人：节奏更松
_MATE_PROFILE = {
    "unspecified": {"slot_scale": 1.0, "max_attractions_per_day": 3},
    "solo": {"slot_scale": 1.0, "max_attractions_per_day": 3},
    "couple": {"slot_scale": 1.0, "max_attractions_per_day": 3},
    "family_with_kids": {"slot_scale": 0.8, "max_attractions_per_day": 2},
    "elderly": {"slot_scale": 0.85, "max_attractions_per_day": 2},
}


def _parse_hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _fmt(minute_of_day: int) -> str:
    m = minute_of_day % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def build_skeleton(days: int, day_windows: List[Dict], travel_mates: Optional[str] = None) -> Skeleton:
    """Build daily slots, including explicit lodging-only and end-after-lunch days."""
    profile = _MATE_PROFILE.get(travel_mates or "unspecified", _MATE_PROFILE["unspecified"])
    scale = profile["slot_scale"]
    slots: List[Slot] = []
    for day in range(1, days + 1):
        win = next((w for w in day_windows if int(w.get("day", day)) == day), None)
        start = _parse_hm(win["start"]) if win else 9 * 60
        end = _parse_hm(win["end"]) if win else 20 * 60
        cursor = start
        slot_index = 0
        # 午餐固定在 11:30-13:00 附近，晚餐 17:30-19:00；景点填空隙
        lunch_at = max(cursor + 90, 11 * 60 + 30)
        dinner_at = max(lunch_at + 150, 17 * 60 + 30)

        def add(slot_type: str, at: int, minutes: int) -> None:
            nonlocal slot_index
            slots.append(Slot(day=day, slot_index=slot_index, slot_type=slot_type,
                              start=_fmt(at), end=_fmt(at + minutes)))
            slot_index += 1

        if win and win.get("lodging_only"):
            add("hotel", max(start, end - 30), 30)
            continue

        # 上午景点
        if lunch_at - cursor >= 60:
            add("attraction", cursor, int(min(lunch_at - cursor - 20, 150 * scale)))
        # 午餐
        add("meal", lunch_at, 75)
        cursor = lunch_at + 75
        if win and win.get("end_after_lunch"):
            continue
        # 下午景点
        if dinner_at - cursor >= 60:
            add("attraction", cursor, int(min(dinner_at - cursor - 20, 180 * scale)))
        # 晚餐
        add("meal", dinner_at, 90)
        cursor = dinner_at + 90
        if win and win.get("end_after_dinner"):
            continue
        # 晚上若还有 90+ 分钟，加一个夜景/街区景点
        if end - cursor >= 90:
            add("attraction", cursor, min(end - cursor, 120))
        if day < days:
            add("hotel", max(end - 30, cursor), 30)
    return Skeleton(slots=slots)


async def llm_skeleton(base: Skeleton, travel_mates: Optional[str], food_preferences: List[str], day_windows: Optional[List[Dict]] = None) -> Skeleton:
    """Optional LLM refinement at temperature 0.1. Only slot order/times may
    change; on any validation failure the rule-based skeleton is returned."""
    if not llm.llm_ready():
        return base
    prompt = (
        "你是行程排程器。给定一个一日行程骨架（只有时间段和类型），请微调各槽位时间让节奏更合理。"
        "输出 JSON：{\"slots\":[{\"day\":1,\"slot_index\":0,\"slot_type\":\"attraction\",\"start\":\"09:00\",\"end\":\"11:10\"}]}。"
        "规则：slot_type 只能是 attraction/meal/hotel；不得新增或删除槽位；时间必须递增且在同一天内；"
        "不要输出任何地点名、店名、评分、价格、距离。"
        f"旅行同伴：{travel_mates or '未确认'}；饮食偏好：{'、'.join(food_preferences) or '无'}。骨架：{base.model_dump()}"
    )
    try:
        raw = await llm.chat(
            [{"role": "user", "content": prompt}], temperature=0.1, max_tokens=1200
        )
        data = llm.extract_json(raw)
        if not data:
            return base
        refined = Skeleton.model_validate(data)
        if len(refined.slots) != len(base.slots):
            return base
        constrained_days = {int(window["day"]) for window in day_windows or []
                            if window.get("lodging_only") or window.get("end_after_lunch") or window.get("end_after_dinner")}
        base_by_key = {(slot.day, slot.slot_index): slot for slot in base.slots}
        if {(slot.day, slot.slot_index) for slot in refined.slots} != set(base_by_key):
            return base
        for slot in refined.slots:
            original = base_by_key.get((slot.day, slot.slot_index))
            if not original or original.slot_type != slot.slot_type:
                return base
            if slot.day in constrained_days and (slot.start, slot.end) != (original.start, original.end):
                return base
        return refined
    except Exception:
        return base


def slot_minutes(slot: Slot) -> int:
    return _parse_hm(slot.end) - _parse_hm(slot.start)
