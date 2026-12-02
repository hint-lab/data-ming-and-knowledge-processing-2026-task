from collections import Counter
from typing import Any, Dict, Iterable, List

from . import planner, planning_rules, storage, travel_bases


def active_cards(plan_id: str):
    canvas = storage.get_canvas(plan_id)
    cards = {card.card_id: card for card in storage.list_cards(plan_id, include_archived=True)}
    return [cards[node["card_id"]] for node in canvas["nodes"] if node["card_id"] in cards]


def is_anchor_card(card) -> bool:
    return any(fact.get("k") == "行程锚点" for fact in (card.facts or []))


def active_routes(plan_id: str):
    canvas = storage.get_canvas(plan_id)
    routes = {route.route_id: route for route in storage.list_routes(plan_id)}
    selected = {edge["route_id"] for edge in canvas["edges"] if edge["route_id"] in routes}
    anchor_ids = {card.card_id for card in storage.list_cards(plan_id) if is_anchor_card(card)}
    for route in routes.values():
        if route.from_card_id in anchor_ids or route.to_card_id in anchor_ids:
            selected.add(route.route_id)
    return [routes[route_id] for route_id in selected]


def _window(plan, day: int) -> Dict[str, Any]:
    return next((window for window in plan.day_windows if int(window.get("day", 0)) == day), {})


def _slot_key(card) -> tuple[int, int]:
    return card.day or 1, card.slot_index if card.slot_index is not None else 0


def _hotel_covered(cards, day: int) -> bool:
    return any(card.type == "hotel" and (card.day or 1) <= day < (card.end_day or card.day + 1) for card in cards)


def _requires_hotel(window: Dict[str, Any], day: int, days: int) -> bool:
    return bool(window.get("lodging_only")) or (
        day < days and not window.get("end_after_lunch") and not window.get("end_after_dinner"))


def _located(card) -> bool:
    return isinstance(card.lat, (int, float)) and isinstance(card.lng, (int, float))


def _meal_distance_violations(plan, cards: Iterable[storage.Card]) -> List[str]:
    from .mock_data import haversine_km

    cards = list(cards)
    skeleton = planner.build_skeleton(len(plan.day_windows) or 1, plan.day_windows, plan.travel_mates)
    cards_by_slot = {_slot_key(card): card for card in cards}
    reasons = []
    limit = planning_rules.meal_max_distance(plan.quality_preferences)
    for meal_slot in (slot for slot in skeleton.slots if slot.slot_type == "meal"):
        meal = cards_by_slot.get((meal_slot.day, meal_slot.slot_index))
        if not meal or meal.type != "meal" or not _located(meal):
            continue
        day_slots = [slot for slot in skeleton.slots if slot.day == meal_slot.day]
        anchor_slots, period = planning_rules.meal_anchor_slots(day_slots, meal_slot)
        anchors = [cards_by_slot[(slot.day, slot.slot_index)] for slot in anchor_slots
                   if (slot.day, slot.slot_index) in cards_by_slot]
        anchors = [card for card in anchors if card.type == "attraction" and _located(card)]
        if not anchors:
            continue
        lat = sum(card.lat for card in anchors) / len(anchors)
        lng = sum(card.lng for card in anchors) / len(anchors)
        distance = haversine_km(lat, lng, meal.lat, meal.lng)
        if distance > limit:
            reasons.append(
                f"第{meal_slot.day}天{period}餐饮「{meal.title}」距对应景点约 {distance:.1f} 公里，"
                f"超过 {limit:g} 公里上限")
    return reasons


def day_constraint_violations(plan, cards: Iterable[storage.Card]) -> List[str]:
    cards = list(cards)
    skeleton = planner.build_skeleton(len(plan.day_windows) or 1, plan.day_windows, plan.travel_mates)
    slot_by_key = {(slot.day, slot.slot_index): slot for slot in skeleton.slots}
    days = len(plan.day_windows) or 1
    reasons = []
    for day in range(1, days + 1):
        window = _window(plan, day)
        day_cards = [card for card in cards if (card.day or 1) == day]
        if window.get("lodging_only"):
            non_hotels = [card for card in day_cards if card.type != "hotel"]
            if non_hotels:
                reasons.append(f"第{day}天要求只住宿，但实际有{len(non_hotels)}张景点或餐饮卡")
            if not _hotel_covered(cards, day):
                reasons.append(f"第{day}天要求只住宿，但缺少住宿卡")
        if window.get("end_after_lunch"):
            day_slots = [slot for slot in skeleton.slots if slot.day == day]
            lunch_slots = {slot.slot_index: slot for slot in day_slots
                           if slot.slot_type == "meal" and planning_rules.minute(slot.start) < 15 * 60}
            lunch_cards = [card for card in day_cards if card.type == "meal" and _slot_key(card)[1] in lunch_slots]
            if not lunch_cards:
                reasons.append(f"第{day}天要求午饭后返程，但缺少午餐")
            lunch_start = min((planning_rules.minute(slot.start) for slot in lunch_slots.values()), default=15 * 60)
            for card in day_cards:
                key = _slot_key(card)
                slot = slot_by_key.get(key)
                if card.type == "meal" and key[1] in lunch_slots and slot and slot.slot_type == "meal":
                    continue
                if (card.type == "attraction" and slot and slot.slot_type == "attraction"
                        and planning_rules.minute(slot.end) <= lunch_start):
                    continue
                reasons.append(f"第{day}天「{card.title}」不符合午饭后返程约束")
        if window.get("end_after_dinner"):
            day_slots = [slot for slot in skeleton.slots if slot.day == day]
            dinner_slots = {slot.slot_index: slot for slot in day_slots
                            if slot.slot_type == "meal" and planning_rules.minute(slot.start) >= 15 * 60}
            dinner_cards = [card for card in day_cards if card.type == "meal" and _slot_key(card)[1] in dinner_slots]
            if not dinner_cards:
                reasons.append(f"第{day}天要求晚饭后返程，但缺少晚餐")
            dinner_start = min((planning_rules.minute(slot.start) for slot in dinner_slots.values()), default=17 * 60 + 30)
            for card in day_cards:
                slot = slot_by_key.get(_slot_key(card))
                if (card.type == "meal" and _slot_key(card)[1] in dinner_slots
                        and slot and slot.slot_type == "meal"):
                    continue
                if (card.type in {"attraction", "meal"} and slot and slot.slot_type == card.type
                        and planning_rules.minute(slot.end) <= dinner_start):
                    continue
                reasons.append(f"第{day}天「{card.title}」不符合晚饭后返程约束")
    return list(dict.fromkeys(reasons))


def constraint_violations(plan, cards: Iterable[storage.Card]) -> List[str]:
    cards = list(cards)
    reasons = day_constraint_violations(plan, cards)
    for card in cards:
        if card.type == "hotel" and travel_bases.lodging_excluded({"title": card.title}, plan.quality_preferences or {}):
            reasons.append(f"住宿「{card.title}」属于被排除的住宿设施或类型")
    reasons.extend(_meal_distance_violations(plan, cards))
    return list(dict.fromkeys(reasons))


def preference_violations(plan, cards: Iterable[storage.Card]) -> List[str]:
    cards = list(cards)
    requirements = plan.quality_preferences or {}
    reasons = []
    for card in cards:
        if card.type != "hotel":
            continue
        status = travel_bases.lodging_requirement_status(card, requirements)
        if status == "unknown":
            reasons.append(f"住宿「{card.title}」的品牌和星级均未核验，不能满足已确认的住宿要求")
        elif status == "mismatch":
            reasons.append(f"住宿「{card.title}」的品牌或星级线索不符合已确认的住宿要求")
    missing_foods = travel_bases.missing_food_preferences(cards, requirements)
    if missing_foods and any(card.type == "meal" for card in cards):
        reasons.append("已选餐饮类型未全部覆盖：" + "、".join(missing_foods))
    ratio = requirements.get("activity_ratio")
    attractions = [card for card in cards if card.type == "attraction"]
    if attractions and isinstance(ratio, (int, float)) and ratio >= 0.6:
        entertainment = [card for card in attractions if travel_bases.has_entertainment_evidence(card)]
        if not entertainment:
            reasons.append("已确认以游乐体验为主，但当前没有任何游乐或体验类景点，不能用博物馆、公园等凑齐")
    return reasons


def requirement_differences(plan, cards: Iterable[storage.Card]) -> Dict[str, List[str]]:
    requirements = planning_rules.day_constraint_labels(plan.day_windows)
    return {
        "requirements": requirements,
        "differences": day_constraint_violations(plan, cards) if requirements else [],
    }


def deficits(plan, cards: Iterable[storage.Card]) -> List[Dict[str, Any]]:
    cards = list(cards)
    days = len(plan.day_windows) or 1
    skeleton = planner.build_skeleton(days, plan.day_windows, plan.travel_mates)
    actual = Counter((card.day or 1, card.type) for card in cards if card.type != "hotel")
    missing = []
    for day in range(1, days + 1):
        for kind in ("attraction", "meal"):
            slots = [slot for slot in skeleton.slots if slot.day == day and slot.slot_type == kind]
            shortage = max(0, len(slots) - actual[(day, kind)])
            for slot in slots[-shortage:] if shortage else []:
                missing.append({"day": day, "type": kind, "start": slot.start})
        window = _window(plan, day)
        if _requires_hotel(window, day, days) and not _hotel_covered(cards, day):
            slot = next((slot for slot in skeleton.slots if slot.day == day and slot.slot_type == "hotel"), None)
            missing.append({"day": day, "type": "hotel", "start": slot.start if slot else "19:30"})
    return missing


def metrics(plan, cards, routes, missing=None) -> Dict[str, Any]:
    cards = list(cards)
    routes = list(routes)
    return {
        "cards": len(cards),
        "missing": len(deficits(plan, cards)) if missing is None else len(missing),
        "distance_km": round(sum(route.distance_km for route in routes), 1),
        "duration_min": sum(route.duration_min for route in routes),
        "hotel_nights": sum(travel_bases.lodging_nights(card) for card in cards),
    }


def composition_timing(plan, cards, routes) -> Dict[str, Any]:
    cards = sorted(cards, key=lambda card: (card.day or 1, card.slot_index or 0))
    window = _window(plan, 1) or {"start": "09:00", "end": "20:00"}
    start = planning_rules.minute(window["start"])
    window_end = planning_rules.minute(window["end"])
    cursor = start
    timeline = []
    for index, card in enumerate(cards):
        if index < len(routes):
            cursor += int(routes[index].duration_min)
        begin = cursor
        cursor += int(card.stay_minutes or 0)
        timeline.append({
            "card_id": card.card_id, "title": card.title, "type": card.type,
            "start": f"{begin // 60:02d}:{begin % 60:02d}", "end": f"{cursor // 60:02d}:{cursor % 60:02d}",
        })
    if len(routes) > len(cards):
        cursor += int(routes[len(cards)].duration_min)
    total = cursor - start
    return {
        "start": window["start"], "end": f"{cursor // 60:02d}:{cursor % 60:02d}",
        "window_end": window["end"], "window_minutes": window_end - start,
        "stay_minutes": sum(int(card.stay_minutes or 0) for card in cards),
        "travel_minutes": sum(int(route.duration_min) for route in routes),
        "total_minutes": total, "overrun_minutes": max(0, total - (window_end - start)),
        "timeline": timeline,
    }


def composition_violations(plan, cards, routes, scope=None, preview_cards=None) -> List[str]:
    if not scope or scope.get("action") != "compose_day":
        return []
    cards = sorted(cards, key=lambda card: (card.day or 1, card.slot_index or 0))
    preview_cards = list(preview_cards or [])
    reasons = []
    expected = ["attraction", "meal", "attraction", "attraction", "meal"]
    if [card.type for card in cards] != expected:
        reasons.append("一日游组合必须是景点→午餐→景点→景点→晚餐")
    if len(plan.day_windows) != int(scope.get("days_before") or len(plan.day_windows)):
        reasons.append("组合编排不得改变总天数")
    preserved = {item["card_id"]: item.get("title", item["card_id"]) for item in scope.get("preserve_cards", [])}
    sources = {raw.get("source_card_id") for raw in preview_cards if raw.get("source_card_id")}
    missing = [title for card_id, title in preserved.items() if card_id not in sources]
    if missing:
        reasons.append("原景点被移除或替换：" + "、".join(missing))
    for raw in preview_cards:
        if raw.get("is_anchor"):
            continue
        if raw.get("type") == "attraction" and not raw.get("source_card_id"):
            reasons.append(f"组合编排不得新增或替换景点「{raw.get('title', '')}」")
    ordered_preview = sorted(
        (raw for raw in preview_cards if not raw.get("is_anchor")),
        key=lambda raw: (raw.get("day") or 1, raw.get("slot_index") or 0),
    )
    anchors = [raw for raw in preview_cards if raw.get("is_anchor")]
    if len(anchors) != 1:
        reasons.append("组合编排必须恰好包含一个已核验的往返锚点")
    elif (anchors[0].get("interest_data") or {}).get("poi_id") != scope.get("anchor_poi_id"):
        reasons.append("往返锚点与已核验 POI 不一致")
    if len(routes) != 6:
        reasons.append(f"杭州站往返的一日游应有 6 段路线，实际为 {len(routes)} 段")
    if anchors and len(ordered_preview) == 5 and len(routes) == 6:
        anchor_id = anchors[0]["card_id"]
        first_card_id = ordered_preview[0]["card_id"]
        last_card_id = ordered_preview[-1]["card_id"]
        if routes[0].from_card_id != anchor_id or routes[0].to_card_id != first_card_id:
            reasons.append("首段路线必须从往返锚点连接到第一个景点")
        if routes[-1].from_card_id != last_card_id or routes[-1].to_card_id != anchor_id:
            reasons.append("末段路线必须从晚餐连接到往返锚点")
    timing = composition_timing(plan, cards, routes)
    if timing["overrun_minutes"]:
        reasons.append(
            f"停留与 6 段交通合计 {timing['total_minutes']} 分钟，超过当天时间窗 "
            f"{timing['window_minutes']} 分钟 {timing['overrun_minutes']} 分钟；请缩短停留或延长时间窗")
    return list(dict.fromkeys(reasons))


def scope_violations(plan, preview_cards, scope=None) -> List[str]:
    if not scope:
        return []
    action = scope.get("action")
    if action not in {"refine", "repair", "optimize_route"}:
        return []
    reasons = []
    days_before = int(scope.get("days_before") or len(plan.day_windows))
    if len(plan.day_windows) != days_before:
        reasons.append(f"局部修改不得改变总天数（原 {days_before} 天，预览 {len(plan.day_windows)} 天）")
    preserved = {item["card_id"]: item.get("title", item["card_id"]) for item in scope.get("preserve_cards", [])}
    source_ids = {raw.get("source_card_id") for raw in preview_cards if raw.get("source_card_id")}
    missing = [title for card_id, title in preserved.items() if card_id not in source_ids]
    if missing:
        reasons.append("非目标卡片被移除：" + "、".join(missing[:6]))
    target_days = set(scope.get("target_days") or [])
    target_types = set(scope.get("target_types") or [])
    for raw in preview_cards:
        if raw.get("source_card_id"):
            continue
        day = raw.get("day") or 1
        kind = raw.get("type")
        if action == "optimize_route":
            reasons.append("路线优化不得新增或替换地点")
            break
        if target_days and day not in target_days:
            reasons.append(f"第{day}天不在本次修改范围内，却出现新卡「{raw.get('title', '')}」")
        if target_types and kind not in target_types:
            reasons.append(f"类型 {kind} 不在本次修改范围内，却出现新卡「{raw.get('title', '')}」")
    return list(dict.fromkeys(reasons))


def evaluate(plan, cards, routes, search_failures=None, scope=None, preview_cards=None) -> Dict[str, Any]:
    current_cards = active_cards(plan.plan_id)
    current_routes = active_routes(plan.plan_id)
    old = metrics(plan, current_cards, current_routes)
    new = metrics(plan, cards, routes)
    reasons = []
    fatal = [failure for failure in search_failures or [] if failure.get("fatal")]
    if fatal:
        reasons.append("部分必需搜索失败：" + "、".join(sorted({failure.get("poi_type", "unknown") for failure in fatal})))
    days = len(plan.day_windows) or 1
    for day in range(1, days + 1):
        window = _window(plan, day)
        if not window.get("lodging_only") and not any(
                (card.day or 1) == day and card.type in {"attraction", "meal"} for card in cards):
            reasons.append(f"第 {day} 天没有景点或餐饮活动")
        if _requires_hotel(window, day, days) and not _hotel_covered(cards, day):
            reasons.append(f"第 {day} 晚没有住宿覆盖")
    is_composition = bool(scope and scope.get("action") == "compose_day")
    if not is_composition:
        reasons.extend(constraint_violations(plan, cards))
    reasons.extend(preference_violations(plan, cards))
    if preview_cards is not None:
        reasons.extend(scope_violations(plan, preview_cards, scope))
        reasons.extend(composition_violations(plan, cards, routes, scope, preview_cards))
    if not current_cards and new["missing"]:
        reasons.append(f"首次行程仍有 {new['missing']} 个必需槽位未补齐，不得落板半成品")
    if new["missing"] > old["missing"]:
        reasons.append(f"缺失槽位从 {old['missing']} 增加到 {new['missing']}")
    if old["distance_km"] and new["distance_km"] > max(old["distance_km"] * 1.1, old["distance_km"] + 5):
        reasons.append(f"路线距离从 {old['distance_km']:g} 公里增加到 {new['distance_km']:g} 公里")
    reasons = list(dict.fromkeys(reasons))
    return {"can_apply": not reasons, "reasons": reasons, "old": old, "new": new}
