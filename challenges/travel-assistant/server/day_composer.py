"""Compose one day from three existing attractions, two meals and a verified round-trip anchor."""
from __future__ import annotations

import re
from copy import deepcopy
from itertools import permutations
from typing import Any, Dict, List

from sqlmodel import select

from . import amap, assembler, itinerary_quality, planning_rules, searcher, storage, travel_bases
from .schemas import Skeleton, Slot


class ComposeError(ValueError):
    pass


def round_trip_anchor(text: str) -> str:
    pair = re.search(r"出发点?和(?:结束点?|终点)都是([^，。；\n]{2,40})", text)
    if pair:
        return pair.group(1).strip()
    origin = re.search(r"从([^，。；\n]{2,40}?)(?:出发|出(?=[，。；]))", text)
    destination = re.search(r"(?:返程回到|回到|返回)([^，。；\n]{2,40})", text)
    if origin and destination:
        first = origin.group(1).strip()
        second = destination.group(1).strip()
        if first != second:
            raise ComposeError(f"出发地「{first}」和返回地「{second}」不同，请先明确是否同一往返点")
        return first
    if origin and "返程" in text:
        return origin.group(1).strip()
    raise ComposeError("请明确相同的出发点和结束点，例如“从杭州站出发，最后返回杭州站”")


def _identity(poi: Dict[str, Any]) -> str:
    return str(poi.get("poi_id") or poi.get("title") or "")


def _located(poi: Dict[str, Any]) -> bool:
    return isinstance(poi.get("lat"), (int, float)) and isinstance(poi.get("lng"), (int, float))


def _skeleton(window: Dict[str, Any]) -> Skeleton:
    cursor = planning_rules.minute(window.get("start", "09:00"))
    slots = []
    for index, (kind, minutes) in enumerate((
        ("attraction", 120), ("meal", 75), ("attraction", 120), ("attraction", 120), ("meal", 90),
    )):
        slots.append(Slot(day=1, slot_index=index, slot_type=kind,
                          start=f"{cursor // 60:02d}:{cursor % 60:02d}",
                          end=f"{(cursor + minutes) // 60:02d}:{(cursor + minutes) % 60:02d}"))
        cursor += minutes + 15
    return Skeleton(slots=slots)


async def _verified_anchor(destination: str, name: str) -> Dict[str, Any]:
    result = await searcher.search_place_candidates(destination, "station", name, k=10)
    if result.get("failures") and not result.get("pois"):
        raise ComposeError("车站搜索服务暂不可用，请稍后重试；本轮没有生成预览")
    exact = [poi for poi in result.get("pois") or [] if searcher._place_match_rank(poi, name) == 0]
    if not exact:
        raise ComposeError(f"没有找到名称精确匹配的交通枢纽「{name}」，请先核验车站名称")
    exact.sort(key=lambda poi: (len(poi.get("title") or ""), _identity(poi)))
    return exact[0]


async def compose_day(plan: storage.Plan, requirements_text: str,
                      current_cards: List[storage.Card]) -> Dict[str, Any]:
    if len(plan.day_windows) != 1:
        raise ComposeError("当前组合编排只支持一日游，请改用整份行程生成")
    if len(current_cards) != 3 or any(card.type != "attraction" for card in current_cards):
        raise ComposeError("组合编排目前只接受画板上恰好 3 个无序景点；为保护其他卡片，本次没有修改画板")
    if any(card.day is not None or card.slot_index is not None for card in current_cards):
        raise ComposeError("这些景点已经有日期或槽位，请使用局部修复或路线优化，不重复组合")
    if any(not _located({"lat": card.lat, "lng": card.lng}) for card in current_cards):
        raise ComposeError("有景点缺少已核验坐标，无法计算顺路路线")
    anchor_name = round_trip_anchor(requirements_text)
    anchor_poi = await _verified_anchor(plan.destination, anchor_name)
    with storage._session() as session:
        interest_rows = session.exec(select(storage.CardInterest).where(
            storage.CardInterest.plan_id == plan.plan_id)).all()
    interests = {row.card_id: row for row in interest_rows}
    attractions = [assembler._existing_poi(card, interests.get(card.card_id)) for card in current_cards]
    transit = plan.transit_preference or "auto"
    route_cache = {}

    async def route_info(origin: Dict[str, Any], target: Dict[str, Any]):
        origin_key = _identity(origin)
        target_key = _identity(target)
        mode = amap.recommended_mode(origin, target) if transit == "auto" else transit
        key = (origin_key, target_key, mode)
        if key in route_cache:
            return route_cache[key]
        info = await amap.compute_route(
            {"title": origin["title"], "lat": origin["lat"], "lng": origin["lng"], "city": origin.get("city") or plan.destination},
            {"title": target["title"], "lat": target["lat"], "lng": target["lng"], "city": target.get("city") or plan.destination},
            mode, strict=not searcher.MOCK_MODE,
        )
        if info.get("provenance") == "unavailable" or info.get("distance_km") is None or info.get("duration_min") is None:
            raise ComposeError(f"无法核验「{origin['title']}」到「{target['title']}」的路线，未使用估算结果替代")
        info = {**info, "mode": mode}
        route_cache[key] = info
        return info

    async def path_cost(points: List[Dict[str, Any]]):
        infos = [await route_info(origin, target) for origin, target in zip(points, points[1:])]
        return sum(info["duration_min"] for info in infos), sum(info["distance_km"] for info in infos)

    ordered_options = []
    for order in permutations(attractions):
        points = [anchor_poi, *order, anchor_poi]
        minutes, kilometers = await path_cost(points)
        ordered_options.append((minutes, kilometers, [_identity(poi) for poi in order], order))
    ordered_options.sort(key=lambda item: item[:3])
    _, _, _, best_order = ordered_options[0]
    first, second, third = best_order

    food_hints = travel_bases.positive_food_preferences(plan.quality_preferences or {})
    hint = " ".join(food_hints)

    async def meal_options(anchor: Dict[str, Any], label: str):
        result = await searcher.search_meals_around(
            plan.destination, anchor["lat"], anchor["lng"],
            radius_km=planning_rules.meal_max_distance(plan.quality_preferences), k=12, hint=hint,
        )
        if result.get("failures") and not result.get("pois"):
            raise ComposeError(f"{label}餐厅搜索失败，未使用其他区域或无关餐厅代替")
        candidates = [poi for poi in result.get("pois") or [] if _located(poi)]
        if not candidates:
            raise ComposeError(f"{label}景点 5 公里内没有合格餐厅，未用远端餐厅补位")
        return candidates

    lunch_options = await meal_options(first, "上午")
    dinner_options = await meal_options(third, "下午")

    async def best_meal(options, before, after, excluded=None):
        ranked = []
        for poi in options:
            if excluded and _identity(poi) == excluded:
                continue
            detour = assembler._distance(poi, before) + assembler._distance(poi, after)
            ranked.append((detour, _identity(poi), poi))
        ranked.sort(key=lambda item: item[:2])
        if not ranked:
            raise ComposeError("午餐和晚餐不能使用同一家餐厅，且当前没有其他近邻候选")
        measured = []
        for _, _, poi in ranked[:3]:
            minutes, kilometers = await path_cost([before, poi, after])
            measured.append((minutes, kilometers, _identity(poi), poi))
        measured.sort(key=lambda item: item[:3])
        return measured[0][3]

    lunch = await best_meal(lunch_options, first, second)
    dinner = await best_meal(dinner_options, third, anchor_poi, excluded=_identity(lunch))
    window = deepcopy(plan.day_windows[0])
    skeleton = _skeleton(window)
    clones = []
    for card, slot in zip((current_cards[attractions.index(first)], current_cards[attractions.index(second)],
                           current_cards[attractions.index(third)]), (0, 2, 3)):
        clones.append(card.model_copy(update={"day": 1, "slot_index": slot}))
    cards, _, report = await assembler.build_itinerary(
        plan.plan_id, skeleton, plan.destination, transit_mode=transit,
        requirements=plan.quality_preferences, persist=False, details=True,
        base_stops=travel_bases.single_stop(plan.destination, 1), existing_cards=clones,
        pool={"attraction": [], "meal": [lunch, dinner], "hotel": []},
        selection={(1, 1): lunch, (1, 4): dinner},
        meal_anchor_overrides={(1, 1): [skeleton.slots[0]], (1, 4): [skeleton.slots[3]]},
    )
    if len(cards) != 5:
        raise ComposeError(f"两个餐饮槽位未能全部补齐，未生成可应用预览：{report.get('missing_slots') or '候选校验失败'}")
    anchor_existing = next((card for card in storage.list_cards(plan.plan_id, include_archived=True)
                            if itinerary_quality.is_anchor_card(card)
                            and interests.get(card.card_id)
                            and interests[card.card_id].poi_id == anchor_poi.get("poi_id")), None)
    anchor_card = storage.Card(
        plan_id=plan.plan_id, type="attraction", title=anchor_poi["title"],
        subtitle="往返行程锚点，不计入景点数量", city=anchor_poi.get("city") or plan.destination,
        stay_minutes=15, image_local=anchor_poi.get("image_local") or "/static/placeholder.svg",
        lat=anchor_poi["lat"], lng=anchor_poi["lng"], opening_hours=anchor_poi.get("opening_hours"),
        facts=[*(anchor_poi.get("facts") or []), {"k": "行程锚点", "v": "出发和返回地点，不计入景点数量与停留时间"}],
        tips=list(anchor_poi.get("tips") or []), links=list(anchor_poi.get("links") or []),
        source_urls=list(anchor_poi.get("source_urls") or []), status="planned",
    )
    anchor_card.card_id = anchor_existing.card_id if anchor_existing else storage.new_id("card")

    def route_model(origin, target, info):
        return storage.RouteCard(
            plan_id=plan.plan_id, from_card_id=origin.card_id, to_card_id=target.card_id,
            from_name=origin.title, to_name=target.title, mode=info["mode"],
            mode_user_confirmed=transit != "auto", distance_km=info["distance_km"],
            duration_min=info["duration_min"], map_image_local=info.get("map_image_local"),
            steps_text=info.get("steps_text") or [], source_urls=info.get("source_urls") or ["https://www.amap.com/"],
        )

    routes = []
    first_info = await route_info(anchor_poi, first)
    routes.append(route_model(anchor_card, cards[0], first_info))
    for index, (origin_card, target_card) in enumerate(zip(cards, cards[1:])):
        origin_poi = (first, lunch, second, third)[index]
        target_poi = (lunch, second, third, dinner)[index]
        info = await route_info(origin_poi, target_poi)
        routes.append(route_model(origin_card, target_card, info))
    last_info = await route_info(dinner, anchor_poi)
    routes.append(route_model(cards[-1], anchor_card, last_info))
    timing = itinerary_quality.composition_timing(plan, cards, routes)
    preferences = deepcopy(plan.quality_preferences or {})
    preferences.setdefault("day_anchors", {})["1"] = {
        "poi_id": anchor_poi.get("poi_id"), "title": anchor_poi["title"], "return_to_origin": True,
    }
    day_window = deepcopy(plan.day_windows[0])
    day_window["end_after_dinner"] = True
    scope = {
        "action": "compose_day", "target_types": ["meal"], "target_days": [1],
        "days_before": len(plan.day_windows), "anchor_poi_id": anchor_poi.get("poi_id"),
        "preserve_cards": [{"card_id": card.card_id, "title": card.title} for card in current_cards],
    }
    report.update({
        "timing": timing, "scope": scope, "anchor": anchor_card,
        "anchor_interest": {
            "poi_id": anchor_poi.get("poi_id"), "typecode": anchor_poi.get("typecode"),
            "features": anchor_poi.get("interest_tags", {}), "source": anchor_poi.get("data_source", "unknown"),
            "coord_system": anchor_poi.get("coord_system"),
        },
        "plan_patch": {
            "quality_preferences": preferences, "day_windows": [day_window],
            "base_stops": travel_bases.single_stop(plan.destination, 1),
        },
        "order_alternatives": [
            {"minutes": minutes, "kilometers": round(kilometers, 2), "poi_ids": ids}
            for minutes, kilometers, ids, _ in ordered_options
        ],
    })
    return {"cards": cards, "routes": routes, "report": report}
