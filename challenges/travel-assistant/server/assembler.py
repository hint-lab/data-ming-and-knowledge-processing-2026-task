"""Assemble cards and routes from validated POIs, preserving local edits."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlmodel import select

from . import amap, card_images, conversation_actions, deepseek_decisions, llm, planning_rules, poi_features, preferences, retriever, searcher, storage, travel_bases, verifier
from .schemas import Skeleton

_PLACEHOLDER_IMAGE = "/static/placeholder.svg"


async def _polish_batch(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    if not items or not llm.llm_ready():
        return {}
    lines = []
    for item in items:
        facts = "；".join(f"{fact['k']}:{fact['v']}" for fact in item["facts"]) or "无"
        lines.append(f"{item['card_id']}|类型:{item['type']}|名称:{item['title']}|事实:{facts}")
    prompt = (
        "你是旅游卡片文案助手。根据每张卡的事实写一句副标题(≤28字)和一条贴心提示(≤28字)。"
        "只能使用事实里出现过的数字，不得编造任何数字、评分、价格。"
        '输出JSON：{"结果":[{"card_id":"...","subtitle":"...","tip":"..."}]}。输入：\n' + "\n".join(lines)
    )
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=1400)
        data = llm.extract_json(raw)
        results = (data or {}).get("结果") if isinstance(data, dict) else None
        if not results:
            return {}
        out = {}
        by_id = {item["card_id"]: item for item in items}
        for row in results:
            item = by_id.get(row.get("card_id"))
            if not item:
                continue
            whitelist = verifier.facts_whitelist(item["facts"])
            entry = {}
            subtitle = verifier.sanitize_text(str(row.get("subtitle", "")), whitelist)[:40]
            tip = verifier.sanitize_text(str(row.get("tip", "")), whitelist)[:40]
            if subtitle:
                entry["subtitle"] = subtitle
            if tip:
                entry["tip"] = tip
            if entry:
                out[row["card_id"]] = entry
        return out
    except Exception:
        return {}


def _located(poi: Dict[str, Any]) -> bool:
    return isinstance(poi.get("lat"), (int, float)) and isinstance(poi.get("lng"), (int, float))


def _distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    from .mock_data import haversine_km
    if not _located(a) or not _located(b):
        return 0.0
    return haversine_km(a["lat"], a["lng"], b["lat"], b["lng"])


def _city(poi: Dict[str, Any]) -> str:
    return travel_bases.normalize_city(poi.get("city"))


def _centroid(pois: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    located = [poi for poi in pois if _located(poi)]
    if not located:
        return None
    return {"lat": sum(poi["lat"] for poi in located) / len(located),
            "lng": sum(poi["lng"] for poi in located) / len(located)}


def _identity(poi: Dict[str, Any]) -> str:
    return poi.get("poi_id") or "title:" + " ".join(str(poi.get("title", "")).split()).casefold()


def _existing_poi(card: storage.Card, interest: Optional[storage.CardInterest]) -> Dict[str, Any]:
    return {
        "poi_id": interest.poi_id if interest else None,
        "typecode": interest.typecode if interest else None,
        "interest_tags": interest.features if interest else {},
        "tag_source": interest.source if interest else "unknown",
        "coord_system": interest.coord_system if interest else None,
        "title": card.title, "subtitle": card.subtitle, "type": card.type, "city": card.city,
        "lat": card.lat, "lng": card.lng, "stay_minutes": card.stay_minutes,
        "image_local": card.image_local, "price_level": card.price_level,
        "opening_hours": card.opening_hours, "facts": [dict(fact) for fact in card.facts],
        "tips": list(card.tips), "links": [dict(link) for link in card.links],
        "source_urls": list(card.source_urls), "day": card.day, "end_day": card.end_day,
        "slot_index": card.slot_index, "source_card_id": card.card_id, "_existing": True,
    }


def _select_slots(skeleton: Skeleton, pool: Dict[str, List[Dict[str, Any]]], requirements: Dict[str, Any],
                  optimize=False, base_stops=None, existing_by_slot=None, preferred_by_slot=None,
                  frozen_slots=None, meal_anchor_overrides=None):
    selected, missing = {}, []
    existing_by_slot = existing_by_slot or {}
    preferred_by_slot = preferred_by_slot or {}
    frozen_slots = set(frozen_slots or ())
    meal_anchor_overrides = meal_anchor_overrides or {}
    missing_reasons = {}
    existing_hotels = [poi for poi in existing_by_slot.values() if poi["type"] == "hotel"]
    used = {_identity(poi) for poi in existing_by_slot.values()}
    previous_center = None
    previous_hotel = None
    previous_city = None
    hotel_by_city = {}
    stops = base_stops or []
    transfer_days = {int(day) for day in requirements.get("transfer_days", [])}

    def entertainment_required() -> bool:
        ratio = requirements.get("activity_ratio")
        if not isinstance(ratio, (int, float)) or ratio < 0.6:
            return False
        chosen = [*existing_by_slot.values(), *selected.values()]
        if any(poi and poi.get("type") == "attraction" and travel_bases.has_entertainment_evidence(poi) for poi in chosen):
            return False
        return any(travel_bases.has_entertainment_evidence(poi) for poi in pool.get("attraction", []))

    def meal_allowed(poi: Dict[str, Any]) -> bool:
        required_foods = travel_bases.positive_food_preferences(requirements)
        if not required_foods:
            return True
        chosen_by_slot = {**existing_by_slot, **selected}
        chosen = list(chosen_by_slot.values())
        uncovered = travel_bases.missing_food_preferences(chosen, requirements)
        if not uncovered:
            return True
        pool_has_uncovered = any(
            travel_bases.meal_matches_preference(candidate, preference)
            for candidate in pool.get("meal", []) for preference in uncovered
        )
        if pool_has_uncovered and not any(
            travel_bases.meal_matches_preference(poi, preference) for preference in uncovered
        ):
            return False
        meal_slots = sum(slot.slot_type == "meal" for slot in skeleton.slots)
        chosen_meals = sum(poi is not None and poi.get("type") == "meal" for poi in chosen)
        if chosen_meals + 1 >= meal_slots:
            full_coverage_exists = any(
                all(travel_bases.meal_matches_preference(candidate, preference) for preference in uncovered)
                for candidate in pool.get("meal", [])
            )
            if full_coverage_exists:
                return all(travel_bases.meal_matches_preference(poi, preference) for preference in uncovered)
        return True

    def take(kind: str, center=None, preferred=None, allowed_city=None,
             max_distance=None, anchor_districts=(), miss_key=None, period=""):
        candidates = []
        for index, poi in enumerate(pool[kind]):
            if _identity(poi) in used or (_city(poi) and allowed_city and _city(poi) != allowed_city):
                continue
            if kind == "attraction" and entertainment_required() and not travel_bases.has_entertainment_evidence(poi):
                continue
            if kind == "hotel" and travel_bases.lodging_excluded(poi, requirements):
                continue
            if kind == "hotel" and travel_bases.lodging_requirement_status(poi, requirements) not in {"match", "not_required"}:
                continue
            if kind == "meal" and not meal_allowed(poi):
                continue
            if kind == "meal" and center is not None and max_distance is not None:
                if not _located(poi) or _distance(poi, center) > max_distance:
                    continue
            candidates.append((index, poi))
        if not candidates:
            if miss_key is not None and max_distance is not None:
                distances = [
                    _distance(poi, center) for poi in pool[kind]
                    if _located(poi) and (not _city(poi) or not allowed_city or _city(poi) == allowed_city)
                ]
                diagnostic = f"；同城候选 {len(distances)} 家，最近约 {min(distances):.1f} 公里" if distances else "；同城无坐标候选"
                missing_reasons[miss_key] = (
                    f"{period}景点 {max_distance:g} 公里内无合格餐饮，未用远端餐饮补位" + diagnostic
                )
            return None
        if center is None or not any(_located(poi) for _, poi in candidates):
            _, poi = candidates[0]
        else:
            def score(item):
                index, poi = item
                distance = _distance(poi, center) if _located(poi) else 500.0
                brand_penalty = travel_bases.lodging_preference_penalty(poi, requirements) if kind == "hotel" else 0.0
                distance_penalty = 1000.0 if distance > float(requirements.get("max_leg_km", 50)) else 0.0
                continuity = 0.2 * _distance(poi, preferred) if preferred and _located(poi) else 0.0
                district_penalty = 1.5 if anchor_districts and poi.get("district") not in anchor_districts else 0.0
                activity_bonus = 8.0 * travel_bases.activity_preference_score(poi, requirements) if kind == "attraction" else 0.0
                return distance + brand_penalty + distance_penalty + continuity + district_penalty + index * 0.01 - activity_bonus
            _, poi = min(candidates, key=score)
        used.add(_identity(poi))
        return poi

    def suggested(slot, kind: str, center=None, allowed_city=None, max_distance=None):
        poi = preferred_by_slot.get((slot.day, slot.slot_index))
        if not poi or poi.get("type") != kind:
            return None
        if kind != "hotel" and _identity(poi) in used:
            return None
        if kind == "attraction" and entertainment_required() and not travel_bases.has_entertainment_evidence(poi):
            return None
        if _city(poi) and allowed_city and _city(poi) != allowed_city:
            return None
        if kind == "hotel" and travel_bases.lodging_excluded(poi, requirements):
            return None
        if kind == "hotel" and travel_bases.lodging_requirement_status(poi, requirements) not in {"match", "not_required"}:
            return None
        if kind == "meal" and not meal_allowed(poi):
            return None
        if kind == "meal" and center is not None and max_distance is not None:
            if not _located(poi) or _distance(poi, center) > max_distance:
                return None
        used.add(_identity(poi))
        return poi

    days = sorted({slot.day for slot in skeleton.slots})
    for day in days:
        slots = [slot for slot in skeleton.slots if slot.day == day]
        day_city = travel_bases.city_for_day(stops, day) or (None if day in transfer_days else previous_city)
        attractions = []
        for slot in (slot for slot in slots if slot.slot_type == "attraction"):
            key = (slot.day, slot.slot_index)
            if key in frozen_slots:
                poi = existing_by_slot.get(key)
            elif key in existing_by_slot:
                poi = existing_by_slot[key]
            else:
                poi = suggested(slot, "attraction", allowed_city=day_city)
                if poi is None:
                    poi = take("attraction", _centroid(attractions) or previous_center, allowed_city=day_city)
            selected[key] = poi
            if poi:
                attractions.append(poi)
                day_city = day_city or _city(poi) or None
        day_center = _centroid(attractions) or previous_center
        for slot in (slot for slot in slots if slot.slot_type == "meal"):
            key = (slot.day, slot.slot_index)
            anchor_slots, period = planning_rules.meal_anchor_slots(slots, slot)
            anchor_slots = meal_anchor_overrides.get((slot.day, slot.slot_index), anchor_slots)
            anchor_pois = [selected[(anchor.day, anchor.slot_index)] for anchor in anchor_slots
                           if selected.get((anchor.day, anchor.slot_index))]
            anchor_districts = {poi.get("district") for poi in anchor_pois if poi.get("district")}
            anchor_center = _centroid(anchor_pois)
            if key in frozen_slots:
                meal = existing_by_slot.get(key)
            else:
                meal = existing_by_slot.get(key) or suggested(
                    slot, "meal", anchor_center or day_center, allowed_city=day_city,
                    max_distance=planning_rules.meal_max_distance(requirements) if anchor_center else None)
                if meal is None:
                    meal = take("meal", anchor_center or day_center, allowed_city=day_city,
                                max_distance=planning_rules.meal_max_distance(requirements) if anchor_center else None,
                                anchor_districts=anchor_districts, miss_key=key, period=period)
            selected[key] = meal
        for slot in (slot for slot in slots if slot.slot_type == "hotel"):
            key = (slot.day, slot.slot_index)
            poi = existing_by_slot.get(key)
            if key not in frozen_slots:
                if poi is None:
                    poi = next((hotel for hotel in existing_hotels
                                if (hotel.get("day") or 1) <= day < (hotel.get("end_day") or hotel["day"] + 1)
                                and (not day_city or not _city(hotel) or _city(hotel) == day_city)), None)
                if poi is None and day_city in hotel_by_city:
                    poi = hotel_by_city[day_city]
                if poi is None:
                    poi = suggested(slot, "hotel", day_center, allowed_city=day_city)
                if poi is None:
                    poi = take("hotel", day_center, previous_hotel, allowed_city=day_city)
                    if poi:
                        hotel_by_city[day_city] = poi
            selected[key] = poi
            if poi:
                previous_hotel = poi
        for slot in slots:
            if selected.get((slot.day, slot.slot_index)) is None:
                item = {"day": slot.day, "type": slot.slot_type, "slot_index": slot.slot_index, "start": slot.start}
                if (slot.day, slot.slot_index) in missing_reasons:
                    item["reason"] = missing_reasons[(slot.day, slot.slot_index)]
                elif day_city:
                    item["reason"] = f"仅使用{day_city}候选，未以跨城地点补足"
                missing.append(item)
        previous_city = day_city or previous_city
        previous_center = day_center
    if optimize:
        from itertools import permutations
        for day in days:
            slots = [slot for slot in skeleton.slots if slot.day == day]
            attraction_slots = [slot for slot in slots if slot.slot_type == "attraction" and selected.get((day, slot.slot_index))]
            attractions = [selected[(day, slot.slot_index)] for slot in attraction_slots]
            if len(attraction_slots) < 2:
                continue
            def cost(order):
                assignment = {slot.slot_index: poi for slot, poi in zip(attraction_slots, order)}
                sequence = [assignment.get(slot.slot_index, selected.get((day, slot.slot_index))) for slot in slots]
                return sum(_distance(a, b) for a, b in zip(sequence, sequence[1:]) if a and b)
            best = min(permutations(attractions), key=lambda order: (cost(order), [_identity(poi) for poi in order]))
            if cost(best) < cost(attractions):
                for slot, poi in zip(attraction_slots, best):
                    selected[(day, slot.slot_index)] = poi
    return [(slot, selected.get((slot.day, slot.slot_index))) for slot in skeleton.slots], missing


async def build_itinerary(
    plan_id: str,
    skeleton: Skeleton,
    destination: str,
    budget: str = "moderate",
    transit_mode: str = "auto",
    food_preferences: Optional[List[str]] = None,
    interests: Optional[List[str]] = None,
    requirements: Optional[Dict[str, Any]] = None,
    exclude_poi_ids=None,
    route_optimize: bool = False,
    persist: bool = True,
    details: bool = False,
    base_stops=None,
    existing_cards=None,
    target_types=None,
    target_days=None,
    target_card_ids=None,
    pool=None,
    selection=None,
    meal_anchor_overrides=None,
):
    requirements = requirements or {}
    food_preferences = food_preferences or []
    interests = [interest for interest in interests or [] if interest not in (requirements.get("negative_interests") or [])]
    existing_cards = list(existing_cards or [])
    target_types = set(target_types or ())
    target_days = set(target_days or ())
    with storage._session() as session:
        interests_by_card = {row.card_id: row for row in session.exec(select(storage.CardInterest).where(
            storage.CardInterest.plan_id == plan_id)).all()}
    existing_by_slot = {}
    for card in existing_cards:
        targeted = conversation_actions.card_matches_scope(card, target_types, target_days, target_card_ids)
        if not targeted:
            existing_by_slot[(card.day or 1, card.slot_index or 0)] = _existing_poi(card, interests_by_card.get(card.card_id))
    target_card_slots = {
        (card.day or 1, card.slot_index or 0)
        for card in existing_cards if card.card_id in set(target_card_ids or ())
    }
    frozen_slots = set()
    for slot in skeleton.slots:
        key = (slot.day, slot.slot_index)
        if route_optimize and key not in existing_by_slot:
            frozen_slots.add(key)
        elif target_types or target_days:
            if (target_days and slot.day not in target_days) or (target_types and slot.slot_type not in target_types):
                frozen_slots.add(key)
        elif target_card_ids and key not in target_card_slots:
            frozen_slots.add(key)

    needed = {
        kind: sum(
            slot.slot_type == kind
            and (slot.day, slot.slot_index) not in existing_by_slot
            and (slot.day, slot.slot_index) not in frozen_slots
            for slot in skeleton.slots
        )
        for kind in ("attraction", "meal", "hotel")
    }
    existing_hotels = [poi for poi in existing_by_slot.values() if poi["type"] == "hotel"]
    needed["hotel"] = sum(
        slot.slot_type == "hotel"
        and (slot.day, slot.slot_index) not in frozen_slots
        and not any(
            (hotel.get("day") or 1) <= slot.day < (hotel.get("end_day") or hotel["day"] + 1)
            for hotel in existing_hotels)
        for slot in skeleton.slots)
    stops = list(base_stops or [])
    failures = []
    attraction_hints = travel_bases.activity_hints(requirements, interests)
    hotel_hints = []
    if requirements.get("hotel_chain") or requirements.get("hotel_brands"):
        hotel_hints.extend(requirements.get("hotel_brands") or ["连锁", "全季", "亚朵", "如家"])
    if requirements.get("hotel_star_min") is not None:
        star_names = {1: "一星", 2: "二星", 3: "三星", 4: "四星", 5: "五星"}
        low = int(requirements["hotel_star_min"])
        high = int(requirements.get("hotel_star_max") or low)
        hotel_hints.extend(star_names[value] for value in range(low, high + 1))
    if not stops and destination not in travel_bases._BROAD_DESTINATIONS:
        stops = travel_bases.single_stop(destination, max(slot.day for slot in skeleton.slots))
    provided_pool = pool
    pool = provided_pool if provided_pool is not None else {"attraction": [], "meal": [], "hotel": []}
    if not stops and provided_pool is not None:
        stops = await deepseek_decisions.choose_base(
            destination, pool, max(slot.day for slot in skeleton.slots), requirements, attraction_hints,
        )
        if not stops:
            stops = travel_bases.choose_base_from_pool(
                pool.get("attraction", []), max(slot.day for slot in skeleton.slots), attraction_hints,
            )
    if not stops and provided_pool is None:
        result = await searcher.search_pois_result(destination, "attraction", budget=budget, k=30,
                                                  hint=" ".join(attraction_hints), exclude_poi_ids=exclude_poi_ids)
        failures.extend(result["failures"])
        stops = travel_bases.choose_base_from_pool(result["pois"], max(slot.day for slot in skeleton.slots), attraction_hints)
    if not stops:
        stops = travel_bases.single_stop(destination, max(slot.day for slot in skeleton.slots))
    cities = list(dict.fromkeys(stop["city"] for stop in stops))
    top_ups = []

    def slot_needed(slot):
        key = (slot.day, slot.slot_index)
        if key in existing_by_slot or key in frozen_slots:
            return False
        if slot.slot_type == "hotel":
            return not any(
                (hotel.get("day") or 1) <= slot.day < (hotel.get("end_day") or hotel["day"] + 1)
                for hotel in existing_hotels
            )
        return True

    for city in cities:
        city_days = {
            day
            for stop in stops if travel_bases.normalize_city(stop["city"]) == travel_bases.normalize_city(city)
            for day in range(int(stop["start_day"]), int(stop["end_day"]) + 1)
        }
        city_slots = [slot for slot in skeleton.slots if slot.day in city_days]
        for kind in ("attraction", "meal", "hotel"):
            if not needed[kind]:
                continue
            required = sum(slot.slot_type == kind and slot_needed(slot) for slot in city_slots)
            if kind == "hotel":
                required = int(required > 0)
            if not required:
                continue
            eligible = sum(
                (not _city(poi) or _city(poi) == travel_bases.normalize_city(city))
                and (kind != "hotel" or travel_bases.lodging_requirement_status(poi, requirements) == "match")
                for poi in pool[kind]
            )
            if provided_pool is not None and eligible >= required:
                continue
            if kind == "meal":
                hint = " ".join(food_preferences)
            elif kind == "attraction":
                hint = " ".join(attraction_hints)
            else:
                hint = " ".join(hotel_hints)
            result = await searcher.search_pois_result(city, kind, budget=budget,
                                                      k=min(50, max(12, required * 2 + 4)),
                                                      hint=hint, exclude_poi_ids=exclude_poi_ids)
            failures.extend(result["failures"])
            pool[kind].extend(result["pois"])
            if provided_pool is not None:
                top_ups.append({
                    "city": city, "type": kind, "required": required,
                    "existing": eligible, "added": len(result["pois"]),
                })
    current_profile = preferences.profile(plan_id)
    for kind in pool:
        unique = {_identity(poi): poi for poi in pool[kind] if not (kind == "hotel" and travel_bases.lodging_excluded(poi, requirements))}
        candidates = list(unique.values())
        for poi in candidates:
            poi.setdefault("city", cities[0] if len(cities) == 1 else poi.get("city"))
            poi.setdefault("source_urls", [])
        ranked = preferences.rank(await poi_features.enrich(candidates), current_profile)
        if kind == "attraction" and requirements.get("activity_ratio") is not None:
            ranked.sort(key=lambda poi: -travel_bases.activity_preference_score(poi, requirements))
        elif kind == "hotel":
            ranked.sort(key=lambda poi: travel_bases.lodging_preference_penalty(poi, requirements))
        pool[kind] = ranked

    selected, missing = _select_slots(skeleton, pool, requirements, optimize=route_optimize,
                                     base_stops=stops, existing_by_slot=existing_by_slot,
                                     preferred_by_slot=selection, frozen_slots=frozen_slots,
                                     meal_anchor_overrides=meal_anchor_overrides)
    card_rows = []
    hotel_rows = {}
    for slot, poi in selected:
        if poi is None:
            continue
        identity = _identity(poi)
        if slot.slot_type == "hotel" and identity in hotel_rows:
            row = hotel_rows[identity]
            row["end_day"] = max(row["end_day"], slot.day + 1)
            continue
        facts = [dict(fact) for fact in poi.get("facts", [])]
        if poi.get("recommendation_reason") and not poi.get("_existing"):
            facts.insert(0, {"k": "偏好排序依据", "v": poi["recommendation_reason"]})
        fact_keys = {fact.get("k") for fact in facts}
        if slot.slot_type == "hotel" and poi.get("brand") and "品牌线索" not in fact_keys:
            facts.append({"k": "品牌线索", "v": f"{poi['brand']}（待核实）"})
        if slot.slot_type == "hotel" and poi.get("hotel_stars") and "星级线索" not in fact_keys:
            stars = "/".join(str(value) for value in poi["hotel_stars"])
            facts.append({"k": "星级线索", "v": f"{stars} 星（{poi.get('hotel_star_source') or '供应方字段'}，待核实）"})
        if slot.slot_type == "hotel" and requirements.get("hotel_chain") and not poi.get("brand"):
            facts.append({"k": "品牌信息", "v": "未从返回资料或名称中识别，待核实"})
        if slot.slot_type == "hotel" and requirements.get("hotel_star_min") is not None and not poi.get("hotel_stars"):
            facts.append({"k": "星级信息", "v": "未从返回资料或名称中识别，待核实"})
        row = {
            "plan_id": plan_id,
            "interest_data": {"poi_id": poi.get("poi_id"), "typecode": poi.get("typecode"),
                "features": poi.get("interest_tags", {}), "source": poi.get("tag_source", "unknown"),
                "coord_system": poi.get("coord_system")},
            "type": slot.slot_type, "title": poi["title"], "subtitle": poi.get("subtitle", ""),
            "city": _city(poi) or travel_bases.city_for_day(stops, slot.day) or destination,
            "stay_minutes": poi.get("stay_minutes") or 90,
            "image_local": poi.get("image_local") or _PLACEHOLDER_IMAGE,
            "lat": poi.get("lat"), "lng": poi.get("lng"), "price_level": poi.get("price_level"),
            "opening_hours": poi.get("opening_hours"), "facts": facts, "tips": list(poi.get("tips", [])),
            "links": poi.get("links") or [{"label": "查看来源", "url": url} for url in poi.get("source_urls", [])][:3],
            "source_urls": poi.get("source_urls") or [], "status": "planned", "day": slot.day,
            "end_day": slot.day + 1 if slot.slot_type == "hotel" else None, "slot_index": slot.slot_index,
            "_slot": slot.start, "_existing": poi.get("_existing", False),
            "_source_card_id": poi.get("source_card_id"), "_photo_urls": poi.get("photo_urls", []),
        }
        if slot.slot_type == "hotel":
            hotel_rows[identity] = row
        if not row["_existing"]:
            verifier.verify_card_payload(row)
        card_rows.append(row)
    for row in hotel_rows.values():
        nights = row["end_day"] - row["day"]
        row["facts"] = [fact for fact in row["facts"] if fact.get("k") != "安排"]
        row["facts"].append({"k": "安排", "v": f"连续住宿 {nights} 晚" if nights > 1 else "当晚住宿"})

    images = await card_images.photos_for_pois(card_rows, commons=True)
    for row in card_rows:
        photo = images.get(row["interest_data"].get("poi_id"))
        if photo and not row["_existing"]:
            card_images.apply_photo(row, photo)
    polish_input = [{"card_id": str(index), "type": row["type"], "title": row["title"], "facts": row["facts"]}
                    for index, row in enumerate(card_rows) if not row["_existing"]]
    polished = await _polish_batch(polish_input)
    for index, row in enumerate(card_rows):
        values = polished.get(str(index))
        if values:
            row["subtitle"] = values.get("subtitle") or row["subtitle"]
            if values.get("tip"):
                row["tips"] = [values["tip"]] + row["tips"]

    cards = []
    for row in card_rows:
        data = {key: value for key, value in row.items() if not key.startswith("_")}
        if persist:
            card = storage.create_itinerary_card(data)
        else:
            interest = data.pop("interest_data", None)
            card = storage.Card(**data)
            card.card_id = storage.new_id("card")
            data["interest_data"] = interest
        cards.append(card)
    if persist:
        for card in cards:
            text = f"{card.title}（{card.type}）" + " ".join(f"{fact['k']}:{fact['v']}" for fact in card.facts)
            retriever.index("card", card.card_id, plan_id, text, {"title": card.title, "type": card.type})

    report = {"missing_slots": missing, "warnings": [], "rows": card_rows, "route_optimized": route_optimize,
              "base_stops": stops, "search_failures": failures, "top_ups": top_ups}
    route_rows = []
    by_day = {}
    for card in cards:
        by_day.setdefault(card.day or 0, []).append(card)
    for day in sorted(by_day):
        day_cards = sorted((card for card in by_day[day] if card.status == "planned"), key=lambda card: card.slot_index or 0)
        for origin_card, target_card in zip(day_cards, day_cards[1:]):
            origin = {**_poi_of(origin_card), "city": origin_card.city or destination}
            target = {**_poi_of(target_card), "city": target_card.city or destination}
            mode = amap.recommended_mode(origin, target) if transit_mode == "auto" else transit_mode
            existing = storage.find_route(plan_id, origin_card.card_id, target_card.card_id, mode) if persist else None
            if existing:
                route_rows.append(existing)
                continue
            info = await amap.compute_route(origin, target, mode)
            if max(_distance(_poi_of(origin_card), _poi_of(target_card)), float(info.get("distance_km") or 0)) > float(requirements.get("max_leg_km", 50)):
                report["warnings"].append(
                    f"第 {day} 天「{origin_card.title}」到「{target_card.title}」约 {info['distance_km']:.1f} 公里，"
                    f"超过单段参考上限 {float(requirements.get('max_leg_km', 50)):g} 公里；候选不足时保留并明确提示，请确认是否接受跨区/换城。")
            route_data = {
                "plan_id": plan_id, "from_card_id": origin_card.card_id, "to_card_id": target_card.card_id,
                "from_name": origin_card.title, "to_name": target_card.title, "mode": mode,
                "mode_user_confirmed": transit_mode != "auto", "distance_km": info["distance_km"],
                "duration_min": info["duration_min"], "map_image_local": info.get("map_image_local"),
                "steps_text": info.get("steps_text") or [], "source_urls": info.get("source_urls") or ["https://www.amap.com/"],
            }
            route = storage.create_route(route_data) if persist else storage.RouteCard(**route_data)
            route_rows.append(route)
            if persist:
                retriever.index("route", route.route_id, plan_id,
                                f"路线 {origin_card.title}→{target_card.title} {route.mode} {route.distance_km}公里 {route.duration_min}分钟")
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    if details:
        return cards, route_rows, report
    return cards, route_rows


def _poi_of(card: storage.Card) -> Dict[str, Any]:
    return {"title": card.title, "lat": card.lat, "lng": card.lng}
