"""真实候选池：按骨架扩充候选，模型只能从中选择编号。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import deepseek_decisions, planning_rules, searcher, travel_bases

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "candidates"
TYPE_FILTER = {
    "attraction": "110000|140000|060100|080000",
    "meal": "050000",
    "hotel": "100000",
}
DEFAULT_KEYWORD = {"attraction": "景点", "meal": "餐厅", "hotel": "酒店"}
BUFFER = {"attraction": 1.7, "meal": 1.5, "hotel": 1.6}
MIN_FETCH = {"attraction": 8, "meal": 6, "hotel": 4}
MAX_FETCH = {"attraction": 30, "meal": 24, "hotel": 10}
MAX_RADIUS_KM = {"attraction": 30.0, "meal": 12.0, "hotel": 15.0}


def slot_counts(skeleton: Any) -> Dict[str, int]:
    counts = {"attraction": 0, "meal": 0, "hotel": 0}
    for slot in getattr(skeleton, "slots", []):
        counts[slot.slot_type] = counts.get(slot.slot_type, 0) + 1
    return counts


def target_counts(skeleton: Any) -> Dict[str, int]:
    need = slot_counts(skeleton)
    targets: Dict[str, int] = {}
    for poi_type, need_count in need.items():
        if poi_type not in BUFFER:
            continue
        wanted = math.ceil(need_count * BUFFER[poi_type]) + 2
        targets[poi_type] = max(MIN_FETCH[poi_type], min(MAX_FETCH[poi_type], wanted))
    return targets


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = phi2 - phi1, math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def _center_of(candidates: Dict[str, List[Dict[str, Any]]]) -> Optional[tuple]:
    points = [(c["lat"], c["lng"]) for items in candidates.values() for c in items
              if c.get("lat") is not None and c.get("lng") is not None]
    if not points:
        return None
    return _median([p[0] for p in points]), _median([p[1] for p in points])


def _trim_far(items: List[Dict[str, Any]], center: Optional[tuple], max_km: float) -> List[Dict[str, Any]]:
    if not center:
        return items
    return [c for c in items if _distance_km(center[0], center[1], c["lat"], c["lng"]) <= max_km]


def _price_level(poi_type: str, cost: Optional[float]) -> Optional[str]:
    if cost is None:
        return None
    if poi_type == "hotel":
        return "经济" if cost < 300 else "中档" if cost < 800 else "高档"
    if poi_type == "attraction":
        return "免费" if cost <= 0 else None
    return "便宜" if cost < 60 else "中等" if cost < 150 else "高档"


def _float(value: Any) -> Optional[float]:
    try:
        number = float(str(value).replace("元", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize(item: Dict[str, Any], poi_type: str, cid: str) -> Optional[Dict[str, Any]]:
    base = searcher._amap_to_poi(item, poi_type)
    if not base or not searcher.suitable_poi(base, poi_type):
        return None
    if poi_type == "hotel" and travel_bases.lodging_excluded(base, {}):
        return None
    biz = item.get("biz_ext") or {}
    rating = _float(biz.get("rating"))
    cost = _float(biz.get("cost"))
    if rating is not None:
        base["facts"].append({"k": "高德评分", "v": f"{rating:g}/5"})
    hours = base.get("opening_hours") or biz.get("open_time") or biz.get("opentime2")
    if item.get("tel"):
        base["facts"].append({"k": "电话", "v": str(item["tel"])})
    if base.get("address"):
        base["facts"].append({"k": "地址", "v": base["address"]})
    base.update({
        "cid": cid, "rating": rating, "cost": cost,
        "district": str(item.get("adname") or item.get("cityname") or ""),
        "opening_hours": hours or None,
        "price_level": _price_level(poi_type, cost),
    })
    return base


async def _amap_pages(destination: str, poi_type: str, keywords: str, limit: int) -> Dict[str, Any]:
    if not searcher.AMAP_KEY or not destination:
        return {"pois": [], "failure": {"infocode": "configuration", "info": "no live POI provider"}}
    params = {"key": searcher.AMAP_KEY, "city": destination, "citylimit": "true",
              "keywords": keywords, "types": TYPE_FILTER[poi_type],
              "offset": min(max(limit, 1), 25), "page": 1, "extensions": "all"}
    async with searcher.httpx.AsyncClient(timeout=20) as client:
        result = await searcher._amap_query(client, params)
    return result


def _completeness(candidate: Dict[str, Any]) -> float:
    score = 0.0
    for field, weight in (("rating", 0.4), ("cost", 0.2), ("opening_hours", 0.2), ("district", 0.2)):
        if candidate.get(field):
            score += weight
    return score


def _budget_fit(candidate: Dict[str, Any], budget_level: str) -> float:
    cost = candidate.get("cost")
    if cost is None or candidate["type"] == "attraction":
        return 0.0
    if budget_level == "cheap":
        return 1.0 if cost <= 80 else -0.5 if cost >= 200 else 0.0
    if budget_level == "expensive":
        return 1.0 if cost >= 150 else -0.3
    return 1.0 if 60 <= cost <= 250 else 0.0


def rank(candidates: List[Dict[str, Any]], budget_level: str = "moderate") -> List[Dict[str, Any]]:
    def score(item: Dict[str, Any]) -> float:
        return (item.get("rating") or 3.0) * 2 + _completeness(item) + _budget_fit(item, budget_level)

    ordered = sorted(candidates, key=score, reverse=True)
    by_district: Dict[str, List[Dict[str, Any]]] = {}
    for item in ordered:
        by_district.setdefault(item.get("district") or "未知", []).append(item)
    spread: List[Dict[str, Any]] = []
    while any(by_district.values()):
        for district in list(by_district):
            bucket = by_district[district]
            if bucket:
                spread.append(bucket.pop(0))
            else:
                by_district.pop(district)
    return spread


def _dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = {}, []
    for item in items:
        key = item.get("poi_id") or item.get("title")
        if key in seen:
            previous = seen[key]
            previous["matched_queries"] = list(dict.fromkeys([
                *(previous.get("matched_queries") or []), *(item.get("matched_queries") or []),
            ]))
            continue
        seen[key] = item
        out.append(item)
    return out


def _fallback_query_plan(
    requirements: Dict[str, Any], interests: List[str], food_preferences: List[str],
) -> Dict[str, List[str]]:
    plan = {kind: [keyword] for kind, keyword in DEFAULT_KEYWORD.items()}
    plan["attraction"].extend(travel_bases.activity_hints(requirements, interests))
    plan["meal"].extend(food_preferences[:3])
    brands = requirements.get("hotel_brands") or []
    if requirements.get("hotel_chain") or brands:
        plan["hotel"].append(" ".join(brands or ["连锁", "品牌", "全季", "亚朵"]))
    if requirements.get("hotel_star_min") is not None:
        names = {1: "一星", 2: "二星", 3: "三星", 4: "四星", 5: "五星"}
        low = int(requirements["hotel_star_min"])
        high = int(requirements.get("hotel_star_max") or low)
        plan["hotel"].append(" ".join(names[value] for value in range(low, high + 1)))
    return {kind: list(dict.fromkeys(values)) for kind, values in plan.items()}


async def query_plan(
    destination: str,
    targets: Dict[str, int],
    requirements: Dict[str, Any],
    interests: List[str],
    food_preferences: List[str],
) -> tuple[Dict[str, List[str]], str]:
    fallback = _fallback_query_plan(requirements, interests, food_preferences)
    model = await deepseek_decisions.search_queries(
        destination, targets, requirements, interests, food_preferences,
    ) if not searcher.MOCK_MODE else None
    if not model:
        return fallback, "fallback"
    merged = {}
    for kind in DEFAULT_KEYWORD:
        merged[kind] = list(dict.fromkeys([
            DEFAULT_KEYWORD[kind], *(model.get(kind) or []), *(fallback.get(kind) or [])[1:],
        ]))[:6]
    return merged, "deepseek"


def _preference_trim(
    ordered: List[Dict[str, Any]], target: int, poi_type: str, requirements: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if poi_type == "hotel":
        matched = [item for item in ordered if travel_bases.lodging_requirement_status(item, requirements) == "match"]
        if matched:
            rest = [item for item in ordered if item not in matched]
            return (matched + rest)[:target]
    ratio = requirements.get("activity_ratio")
    if poi_type == "attraction" and isinstance(ratio, (int, float)) and ratio >= 0.6:
        preferred = [
            item for item in ordered
            if any(query != DEFAULT_KEYWORD["attraction"] for query in item.get("matched_queries") or [])
        ]
        quota = min(len(preferred), max(1, math.ceil(target * min(1.0, ratio))))
        rest = [item for item in ordered if item not in preferred]
        return (preferred[:quota] + rest + preferred[quota:])[:target]
    return ordered[:target]


async def gather(
    destination: str,
    skeleton: Any,
    *,
    budget_level: str = "moderate",
    interests: Optional[List[str]] = None,
    food_preferences: Optional[List[str]] = None,
    requirements: Optional[Dict[str, Any]] = None,
    plan_id: Optional[str] = None,
) -> Dict[str, Any]:
    targets = target_counts(skeleton)
    interests = interests or []
    food_preferences = food_preferences or []
    requirements = requirements or {}
    candidates: Dict[str, List[Dict[str, Any]]] = {}
    queries: Dict[str, List[str]] = {}
    failures: List[Dict[str, Any]] = []
    planned_queries, query_source = await query_plan(
        destination, targets, requirements, interests, food_preferences,
    )

    for poi_type, target in targets.items():
        keywords = planned_queries.get(poi_type) or [DEFAULT_KEYWORD[poi_type]]
        raw: List[Dict[str, Any]] = []
        if searcher.MOCK_MODE:
            raw = searcher.search_mock(poi_type, budget=budget_level, k=target, destination=destination)
            normalized = [dict(item, cid=f"{poi_type[0].upper()}{index:02d}", rating=None, cost=None,
                               district=None, data_source=item.get("data_source", "demo"))
                          for index, item in enumerate(raw, 1)]
        else:
            for keyword in keywords:
                result = await _amap_pages(destination, poi_type, keyword, limit=25)
                if result.get("failure"):
                    failures.append({"city": destination, "poi_type": poi_type, "keyword": keyword,
                                     "fatal": False, **result["failure"]})
                for item in result.get("pois") or []:
                    normalized_item = normalize(item, poi_type, cid="")
                    if normalized_item:
                        normalized_item["matched_queries"] = [keyword]
                        raw.append(normalized_item)
            normalized = _dedupe(raw)
            center = _center_of({poi_type: normalized})
            normalized = _trim_far(normalized, center, MAX_RADIUS_KM.get(poi_type, 30.0))
            normalized = _preference_trim(rank(normalized, budget_level), target, poi_type, requirements)
            for index, item in enumerate(normalized, 1):
                item["cid"] = f"{poi_type[0].upper()}{index:02d}"
            if not normalized and failures:
                failures[-1]["fatal"] = True
        queries[poi_type] = keywords
        candidates[poi_type] = normalized[:target]

    counts = {key: len(value) for key, value in candidates.items()}
    meta = {"destination": destination, "targets": targets, "counts": counts, "queries": queries,
            "query_source": query_source, "slots": slot_counts(skeleton),
            "mock": bool(searcher.MOCK_MODE), "failures": failures}
    if plan_id:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (CACHE_DIR / f"{plan_id}.json").write_text(
                json.dumps({"meta": meta, "candidates": candidates}, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
    return {"candidates": candidates, "meta": meta}


def summary_text(meta: Dict[str, Any]) -> str:
    counts = meta.get("counts") or {}
    slots = meta.get("slots") or {}
    return (f"景点 {counts.get('attraction', 0)} 个（需 {slots.get('attraction', 0)}）、"
            f"餐厅 {counts.get('meal', 0)} 家（需 {slots.get('meal', 0)}）、"
            f"住宿 {counts.get('hotel', 0)} 家（需 {slots.get('hotel', 0)}）")


def reindex(pool: Dict[str, List[Dict[str, Any]]]) -> None:
    for kind, items in pool.items():
        for index, item in enumerate(items, 1):
            item["cid"] = f"{kind[0].upper()}{index:02d}"


async def extend_missing_meals(
    skeleton: Any,
    missing_slots: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    pool: Dict[str, List[Dict[str, Any]]],
    requirements: Optional[Dict[str, Any]] = None,
    base_stops: Optional[List[Dict[str, Any]]] = None,
    exclude_poi_ids=None,
    previous_queries: Optional[List[Dict[str, Any]]] = None,
    max_queries: int = 6,
    preference_queries: Optional[List[str]] = None,
) -> Dict[str, Any]:
    requirements = requirements or {}
    base_stops = base_stops or []
    row_by_slot = {
        (row.get("day") or 1, row.get("slot_index") if row.get("slot_index") is not None else 0): row
        for row in rows
    }
    seen = {
        item.get("poi_id") or "title:" + str(item.get("title", "")).casefold()
        for item in pool.get("meal", [])
    }
    queried = {
        (
            item.get("city") or "", round(float(item["lat"]), 5), round(float(item["lng"]), 5),
            float(item.get("radius_km") or 5.0), item.get("keyword") or "",
        )
        for item in previous_queries or []
        if isinstance(item.get("lat"), (int, float)) and isinstance(item.get("lng"), (int, float))
    }
    queries, failures = [], []
    added = 0
    for missing in missing_slots:
        if missing.get("type") != "meal" or len(queries) >= max_queries:
            continue
        day = int(missing["day"])
        day_slots = [slot for slot in skeleton.slots if slot.day == day]
        slot = next((
            item for item in day_slots
            if missing.get("slot_index") is not None and item.slot_index == missing["slot_index"]
        ), None) or next((item for item in day_slots if item.start == missing.get("start")), None)
        if slot is None:
            continue
        anchor_slots, period = planning_rules.meal_anchor_slots(day_slots, slot)
        anchors = [
            row_by_slot[(anchor.day, anchor.slot_index)] for anchor in anchor_slots
            if (anchor.day, anchor.slot_index) in row_by_slot
            and row_by_slot[(anchor.day, anchor.slot_index)].get("type") == "attraction"
            and isinstance(row_by_slot[(anchor.day, anchor.slot_index)].get("lat"), (int, float))
            and isinstance(row_by_slot[(anchor.day, anchor.slot_index)].get("lng"), (int, float))
        ]
        if not anchors:
            continue
        lat = sum(row["lat"] for row in anchors) / len(anchors)
        lng = sum(row["lng"] for row in anchors) / len(anchors)
        city = travel_bases.city_for_day(base_stops, day) or travel_bases.normalize_city(anchors[0].get("city"))
        radius = planning_rules.meal_max_distance(requirements)
        keywords = ["", *(preference_queries or [])[:3]]
        for keyword in keywords:
            if len(queries) >= max_queries:
                break
            query_key = (city, round(lat, 5), round(lng, 5), radius, keyword)
            if query_key in queried:
                continue
            queried.add(query_key)
            hint = keyword.replace(city, "").strip() if keyword else ""
            result = await searcher.search_meals_around(
                city, lat, lng, radius_km=radius, k=12, exclude_poi_ids=exclude_poi_ids, hint=hint,
            )
            failures.extend(result.get("failures") or [])
            new_items = []
            for item in result.get("pois") or []:
                identity = item.get("poi_id") or "title:" + str(item.get("title", "")).casefold()
                if identity in seen:
                    continue
                seen.add(identity)
                item["matched_queries"] = [keyword] if keyword else []
                new_items.append(item)
            pool.setdefault("meal", []).extend(new_items)
            added += len(new_items)
            queries.append({
                "day": day, "slot_index": slot.slot_index, "period": period, "keyword": keyword,
                "city": city, "lat": lat, "lng": lng, "radius_km": radius, "added": len(new_items),
            })
    reindex(pool)
    return {"added": added, "queries": queries, "failures": failures}


async def extend_preference_candidates(
    pool: Dict[str, List[Dict[str, Any]]],
    base_stops: List[Dict[str, Any]],
    queries: Dict[str, List[str]],
    exclude_poi_ids=None,
    previous_queries: Optional[List[Dict[str, Any]]] = None,
    max_queries: int = 4,
) -> Dict[str, Any]:
    seen = {
        (kind, item.get("poi_id") or "title:" + str(item.get("title", "")).casefold())
        for kind, items in pool.items() for item in items
    }
    queried = {
        (item.get("city") or "", item.get("type") or "", item.get("keyword") or "")
        for item in previous_queries or [] if item.get("keyword")
    }
    records, failures = [], []
    added = 0
    for stop in base_stops or []:
        city = travel_bases.normalize_city(stop.get("city"))
        if not city:
            continue
        for kind in ("attraction", "hotel"):
            for keyword in (queries.get(kind) or [])[:3]:
                if len(records) >= max_queries or keyword == DEFAULT_KEYWORD[kind]:
                    continue
                key = (city, kind, keyword)
                if key in queried:
                    continue
                queried.add(key)
                result = await searcher.search_pois_result(
                    city, kind, k=20, hint=keyword, exclude_poi_ids=exclude_poi_ids,
                )
                failures.extend(result.get("failures") or [])
                new_items = []
                for item in result.get("pois") or []:
                    identity = (kind, item.get("poi_id") or "title:" + str(item.get("title", "")).casefold())
                    if identity in seen:
                        continue
                    seen.add(identity)
                    item["matched_queries"] = [keyword]
                    new_items.append(item)
                pool.setdefault(kind, []).extend(new_items)
                added += len(new_items)
                records.append({"city": city, "type": kind, "keyword": keyword, "added": len(new_items)})
    reindex(pool)
    return {"added": added, "queries": records, "failures": failures}
