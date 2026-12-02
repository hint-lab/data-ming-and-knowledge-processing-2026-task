"""POI search: mock (MOCK_MODE) or Bocha web-search + Tavily fallback (design doc §3, Task 12)."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import os
import re
import math
import time
from urllib.parse import quote, urlsplit
from typing import Any, Dict, List, Optional

import httpx

from . import mock_data, share_links, travel_bases
from .card_images import extract_photo_urls
from .llm import MOCK_MODE

BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
AMAP_KEY = os.getenv("AMAP_KEY", "").strip()
AMAP_POI_URL = "https://restapi.amap.com/v3/place/text"
AMAP_AROUND_URL = "https://restapi.amap.com/v3/place/around"
AMAP_POI_TYPES = {
    "attraction": "110000|140100|140400|060100|080000",
    "meal": "050000",
    "hotel": "100000",
    "station": "150200|150300|150400|150500|150600",
}

BOCHA_URL = "https://api.bochaai.com/v1/web-search"
TAVILY_URL = "https://api.tavily.com/search"

_TYPE_QUERY = {
    "attraction": "景点 必去 推荐",
    "meal": "餐厅 美食 本地菜 推荐",
    "hotel": "酒店 住宿 推荐",
}


def search_mock(poi_type: str, budget: str = "moderate", k: int = 6, destination: str = "杭州") -> List[Dict[str, Any]]:
    """Return only demo POIs explicitly assigned to the requested city."""
    city = (destination or "").strip()
    pool = [dict(p) for p in mock_data.MOCK_POIS
            if p.get("type") == poi_type and p.get("city") == city]
    if poi_type == "meal":
        order = {"cheap": ["便宜", "中等", "偏贵"], "moderate": ["中等", "便宜", "偏贵"], "expensive": ["偏贵", "中等", "便宜"]}
        pref = order.get(budget, ["中等", "便宜", "偏贵"])
        pool.sort(key=lambda p: pref.index(p.get("price_level")) if p.get("price_level") in pref else 9)
    elif poi_type == "hotel":
        order = {"cheap": ["中档", "高档"], "moderate": ["中档", "高档"], "expensive": ["高档", "中档"]}
        pref = order.get(budget, ["中档", "高档"])
        pool.sort(key=lambda p: pref.index(p.get("price_level")) if p.get("price_level") in pref else 9)
    for poi in pool:
        poi["data_source"] = "demo"
        poi["poi_id"] = poi.get("poi_id") or "demo_" + hashlib.sha1(
            f'{city}:{poi_type}:{poi["title"]}'.encode()).hexdigest()[:16]
        poi["demo_interest_tags"] = mock_data.DEMO_INTERESTS.get(poi["title"],
            {"food": 1} if poi_type == "meal" else {})
    return pool[:k]


def _clean_snippet(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:limit]


async def _bocha_search(query: str, count: int = 8, include: Optional[str] = None) -> List[Dict[str, Any]]:
    payload = {"query": query, "count": count, "summary": True}
    if include:
        payload["include"] = include
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(
            BOCHA_URL,
            headers={"Authorization": f"Bearer {BOCHA_API_KEY}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        pages = (resp.json().get("data") or {}).get("webPages") or {}
        return pages.get("value") or []


async def _tavily_search(query: str, count: int = 8, include: Optional[str] = None) -> List[Dict[str, Any]]:
    payload = {"api_key": TAVILY_API_KEY, "query": query, "max_results": count}
    if include:
        payload["include_domains"] = [include]
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(TAVILY_URL, json=payload)
        resp.raise_for_status()
        return resp.json().get("results") or []


def suitable_poi(poi, poi_type):
    code = str(poi.get("typecode") or "")
    title = str(poi.get("title") or "")
    category = str(poi.get("poi_type") or "")
    if poi_type == "hotel":
        return (code.startswith(("1001", "1002")) and "行政酒廊" not in title
                and not travel_bases.lodging_excluded({"title": title}, {}))
    if poi_type == "meal":
        if not code.startswith("05") or any(word in title + category for word in ("大堂吧", "行政酒廊")):
            return False
        if re.search(r"(?:酒店|宾馆|旅馆)$", title) and not any(word in title for word in ("餐厅", "酒楼", "海鲜", "饭店", "菜馆")):
            return False
    return True


def _amap_to_poi(item, poi_type):
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
        return None
    if not isinstance(item.get("name"), str) or not item["name"].strip():
        return None
    try:
        lng, lat = map(float, item["location"].split(","))
        if not (math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180):
            return None
    except (ValueError, KeyError, AttributeError, TypeError):
        return None
    category = item.get("type") if isinstance(item.get("type"), str) else ""
    code = item.get("typecode") if isinstance(item.get("typecode"), str) else ""
    business = item.get("business") if isinstance(item.get("business"), dict) else {}
    facts = [{"k": "高德分类", "v": category}, {"k": "停留时长", "v": "规划默认值，可修改"}]
    cost = business.get("cost")
    if cost is None and isinstance(item.get("biz_ext"), dict):
        cost = item["biz_ext"].get("cost")
    try:
        if cost not in (None, "", []):
            value = float(cost)
            if math.isfinite(value) and value > 0:
                facts.append({"k": "高德参考价", "v": f"¥{value:g}（消费口径待核实）"})
    except (TypeError, ValueError):
        pass
    city = item.get("cityname") if isinstance(item.get("cityname"), str) else ""
    address = item.get("address") if isinstance(item.get("address"), str) else ""
    district = item.get("adname") if isinstance(item.get("adname"), str) else ""
    hours = business.get("opentime") or business.get("open_time")
    brand = business.get("brand") if isinstance(business.get("brand"), str) else None
    if poi_type == "hotel":
        from .budgeting import HOTEL_BRANDS
        brand = brand or next((name for name in HOTEL_BRANDS if name in item["name"]), None)
    if brand:
        facts.append({"k": "品牌线索", "v": f"{brand}（待核实）"})
    hotel_stars = []
    hotel_star_source = ""
    if poi_type == "hotel":
        star_numbers = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
        raw_star = next((value for value in (item.get("hotel_star"), item.get("star"), business.get("star")) if value), "")
        for source_name, raw in (("供应方字段", raw_star), ("名称", item["name"]), ("高德分类", category)):
            values = re.findall(r"([1-5一二三四五])\s*星", str(raw or ""))
            if values:
                hotel_stars = sorted({int(value) if value.isdigit() else star_numbers[value] for value in values})
                hotel_star_source = source_name
                break
        if hotel_stars:
            facts.append({"k": "星级线索", "v": f"{'/'.join(map(str, hotel_stars))} 星（{hotel_star_source}，待核实）"})
    return {"poi_id": item["id"], "title": item["name"], "type": poi_type,
        "poi_type": category, "typecode": code, "data_source": "amap", "coord_system": "gcj02",
        "lat": lat, "lng": lng, "subtitle": category, "city": city, "district": district, "address": address,
        "brand": brand, "hotel_stars": hotel_stars, "hotel_star_source": hotel_star_source,
        "stay_minutes": {"attraction": 120, "meal": 75, "hotel": 30}.get(poi_type, 90),
        "opening_hours": hours if isinstance(hours, str) else None, "facts": facts,
        "tips": [], "source_urls": ["https://www.amap.com/place/" + quote(item["id"], safe="")],
        "photo_urls": extract_photo_urls(item)}


logger = logging.getLogger(__name__)
AMAP_MIN_INTERVAL = 0.34
AMAP_CACHE_TTL = 600
_AMAP_LOCK = asyncio.Lock()
_AMAP_LAST = 0.0
_AMAP_CACHE = {}


async def _amap_query(client, params, url=AMAP_POI_URL):
    global _AMAP_LAST
    cache_key = (url, tuple(sorted((key, value) for key, value in params.items() if key != "key")))
    cached = _AMAP_CACHE.get(cache_key)
    if cached and time.monotonic() - cached[0] < AMAP_CACHE_TTL:
        return {"pois": copy.deepcopy(cached[1])}
    failure = {}
    for attempt in range(2):
        try:
            async with _AMAP_LOCK:
                wait = max(0, AMAP_MIN_INTERVAL - (time.monotonic() - _AMAP_LAST))
                if wait:
                    await asyncio.sleep(wait)
                _AMAP_LAST = time.monotonic()
                response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if data.get("status") == "1":
                raw = data.get("pois") or []
                if len(_AMAP_CACHE) >= 256:
                    _AMAP_CACHE.pop(next(iter(_AMAP_CACHE)))
                _AMAP_CACHE[cache_key] = (time.monotonic(), copy.deepcopy(raw))
                return {"pois": raw}
            failure = {"infocode": str(data.get("infocode") or "unknown"), "info": str(data.get("info") or "query failed")[:120]}
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            failure = {"infocode": type(exc).__name__, "info": "request failed"}
        if attempt == 0:
            await asyncio.sleep(0.35)
    return {"pois": [], "failure": failure}


async def _amap_search(destination, poi_type, k, hint="", exclude_poi_ids=None, details=False):
    excluded = set(exclude_poi_ids or ())
    keywords = []
    for raw in re.split(r"[\s,，、+]+", hint or ""):
        word = raw.strip()
        if word and not word.startswith(("不吃", "不要", "忌")):
            mapped = {"海滨活动": "海滩", "自然风景": "自然风景", "本地特色美食": "本地菜", "美食": "美食"}.get(word, word)
            if mapped not in keywords:
                keywords.append(mapped)
    queries = [(None, page) for page in range(1, min(3, max(1, math.ceil(k / 25))) + 1)]
    queries.extend((word, 1) for word in keywords[:4])
    pois, seen, failures = [], set(), []
    async with httpx.AsyncClient(timeout=20) as client:
        for keyword, page in queries:
            params = {"key": AMAP_KEY, "city": destination, "citylimit": "true", "types": AMAP_POI_TYPES[poi_type],
                      "offset": min(max(k, 1), 25), "page": page, "extensions": "all"}
            if keyword:
                params["keywords"] = keyword
            result = await _amap_query(client, params)
            if result.get("failure"):
                failure = {"city": destination, "poi_type": poi_type, "keyword": keyword or "", "page": page,
                           "fatal": keyword is None and page == 1, **result["failure"]}
                failures.append(failure)
                logger.warning("AMap query failed city=%s type=%s code=%s info=%s",
                               destination, poi_type, failure["infocode"], failure["info"])
                continue
            for raw in result["pois"]:
                poi = _amap_to_poi(raw, poi_type)
                if poi and suitable_poi(poi, poi_type) and poi["poi_id"] not in seen | excluded:
                    seen.add(poi["poi_id"])
                    pois.append(poi)
    if pois:
        for failure in failures:
            failure["fatal"] = False
    hinted = [p for p in pois if any(word in p["title"] + p["address"] + p["poi_type"] for word in keywords)]
    plain = [p for p in pois if p not in hinted]
    result = {"pois": (hinted + plain)[:k], "failures": failures}
    return result if details else result["pois"]


def _place_match_rank(poi: Dict[str, Any], query: str) -> Optional[int]:
    normalized = " ".join(query.split()).casefold()
    title = str(poi.get("title") or "").strip().casefold()
    leaf_title = re.split(r"[-－—]", title)[-1].strip()
    haystack = " ".join(str(poi.get(key) or "") for key in (
        "title", "subtitle", "address", "district", "poi_type", "category",
    )).casefold()
    if normalized in {title, leaf_title}:
        return 0
    if leaf_title.startswith(normalized):
        return 1
    if normalized in leaf_title:
        return 2
    if normalized in title:
        return 3
    if normalized in haystack or all(term in haystack for term in normalized.split()):
        return 4
    return None


async def search_place_candidates(destination: str, poi_type: str, query: str,
                                  k: int = 8) -> Dict[str, Any]:
    if poi_type not in AMAP_POI_TYPES:
        raise ValueError("unsupported poi_type")
    query = " ".join(query.split()).strip()
    k = min(10, max(1, int(k)))
    if not query:
        return {"pois": [], "failures": []}
    if MOCK_MODE:
        ranked = []
        for poi in search_mock(poi_type, k=50, destination=destination):
            rank = _place_match_rank(poi, query)
            if rank is not None:
                ranked.append((rank, poi))
        ranked.sort(key=lambda item: item[0])
        return {"pois": [poi for _, poi in ranked[:k]], "failures": []}
    if not AMAP_KEY:
        return {"pois": [], "failures": [{
            "city": destination, "poi_type": poi_type, "fatal": True,
            "infocode": "configuration", "info": "no live POI provider",
        }]}
    params = {
        "key": AMAP_KEY, "city": destination, "citylimit": "true",
        "types": AMAP_POI_TYPES[poi_type], "keywords": query,
        "offset": 25, "page": 1, "extensions": "all",
    }
    async with httpx.AsyncClient(timeout=20) as client:
        result = await _amap_query(client, params)
    if result.get("failure"):
        return {"pois": [], "failures": [{
            "city": destination, "poi_type": poi_type, "fatal": True,
            "keyword": query, **result["failure"],
        }]}
    ranked = []
    for raw in result.get("pois") or []:
        poi = _amap_to_poi(raw, poi_type)
        if not poi or not suitable_poi(poi, poi_type):
            continue
        rank = _place_match_rank(poi, query)
        if rank is not None:
            ranked.append((rank, poi))
    ranked.sort(key=lambda item: item[0])
    return {"pois": [poi for _, poi in ranked[:k]], "failures": []}


async def insertion_pois(destination, kind, category):
    """Constrain local additions before ranking; never substitute demo POIs in live mode."""
    codes = {"shopping": "060100|060400", "coffee": "050500", "meal": "050000",
             "museum": "140100", "park": "110101", "attraction": "110000"}
    if MOCK_MODE:
        pool = search_mock(kind, k=30, destination=destination)
        if category == "shopping":
            return [p for p in pool if p.get("demo_interest_tags", {}).get("shopping", 0) > 0]
        if category == "coffee":
            return [p for p in pool if p.get("category") == "coffee"]
        return pool
    if not AMAP_KEY:
        return []
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(AMAP_POI_URL, params={"key": AMAP_KEY, "city": destination,
                "citylimit": "true", "types": codes[category], "offset": 8, "page": 1, "extensions": "all"})
            response.raise_for_status()
            data = response.json()
        if data.get("status") != "1":
            return []
        prefixes = codes[category].split("|")
        return [p for raw in data.get("pois", [])
                if (p := _amap_to_poi(raw, kind)) and any(p["typecode"].startswith(code.rstrip('0')) for code in prefixes)]
    except (httpx.HTTPError, ValueError, TypeError):
        return []


def _result_to_poi(item: Dict[str, Any], poi_type: str) -> Optional[Dict[str, Any]]:
    title = item.get("name") or item.get("title") or ""
    url = item.get("url") or item.get("link") or ""
    snippet = _clean_snippet(item.get("summary") or item.get("content") or item.get("snippet") or "")
    if not title or not url:
        return None
    return {
        "title": title,
        "type": poi_type,
        "subtitle": snippet[:60],
        "stay_minutes": {"attraction": 120, "meal": 75, "hotel": 0}.get(poi_type, 90),
        "facts": ([{"k": "来源摘要", "v": snippet}] if snippet else []),
        "tips": [],
        "source_urls": [url],
        "lat": None,
        "lng": None,
    }


async def search_pois_result(destination: str, poi_type: str, budget: str = "moderate",
                             k: int = 6, hint: str = "", exclude_poi_ids=None) -> Dict[str, Any]:
    """Return POIs and sanitized provider failures for planning and quality gates."""
    # MOCK_MODE is the only switch that permits built-in demo POIs.
    # In real-data mode, missing credentials must fail closed rather than
    # silently mixing unrelated demo destinations into a user's itinerary.
    if MOCK_MODE:
        pool = search_mock(poi_type, budget=budget, k=k + len(exclude_poi_ids or ()), destination=destination)
        return {"pois": [poi for poi in pool if poi.get("poi_id") not in set(exclude_poi_ids or ())][:k], "failures": []}
    if AMAP_KEY:
        return await _amap_search(destination, poi_type, k, hint=hint, exclude_poi_ids=exclude_poi_ids, details=True)
    if not BOCHA_API_KEY and not TAVILY_API_KEY:
        return {"pois": [], "failures": [{"city": destination, "poi_type": poi_type, "fatal": True,
                                           "infocode": "configuration", "info": "no live POI provider"}]}

    query = f"{destination} {hint} {_TYPE_QUERY.get(poi_type, '')}".strip()
    raw: List[Dict[str, Any]] = []
    failures = []
    try:
        if BOCHA_API_KEY:
            raw = await _bocha_search(query)
    except Exception:
        failures.append({"city": destination, "poi_type": poi_type, "infocode": "bocha", "info": "provider failed", "fatal": False})
    if not raw and TAVILY_API_KEY:
        try:
            raw = await _tavily_search(query)
        except Exception:
            failures.append({"city": destination, "poi_type": poi_type, "infocode": "tavily", "info": "provider failed", "fatal": False})
    pois = [p for p in (_result_to_poi(item, poi_type) for item in raw) if p]
    for failure in failures:
        failure["fatal"] = not pois
    return {"pois": pois[:k], "failures": failures}


async def search_meals_around(destination: str, lat: float, lng: float, radius_km: float = 5.0,
                              k: int = 12, exclude_poi_ids=None, hint: str = "") -> Dict[str, Any]:
    excluded = set(exclude_poi_ids or ())
    radius_km = min(50.0, max(0.1, float(radius_km)))
    k = min(25, max(1, int(k)))
    if MOCK_MODE:
        raw = search_mock("meal", k=50, destination=destination)
    elif AMAP_KEY:
        params = {
            "key": AMAP_KEY, "location": f"{lng:.6f},{lat:.6f}",
            "radius": int(round(radius_km * 1000)), "types": "050000",
            "sortrule": "distance", "offset": k, "page": 1, "extensions": "all",
        }
        if hint.strip():
            params["keywords"] = hint.strip()
        async with httpx.AsyncClient(timeout=20) as client:
            result = await _amap_query(client, params, AMAP_AROUND_URL)
        if result.get("failure"):
            return {"pois": [], "failures": [{
                "city": destination, "poi_type": "meal", "fatal": False,
                "around": {"lat": lat, "lng": lng, "radius_km": radius_km}, **result["failure"],
            }]}
        raw = result.get("pois") or []
    else:
        return {"pois": [], "failures": [{
            "city": destination, "poi_type": "meal", "fatal": False,
            "infocode": "configuration", "info": "no live POI provider",
        }]}
    pois = []
    for item in raw:
        poi = _amap_to_poi(item, "meal") if not MOCK_MODE else item
        if not poi or not suitable_poi(poi, "meal") or poi.get("poi_id") in excluded:
            continue
        if not isinstance(poi.get("lat"), (int, float)) or not isinstance(poi.get("lng"), (int, float)):
            continue
        if mock_data.haversine_km(lat, lng, poi["lat"], poi["lng"]) > radius_km:
            continue
        poi.setdefault("city", destination)
        poi["data_source"] = "demo" if MOCK_MODE else "amap"
        pois.append(poi)
        if len(pois) >= k:
            break
    return {"pois": pois, "failures": []}


async def search_pois(destination: str, poi_type: str, budget: str = "moderate",
                      k: int = 6, hint: str = "", exclude_poi_ids=None) -> List[Dict[str, Any]]:
    result = await search_pois_result(destination, poi_type, budget, k, hint, exclude_poi_ids)
    return result["pois"]


def web_search_enabled() -> bool:
    return bool(BOCHA_API_KEY or TAVILY_API_KEY)


def platform_queries(base: str) -> List[str]:
    base = re.sub(r"\s+", " ", base or "").strip()
    return [f"小红书 {base}", f"抖音 {base}"] if base else []


async def _web_results(query: str, count: int = 8, include: Optional[str] = None) -> List[Dict[str, Any]]:
    if BOCHA_API_KEY:
        try:
            raw = await _bocha_search(query, count, include)
        except Exception:
            raw = []
        if raw:
            return raw
    if TAVILY_API_KEY:
        try:
            return await _tavily_search(query, count, include)
        except Exception:
            return []
    return []


def _hit_field(raw: Dict[str, Any], *names: str) -> str:
    for name in names:
        value = raw.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


async def find_platform_links(queries: List[str], limit: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen = set()
    for query in queries:
        for raw in await _web_results(query):
            if len(items) >= limit:
                return items
            if not isinstance(raw, dict):
                continue
            url = _hit_field(raw, "url", "link")
            platform = share_links.platform_of(url)
            if not platform:
                continue
            note_id = share_links.note_id(url)
            key = (platform, note_id or url)
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "platform": platform,
                "platform_name": share_links.platform_name(platform),
                "url": share_links.canonical_url(url),
                "note_id": note_id,
                "title": _clean_snippet(_hit_field(raw, "name", "title"), 80),
                "snippet": _clean_snippet(_hit_field(raw, "summary", "content", "snippet"), 120),
                "query": query,
            })
    return items


_NOTE_PATHS = {
    "xiaohongshu": [r"^/explore/([0-9a-f]{16,32})", r"^/discovery/item/([0-9a-f]{16,32})"],
    "douyin": [r"^/video/(\d{10,25})", r"^/share/note/(\d{10,25})", r"^/note/(\d{10,25})"],
}
_XHS_JUNK_HOSTS = ("post.", "ark.", "creator.", "s4.")
_XHS_LEGACY_HOSTS = ("s.", "android.", "ios.")
PLATFORM_DOMAINS = {"xiaohongshu": "xiaohongshu.com", "douyin": "douyin.com"}


def _note_url_ok(platform: str, url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    host = (parts.netloc or "").lower()
    path = parts.path or ""
    if any(host.startswith(prefix) for prefix in _XHS_JUNK_HOSTS):
        return ""
    if any(host.startswith(prefix) for prefix in _XHS_LEGACY_HOSTS):
        found = re.match(r"^/discovery/item/([0-9a-f]{16,32})", path)
        return found.group(1) if found else ""
    for pattern in _NOTE_PATHS.get(platform, []):
        found = re.match(pattern, path)
        if found:
            return found.group(1)
    return ""


async def find_platform_notes(platform: str, query: str, count: int = 6) -> List[Dict[str, Any]]:
    domain = PLATFORM_DOMAINS.get(platform)
    if not domain:
        return []
    items: List[Dict[str, Any]] = []
    seen = set()
    for raw in await _web_results(query, count, include=domain):
        if len(items) >= count:
            break
        if not isinstance(raw, dict):
            continue
        url = _hit_field(raw, "url", "link")
        if share_links.platform_of(url) != platform:
            continue
        note_id = _note_url_ok(platform, url)
        if not note_id or note_id in seen:
            continue
        seen.add(note_id)
        items.append({
            "platform": platform,
            "platform_name": share_links.platform_name(platform),
            "url": share_links.canonical_url(url),
            "note_id": note_id,
            "title": _clean_snippet(_hit_field(raw, "name", "title"), 80),
            "snippet": _clean_snippet(_hit_field(raw, "summary", "content", "snippet"), 120),
            "query": query,
        })
    return items


OPINION_QUERIES = (
    "{city} {place} 值得去吗 真实评价",
    "{place} 避雷 踩雷 后悔",
    "{place} 差评 吐槽 体验差",
    "{place} 不值得 去了后悔 劝退",
    "{place} 排队 人多 门票 价格 怎么样",
    "{place} 服务差 卫生差 收费 坑",
)


async def place_opinions(place: str, city: str = "", limit: int = 20) -> List[Dict[str, Any]]:
    place = (place or "").strip()
    if not place:
        return []
    city = (city or "").strip()
    items: List[Dict[str, Any]] = []
    seen = set()
    for template in OPINION_QUERIES:
        query = template.format(city=city, place=place).replace("  ", " ").strip()
        for raw in await _web_results(query, count=8):
            if len(items) >= limit:
                return items
            if not isinstance(raw, dict):
                continue
            url = _hit_field(raw, "url", "link")
            if not url.startswith(("http://", "https://")) or url in seen:
                continue
            if share_links.is_demo_url(url):
                continue
            seen.add(url)
            items.append({
                "title": _clean_snippet(_hit_field(raw, "name", "title"), 90),
                "url": url,
                "site": _clean_snippet(_hit_field(raw, "siteName", "displayUrl"), 40)
                        or share_links.source_label(url),
                "snippet": _clean_snippet(_hit_field(raw, "summary", "snippet", "content"), 220),
                "date": _clean_snippet(_hit_field(raw, "datePublished"), 20),
                "query": query,
            })
    return items
