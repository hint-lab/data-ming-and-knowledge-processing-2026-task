"""地图模式：免密钥栅格底图配置 + 真实道路导航路线（设计新增，Task M1）。

为什么是这个组合（2026-10 本机实测）：
  * OSM / Carto 官方瓦片在本机网络下超时不可达；
  * 高德栅格瓦片（webrd0{n}.is.autonavi.com）可达且中文标注，无需密钥；
  * OSRM 公共路由服务器（routing.openstreetmap.de）可达，能按步行/骑行/驾车
    给出真实道路几何，满足「符合地图导航标准的线路」。

坐标系：演示 POI 是 WGS-84，高德瓦片是 GCJ-02，直接叠会整体偏移约 500 米。
本模块在服务端把「卡片坐标」和「路线折线」统一转换到底图坐标系后再返回，
前端只管画。

环境变量（.env，全部可选，留空即用默认值）：
  MAP_TILE_URL          瓦片地址模板，支持 {s} {x} {y} {z}
  MAP_TILE_SUBDOMAINS   子域列表，逗号分隔
  MAP_TILE_ATTRIBUTION  版权标注文字
  MAP_MIN_ZOOM / MAP_MAX_ZOOM
  MAP_TILE_COORD        底图坐标系：gcj02（默认）| wgs84
  MAP_DATA_COORD        卡片坐标所属坐标系：wgs84（演示数据默认）| gcj02
  MAP_ROUTE_BASE        OSRM 服务地址
  MAP_ROUTE_ENABLED     false 可关闭真实路线，只画示意直线
"""
from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from . import itinerary_quality, mock_data, storage

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ------------------------------------------------------------------ 配置
DEFAULT_TILE_URL = (
    "https://webrd0{s}.is.autonavi.com/appmaptile"
    "?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}"
)

TILE_URL = os.getenv("MAP_TILE_URL", "").strip() or DEFAULT_TILE_URL
TILE_SUBDOMAINS = [s.strip() for s in os.getenv("MAP_TILE_SUBDOMAINS", "1,2,3,4").split(",") if s.strip()]
TILE_ATTRIBUTION = os.getenv("MAP_TILE_ATTRIBUTION", "").strip() or "© 高德地图"
MIN_ZOOM = int(os.getenv("MAP_MIN_ZOOM", "3"))
MAX_ZOOM = int(os.getenv("MAP_MAX_ZOOM", "18"))
TILE_COORD = os.getenv("MAP_TILE_COORD", "gcj02").strip().lower()
DATA_COORD = os.getenv("MAP_DATA_COORD", "wgs84").strip().lower()
ROUTE_BASE = os.getenv("MAP_ROUTE_BASE", "").strip() or "https://routing.openstreetmap.de"
# 备用路由服务：主服务被限流（实测突发请求会先 429、继续压就整批 ConnectTimeout）时兜底。
# OSRM 官方 demo 只提供驾车路网，所以备用结果只用它的「道路几何」，距离与耗时按当前交通方式重算。
ROUTE_FALLBACK = os.getenv("MAP_ROUTE_FALLBACK", "").strip() or "https://router.project-osrm.org"
ROUTE_ENABLED = os.getenv("MAP_ROUTE_ENABLED", "true").strip().lower() not in ("0", "false", "no")

# 兜底估算用速度（km/h）
_SPEED = {"walk": 4.5, "bike": 12.0, "transit": 18.0, "drive": 22.0}

# OSRM 实例按交通方式区分 profile；公交没有开源路由数据，退回按道路（驾车）几何估算
_PROFILE = {
    "walk": "routed-foot",
    "bike": "routed-bike",
    "drive": "routed-car",
    "transit": "routed-car",
}
_MODE_LABEL = {"walk": "步行", "bike": "骑行", "transit": "公交", "drive": "驾车"}
_TRANSIT_NOTE = "公交折线仅作道路参考，不表示实际公交线路；已有路线的耗时按画板记录显示。"

_ROUTE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
# 公共 OSRM 对突发请求很敏感：实测并发 4 连发两轮就开始返 429，
# 继续压会直接 ConnectTimeout 整批失败。所以并发压到 2，并加一个全局熔断退避。
_SEM = asyncio.Semaphore(2)
_ROUTE_ATTEMPTS = 3
_cooldown_until = 0.0
_LAST_ROUTE_ERR: Exception = RuntimeError("osrm unreachable")


def _now() -> float:
    return asyncio.get_running_loop().time()


async def _wait_cooldown() -> None:
    """被限流后让所有在途请求一起等，而不是各自继续撞。"""
    while True:
        remain = _cooldown_until - _now()
        if remain <= 0:
            return
        await asyncio.sleep(remain)


def _trip_cooldown(seconds: float) -> None:
    global _cooldown_until
    _cooldown_until = max(_cooldown_until, _now() + seconds)


def _is_throttled(exc: Exception) -> bool:
    if isinstance(exc, httpx.TransportError):      # 连接超时 / 拒绝，通常是服务端在降压
        return True
    msg = str(exc)
    return "http 429" in msg or any(f"http {c}" in msg for c in (500, 502, 503, 504))



# ------------------------------------------------------- 坐标系转换 GCJ-02
_A = 6378245.0
_EE = 0.00669342162296594323


def _out_of_china(lat: float, lng: float) -> bool:
    return not (73.66 < lng < 135.05 and 3.86 < lat < 53.55)


def _transform_lat(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lng(x: float, y: float) -> float:
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lat: float, lng: float) -> Tuple[float, float]:
    if _out_of_china(lat, lng):
        return lat, lng
    dlat = _transform_lat(lng - 105.0, lat - 35.0)
    dlng = _transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - _EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (_A / sqrtmagic * math.cos(radlat) * math.pi)
    return lat + dlat, lng + dlng


def gcj02_to_wgs84(lat: float, lng: float) -> Tuple[float, float]:
    """迭代逼近求逆变换（GCJ-02 → WGS-84）。"""
    if _out_of_china(lat, lng):
        return lat, lng
    wlat, wlng = lat, lng
    for _ in range(8):
        glat, glng = wgs84_to_gcj02(wlat, wlng)
        wlat += lat - glat
        wlng += lng - glng
    return wlat, wlng


def to_tile_coord(lat: float, lng: float) -> Tuple[float, float]:
    """把卡片数据坐标转换到底图坐标系（两者相同则原样返回）。"""
    if TILE_COORD == DATA_COORD:
        return lat, lng
    if DATA_COORD == "wgs84" and TILE_COORD == "gcj02":
        return wgs84_to_gcj02(lat, lng)
    if DATA_COORD == "gcj02" and TILE_COORD == "wgs84":
        return gcj02_to_wgs84(lat, lng)
    return lat, lng


# ----------------------------------------------------------------- 路线
_MANEUVER_BASE = {
    "depart": "出发", "arrive": "到达终点", "turn": "转向", "continue": "继续直行",
    "merge": "汇入主路", "fork": "走岔路", "end of road": "到路口", "new name": "继续直行",
    "roundabout": "进入环岛", "rotary": "进入环岛", "roundabout turn": "环岛转向",
    "exit roundabout": "驶出环岛", "exit rotary": "驶出环岛",
    "on ramp": "上匝道", "off ramp": "下匝道", "notification": "提示",
}
_MANEUVER_MOD = {
    "left": "左转", "right": "右转", "slight left": "稍向左", "slight right": "稍向右",
    "sharp left": "急左转", "sharp right": "急右转", "straight": "直行", "uturn": "掉头",
}


def _step_text(step: Dict[str, Any]) -> str:
    man = step.get("maneuver") or {}
    verb = _MANEUVER_MOD.get(man.get("modifier") or "") or _MANEUVER_BASE.get(man.get("type") or "", "继续")
    name = (step.get("name") or "").strip()
    meters = int(round(step.get("distance") or 0))
    if name:
        return f"{verb}，沿{name} {meters} 米"
    return f"{verb} {meters} 米"


def _profile_for(mode: str) -> str:
    return _PROFILE.get(mode, "routed-foot")


def _polyline_km(polyline: List[Tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(polyline)):
        total += mock_data.haversine_km(polyline[i - 1][0], polyline[i - 1][1],
                                        polyline[i][0], polyline[i][1])
    return total


def _candidates(coords: str, profile: str) -> List[Tuple[str, bool]]:
    """按优先级返回 [(完整 URL, 是否备用服务)]。"""
    out = [(f"{ROUTE_BASE}/{profile}/route/v1/driving/{coords}", False)]
    if ROUTE_FALLBACK and ROUTE_FALLBACK != ROUTE_BASE:
        out.append((f"{ROUTE_FALLBACK}/route/v1/driving/{coords}", True))
    return out


async def _request_route(client: httpx.AsyncClient, url: str,
                         params: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """向单个路由服务取路网数据：指数退避 + 全局熔断。失败返回 None 并记下最后一个错误。"""
    global _LAST_ROUTE_ERR
    for attempt in range(_ROUTE_ATTEMPTS):
        await _wait_cooldown()
        try:
            async with _SEM:
                resp = await client.get(url, params=params)
            if resp.status_code >= 400:
                raise RuntimeError(f"http {resp.status_code}")
            data = resp.json()
            if data.get("code") != "Ok" or not data.get("routes"):
                raise RuntimeError(f"code={data.get('code')}")
            return data
        except Exception as exc:
            _LAST_ROUTE_ERR = exc
            if _is_throttled(exc):
                _trip_cooldown(1.2 * (attempt + 1))
            if attempt < _ROUTE_ATTEMPTS - 1:
                await asyncio.sleep(0.6 * (2 ** attempt))
    return None


async def fetch_route(client: httpx.AsyncClient, from_ll: Tuple[float, float],
                      to_ll: Tuple[float, float], mode: str) -> Dict[str, Any]:
    """取两点的真实道路路线（WGS-84 入参/出参，折线在 build_map 里再转底图坐标）。

    公共 OSRM 对突发请求很敏感：实测先返 429，继续压则整批 ConnectTimeout。
    因此并发压到 2、失败做指数退避 + 全局熔断，主服务不通时切备用服务；
    **失败结果不进缓存**，下一次刷新会重新尝试。
    """
    key = (round(from_ll[0], 5), round(from_ll[1], 5),
           round(to_ll[0], 5), round(to_ll[1], 5), mode)
    if key in _ROUTE_CACHE:
        return dict(_ROUTE_CACHE[key])

    profile = _profile_for(mode)
    coords = f"{from_ll[1]},{from_ll[0]};{to_ll[1]},{to_ll[0]}"
    params = {"overview": "full", "geometries": "geojson", "steps": "true"}

    for url, is_alt in _candidates(coords, profile):
        data = await _request_route(client, url, params)
        if data is None:
            continue
        route = data["routes"][0]
        polyline = [(pt[1], pt[0]) for pt in route.get("geometry", {}).get("coordinates", [])]
        if len(polyline) < 2:
            continue
        steps: List[str] = []
        for step in (route.get("legs") or [{}])[0].get("steps") or []:
            if (step.get("distance") or 0) < 1:
                continue
            steps.append(_step_text(step))
        if not steps:
            steps = [f"沿道路前往（{_MODE_LABEL.get(mode, mode)}）"]
        if is_alt:
            # 备用服务只有驾车路网：用它的道路几何，距离与耗时按本行程的交通方式重算
            km = _polyline_km(polyline)
            info = {
                "distance_km": round(km, 2),
                "duration_min": max(1, int(round(km / _SPEED.get(mode, 4.5) * 60))),
                "polyline": polyline,
                "steps_text": steps[:8],
                "provider": "osrm-alt",
            }
        else:
            info = {
                "distance_km": round(float(route.get("distance") or 0) / 1000.0, 2),
                "duration_min": max(1, int(round(float(route.get("duration") or 0) / 60.0))),
                "polyline": polyline,
                "steps_text": steps[:8],
                "provider": "osrm",
            }
        _ROUTE_CACHE[key] = info
        return dict(info)

    raise _LAST_ROUTE_ERR


def _straight_line(from_ll: Tuple[float, float], to_ll: Tuple[float, float],
                   mode: str) -> Dict[str, Any]:
    """路由服务都不可用时的兜底：直线 + 直线距离估算。"""
    km = mock_data.haversine_km(from_ll[0], from_ll[1], to_ll[0], to_ll[1])
    speed = _SPEED.get(mode, 4.5)
    return {
        "distance_km": round(km, 2),
        "duration_min": max(1, int(round(km / speed * 60))),
        "polyline": [from_ll, to_ll],
        "steps_text": [f"直线示意（{_MODE_LABEL.get(mode, mode)}），实际道路请以现场为准"],
        "provider": "straight",
    }


# ------------------------------------------------------------- 地图数据
async def _inspiration_or_fetch(client, a, b, mode, saved, transit_router):
    if saved:
        from .inspiration_storage import Record
        with storage._session() as session:
            row = session.get(Record, f'{saved.plan_id}:route_meta:{saved.route_id}')
            leg = row.payload if row else None
        if leg:
            info = {'steps_text': saved.steps_text, 'distance_km': saved.distance_km,
                    'duration_min': saved.duration_min,
                    'provider': 'amap' if leg['provenance'] == 'amap' else 'inspiration-estimated'}
            if mode == 'transit' and info['provider'] == 'amap':
                parts = leg.get('polyline_parts')
                if parts is None:
                    from .inspiration_schemas import Problem

                    a_lat, a_lng = wgs84_to_gcj02(*a)
                    b_lat, b_lng = wgs84_to_gcj02(*b)
                    start = {'poi_id': leg['from_poi_id'], 'name': saved.from_name,
                             'lat': round(a_lat, 6), 'lng': round(a_lng, 6)}
                    end = {'poi_id': leg['to_poi_id'], 'name': saved.to_name,
                           'lat': round(b_lat, 6), 'lng': round(b_lng, 6)}
                    try:
                        refreshed = await transit_router.get(start, end)
                        parts = refreshed.get('polyline_parts', [])
                    except Problem:
                        parts = []
                info['polyline'] = []
                info['polyline_parts'] = [[gcj02_to_wgs84(lat, lng) for lng, lat in part] for part in parts]
            else:
                info['polyline'] = [gcj02_to_wgs84(lat, lng) for lng, lat in leg.get('polyline', [])]
            return info
    return await fetch_route(client, a, b, mode)


def _plan_order(cards: List[storage.Card]) -> List[storage.Card]:
    return sorted(cards, key=lambda c: (c.day or 1,
                                        c.slot_index if c.slot_index is not None else 0,
                                        c.title))


def _canvas_order(nodes: List[Dict[str, Any]],
                  cards: Dict[str, storage.Card], edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order map labels by directed route edges, never by display coordinates."""
    from .canvas_order import order_day_nodes

    groups = {}
    for node in nodes:
        card = cards.get(node["card_id"])
        groups.setdefault((card.day or 1) if card else 1, []).append(node)
    ordered = []
    for day in sorted(groups):
        ordered.extend(node for node, _ in order_day_nodes(groups[day], edges, cards))
    return ordered


async def build_map(plan_id: str) -> Dict[str, Any]:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise ValueError("plan not found")

    cards = {c.card_id: c for c in storage.list_cards(plan_id, status="planned")}
    with storage._session() as session:
        coordinates = {cid: session.get(storage.CardInterest, cid) for cid in cards}
        from .inspiration_storage import Record, State
        inspiration = {cid: session.get(Record, f'{plan_id}:card_meta:{cid}') for cid in cards}
        inspiration_state = session.get(State, plan_id)
        transit_settings = inspiration_state.settings if inspiration_state else {}

    def card_coord(card, target):
        metadata = coordinates.get(card.card_id)
        source = (metadata.coord_system if metadata else None) or DATA_COORD
        lat, lng = float(card.lat), float(card.lng)
        if source == "gcj02" and target == "wgs84":
            return gcj02_to_wgs84(lat, lng)
        if source == "wgs84" and target == "gcj02":
            return wgs84_to_gcj02(lat, lng)
        return lat, lng
    canvas = storage.get_canvas(plan_id)
    nodes = [n for n in canvas["nodes"] if n["card_id"] in cards]
    edges = [e for e in canvas["edges"]
             if any(n["node_id"] == e["from_node_id"] for n in nodes)
             and any(n["node_id"] == e["to_node_id"] for n in nodes)]
    from . import amap
    mode = plan.transit_preference or "auto"
    saved_routes = {r.route_id: r for r in storage.list_routes(plan_id)}
    route_by_edge = {e["edge_id"]: saved_routes.get(e.get("route_id")) for e in edges}
    warnings: List[str] = []

    # ---- 选点：优先画板；画板为空时退回「全部正式卡片」
    if nodes:
        ordered_nodes = _canvas_order(nodes, cards, edges)
        source = "canvas"
        entries = [{"node_id": n["node_id"], "card": cards[n["card_id"]],
                    "stay_override": n.get("stay_minutes_override")} for n in ordered_nodes]
        pairs = []
        node_by_id = {n["node_id"]: n for n in nodes}
        for e in edges:
            pairs.append((node_by_id[e["from_node_id"]], node_by_id[e["to_node_id"]], e["edge_id"]))
    else:
        source = "cards"
        planned = _plan_order(list(cards.values()))
        entries = [{"node_id": f"cardnode_{c.card_id}", "card": c, "stay_override": None}
                   for c in planned]
        pairs = []
        for i in range(1, len(planned)):
            a, b = planned[i - 1], planned[i]
            if (a.day or 1) != (b.day or 1):
                continue
            pairs.append(({"node_id": f"cardnode_{a.card_id}", "card_id": a.card_id},
                          {"node_id": f"cardnode_{b.card_id}", "card_id": b.card_id}, None))
        if planned:
            warnings.append("画板尚未初始化，已按卡片的天数顺序连线；点「⚡ 一键初始化」可自定义顺序。")

    if entries:
        first_entry, last_entry = entries[0], entries[-1]
        anchor_cards = [card for card in cards.values() if itinerary_quality.is_anchor_card(card)]
        for anchor in anchor_cards:
            start_route = next((route for route in saved_routes.values()
                                if route.from_card_id == anchor.card_id
                                and route.to_card_id == first_entry["card"].card_id), None)
            end_route = next((route for route in saved_routes.values()
                              if route.from_card_id == last_entry["card"].card_id
                              and route.to_card_id == anchor.card_id), None)
            if start_route:
                anchor_node = {"node_id": f"anchor_start_{anchor.card_id}", "card_id": anchor.card_id}
                entries.insert(0, {"node_id": anchor_node["node_id"], "card": anchor, "stay_override": 0})
                pairs.insert(0, (anchor_node, first_entry, start_route.route_id))
                route_by_edge[start_route.route_id] = start_route
            if end_route:
                anchor_node = {"node_id": f"anchor_end_{anchor.card_id}", "card_id": anchor.card_id}
                entries.append({"node_id": anchor_node["node_id"], "card": anchor, "stay_override": 0})
                pairs.append((last_entry, anchor_node, end_route.route_id))
                route_by_edge[end_route.route_id] = end_route

    missing = [e["card"].title for e in entries if e["card"].lat is None or e["card"].lng is None]
    if missing:
        warnings.append(f"{len(missing)} 张卡片没有坐标，未在地图上显示：" + "、".join(missing[:5]))

    # ---- 点位
    points: List[Dict[str, Any]] = []
    seq = 0
    for e in entries:
        card = e["card"]
        if card.lat is None or card.lng is None:
            continue
        seq += 1
        dlat, dlng = card_coord(card, TILE_COORD)
        # stay_minutes_override 在数据库里是字符串列，统一转成整数分钟
        try:
            stay = int(e["stay_override"]) if e["stay_override"] not in (None, "") else None
        except (TypeError, ValueError):
            stay = None
        if stay is None:
            stay = 0 if itinerary_quality.is_anchor_card(card) else int(card.stay_minutes or 90)
        points.append({
            "node_id": e["node_id"], "card_id": card.card_id, "seq": seq,
            "day": card.day or 1, "title": card.title, "type": card.type,
            "subtitle": card.subtitle or "", "price_level": card.price_level,
            "opening_hours": card.opening_hours,
            "stay_minutes": stay,
            "lat": round(dlat, 6), "lng": round(dlng, 6),
            "facts": card.facts or [], "tips": card.tips or [],
            "source_urls": card.source_urls or [],
            "image_local": card.image_local,
            "start_time": None,
            "inspiration": inspiration[card.card_id].payload if inspiration.get(card.card_id) else None,
        })
    point_by_node = {p["node_id"]: p for p in points}

    # ---- 路线
    segments: List[Dict[str, Any]] = []
    if ROUTE_ENABLED and len(points) >= 2:
        card_by_id = {c.card_id: c for c in cards.values()}
        jobs = []
        for a_node, b_node, edge_id in pairs:
            a_card = card_by_id.get(a_node["card_id"])
            b_card = card_by_id.get(b_node["card_id"])
            a_pt = point_by_node.get(a_node["node_id"])
            b_pt = point_by_node.get(b_node["node_id"])
            if not (a_card and b_card and a_pt and b_pt):
                continue
            if a_card.lat is None or b_card.lat is None:
                continue
            saved = route_by_edge.get(edge_id)
            leg_mode = saved.mode if saved else (plan.transit_preference or amap.recommended_mode(
                {"lat": a_card.lat, "lng": a_card.lng}, {"lat": b_card.lat, "lng": b_card.lng}))
            jobs.append((a_node, b_node, edge_id, a_pt, b_pt,
                         card_coord(a_card, "wgs84"), card_coord(b_card, "wgs84"), leg_mode, saved))

        if jobs:
            from .inspiration_plan import Legs

            transit_router = Legs({**transit_settings,
                                   'destination_city': transit_settings.get('destination_city') or plan.destination,
                                   'allow_estimated_routes': False}, 'transit')
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, connect=10)) as client:
                results = await asyncio.gather(
                    *[_inspiration_or_fetch(client, j[5], j[6], j[7], j[8], transit_router) for j in jobs],
                    return_exceptions=True,
                )

            def tile_polyline(points):
                if TILE_COORD == 'gcj02':
                    points = [wgs84_to_gcj02(lat, lng) for lat, lng in points]
                return [[round(lat, 6), round(lng, 6)] for lat, lng in points]

            failed = 0
            for job, info in zip(jobs, results):
                a_node, b_node, edge_id, a_pt, b_pt, a_ll, b_ll, mode, saved = job
                if isinstance(info, Exception):
                    failed += 1
                    info = _straight_line(a_ll, b_ll, mode)
                segments.append({
                    "edge_id": edge_id,
                    "from_node_id": a_node["node_id"], "to_node_id": b_node["node_id"],
                    "from_card_id": a_node["card_id"], "to_card_id": b_node["card_id"],
                    "from_title": a_pt["title"], "to_title": b_pt["title"],
                    "mode": mode, "mode_label": _MODE_LABEL.get(mode, mode),
                    "distance_km": saved.distance_km if saved else info["distance_km"], "duration_min": saved.duration_min if saved else info["duration_min"],
                    "polyline": tile_polyline(info["polyline"]),
                    "steps_text": info["steps_text"],
                    "provider": info["provider"],
                    # estimated 只表示「没有真实道路几何」（直线兜底）；
                    # 备用服务器给的仍是真实道路，只是耗时按交通方式折算，不算估算。
                    "estimated": info["provider"] in ("straight", "inspiration-estimated"),
                })
                if 'polyline_parts' in info:
                    segments[-1]['polyline_parts'] = [tile_polyline(part) for part in info['polyline_parts']]
            if failed:
                warnings.append(f"{failed} 段路线未能取到真实道路数据，已退化为直线示意。")
            if any(s['mode'] == 'transit' and s['provider'] != 'amap' for s in segments):
                warnings.append(_TRANSIT_NOTE)
            if any(s['mode'] == 'transit' and s['provider'] == 'amap' and not s.get('polyline_parts') for s in segments):
                warnings.append('部分公交或地铁路线暂无可用轨迹，地图暂未显示这些线段。')

    # ---- 各点预计开始时间（与卡片模式同一套算法：起始时间 + 停留 + 路上耗时）
    windows = {int(w.get("day") or 1): w for w in (plan.day_windows or [])}
    by_day: Dict[int, List[Dict[str, Any]]] = {}
    for p in points:
        by_day.setdefault(p["day"], []).append(p)
    seg_by_pair = {(s["from_node_id"], s["to_node_id"]): s for s in segments}
    for day, pts in by_day.items():
        start = (windows.get(day) or {}).get("start") or "09:00"
        try:
            hh, mm = (int(x) for x in str(start).split(":")[:2])
        except Exception:
            hh, mm = 9, 0
        minutes = hh * 60 + mm
        def saved_schedule_valid(index, point):
            schedule = (point.get('inspiration') or {}).get('schedule') or {}
            if (schedule.get('sequence') != index or schedule.get('day') != day
                    or schedule.get('stay_minutes') != point['stay_minutes']
                    or schedule.get('day_window') != windows.get(day)):
                return False
            if index:
                segment = seg_by_pair.get((pts[index-1]['node_id'], point['node_id']))
                if not segment or segment['duration_min'] != schedule.get('incoming_duration_min'):
                    return False
            return True
        use_saved_schedule = all(saved_schedule_valid(i, p) for i, p in enumerate(pts))
        for i, p in enumerate(pts):
            if use_saved_schedule:
                p['start_time'] = p['inspiration']['schedule']['start']
                continue
            if i:
                seg = seg_by_pair.get((pts[i - 1]["node_id"], p["node_id"]))
                if seg is None:
                    minutes = None
                elif minutes is not None:
                    minutes += pts[i - 1]["stay_minutes"] + int(seg["duration_min"] or 0)
            if minutes is None:
                p["start_time"] = "待连接"
            else:
                p["start_time"] = (f"+{minutes // 1440}天 " if minutes >= 1440 else "") + \
                    f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"

    return {
        "plan_id": plan_id,
        "plan_name": plan.name,
        "destination": plan.destination,
        "source": source,
        "mode": "mixed" if len({s["mode"] for s in segments}) > 1 else mode,
        "mode_label": "逐段交通" if len({s["mode"] for s in segments}) > 1 else _MODE_LABEL.get(mode, mode),
        "points": points,
        "segments": segments,
        "warnings": warnings,
    }


def map_config() -> Dict[str, Any]:
    return {
        "tile_url": TILE_URL,
        "subdomains": TILE_SUBDOMAINS,
        "attribution": TILE_ATTRIBUTION,
        "min_zoom": MIN_ZOOM,
        "max_zoom": MAX_ZOOM,
        "tile_coord": TILE_COORD,
        "data_coord": DATA_COORD,
        "routing_enabled": ROUTE_ENABLED,
        "routing_provider": f"OSRM ({ROUTE_BASE})",
        "routing_fallback": f"OSRM ({ROUTE_FALLBACK})" if ROUTE_FALLBACK else None,
        "mode_profiles": dict(_PROFILE),
    }
