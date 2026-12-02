"""Amap (高德) routing: mock estimation or real Web service API (design doc Task 12).

Mock mode: haversine-based estimation with a per-mode speed table, plus a
generated SVG "map screenshot" written to data/media/route_maps/.
Real mode: direction API + staticmap screenshot saved locally.
"""
from __future__ import annotations

import os
import math
import uuid
from pathlib import Path
from typing import Any, Dict

import httpx

from . import mock_data
from .llm import MOCK_MODE

AMAP_KEY = os.getenv("AMAP_KEY", "").strip()
BASE_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = BASE_DIR / "data" / "media" / "route_maps"

AMAP_DIRECTION_URL = "https://restapi.amap.com/v3/direction/{plugin}"
AMAP_STATICMAP_URL = "https://restapi.amap.com/v3/staticmap"

_MODE_PLUGIN = {
    "walk": "walking",
    "bike": "bicycling",
    "drive": "driving",
    "transit": "transit/integrated",
}

_MODE_LABEL = {"walk": "步行", "bike": "骑行", "transit": "公交", "drive": "驾车"}


def recommended_mode(from_poi: Dict[str, Any], to_poi: Dict[str, Any]) -> str:
    """Distance heuristic, not a claim of comparing live journey times."""
    coords = [from_poi.get("lat"), from_poi.get("lng"), to_poi.get("lat"), to_poi.get("lng")]
    if any(v is None for v in coords):
        return "drive"
    km = mock_data.haversine_km(*map(float, coords))
    return "walk" if km <= 1.5 else ("transit" if km <= 30 else "drive")


def _svg_route_map(from_name: str, to_name: str, mode: str, distance_km: float) -> str:
    """Generate a simple SVG 'map screenshot' for mock mode."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"route_{uuid.uuid4().hex[:10]}.svg"
    w, h = 480, 220
    x1, y1, x2, y2 = 60, 150, 420, 70
    colors = {"walk": "#3b82f6", "bike": "#10b981", "transit": "#f59e0b", "drive": "#ef4444"}
    color = colors.get(mode, "#3b82f6")
    label = f"{_MODE_LABEL.get(mode, mode)} 约{distance_km}公里"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#eef3ea"/>
  <path d="M0 {h*0.55} Q {w*0.35} {h*0.35}, {w*0.5} {h*0.6} T {w} {h*0.4}" stroke="#d7e0cf" stroke-width="14" fill="none"/>
  <line x1="0" y1="{h*0.8}" x2="{w}" y2="{h*0.75}" stroke="#d7e0cf" stroke-width="9"/>
  <path d="M{x1} {y1} C {w*0.45} {y1+30}, {w*0.55} {y2+30}, {x2} {y2}" stroke="{color}" stroke-width="5" stroke-dasharray="2 7" fill="none" stroke-linecap="round"/>
  <circle cx="{x1}" cy="{y1}" r="9" fill="{color}"/>
  <circle cx="{x2}" cy="{y2}" r="9" fill="#111827"/>
  <text x="{x1-8}" y="{y1+28}" font-size="13" fill="#374151" font-family="sans-serif">● {from_name[:14]}</text>
  <text x="{x2-40}" y="{y2-16}" font-size="13" fill="#111827" font-family="sans-serif">◆ {to_name[:14]}</text>
  <rect x="{w//2-70}" y="12" width="140" height="26" rx="13" fill="#ffffff" opacity="0.9"/>
  <text x="{w//2}" y="29" font-size="13" text-anchor="middle" fill="#111827" font-family="sans-serif">{label}</text>
</svg>"""
    path = MEDIA_DIR / fname
    path.write_text(svg, encoding="utf-8")
    return f"/media/route_maps/{fname}"


async def route_mock(from_poi: Dict[str, Any], to_poi: Dict[str, Any], mode: str) -> Dict[str, Any]:
    result = mock_data.mock_route(from_poi, to_poi, mode)
    distance = round(float(result["distance_km"]), 2)
    result["distance_km"] = distance
    result["estimated"] = True
    result["data_source"] = "estimate"
    result.setdefault(
        "steps_text",
        [f"从「{from_poi['title']}」出发", f"{mock_data.MODE_ICON.get(mode, '🚶')} 前往「{to_poi['title']}」",
         f"全程约 {distance} 公里，预计 {result['duration_min']} 分钟"],
    )
    result["map_image_local"] = _svg_route_map(from_poi.get("title", "起点"), to_poi.get("title", "终点"), mode, distance)
    result["steps_text"].insert(0, "估算路线：不是实时路线结果，请核实交通时间。")
    result["source_urls"] = [
        f"https://uri.amap.com/navigation?from={from_poi.get('lng', 0)},{from_poi.get('lat', 0)},{from_poi.get('title', '起点')}"
        f"&to={to_poi.get('lng', 0)},{to_poi.get('lat', 0)},{to_poi.get('title', '终点')}&mode={mode}"
    ]
    return result


def _polyline(steps):
    points = []
    for step in steps:
        for point in str(step.get('polyline') or '').split(';'):
            try:
                lng, lat = map(float, point.split(','))
            except ValueError:
                continue
            if not points or points[-1] != [lng, lat]:
                points.append([lng, lat])
    return points


def _transit_parts(segments):
    parts = []
    for segment in segments:
        walking = (segment.get('walking') or {}).get('steps') or []
        walk_parts = []
        for step in walking:
            points = _polyline([step])
            if len(points) < 2:
                continue
            if walk_parts and walk_parts[-1][-1] == points[0]:
                walk_parts[-1].extend(points[1:])
            else:
                walk_parts.append(points)
        parts.extend(walk_parts)
        # Multiple buslines in one segment represent choices for the same ride.
        buslines = (segment.get('bus') or {}).get('buslines') or []
        first_bus = next(iter(buslines), None)
        for transit in (first_bus, segment.get('railway'), segment.get('taxi')):
            if transit:
                points = _polyline([transit])
                if len(points) >= 2:
                    parts.append(points)
    return parts


async def _route_real(from_poi: Dict[str, Any], to_poi: Dict[str, Any], mode: str) -> Dict[str, Any]:
    plugin = _MODE_PLUGIN[mode]
    origin = f"{from_poi.get('lng')},{from_poi.get('lat')}"
    destination = f"{to_poi.get('lng')},{to_poi.get('lat')}"
    params: Dict[str, Any] = {"key": AMAP_KEY, "origin": origin, "destination": destination}
    if mode == "transit":
        params["city"] = from_poi.get("city")
    async with httpx.AsyncClient(timeout=20) as client:
        url = "https://restapi.amap.com/v4/direction/bicycling" if mode == "bike" else AMAP_DIRECTION_URL.format(plugin=plugin)
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
        if (mode == "bike" and data.get("errcode") != 0) or (mode != "bike" and data.get("status") != "1"):
            raise RuntimeError(f"amap direction failed: {data.get('info')}")
        if mode == "transit":
            t = data["route"]["transits"][0]
            duration = math.ceil(int(t.get("duration", 0)) / 60)
            distance = int(t.get("distance", 0)) / 1000
            segments = t.get('segments') or []
            steps = [step['instruction'] for segment in segments
                     for step in ((segment.get('walking') or {}).get('steps') or []) if step.get('instruction')]
            geometry = {'polyline': [], 'polyline_parts': _transit_parts(segments)}
        else:
            path = data["data" if mode == "bike" else "route"]["paths"][0]
            duration = math.ceil(int(path.get("duration", 0)) / 60)
            distance = int(path.get("distance", 0)) / 1000
            steps = [s.get("instruction", "") for s in path.get("steps", [])]
            geometry = {'polyline': _polyline(path.get('steps') or [])}
        # static map screenshot
        map_path = ""
        try:
            m = await client.get(AMAP_STATICMAP_URL, params={
                "key": AMAP_KEY,
                "paths": f"{round(distance*1000)},{_MODE_PLUGIN[mode]},{color_hex(mode)}::-1|{origin};{destination}",
                "size": "480*220",
                "zoom": "11",
            })
            if m.status_code == 200 and m.headers.get("content-type", "").startswith("image"):
                MEDIA_DIR.mkdir(parents=True, exist_ok=True)
                fname = f"route_{uuid.uuid4().hex[:10]}.png"
                (MEDIA_DIR / fname).write_bytes(m.content)
                map_path = f"/media/route_maps/{fname}"
        except Exception:
            map_path = ""
    return {
        "distance_km": round(distance, 2),
        "duration_min": max(1, duration),
        "mode": mode,
        "provenance": "amap",
        **geometry,
        "steps_text": steps[:8],
        "map_image_local": map_path or None,
        "source_urls": [
            f"https://uri.amap.com/navigation?from={origin},{from_poi.get('title', '起点')}"
            f"&to={destination},{to_poi.get('title', '终点')}&mode={mode}"
        ],
    }


def color_hex(mode: str) -> str:
    return {"walk": "0x3b82f6", "bike": "0x10b981", "transit": "0xf59e0b", "drive": "0xef4444"}.get(mode, "0x3b82f6")


async def compute_route(from_poi: Dict[str, Any], to_poi: Dict[str, Any], mode: str, strict: bool = False) -> Dict[str, Any]:
    """Entry: mock when MOCK_MODE / no key / missing coords; real otherwise."""
    if mode == "auto":
        mode = recommended_mode(from_poi, to_poi)
    if strict:
        if not AMAP_KEY or any(p.get(k) is None for p in (from_poi, to_poi) for k in ('lat', 'lng')):
            return {"provenance": "unavailable", "mode": mode}
        try:
            return await _route_real(from_poi, to_poi, mode)
        except Exception:
            return {"provenance": "unavailable", "mode": mode}
    if MOCK_MODE or not AMAP_KEY or not from_poi.get("lat") or not to_poi.get("lat"):
        return await route_mock(from_poi, to_poi, mode)
    try:
        return await _route_real(from_poi, to_poi, mode)
    except Exception:
        return await route_mock(from_poi, to_poi, mode)
