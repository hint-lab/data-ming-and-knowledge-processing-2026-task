"""FastAPI app: all routes from design doc §5 + extras (PDF export, backup)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import assembler, card_images, itinerary_quality, llm, mapview, orchestrator, preferences, retriever, searcher, storage
from .llm import BASE_DIR
from .schemas import (
    CanvasChildrenState, CanvasData, CardCreate, CardUpdate, ChildCreate, ChildUpdate,
    ConversationCreate, PlaceCardCreate, PlanCreate, PlanOut, PlanUpdate, RouteRequest,
)
from . import inspiration_api, inspiration_jobs, photo_api, reputation_api, share_api

app = FastAPI(title="旅游攻略助手", version="1.8.0")
app.include_router(inspiration_api.router)
app.include_router(share_api.router)
app.include_router(reputation_api.router)
app.include_router(photo_api.router)


@app.on_event("startup")
async def _start_inspiration():
    storage.init_db()
    inspiration_jobs.start()


@app.on_event("shutdown")
async def _stop_inspiration():
    await inspiration_jobs.stop()

WEB_DIR = BASE_DIR / "web"
STATIC_DIR = WEB_DIR / "static"
MEDIA_DIR = card_images.MEDIA_DIR
BACKUP_DIR = BASE_DIR / "data" / "backup"

# MEDIA_DIR 必须在 mount 之前建好：StaticFiles 在**构造时**就要求目录已存在，
# 而这一行位于模块导入阶段，早于 startup 事件里 init_db() 的建目录逻辑。
# 少了它，任何没有 data/media/ 的副本（例如 make_release.py --no-data 打出来的
# 发布包）会在 import server.main 时直接抛 RuntimeError，服务根本起不来。
# STATIC_DIR 故意不这样处理：它是代码资产，缺了应当在启动时就明确报错。
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")


@app.on_event("startup")
def _startup() -> None:
    storage.init_db()
    llm.warmup(background=True)
    threading.Thread(target=_auto_backup, daemon=True).start()


def _auto_backup() -> None:
    try:
        if storage.DB_PATH.exists():
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            with sqlite3.connect(storage.DB_PATH) as source, sqlite3.connect(BACKUP_DIR / f"travel_{stamp}.db") as target:
                source.backup(target)
            keep = sorted(BACKUP_DIR.glob("travel_*.db"))
            for old in keep[:-10]:
                old.unlink(missing_ok=True)
    except Exception:
        pass


# ------------------------------------------------------------------- misc
@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status() -> Dict[str, Any]:
    return {**llm.llm_status(), "app": "travel-assistant"}


@app.post("/api/backup")
def backup() -> Dict[str, Any]:
    if not storage.DB_PATH.exists():
        raise HTTPException(404, "no db yet")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"travel_{stamp}.db"
    with sqlite3.connect(storage.DB_PATH) as source, sqlite3.connect(dest) as target:
        source.backup(target)
    keep = sorted(BACKUP_DIR.glob("travel_*.db"))
    for old in keep[:-10]:
        old.unlink(missing_ok=True)
    return {"ok": True, "backup": str(dest)}


# ------------------------------------------------------------------- plans
def _plan_out(p: storage.Plan) -> PlanOut:
    return PlanOut(plan_id=p.plan_id, name=p.name, destination=p.destination,
                   budget_level=p.budget_level, budget_amount=p.budget_amount,
                   party_size=p.party_size, quality_preferences=p.quality_preferences,
                   budget_policy=p.budget_policy, base_stops=p.base_stops, transit_preference=p.transit_preference,
                   travel_mates=p.travel_mates, day_windows=p.day_windows,
                   created_at=p.created_at)


@app.post("/api/plans", response_model=PlanOut)
def create_plan(body: PlanCreate) -> PlanOut:
    from . import budgeting
    data = body.model_dump()
    if data.get("budget_amount"):
        data["budget_policy"] = budgeting.allocation(data["budget_amount"], len(data["day_windows"]), data["party_size"])
    plan = storage.create_plan(data)
    return _plan_out(plan)


@app.get("/api/plans", response_model=List[PlanOut])
def list_plans() -> List[PlanOut]:
    return [_plan_out(p) for p in storage.list_plans()]


@app.get("/api/plans/{plan_id}", response_model=PlanOut)
def get_plan(plan_id: str) -> PlanOut:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    return _plan_out(plan)


@app.patch("/api/plans/{plan_id}", response_model=PlanOut)
def update_plan(plan_id: str, body: PlanUpdate) -> PlanOut:
    nullable = {"budget_amount", "party_size", "transit_preference", "travel_mates"}
    patch = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None or k in nullable}
    if "day_windows" in patch:
        patch["day_windows"] = [w if isinstance(w, dict) else w.model_dump() for w in patch["day_windows"]]
    plan = storage.update_plan(plan_id, patch)
    if not plan:
        raise HTTPException(404, "plan not found")
    if {"budget_amount", "party_size", "day_windows"} & set(patch):
        from . import budgeting
        policy = budgeting.allocation(plan.budget_amount, len(plan.day_windows), plan.party_size) if plan.budget_amount else {}
        plan = storage.update_plan(plan_id, {"budget_policy": policy})
    return _plan_out(plan)


@app.delete("/api/plans/{plan_id}")
def delete_plan(plan_id: str) -> Dict[str, Any]:
    if not storage.delete_plan(plan_id):
        raise HTTPException(404, "plan not found")
    retriever.delete_plan(plan_id)
    return {"ok": True}


# ----------------------------------------------------------- conversations
@app.post("/api/plans/{plan_id}/conversations")
def create_conversation(plan_id: str, body: ConversationCreate = None) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    title = body.title if body else "新对话"
    conv = storage.create_conversation(plan_id, title)
    return {"conversation_id": conv.conversation_id, "plan_id": conv.plan_id,
            "title": conv.title, "created_at": conv.created_at}


@app.get("/api/plans/{plan_id}/conversations")
def list_conversations(plan_id: str) -> List[Dict[str, Any]]:
    return [{"conversation_id": c.conversation_id, "plan_id": c.plan_id, "title": c.title,
             "created_at": c.created_at} for c in storage.list_conversations(plan_id)]


class SendMessageBody(BaseModel):
    content: str


@app.post("/api/conversations/{conv_id}/messages")
async def send_message(conv_id: str, body: SendMessageBody) -> StreamingResponse:
    conv = storage.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "conversation not found")
    plan = storage.get_plan(conv.plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")

    async def gen():
        try:
            async for event in orchestrator.handle_message(plan, conv, body.content):
                yield f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/conversations/{conv_id}/messages")
def get_messages(conv_id: str) -> List[Dict[str, Any]]:
    conv = storage.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "conversation not found")
    messages = storage.list_messages(conv_id)
    latest_intake_id = next((
        m.message_id for m in reversed(messages)
        if isinstance(m.content, dict) and m.content.get("intake_actions")
    ), None)
    pending = (conv.intake_state or {}).get("status") == "pending"
    output = []
    for m in messages:
        content = m.content
        if isinstance(content, dict) and content.get("intake_actions"):
            content = {**content, "intake_actions_active": pending and m.message_id == latest_intake_id}
        output.append({"message_id": m.message_id, "conversation_id": m.conversation_id,
                       "role": m.role, "content": content, "created_at": m.created_at})
    return output


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str) -> Dict[str, Any]:
    from sqlmodel import select as sq_select

    conv = storage.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "conversation not found")
    with storage._session() as s:
        for m in s.exec(sq_select(storage.Message).where(storage.Message.conversation_id == conv_id)).all():
            s.delete(m)
        s.delete(conv)
        s.commit()
    return {"ok": True}


# ------------------------------------------------------------------- cards
async def _place_candidates(plan: storage.Plan, kind: str, query: str) -> List[Dict[str, Any]]:
    if kind not in {"attraction", "meal", "hotel"}:
        raise HTTPException(422, "unsupported place type")
    query = " ".join(query.split()).strip()
    if not query or len(query) > 80:
        raise HTTPException(422, "query must contain 1 to 80 characters")
    if not plan.destination.strip():
        raise HTTPException(409, "当前计划未填写目的地，请使用手动录入")
    result = await searcher.search_place_candidates(plan.destination.strip(), kind, query)
    if not result["pois"] and result["failures"]:
        configuration = any(item.get("infocode") == "configuration" for item in result["failures"])
        message = ("地点搜索服务未配置，请配置高德 Key 或使用手动录入" if configuration
                   else "地点搜索暂时不可用，请稍后重试或使用手动录入")
        raise HTTPException(503, message)
    return result["pois"]


@app.get("/api/plans/{plan_id}/place-search")
async def search_card_places(plan_id: str, query: str, kind: str = "attraction") -> Dict[str, Any]:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    pois = await _place_candidates(plan, kind, query)
    return {"destination": plan.destination.strip(), "pois": pois}


@app.post("/api/plans/{plan_id}/cards/from-place")
async def create_card_from_place(plan_id: str, body: PlaceCardCreate) -> Dict[str, Any]:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    pois = await _place_candidates(plan, body.type, body.query)
    poi = next((item for item in pois if item.get("poi_id") == body.poi_id), None)
    if poi is None:
        raise HTTPException(409, "搜索结果已变化，请重新搜索并选择地点")
    from . import verifier

    tip = body.tip.strip()
    data = {
        "plan_id": plan_id,
        "type": body.type,
        "title": poi["title"],
        "subtitle": body.subtitle.strip() if body.subtitle and body.subtitle.strip() else poi.get("subtitle", ""),
        "city": poi.get("city") or plan.destination.strip(),
        "stay_minutes": body.stay_minutes if body.stay_minutes is not None else max(15, int(poi.get("stay_minutes") or 90)),
        "image_local": None,
        "lat": poi.get("lat"),
        "lng": poi.get("lng"),
        "price_level": poi.get("price_level"),
        "opening_hours": poi.get("opening_hours"),
        "facts": list(poi.get("facts") or []),
        "tips": [tip] if tip else list(poi.get("tips") or []),
        "links": list(poi.get("links") or []),
        "source_urls": list(poi.get("source_urls") or []),
        "status": "planned",
        "interest_data": {
            "poi_id": poi["poi_id"],
            "typecode": poi.get("typecode"),
            "coord_system": poi.get("coord_system"),
            "source": poi.get("data_source") or "amap",
        },
    }
    verifier.verify_card_payload(data)
    try:
        images = await card_images.images_for_pois([poi])
    except Exception:
        images = {}
    if images.get(poi["poi_id"]):
        data["image_local"] = images[poi["poi_id"]]
    card = storage.create_card(data)
    retriever.index("card", card.card_id, plan_id, f"{card.title}（{card.type}）")
    return orchestrator._card_out(card)


@app.get("/api/plans/{plan_id}/cards")
async def list_cards(plan_id: str, status: Optional[str] = None) -> List[Dict[str, Any]]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    await card_images.backfill_existing_cards(plan_id)
    return [orchestrator._card_out(c) for c in storage.list_cards(plan_id, status=status)]


@app.post("/api/plans/{plan_id}/cards")
def create_card(plan_id: str, body: CardCreate) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    from . import verifier

    data = body.model_dump()
    data["plan_id"] = plan_id
    verifier.verify_card_payload(data)
    card = storage.create_card(data)
    retriever.index("card", card.card_id, plan_id, f"{card.title}（{card.type}）")
    return orchestrator._card_out(card)


@app.patch("/api/cards/{card_id}")
def update_card(card_id: str, body: CardUpdate) -> Dict[str, Any]:
    card = storage.update_card(card_id, {k: v for k, v in body.model_dump().items() if v is not None})
    if not card:
        raise HTTPException(404, "card not found")
    return orchestrator._card_out(card)


@app.delete("/api/cards/{card_id}")
def soft_delete_card(card_id: str) -> Dict[str, Any]:
    card = storage.soft_delete_card(card_id)
    if not card:
        raise HTTPException(404, "card not found")
    return orchestrator._card_out(card)


# ----------------------------------------------------------- card children
def _child_out(child: storage.CardChild) -> Dict[str, Any]:
    return child.model_dump()


@app.get("/api/plans/{plan_id}/card-children")
def list_card_children(plan_id: str) -> Dict[str, List[Dict[str, Any]]]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    grouped = {}
    for child in storage.list_children(plan_id):
        grouped.setdefault(child.card_id, []).append(_child_out(child))
    return grouped


@app.post("/api/cards/{card_id}/children")
def create_child(card_id: str, body: ChildCreate) -> Dict[str, Any]:
    card = storage.get_card(card_id)
    if not card:
        raise HTTPException(404, "card not found")
    try:
        child = storage.create_child(card.plan_id, card_id, body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return _child_out(child)


@app.patch("/api/children/{child_id}")
def update_child(child_id: str, body: ChildUpdate) -> Dict[str, Any]:
    try:
        child = storage.update_child(child_id, body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not child:
        raise HTTPException(404, "child not found")
    return _child_out(child)


@app.delete("/api/children/{child_id}")
def delete_child(child_id: str) -> Dict[str, Any]:
    if not storage.delete_child(child_id):
        raise HTTPException(404, "child not found")
    return {"ok": True, "child_id": child_id}


# ------------------------------------------------------------------ routes
@app.post("/api/routes")
async def create_route(body: RouteRequest) -> Dict[str, Any]:
    plan = storage.get_plan(body.plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    a = storage.get_card(body.from_card_id)
    b = storage.get_card(body.to_card_id)
    if not a or not b or a.plan_id != body.plan_id or b.plan_id != body.plan_id:
        raise HTTPException(404, "card not found")
    origin = {"title": a.title, "lat": a.lat, "lng": a.lng, "city": plan.destination}
    target = {"title": b.title, "lat": b.lat, "lng": b.lng, "city": plan.destination}
    mode = assembler.amap.recommended_mode(origin, target) if body.mode == "auto" else body.mode
    confirmed = body.mode != "auto"
    existing = storage.find_route(body.plan_id, a.card_id, b.card_id, mode)
    if existing and existing.mode_user_confirmed == confirmed:
        return orchestrator._route_out(existing)
    info = orchestrator._route_out(existing) if existing else await assembler.amap.compute_route(origin, target, mode)
    route = storage.create_route({
        "plan_id": body.plan_id, "from_card_id": a.card_id, "to_card_id": b.card_id,
        "from_name": a.title, "to_name": b.title, "mode": mode, "mode_user_confirmed": confirmed,
        "distance_km": info["distance_km"], "duration_min": info["duration_min"],
        "map_image_local": info.get("map_image_local"),
        "steps_text": info.get("steps_text") or [],
        "source_urls": info.get("source_urls") or ["https://www.amap.com/"],
    })
    retriever.index("route", route.route_id, body.plan_id,
                    f"路线 {a.title}→{b.title} {route.mode} {route.distance_km}公里 {route.duration_min}分钟")
    return orchestrator._route_out(route)


@app.get("/api/routes/{route_id}")
def get_route(route_id: str) -> Dict[str, Any]:
    route = storage.get_route(route_id)
    if not route:
        raise HTTPException(404, "route not found")
    return orchestrator._route_out(route)


# ------------------------------------------------------------------ canvas
@app.get("/api/plans/{plan_id}/canvas")
def get_canvas(plan_id: str) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    return storage.get_canvas(plan_id)


@app.put("/api/plans/{plan_id}/canvas")
def save_canvas(plan_id: str, body: CanvasData) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    nodes = [n.model_dump() for n in body.nodes]
    for n in nodes:
        n["stay_minutes_override"] = n.get("stay_minutes_override") or None
    edges = [e.model_dump() for e in body.edges]
    try:
        return storage.save_canvas(plan_id, nodes, edges, event_source=body.source)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.put("/api/canvas/nodes/{node_id}/children-state")
def set_children_state(node_id: str, body: CanvasChildrenState) -> Dict[str, Any]:
    view = storage.set_children_expanded(node_id, body.expanded)
    if not view:
        raise HTTPException(404, "node not found")
    return {
        "ok": True,
        "node_id": view.node_id,
        "plan_id": view.plan_id,
        "children_expanded": view.children_expanded,
    }


@app.get("/api/plans/{plan_id}/preferences")
def get_preferences(plan_id: str):
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    return preferences.profile(plan_id)


@app.post("/api/plans/{plan_id}/preferences")
async def correct_preferences(plan_id: str, body: SendMessageBody):
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    intent = await orchestrator.parse_intent(body.content, [])
    changes = preferences.record_statement(plan_id, storage.new_id("correction"), None, body.content, intent.preference_feedback)
    if not changes:
        raise HTTPException(400, "未识别明确偏好，请使用例如：喜欢自然、不喜欢商业街、不讨厌购物。")
    return preferences.profile(plan_id)


@app.delete("/api/plans/{plan_id}/preferences")
def clear_preferences(plan_id: str):
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    preferences.clear(plan_id)
    return {"ok": True}


@app.post("/api/plans/{plan_id}/canvas/init")
def canvas_init(plan_id: str) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    from . import modifications
    try:
        applied = modifications.apply(plan_id) if modifications.pending(plan_id) else None
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return applied if applied is not None else orchestrator.canvas_init(plan_id)


@app.get("/api/plans/{plan_id}/modification")
def modification_status(plan_id: str):
    from . import modifications
    return {"pending": modifications.pending(plan_id)}


@app.post("/api/plans/{plan_id}/itinerary-previews/{message_id}/apply")
def apply_itinerary_preview(plan_id: str, message_id: str):
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    from . import itinerary_versions
    try:
        result = itinerary_versions.apply(plan_id, message_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    if result is None:
        raise HTTPException(404, "itinerary preview not found")
    return result


@app.post("/api/plans/{plan_id}/itinerary-versions/{message_id}/restore-preview")
def restore_itinerary_preview(plan_id: str, message_id: str):
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    from . import itinerary_versions
    try:
        restored = itinerary_versions.propose_restore(plan_id, message_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    if restored is None:
        raise HTTPException(404, "applied itinerary version not found")
    _, preview = restored
    return {"message_id": preview["message_id"], "preview": preview}


@app.post("/api/plans/{plan_id}/canvas/suggest")
async def canvas_suggest(plan_id: str) -> Dict[str, Any]:
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    suggestions, facts = await orchestrator.build_suggestions(plan_id)
    return {"suggestions": suggestions, "facts": facts}


# ------------------------------------------------------------------- 地图
@app.get("/api/map/config")
def map_config() -> Dict[str, Any]:
    """地图模式的前端配置：瓦片地址、缩放范围、坐标系、路线服务。"""
    return mapview.map_config()


@app.get("/api/plans/{plan_id}/map")
async def plan_map(plan_id: str) -> Dict[str, Any]:
    """地图模式数据：卡片点位 + 落在真实道路上的导航路线。"""
    if not storage.get_plan(plan_id):
        raise HTTPException(404, "plan not found")
    return await mapview.build_map(plan_id)


# --------------------------------------------------------------- PDF export
@app.get("/api/plans/{plan_id}/export.pdf")
def export_pdf(plan_id: str):
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    all_cards = [c for c in storage.list_cards(plan_id) if c.status == "planned"]
    anchors = {c.card_id: c for c in all_cards if itinerary_quality.is_anchor_card(c)}
    cards = [c for c in all_cards if c.card_id not in anchors]
    routes = storage.list_routes(plan_id)
    rows_html = []
    by_day: Dict[int, List[storage.Card]] = {}
    for c in cards:
        by_day.setdefault(c.day or 0, []).append(c)
    route_map = {(r.from_card_id, r.to_card_id): r for r in routes}
    icon = {"attraction": "🎡", "meal": "🍜", "hotel": "🏨"}
    for day in sorted(by_day):
        day_cards = sorted(by_day[day], key=lambda c: c.slot_index or 0)
        items = []
        if day_cards:
            start_route = next((route for route in routes if route.from_card_id in anchors
                                and route.to_card_id == day_cards[0].card_id), None)
            end_route = next((route for route in routes if route.from_card_id == day_cards[-1].card_id
                              and route.to_card_id in anchors), None)
            if start_route:
                items.append(f"<div class='card'><div class='t'>🚉 出发：{anchors[start_route.from_card_id].title}</div></div>")
                items.append(f"<div class='leg'>↓ {start_route.mode} 约{start_route.distance_km}公里 / {start_route.duration_min}分钟</div>")
        else:
            end_route = None
        prev = None
        for c in day_cards:
            if prev is not None:
                r = route_map.get((prev.card_id, c.card_id))
                if r:
                    items.append(f"<div class='leg'>↓ {r.mode} 约{r.distance_km}公里 / {r.duration_min}分钟</div>")
            facts = " ｜ ".join(f"{f['k']}: {f['v']}" for f in c.facts)
            src = " ".join(f"<a href='{u}'>来源</a>" for u in c.source_urls[:2])
            items.append(
                f"<div class='card'><div class='t'>{icon.get(c.type,'📍')} {c.title}</div>"
                f"<div class='s'>{c.subtitle}</div><div class='f'>{facts}</div><div class='src'>{src}</div></div>"
            )
            prev = c
        if day_cards and end_route:
            items.append(f"<div class='leg'>↓ {end_route.mode} 约{end_route.distance_km}公里 / {end_route.duration_min}分钟</div>")
            items.append(f"<div class='card'><div class='t'>🚉 返回：{anchors[end_route.to_card_id].title}</div></div>")
        rows_html.append(f"<h2>第 {day} 天</h2>" + "".join(items))
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{{font-family:"Microsoft YaHei",sans-serif;margin:32px;color:#1f2937}}
    h1{{font-size:22px}} h2{{font-size:16px;margin-top:18px;border-bottom:2px solid #d1d5db;padding-bottom:4px}}
    .card{{border:1px solid #e5e7eb;border-radius:8px;padding:10px 12px;margin:8px 0;page-break-inside:avoid}}
    .t{{font-weight:600}} .s{{color:#6b7280;font-size:13px;margin:2px 0}}
    .f{{font-size:12px;color:#374151}} .src a{{color:#2563eb;text-decoration:none;font-size:12px;margin-right:8px}}
    .leg{{color:#92400e;font-size:12px;margin:2px 0 2px 12px}}
    </style></head><body><h1>{plan.name} · {plan.destination} 行程单</h1>
    <p>预算档位：{plan.budget_level} ｜ 人数：{plan.party_size if plan.party_size is not None else '未知'} ｜ 同行：{plan.travel_mates or '未确认'} ｜ 交通偏好：{plan.transit_preference or '未设置'}</p>
    {''.join(rows_html) or '<p>暂无已规划卡片</p>'}
    </body></html>"""
    try:
        from weasyprint import HTML as WHTML

        pdf_bytes = WHTML(string=html).write_pdf()
        import io

        return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf",
                                 headers={"Content-Disposition": f"attachment; filename=plan_{plan_id}.pdf"})
    except Exception as exc:
        return JSONResponse({"error": f"PDF 导出失败（可使用浏览器打印）：{exc}", "html": html}, status_code=501)
