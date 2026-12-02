"""出片打卡点 HTTP API；写操作均以计划为范围。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from . import inspiration_storage, llm, photo_spots, search_budget, searcher, share_links, storage

router = APIRouter(prefix="/api")
NO_SEARCH_KEY = "自动搜索需要网页搜索密钥：请在本机 .env 填写 BOCHA_API_KEY 或 TAVILY_API_KEY；也可以粘贴链接手动收录。"
SCENES = photo_spots.SCENE_LABELS


class SpotCreate(BaseModel):
    title: str
    scene: str = ""
    card_id: Optional[str] = None
    day: Optional[int] = None
    best_time: str = ""
    angle: str = ""
    composition: str = ""
    tips: List[str] = Field(default_factory=list)
    props: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    source_urls: List[str] = Field(default_factory=list)


class SpotUpdate(BaseModel):
    title: Optional[str] = None
    scene: Optional[str] = None
    card_id: Optional[str] = None
    day: Optional[int] = None
    best_time: Optional[str] = None
    angle: Optional[str] = None
    composition: Optional[str] = None
    tips: Optional[List[str]] = None
    props: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    source_urls: Optional[List[str]] = None
    checked_at: Optional[str] = None


class CheckBody(BaseModel):
    checked: bool = True
    note: Optional[str] = None


class GenerateBody(BaseModel):
    use_ai: bool = False


class BridgeImportBody(BaseModel):
    reply: str = ""


class LinkImportBody(BaseModel):
    text: str = ""
    card_id: Optional[str] = None


class CaptureBody(BaseModel):
    url: str = ""
    title: str = ""


MAX_LINKS_PER_IMPORT = 10


def _plan_or_404(plan_id: str) -> storage.Plan:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "plan not found")
    return plan


def _spot_or_404(spot_id: str, plan_id: Optional[str] = None) -> storage.PhotoSpot:
    spot = storage.get_photo_spot(spot_id, plan_id)
    if not spot:
        raise HTTPException(404, "photo spot not found")
    return spot


def _iso(value) -> Optional[str]:
    return value.isoformat() if value else None


def _spot_out(spot: storage.PhotoSpot) -> Dict[str, Any]:
    urls = list(spot.source_urls or [])
    first = urls[0] if urls else ""
    return {
        "spot_id": spot.spot_id, "plan_id": spot.plan_id, "card_id": spot.card_id,
        "title": spot.title, "scene": spot.scene,
        "scene_label": SCENES.get(spot.scene, SCENES["generic"]), "day": spot.day,
        "best_time": spot.best_time, "angle": spot.angle, "composition": spot.composition,
        "tips": list(spot.tips or []), "props": list(spot.props or []), "tags": list(spot.tags or []),
        "source_urls": urls, "source_href": share_links.link_href(first),
        "source_label": share_links.source_label(first), "source": spot.source,
        "image_local": spot.image_local or "", "checked_at": _iso(spot.checked_at), "note": spot.note or "",
    }


def _summary(plan_id: str, spots: List[Dict[str, Any]]) -> Dict[str, Any]:
    checked = [spot for spot in spots if spot.get("checked_at")]
    by_scene: Dict[str, int] = {}
    for spot in spots:
        by_scene[spot["scene"]] = by_scene.get(spot["scene"], 0) + 1
    days: Dict[str, int] = {}
    for spot in spots:
        if spot.get("day"):
            key = str(spot["day"])
            days[key] = days.get(key, 0) + 1
    return {"plan_id": plan_id, "total": len(spots), "checked": len(checked),
            "progress": round(len(checked) / len(spots), 3) if spots else 0,
            "by_scene": by_scene, "by_day": days}


def _card_places(plan_id: str) -> List[Dict[str, Any]]:
    plan = _plan_or_404(plan_id)
    cards = [card for card in storage.list_cards(plan_id)]
    with storage._session() as session:
        poi_by_card = {}
        for card in cards:
            interest = session.get(storage.CardInterest, card.card_id)
            if interest and interest.poi_id:
                poi_by_card[card.card_id] = interest.poi_id
    return photo_spots.build_rule_spots(plan, cards, poi_by_card)


def _attach_cards(plan_id: str, spots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cards = storage.list_cards(plan_id)
    for spot in spots:
        title = str(spot.get("title") or "")
        for card in cards:
            if card.title and card.title in title:
                spot.setdefault("card_id", card.card_id)
                spot.setdefault("day", card.day)
                spot.setdefault("lat", card.lat)
                spot.setdefault("lng", card.lng)
                break
    return spots


@router.get("/plans/{plan_id}/photo/spots")
def list_spots(plan_id: str) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    rows = storage.list_photo_spots(plan_id)
    spots = [_spot_out(row) for row in rows]
    demo_sources = sum(1 for row in rows if any(share_links.is_demo_url(url) for url in (row.source_urls or [])))
    return {
        "spots": spots, "summary": _summary(plan_id, spots), "scenes": SCENES,
        "demo_sources": demo_sources,
        "capabilities": {"ai": not llm.is_mock_llm(), "bridge": True,
                         "bridge_url": photo_spots.BRIDGE_URL, "search": searcher.web_search_enabled()},
        "search_quota": search_budget.status(),
    }


@router.post("/plans/{plan_id}/photo/spots")
def create_spot(plan_id: str, body: SpotCreate) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    title = body.title.strip()
    if not title:
        raise HTTPException(400, "请填写地点或机位名称")
    data = body.model_dump()
    data["title"] = title[:60]
    scene = str(data.get("scene") or "").strip()
    if scene not in SCENES or scene == "generic":
        scene = photo_spots.classify(title)
    data["scene"] = scene
    if data.get("card_id") and not storage.get_card(data["card_id"]):
        data["card_id"] = None
    return _spot_out(storage.create_photo_spot(plan_id, data))


@router.post("/plans/{plan_id}/photo/spots/generate")
async def generate_spots(plan_id: str, body: GenerateBody) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    places = _card_places(plan_id)
    if not places:
        raise HTTPException(409, "画板里还没有地点，先把想去的点放进行程再生成机位")
    source = "rule"
    spots: List[Dict[str, Any]] = places
    if body.use_ai:
        ai = await photo_spots.ai_spots(storage.get_plan(plan_id).destination, places)
        if ai:
            spots, source = _attach_cards(plan_id, ai), "ai"
    rows = storage.sync_photo_spots(plan_id, spots, source)
    out = [_spot_out(row) for row in rows]
    return {"spots": out, "summary": _summary(plan_id, out), "source": source, "created": len(spots)}


@router.post("/plans/{plan_id}/photo/spots/from-sources")
def spots_from_sources(plan_id: str) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    try:
        with storage._session() as session:
            sources = [dict(row.payload) for row in inspiration_storage.records(session, plan_id, "source")]
            blocks = [dict(row.payload) for row in inspiration_storage.records(session, plan_id, "block")]
            mentions = [dict(row.payload) for row in inspiration_storage.records(session, plan_id, "mention")]
    except Exception:
        sources, blocks, mentions = [], [], []
    if not blocks:
        raise HTTPException(409, "还没有可用的攻略文字：先在「导入灵感」里添加素材并分析")
    found = photo_spots.source_spots(sources, blocks, mentions)
    if not found:
        raise HTTPException(409, "这批素材里没找到拍照/机位的描述，可以手动添加或让 AI 补机位")
    rows = storage.sync_photo_spots(plan_id, found, "source")
    out = [_spot_out(row) for row in rows]
    return {"spots": out, "summary": _summary(plan_id, out), "created": len(found)}


@router.get("/plans/{plan_id}/photo/search-targets")
def search_targets(plan_id: str) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    cards = sorted(storage.list_cards(plan_id), key=lambda card: (card.day or 0, card.slot_index or 0))
    targets = photo_spots.search_targets(plan.destination or "", cards)
    existing = storage.list_photo_spots(plan_id)
    covered: Dict[str, int] = {}
    for spot in existing:
        if spot.card_id:
            covered[spot.card_id] = covered.get(spot.card_id, 0) + 1
    for target in targets:
        target["spot_count"] = covered.get(target.get("card_id") or "", 0)
    return {"targets": targets, "platforms": photo_spots.SEARCH_PLATFORM_LABELS,
            "hint": "点平台按钮会在浏览器里打开搜索页；把笔记链接（App 里「分享 → 复制链接」整段）贴回来即可。",
            "missing": sum(1 for target in targets if not target["spot_count"])}


@router.get("/plans/{plan_id}/photo/capture-bookmarklet")
def capture_bookmarklet(plan_id: str, request: Request, mode: str = "note") -> Dict[str, Any]:
    _plan_or_404(plan_id)
    kind = "list" if str(mode or "").lower() == "list" else "note"
    href = photo_spots.capture_bookmarklet(str(request.base_url), plan_id, kind)
    if kind == "list":
        hint = ("拖到书签栏；在小红书/抖音的搜索结果页（先滚到想收录的卡片）点一下，"
                "会跳回本页并列出这一屏的笔记，勾选后导入。只取页面上已显示的内容，不翻页。")
    else:
        hint = "拖到书签栏；在单条笔记页点一下，会跳回本页并自动收录这条笔记。"
    return {"href": href, "mode": kind, "hint": hint}


MAX_CAPTURE_ITEMS = 12


class CaptureListBody(BaseModel):
    items: List[Dict[str, str]] = Field(default_factory=list)


def _note_key(url: str) -> str:
    return share_links.note_id(url) or url


def _create_note_spot(plan: storage.Plan, url: str, title: str) -> Optional[storage.PhotoSpot]:
    url = share_links.canonical_url(url)
    if not url:
        return None
    platform = share_links.platform_of(url)
    if not platform:
        return None
    path = urlsplit(url).path or ""
    note = share_links.note_id(url)
    if not note or path.startswith("/search") or path.startswith("/user"):
        return None
    existing = storage.list_photo_spots(plan.plan_id)
    known = {_note_key(previous) for spot in existing for previous in (spot.source_urls or [])}
    if _note_key(url) in known:
        return None
    clean = share_links.page_title(title or "")
    cards = storage.list_cards(plan.plan_id)
    place = next((card for card in cards if card.title and card.title in clean), None)
    data = photo_spots.spot_from_link(
        {"platform": platform, "platform_name": share_links.platform_name(platform),
         "url": url, "note_id": note, "title": clean}, place, plan.destination or "")
    data["source"] = "link"
    return storage.create_photo_spot(plan.plan_id, data)


@router.post("/plans/{plan_id}/photo/spots/from-capture")
def spot_from_capture(plan_id: str, body: CaptureBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    url = str(body.url or "").strip()
    platform = share_links.platform_of(url)
    if not platform:
        raise HTTPException(400, "这个地址不是抖音或小红书的笔记：请在具体笔记页面点「收录到出片打卡」")
    path = urlsplit(url).path or ""
    note = share_links.note_id(url)
    if not note or path.startswith("/search") or path.startswith("/user"):
        raise HTTPException(400, "这看起来不是单条笔记（可能是搜索页或个人主页）：点开具体笔记再收录")
    existing = storage.list_photo_spots(plan_id)
    duplicate = next((spot for spot in existing
                      if any(previous == url or (note and share_links.note_id(previous) == note)
                             for previous in (spot.source_urls or []))), None)
    if duplicate:
        return {"created": 0, "duplicate": True, "spot": _spot_out(duplicate),
                "summary": _summary(plan_id, [_spot_out(row) for row in existing])}
    spot = _create_note_spot(plan, url, body.title or "")
    if not spot:
        raise HTTPException(400, "这条笔记没能收录：请点开具体笔记再点书签")
    spots = [_spot_out(row) for row in storage.list_photo_spots(plan_id)]
    return {"created": 1, "duplicate": False, "spot": _spot_out(spot), "summary": _summary(plan_id, spots)}


@router.post("/plans/{plan_id}/photo/spots/from-capture-list")
def spots_from_capture_list(plan_id: str, body: CaptureListBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    items = [item for item in (body.items or []) if isinstance(item, dict)][:MAX_CAPTURE_ITEMS]
    if not items:
        raise HTTPException(400, "没有要导入的笔记：先在搜索结果页点一下「收录这页笔记」")
    created: List[Dict[str, Any]] = []
    skipped = 0
    for item in items:
        spot = _create_note_spot(plan, str(item.get("url") or "").strip(), str(item.get("title") or ""))
        if spot:
            created.append(_spot_out(spot))
        else:
            skipped += 1
    spots = [_spot_out(row) for row in storage.list_photo_spots(plan_id)]
    return {"created": len(created), "skipped": skipped, "spots": spots, "summary": _summary(plan_id, spots)}


@router.post("/plans/{plan_id}/photo/spots/clear-demo-sources")
def clear_demo_sources(plan_id: str) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    cleared = 0
    for spot in storage.list_photo_spots(plan_id):
        urls = [url for url in (spot.source_urls or []) if not share_links.is_demo_url(url)]
        if len(urls) != len(spot.source_urls or []):
            storage.update_photo_spot(spot.spot_id, {"source_urls": urls}, plan_id)
            cleared += 1
    spots = [_spot_out(row) for row in storage.list_photo_spots(plan_id)]
    return {"cleared": cleared, "summary": _summary(plan_id, spots)}


class AutoImportBody(BaseModel):
    replace: bool = Field(False)
    per_place: int = Field(2, ge=1, le=4)
    places: int = Field(6, ge=1, le=12)


_PLACE_NOISE = {"公园", "湿地", "景区", "酒店", "餐厅", "咖啡", "广场", "博物", "饭店",
                "客栈", "民宿", "中心", "大厦", "国家", "森林", "花园"}


def _mentions_place(item: Dict[str, Any], place: str, city: str, title_only: bool = False) -> bool:
    text = str(item.get("title") or "") if title_only else f"{item.get('title') or ''} {item.get('snippet') or ''}"
    core = re.sub(r"[（(].*?[)）]", "", place or "").replace("演示", "").strip()
    if len(core) < 2:
        return bool(city and city in text)
    grams = {core[index:index + 2] for index in range(len(core) - 1)}
    grams = {gram for gram in grams if gram not in _PLACE_NOISE}
    return any(gram in text for gram in grams)


@router.post("/plans/{plan_id}/photo/spots/auto-import")
async def auto_import_spots(plan_id: str, body: AutoImportBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    if not searcher.web_search_enabled():
        raise HTTPException(503, NO_SEARCH_KEY)
    quota = search_budget.take()
    if not quota["allowed"]:
        raise HTTPException(429, f"今天的自动搜索次数用完了（{quota['limit']} 次/天）：明天再来，或粘贴链接手动收录。")
    cards = sorted(storage.list_cards(plan_id), key=lambda card: (card.day or 0, card.slot_index or 0))
    attractions = [card for card in cards if (card.type or "") == "attraction"]
    others = [card for card in cards if (card.type or "") != "attraction"]
    chosen = (attractions + others)[:body.places]
    destination = (plan.destination or plan.name or "").strip()
    old_spots = storage.list_photo_spots(plan_id)
    created: List[Dict[str, Any]] = []
    searched: List[Dict[str, Any]] = []
    seen_urls = set() if body.replace else {url for spot in old_spots for url in (spot.source_urls or [])}
    for card in chosen:
        keyword = f"{destination} {card.title} 拍照 机位".strip()
        core = re.sub(r"[（(].*?[)）]", "", card.title or "").replace("演示", "").strip()
        platform_items = []
        for platform in ("xiaohongshu", "douyin"):
            try:
                platform_items += await searcher.find_platform_notes(platform, keyword, count=body.per_place * 3)
            except Exception:
                pass
        candidates = platform_items
        candidates.sort(key=lambda item: 0 if core and core in (item.get("title") or "") else 1)
        made = 0
        for item in candidates:
            if made >= body.per_place:
                break
            url = item.get("url") or ""
            if not url or url in seen_urls:
                continue
            if not _mentions_place(item, card.title, destination, title_only=True):
                continue
            if not share_links.platform_of(url):
                continue
            note_title = item.get("title") or ""
            if core and core not in note_title:
                note_title = f"{core}｜{note_title}".strip("｜")
            spot = _create_note_spot(plan, url, note_title)
            if not spot:
                continue
            seen_urls.add(url)
            created.append(_spot_out(spot))
            made += 1
        searched.append({"card_id": card.card_id, "title": card.title, "keyword": keyword, "hits": made})
    replaced = 0
    if body.replace and created:
        for spot in old_spots:
            storage.delete_photo_spot(spot.spot_id, plan_id)
            replaced += 1
    spots = [_spot_out(row) for row in storage.list_photo_spots(plan_id)]
    covers = sum(1 for spot in spots if spot["image_local"])
    left = search_budget.status()["remaining"]
    return {
        "created": len(created), "replaced": replaced, "covers": covers,
        "quota": search_budget.status(), "searched": searched, "spots": spots,
        "summary": _summary(plan_id, spots),
        "hint": ("已按行程收录抖音/小红书的公开笔记（只记链接和标题，不抓正文）。"
                 f"今天还剩 {left} 次自动搜索。" if created
                 else "没搜到和这些地点强相关的抖音/小红书笔记：可以手工加机位，或稍后再试。"),
    }


@router.post("/plans/{plan_id}/photo/spots/from-links")
def spots_from_links(plan_id: str, body: LinkImportBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    text = str(body.text or "").strip()
    if not text:
        raise HTTPException(400, "先把笔记链接贴进来")
    items = share_links.parse_share_text(text)
    if not items:
        raise HTTPException(400, "没认出抖音或小红书链接：请在 App 里点「分享 → 复制链接」，把整段文字粘进来（只贴标题不行）")
    items = items[:MAX_LINKS_PER_IMPORT]
    cards = storage.list_cards(plan_id)
    by_id = {card.card_id: card for card in cards}
    chosen = by_id.get(body.card_id or "")
    existing = storage.list_photo_spots(plan_id)
    known_urls = {url for spot in existing for url in (spot.source_urls or [])}
    created: List[Dict[str, Any]] = []
    skipped = 0
    for item in items:
        if item["url"] in known_urls:
            skipped += 1
            continue
        place = chosen
        if not place:
            place = next((card for card in cards if card.title and card.title in str(item.get("title") or "")), None)
        data = photo_spots.spot_from_link(item, place, plan.destination or "")
        data["source"] = "link"
        if not data.get("source_urls") or not data["source_urls"][0]:
            skipped += 1
            continue
        created.append(_spot_out(storage.create_photo_spot(plan_id, data)))
        known_urls.add(item["url"])
    spots = [_spot_out(row) for row in storage.list_photo_spots(plan_id)]
    return {
        "spots": spots, "summary": _summary(plan_id, spots), "created": len(created), "skipped": skipped,
        "recognized": [{"platform": item["platform"], "platform_name": item["platform_name"],
                        "title": item.get("title") or "", "note_id": item.get("note_id") or "",
                        "url": item["url"]} for item in items],
        "platforms": share_links.platform_summary(items),
    }


@router.patch("/photo/spots/{spot_id}")
def update_spot(spot_id: str, body: SpotUpdate) -> Dict[str, Any]:
    spot = _spot_or_404(spot_id)
    patch = body.model_dump(exclude_unset=True)
    if "checked_at" in patch:
        patch["checked_at"] = None if not patch["checked_at"] else _parse_stamp(patch["checked_at"])
    if "scene" in patch and patch["scene"] not in SCENES:
        raise HTTPException(400, "未知的拍摄场景")
    if "title" in patch:
        patch["title"] = patch["title"].strip()[:60] or spot.title
    updated = storage.update_photo_spot(spot_id, patch, spot.plan_id)
    return _spot_out(updated)


@router.post("/photo/spots/{spot_id}/check")
def check_spot(spot_id: str, body: CheckBody) -> Dict[str, Any]:
    spot = _spot_or_404(spot_id)
    patch: Dict[str, Any] = {"checked_at": storage._utcnow() if body.checked else None}
    if body.note is not None:
        patch["note"] = body.note.strip()[:200]
    updated = storage.update_photo_spot(spot_id, patch, spot.plan_id)
    return _spot_out(updated)


@router.delete("/photo/spots/{spot_id}")
def delete_spot(spot_id: str) -> Dict[str, Any]:
    spot = _spot_or_404(spot_id)
    if not storage.delete_photo_spot(spot_id, spot.plan_id):
        raise HTTPException(404, "photo spot not found")
    return {"ok": True, "spot_id": spot_id}


@router.get("/plans/{plan_id}/photo/bridge/prompt")
def bridge_prompt(plan_id: str) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    places = _card_places(plan_id)
    if not places:
        raise HTTPException(409, "画板里还没有地点，先安排行程再生成提示词")
    return {"prompt": photo_spots.bridge_prompt(plan.destination, places),
            "url": photo_spots.BRIDGE_URL, "place_count": len(places)}


@router.post("/plans/{plan_id}/photo/bridge/import")
def bridge_import(plan_id: str, body: BridgeImportBody) -> Dict[str, Any]:
    _plan_or_404(plan_id)
    spots = photo_spots.parse_bridge_spots(body.reply)
    if not spots:
        raise HTTPException(400, "没能从回复里解析出机位：请贴回完整回答，或直接点「按行程生成」")
    rows = storage.sync_photo_spots(plan_id, _attach_cards(plan_id, spots), "ai")
    out = [_spot_out(row) for row in rows]
    return {"spots": out, "summary": _summary(plan_id, out), "created": len(spots)}


def _parse_stamp(value: str):
    from datetime import datetime, timezone

    text = str(value or "").strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise HTTPException(400, "时间格式无效")
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
