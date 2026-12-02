"""地点口碑接口：公开摘要分析、缓存与额度控制。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import reputation, search_budget, searcher, storage

router = APIRouter(prefix="/api")
NO_SEARCH_KEY = "口碑分析需要网页搜索：请在本机 .env 配置 BOCHA_API_KEY 或 TAVILY_API_KEY。"


class AnalyzeBody(BaseModel):
    refresh: bool = False


def _plan_or_404(plan_id: str) -> storage.Plan:
    plan = storage.get_plan(plan_id)
    if not plan:
        raise HTTPException(404, "计划不存在")
    return plan


def _card_or_404(plan_id: str, card_id: str) -> storage.Card:
    card = storage.get_card(card_id)
    if not card or card.plan_id != plan_id:
        raise HTTPException(404, "卡片不存在")
    return card


def cache_is_current(row: storage.PlaceReputation) -> bool:
    return getattr(row, "engine", "") == reputation.ENGINE


def _envelope(card: storage.Card, row: Optional[storage.PlaceReputation], recomputed: bool = False) -> Dict[str, Any]:
    stale = bool(row) and not cache_is_current(row)
    if stale:
        row = None
    return {
        "ready": bool(row), "recomputed": recomputed, "stale": stale,
        "reason": ("口碑算法已升级（新增可信度），点下面的按钮重算一次" if stale
                   else None if row else "还没有做过口碑分析，点下面的按钮开始"),
        "card_id": card.card_id, "place": card.title,
        "reputation": row.payload if row else None,
        "updated_at": row.updated_at.isoformat() if row else "",
        "method": reputation.method_text(), "search": searcher.web_search_enabled(),
        "quota": search_budget.status("reputation"), "engine": reputation.ENGINE,
    }


def _merge_sources(card: storage.Card, payload: Dict[str, Any]) -> None:
    urls: List[str] = list(card.source_urls or [])
    for sample in payload.get("samples") or []:
        url = sample.get("url") or ""
        if url.startswith(("http://", "https://")) and url not in urls:
            urls.append(url)
    if urls != list(card.source_urls or []):
        storage.update_card(card.card_id, {"source_urls": urls[:6]})


@router.get("/plans/{plan_id}/cards/{card_id}/reputation")
def read_reputation(plan_id: str, card_id: str) -> Dict[str, Any]:
    card = _card_or_404(plan_id, card_id)
    return _envelope(card, storage.get_reputation(card_id))


@router.post("/plans/{plan_id}/cards/{card_id}/reputation")
async def analyze_reputation(plan_id: str, card_id: str, body: AnalyzeBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    card = _card_or_404(plan_id, card_id)
    cached = storage.get_reputation(card_id)
    if cached and not body.refresh and cache_is_current(cached):
        return _envelope(card, cached)
    if not searcher.web_search_enabled():
        raise HTTPException(503, NO_SEARCH_KEY)
    quota = search_budget.take("reputation")
    if not quota["allowed"]:
        raise HTTPException(429, f"今天的地点口碑分析次数用完了（{quota['limit']} 次/天）：明天再来，或先看已经算好的结论。")
    documents = await searcher.place_opinions(card.title, plan.destination or plan.name or "")
    if not documents:
        return {"ready": False, "card_id": card_id, "place": card.title,
                "reason": "没有搜到这个地点的公开评价，换个更完整的名字再试",
                "method": reputation.method_text(), "quota": quota, "engine": reputation.ENGINE}
    payload = reputation.analyze(documents, place=card.title, city=plan.destination or plan.name or "")
    row = storage.save_reputation(plan_id, card_id, payload)
    _merge_sources(card, payload)
    fresh = storage.get_card(card_id) or card
    response = _envelope(fresh, row, recomputed=True)
    response["quota"] = quota
    return response


@router.post("/plans/{plan_id}/reputation/batch")
async def analyze_batch(plan_id: str, body: AnalyzeBody) -> Dict[str, Any]:
    plan = _plan_or_404(plan_id)
    if not searcher.web_search_enabled():
        raise HTTPException(503, NO_SEARCH_KEY)
    cards = [card for card in storage.list_cards(plan_id) if (card.type or "") == "attraction"]
    results: List[Dict[str, Any]] = []
    skipped = 0
    for card in cards:
        cached = storage.get_reputation(card.card_id)
        if cached and not body.refresh and cache_is_current(cached):
            skipped += 1
            results.append({"card_id": card.card_id, "place": card.title, "cached": True,
                            "score": cached.score, "label": cached.label})
            continue
        quota = search_budget.take("reputation")
        if not quota["allowed"]:
            results.append({"card_id": card.card_id, "place": card.title, "skipped": True, "reason": "今天额度用完了"})
            continue
        documents = await searcher.place_opinions(card.title, plan.destination or plan.name or "")
        if not documents:
            results.append({"card_id": card.card_id, "place": card.title, "ready": False})
            continue
        payload = reputation.analyze(documents, place=card.title, city=plan.destination or plan.name or "")
        storage.save_reputation(plan_id, card.card_id, payload)
        _merge_sources(card, payload)
        results.append({"card_id": card.card_id, "place": card.title, "ready": True,
                        "score": payload["score"], "label": payload["label"], "confidence": payload["confidence"]})
    return {"cards": results, "skipped": skipped, "quota": search_budget.status("reputation")}
