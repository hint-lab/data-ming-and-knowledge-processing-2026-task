"""Cache photos returned by a verified POI without adding another image provider."""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from PIL import Image, ImageOps
from sqlmodel import select

from . import photo_sources, storage
from .llm import MOCK_MODE

BASE_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = BASE_DIR / "data" / "media"
MAX_PHOTO_BYTES = 8 * 1024 * 1024
COMMONS_BUDGET = 12
_FAILED_LOOKUPS: set[tuple[str, str]] = set()
_LOG = logging.getLogger(__name__)


def extract_photo_urls(raw) -> list[str]:
    photos = raw.get("photos", []) if isinstance(raw, dict) else []
    if not isinstance(photos, list):
        return []
    result = []
    for photo in photos:
        url = photo.get("url") if isinstance(photo, dict) else None
        if not isinstance(url, str) or len(url) > 2048:
            continue
        url = url.strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            continue
        if url not in result:
            result.append(url)
    return result[:8]


def _poi_key(poi) -> str:
    interest = poi.get("interest_data") or {}
    return str(poi.get("poi_id") or interest.get("poi_id") or "").strip()


def _photo_urls(poi) -> list[str]:
    values = poi.get("photo_urls") or poi.get("_photo_urls") or []
    if not isinstance(values, list):
        return []
    return extract_photo_urls({"photos": [{"url": url} for url in values]})


def _paths(key: str, url: str) -> tuple[Path, str]:
    digest = hashlib.sha256(f"{key}\n{url}".encode()).hexdigest()[:32]
    path = MEDIA_DIR / "cards" / f"{digest}.webp"
    return path, f"/media/cards/{path.name}"


async def _download(url: str, client: httpx.AsyncClient) -> bytes:
    async with client.stream("GET", url, follow_redirects=True) as response:
        if response.status_code != 200:
            raise ValueError("photo status is not 200")
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type and not (content_type.startswith("image/") or content_type == "application/octet-stream"):
            raise ValueError("photo response is not an image")
        try:
            if int(response.headers.get("content-length", "0")) > MAX_PHOTO_BYTES:
                raise ValueError("photo is too large")
        except ValueError as exc:
            if str(exc) == "photo is too large":
                raise
        raw = bytearray()
        async for chunk in response.aiter_bytes():
            raw.extend(chunk)
            if len(raw) > MAX_PHOTO_BYTES:
                raise ValueError("photo is too large")
        return bytes(raw)


def _write_webp(raw: bytes, path: Path) -> None:
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        image = ImageOps.exif_transpose(source)
        if image.width < 64 or image.height < 64:
            raise ValueError("photo dimensions are too small")
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        image.thumbnail((1600, 1200), Image.Resampling.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp")
        try:
            image.save(temp, format="WEBP", quality=84, method=4)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


async def cache_photos(photo_map: dict[str, list[str]], client: httpx.AsyncClient | None = None) -> dict[str, str]:
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=20)
    semaphore = asyncio.Semaphore(2)

    async def cache_one(key: str, urls: list[str]) -> str | None:
        for url in urls:
            path, public = _paths(key, url)
            if path.is_file() and path.stat().st_size:
                return public
            try:
                async with semaphore:
                    if path.is_file() and path.stat().st_size:
                        return public
                    raw = await _download(url, http)
                await asyncio.to_thread(_write_webp, raw, path)
                return public
            except (httpx.HTTPError, OSError, ValueError, Image.DecompressionBombError) as exc:
                _LOG.debug("Unable to cache POI photo for %s: %s", key, exc)
        return None

    try:
        items = [(str(key), _photo_urls({"photo_urls": urls})) for key, urls in photo_map.items()]
        values = await asyncio.gather(*(cache_one(key, urls) for key, urls in items))
        return {key: value for (key, _), value in zip(items, values) if value}
    finally:
        if own_client:
            await http.aclose()


async def photos_for_pois(pois: list[dict], commons: bool = True) -> dict[str, dict]:
    photo_map = {}
    pending = []
    for poi in pois:
        key = _poi_key(poi)
        if not key:
            continue
        urls = _photo_urls(poi)
        if urls:
            photo_map[key] = urls
        elif not MOCK_MODE and os.getenv("AMAP_KEY", "").strip() and not key.startswith("existing_"):
            pending.append(key)
    if pending:
        from .inspiration_recommend import amap

        async def detail(key: str):
            try:
                raw = await amap.detail(key)
                return key, extract_photo_urls(raw)
            except Exception as exc:
                _LOG.debug("Unable to refresh POI photos for %s: %s", key, exc)
                return key, []

        for key, urls in await asyncio.gather(*(detail(key) for key in dict.fromkeys(pending))):
            if urls:
                photo_map[key] = urls
    credits = {}
    missing = [] if not commons else [
        poi for poi in pois if _poi_key(poi) and _poi_key(poi) not in photo_map
        and not photo_sources.is_fake_title(str(poi.get("title") or ""))]
    if missing:
        semaphore = asyncio.Semaphore(4)

        async def commons(poi):
            name = str(poi.get("title") or "").strip()
            if not name:
                return
            async with semaphore:
                try:
                    found = await photo_sources.commons_photo(name, str(poi.get("city") or ""))
                except Exception as exc:
                    _LOG.debug("Commons lookup failed for %s: %s", name, exc)
                    return
            if found:
                return _poi_key(poi), found
            return None

        try:
            found_by_key = await asyncio.wait_for(
                asyncio.gather(*(commons(poi) for poi in missing), return_exceptions=True),
                timeout=COMMONS_BUDGET,
            )
        except asyncio.TimeoutError:
            found_by_key = []
        for found in found_by_key:
            if isinstance(found, tuple):
                key, credit = found
                photo_map[key] = credit.get("urls") or [credit["url"]]
                credits[key] = credit
    if not photo_map:
        return {}
    cached = await cache_photos(photo_map)
    result = {}
    for key, path in cached.items():
        credit = credits.get(key)
        result[key] = {"image": path, "credit": None if credit is None else {
            "text": "照片：Wikimedia Commons" + (f" · {credit['credit']}" if credit.get("credit") else ""),
            "page": credit.get("page") or "",
        }}
    return result


async def images_for_pois(pois: list[dict], commons: bool = False) -> dict[str, str]:
    photos = await photos_for_pois(pois, commons=commons)
    return {key: value["image"] for key, value in photos.items()}


def as_photo(value):
    if isinstance(value, str) and value:
        return {"image": value, "credit": None}
    if isinstance(value, dict) and value.get("image"):
        return {"image": value["image"], "credit": value.get("credit")}
    return None


def apply_photo(card: dict, photo) -> dict:
    normalized = as_photo(photo)
    if not normalized:
        return card
    card["image_local"] = normalized["image"]
    credit = normalized.get("credit")
    if credit:
        facts = [fact for fact in card.get("facts") or [] if fact.get("k") != "照片"]
        if credit.get("text"):
            facts.append({"k": "照片", "v": credit["text"]})
        card["facts"] = facts
        if credit.get("page"):
            links = [link for link in card.get("links") or [] if link.get("label") != "照片来源"]
            links.append({"label": "照片来源", "url": credit["page"]})
            card["links"] = links
    return card


async def backfill_existing_cards(plan_id: str) -> dict[str, str]:
    if MOCK_MODE or not os.getenv("AMAP_KEY", "").strip():
        return {}
    candidates = []
    with storage._session() as session:
        cards = session.exec(select(storage.Card).where(storage.Card.plan_id == plan_id)).all()
        for card in cards:
            if card.image_local and card.image_local != "/static/placeholder.svg":
                continue
            interest = session.get(storage.CardInterest, card.card_id)
            poi_id = interest.poi_id if interest else ""
            if poi_id and not poi_id.startswith("existing_") and (card.card_id, poi_id) not in _FAILED_LOOKUPS:
                candidates.append({"poi_id": poi_id, "existing_card_id": card.card_id})
    if not candidates:
        return {}
    images = await photos_for_pois(candidates, commons=True)
    updated = {}
    for poi in candidates:
        card_id = poi["existing_card_id"]
        photo = images.get(poi["poi_id"])
        if photo:
            card = storage.get_card(card_id)
            payload = apply_photo({"image_local": None, "facts": list(card.facts), "links": list(card.links)}, photo)
            storage.update_card(card_id, payload)
            updated[card_id] = as_photo(photo)["image"]
        else:
            _FAILED_LOOKUPS.add((card_id, poi["poi_id"]))
    return updated
