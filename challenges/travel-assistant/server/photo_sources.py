"""Wikimedia Commons 官方 API 照片来源；匹配与署名缺一不可。"""
from __future__ import annotations

import asyncio
import html
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = ("TravelAssistant/1.0 (personal travel planner, local desktop app; "
              "contact: travel-assistant@example.com) python-httpx")
LIMIT = 8
ATTEMPTS = 2
LOOKUP_SECONDS = 15
_BAD_WORDS = ("map", "logo", "diagram", "icon", "signature", "coat of arms", "svg", "chart",
              "screenshot", "banner", "stamp", "seal", "qr code", "poster", "sheet music")
_FAKE_TITLE = ("演示", "虚构", "示例", "demo", "mock")
_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_BRANCH = re.compile(r"[（(][^（()）]{1,14}[)）]")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _plain(text: str) -> str:
    value = _TAG.sub(" ", str(text or ""))
    return _WS.sub(" ", html.unescape(value)).strip()


def _norm(text: str) -> str:
    return _WS.sub("", str(text or "")).replace("·", "").replace("（", "(").replace("）", ")").lower()


def base_name(title: str) -> str:
    cleaned = _BRANCH.sub("", str(title or "")).strip()
    return cleaned or str(title or "").strip()


def is_fake_title(title: str) -> bool:
    lowered = _norm(title)
    return any(word in lowered for word in _FAKE_TITLE)


def _first_index(haystack: str, needle: str) -> int:
    return haystack.find(needle) if needle else -1


def _looks_like_branch(bit: str) -> bool:
    return any(word in bit for word in ("店", "广场", "商场", "机场", "车站", "中心", "分号"))


def _name_ok(file_title: str, name: str) -> bool:
    haystack = _norm(file_title)
    needle = _norm(name)
    index = _first_index(haystack, needle)
    if index < 0:
        return False
    following = haystack[index + len(needle):index + len(needle) + 1]
    if following and _CJK.match(following):
        return False
    wanted = {_norm(bit) for bit in _BRANCH.findall(str(name or ""))}
    for bit in _BRANCH.findall(str(file_title or "")):
        if _looks_like_branch(bit) and _norm(bit) not in wanted:
            return False
    return True


def _score(file_title: str, name: str, width: int, thumb_host: str = "") -> int:
    if not _name_ok(file_title, name):
        return -1
    needle = _norm(name)
    score = 3 + min(len(needle), 6)
    if width >= 1024:
        score += 2
    elif width and width < 640:
        score -= 2
    if thumb_host == "thumb.wikimedia.org":
        score += 3
    return score


def _thumb_url(original: str, width: int = 1200) -> str:
    parsed = urlparse(original)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ""
    parts = [part for part in parsed.path.split("/") if part]
    if "thumb" in parts or len(parts) < 4:
        return ""
    try:
        index = parts.index("commons")
    except ValueError:
        return ""
    rest = parts[index + 1:]
    name = rest[-1]
    head = "/".join(parts[:index + 1])
    return f"https://thumb.wikimedia.org/{head}/thumb/{'/'.join(rest)}/{width}px-{name}"


def _urls(info: Dict[str, Any]) -> List[str]:
    thumb = str(info.get("thumburl") or "")
    original = str(info.get("url") or "")
    width = int(info.get("width") or 0)
    candidates: List[str] = []
    if urlparse(thumb).hostname == "thumb.wikimedia.org":
        candidates.append(thumb)
    if original:
        if width:
            candidates.append(_thumb_url(original, width))
            for bucket in (1280, 1024, 800):
                if width > bucket:
                    candidates.append(_thumb_url(original, bucket))
        candidates.append(thumb)
        candidates.append(original)
    unique: List[str] = []
    for url in candidates:
        parsed = urlparse(url)
        if url and parsed.scheme in ("http", "https") and parsed.hostname and url not in unique:
            unique.append(url)
    return unique[:5]


def _pick(pages: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    best: Optional[Dict[str, Any]] = None
    best_score = 0
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        mime = str(info.get("mime") or "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        title = str(page.get("title") or "")
        lowered = title.lower()
        if any(word in lowered for word in _BAD_WORDS):
            continue
        urls = _urls(info)
        if not urls:
            continue
        thumb_host = (urlparse(str(info.get("thumburl") or "")).hostname or "")
        score = _score(title, name, int(info.get("width") or 0), thumb_host)
        if score > best_score:
            meta = info.get("extmetadata") or {}
            author = _plain((meta.get("Artist") or {}).get("value", ""))
            license_name = _plain((meta.get("LicenseShortName") or {}).get("value", ""))
            credit_bits = [bit for bit in (author, license_name) if bit]
            best_score = score
            best = {
                "url": urls[0], "urls": urls,
                "page": str(info.get("descriptionurl") or ""), "file": title,
                "credit": " · ".join(credit_bits) or "Wikimedia Commons",
                "source": "Wikimedia Commons",
            }
    return best


async def _search(client: httpx.AsyncClient, query: str, attempts: int = ATTEMPTS) -> List[Dict[str, Any]]:
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "generator": "search", "gsrsearch": query, "gsrnamespace": "6", "gsrlimit": str(LIMIT),
        "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata", "iiurlwidth": "1200",
    }
    last = "unknown"
    for attempt in range(max(1, attempts)):
        try:
            response = await client.get(COMMONS_API, params=params)
            if response.status_code == 200:
                payload = response.json()
                pages = (payload.get("query") or {}).get("pages") or []
                return [page for page in pages if isinstance(page, dict)]
            last = f"HTTP {response.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            last = type(exc).__name__
        if attempt + 1 < attempts:
            await asyncio.sleep(0.8 * (attempt + 1))
    raise LookupError(last)


async def _lookup(http: httpx.AsyncClient, name: str, city: str) -> Dict[str, Any] | None:
    names = [name]
    short = base_name(name)
    if short and _norm(short) != _norm(name):
        names.insert(0, short)
    for index, candidate in enumerate(names):
        queries = [candidate]
        if city and _norm(city) not in _norm(candidate):
            queries.append(f"{candidate} {city}")
        for q_index, query in enumerate(queries):
            attempts = ATTEMPTS if index == 0 and q_index == 0 else 1
            found = _pick(await _search(http, query, attempts=attempts), candidate)
            if found:
                return found
    return None


async def commons_photo(title: str, city: str = "",
                        client: Optional[httpx.AsyncClient] = None) -> Optional[Dict[str, Any]]:
    name = str(title or "").strip()
    if not name or is_fake_title(name):
        return None
    cache_key = base_name(name) + "|" + str(city or "").strip()
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    own = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(12, connect=8),
                                       headers={"User-Agent": USER_AGENT})
    try:
        try:
            found = await asyncio.wait_for(_lookup(http, name, str(city or "").strip()), timeout=LOOKUP_SECONDS)
        except asyncio.TimeoutError:
            return None
        except LookupError:
            return None
        _CACHE[cache_key] = found or None
        return found or None
    finally:
        if own:
            await http.aclose()
