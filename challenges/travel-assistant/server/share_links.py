"""抖音/小红书分享文本解析与链接规范化；不请求平台页面。"""
from __future__ import annotations

import re
from typing import Any, Dict, List
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PLATFORM_NAMES = {"douyin": "抖音", "xiaohongshu": "小红书"}
_PLATFORMS = (
    ("douyin", ("douyin.com", "iesdouyin.com")),
    ("xiaohongshu", ("xiaohongshu.com", "xhslink.com")),
)
_HOST_LABELS = (
    (("douyin.com", "iesdouyin.com"), "抖音"),
    (("xiaohongshu.com", "xhslink.com"), "小红书"),
    (("bilibili.com", "b23.tv"), "哔哩哔哩"),
    (("weibo.com", "weibo.cn"), "微博"),
    (("zhihu.com",), "知乎"),
    (("mafengwo.cn",), "马蜂窝"),
    (("ctrip.com", "trip.com"), "携程"),
    (("dianping.com", "meituan.com"), "大众点评"),
    (("amap.com", "autonavi.com"), "高德"),
    (("openstreetmap.org",), "OpenStreetMap"),
    (("example.com",), "演示来源"),
)
_URL_RE = re.compile(r"https?://[^\s<>'`“”\"，。；：！？、（）【】《》「」]+")
_TRAILING = ".,;:!?)]}>'\"，。；：！？、）】》」"
_TITLE_MAX = 80
TEXT_MAX = 20000
_TEXT_MAX = TEXT_MAX
_XHS_TITLE = re.compile(r"【([^】]{2,80}?)\s*[-－—]\s*小红书】")
_BOOK_TITLE = re.compile(r"《([^》]{1,80})》")
_NOISE = re.compile(
    "复制打开抖音|的图文作品|的视频作品|的图文|的长视频|看看|"
    "长按复制此条消息|复制本条信息|打开小红书|打开【小红书】|查看笔记|查看精彩内容|"
    "小红书|抖音"
)
_HASHTAG = re.compile(r"#[^\s#，。；：！？、]+")
_BRACKET = re.compile(r"【[^】]*】")
_SHARE_CODE = re.compile(r"^\d+\.\d+\s*")
_SPACES = re.compile(r"\s+")
_INSTRUCTION = re.compile("复制|直接观看|打开抖音|打开小红书|查看笔记|查看精彩内容|精彩内容")
_JUNK_LEAD = re.compile(r"^(长按|复制|打开|看看|点击|直接观看|查看|分享|下载)")
_ID_PATTERNS = (
    re.compile(r"/(?:video|note)/([A-Za-z0-9]{6,})"),
    re.compile(r"/share/(?:video|note)/([A-Za-z0-9]{6,})"),
    re.compile(r"/explore/([A-Za-z0-9]{6,})"),
    re.compile(r"/discovery/item/([A-Za-z0-9]{6,})"),
    re.compile(r"/a/([A-Za-z0-9]{4,})"),
    re.compile(r"/([A-Za-z0-9]{4,})/?$"),
)


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return ""


def _matches(host: str, domains: tuple) -> bool:
    return bool(host) and any(host == d or host.endswith("." + d) for d in domains)


def platform_of(url: str) -> str:
    host = _host(url)
    for platform, domains in _PLATFORMS:
        if _matches(host, domains):
            return platform
    return ""


def platform_name(platform: str) -> str:
    return PLATFORM_NAMES.get(platform, "")


def note_id(url: str) -> str:
    try:
        path = urlsplit(url).path or ""
    except ValueError:
        return ""
    for pattern in _ID_PATTERNS:
        found = pattern.search(path)
        if found:
            return found.group(1)
    return ""


def source_label(url: str) -> str:
    host = _host(url)
    if not host:
        return ""
    for domains, label in _HOST_LABELS:
        if _matches(host, domains):
            return label
    return "网页"


DEMO_DOMAINS = ("example.com", "example.org", "example.net", "example.invalid")


def is_demo_url(url: str) -> bool:
    host = _host(url)
    return bool(host) and any(host == d or host.endswith("." + d) for d in DEMO_DOMAINS)


_KEEP_XHS_PARAMS = ("xsec_token", "xsec_source", "source", "type")
_DROP_PARAMS = ("utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term",
                "share_from", "app_platform", "app_version", "share_id", "author_share")


def canonical_url(url: str) -> str:
    text = str(url or "").strip().rstrip(_TRAILING)
    if not text.lower().startswith(("http://", "https://")):
        return ""
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=False)]

    def rebuild(netloc: str, path: str, pairs) -> str:
        return urlunsplit(("https", netloc, path, urlencode(pairs, doseq=True), ""))

    platform = platform_of(text)
    if platform == "xiaohongshu":
        if host == "xhslink.com" or host.endswith(".xhslink.com"):
            return rebuild(host, parts.path, query)
        note = note_id(text)
        if note:
            kept = [(key, value) for key, value in query if key in _KEEP_XHS_PARAMS and value]
            return rebuild("www.xiaohongshu.com", f"/explore/{note}", kept)
        return rebuild(host, parts.path, query)
    if platform == "douyin":
        kept = [(key, value) for key, value in query if key not in _DROP_PARAMS]
        return rebuild(host, parts.path, kept)
    return text


def link_href(url: str) -> str:
    text = str(url or "").strip()
    if not text.lower().startswith(("http://", "https://")):
        return ""
    if is_demo_url(text):
        return ""
    return canonical_url(text)


def _urls(text: str) -> List[str]:
    found = _URL_RE.findall(text or "")
    return [url.rstrip(_TRAILING) for url in found if url.strip(_TRAILING)]


def _clean_title(value: str) -> str:
    value = _SPACES.sub(" ", value or "").strip(" 　，。；：！？、:;,!?-_—|·")
    return value[:_TITLE_MAX]


def clean_title(value: str) -> str:
    return _clean_title(value)


_PAGE_SUFFIX = re.compile(r"\s*[-_－—|·]\s*(小红书|抖音短视频|抖音|Xiaohongshu)\s*$", re.I)


def page_title(value: str) -> str:
    return _clean_title(_PAGE_SUFFIX.sub("", str(value or "")))


def _fallback_title(text: str) -> str:
    for raw_line in (text or "").splitlines():
        instruction = _INSTRUCTION.search(raw_line)
        if instruction:
            lead = _BRACKET.sub(" ", raw_line[:instruction.start()])
            lead = _SHARE_CODE.sub("", _NOISE.sub(" ", _HASHTAG.sub(" ", lead)))
            lead = _clean_title(lead)
            if len(lead) >= 4 and not _JUNK_LEAD.search(lead):
                return lead
            continue
        line = _BRACKET.sub(" ", raw_line)
        line = _HASHTAG.sub(" ", line)
        line = _NOISE.sub(" ", line)
        line = _SPACES.sub(" ", line)
        line = _SHARE_CODE.sub("", line.strip())
        title = _clean_title(line)
        if len(title) >= 2:
            return title
    return ""


def parse_share_url(url: str) -> Dict[str, Any] | None:
    platform = platform_of(url)
    if not platform:
        return None
    return {
        "platform": platform,
        "platform_name": platform_name(platform),
        "url": canonical_url(url),
        "note_id": note_id(url),
        "title": "",
    }


def _line_title(line: str) -> str:
    found = _XHS_TITLE.search(line) or _BOOK_TITLE.search(line)
    if found:
        return _clean_title(found.group(1))
    return _fallback_title(_URL_RE.sub(" ", line))


def parse_share_text(text: str) -> List[Dict[str, Any]]:
    if not isinstance(text, str):
        return []
    text = text.strip()
    if not text:
        return []
    text = text[:_TEXT_MAX]
    items: List[Dict[str, Any]] = []
    seen = set()
    for line in text.splitlines():
        line_urls = _urls(line)
        if not line_urls:
            continue
        title = _line_title(line)
        for url in line_urls:
            item = parse_share_url(url)
            if not item:
                continue
            key = (item["platform"], item["note_id"] or item["url"])
            if key in seen:
                continue
            seen.add(key)
            item["title"] = title
            items.append(item)
    return items


def platform_summary(items: List[Dict[str, Any]]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for item in items:
        name = item.get("platform_name") or "链接"
        summary[name] = summary.get(name, 0) + 1
    return summary
