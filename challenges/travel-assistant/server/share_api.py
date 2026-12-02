"""分享链接解析与检索接口；不打开或抓取抖音、小红书页面。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import llm, searcher, share_links, storage

_LIST_PREFIX = re.compile(r"^\s*(?:\d+[.、)]|[-•*·])\s*")
router = APIRouter(prefix="/api/share", tags=["share"])
NOTICE = "只解析你粘贴的文字，不会打开抖音或小红书页面；正文请自行粘贴或截图。"
SEARCH_NOTICE = ("链接来自搜索引擎的公开索引，程序不会打开抖音或小红书页面；"
                 "导入后仍需自己补正文或截图，并按平台规则在 App 里查看原文。")
NO_SEARCH_KEY = "没有配置网页搜索密钥：请在本机 .env 填写博查（BOCHA_API_KEY）或 Tavily（TAVILY_API_KEY）后重试。"
NO_MODEL = "没有配置模型接口：请在本机 .env 配置 DeepSeek 聊天模型后可以自动生成关键词。"


class ParseBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field("", max_length=share_links.TEXT_MAX)


class SearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field("", max_length=120)
    plan_id: Optional[str] = None
    count: int = Field(10, ge=3, le=20)


class QueryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    keywords: str = Field("", max_length=120)


QUERY_PROMPT = """你在帮用户找抖音、小红书上关于这次旅行的笔记。根据下面的行程信息，
给出 3-5 组中文搜索关键词，每组 2-6 个词，具体到地点、场景或活动（例如「上海 武康路 梧桐 拍照」）。
不要写平台名，不要带引号，不要解释。只输出 JSON 数组，例如：
["上海 武康路 拍照", "上海 外滩 夜景 机位"]

目的地：{destination}
行程地点：{places}
用户补充：{keywords}"""


def _plan_label(plan_id: Optional[str]) -> str:
    if not plan_id:
        return ""
    plan = storage.get_plan(plan_id)
    if not plan:
        return ""
    return (plan.destination or "").strip() or (plan.name or "").strip()


def _spaces(text: str) -> str:
    return " ".join(str(text or "").split())


def _clean_query(text: str) -> str:
    text = _spaces(text)
    for word in ("小红书", "抖音", "笔记", "攻略"):
        text = text.replace(word, " ")
    return _spaces(text)[:60]


def queries_from_text(text: str) -> List[str]:
    raw: List[str] = []
    payload: Any = None
    try:
        payload = llm.extract_json(text)
    except Exception:
        payload = None
    if isinstance(payload, dict):
        for key in ("queries", "keywords", "关键词"):
            value = payload.get(key)
            if isinstance(value, list):
                payload = value
                break
        else:
            payload = None
    if isinstance(payload, list):
        raw = [item for item in payload if isinstance(item, str)]
    if not raw:
        raw = [line.strip(" -•*·\t\"'[]【】") for line in (text or "").splitlines()]
    cleaned: List[str] = []
    for item in raw:
        item = _clean_query(_LIST_PREFIX.sub("", item))
        if len(item) >= 2 and item not in cleaned:
            cleaned.append(item)
    return cleaned[:5]


@router.post("/parse")
def parse_share(body: ParseBody) -> Dict[str, Any]:
    items = share_links.parse_share_text(body.text)
    return {"items": items, "count": len(items),
            "platforms": share_links.platform_summary(items), "notice": NOTICE}


@router.post("/search")
async def search_share(body: SearchBody) -> Dict[str, Any]:
    if not searcher.web_search_enabled():
        raise HTTPException(503, NO_SEARCH_KEY)
    base = _clean_query(body.query) or _plan_label(body.plan_id)
    if not base:
        raise HTTPException(400, "请输入关键词，或先打开一个有目的地的计划")
    queries = searcher.platform_queries(base)
    items = await searcher.find_platform_links(queries, limit=body.count)
    return {"items": items, "count": len(items), "queries": queries, "query": base,
            "notice": SEARCH_NOTICE if items else "这次没搜到抖音/小红书链接，换个关键词或地点再试。"}


@router.post("/queries")
async def suggest_queries(body: QueryBody) -> Dict[str, Any]:
    plan = storage.get_plan(body.plan_id)
    if not plan:
        raise HTTPException(404, "计划不存在")
    if llm.is_mock_llm():
        raise HTTPException(503, NO_MODEL)
    places = [card.title for card in storage.list_cards(body.plan_id)][:12]
    prompt = QUERY_PROMPT.format(
        destination=(plan.destination or plan.name or "").strip() or "（未填写）",
        places="、".join(places) or "（还没有排地点）",
        keywords=body.keywords.strip() or "（无）",
    )
    try:
        answer = await llm.chat(
            [{"role": "system", "content": "你只输出 JSON 数组，不输出解释。"},
             {"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=300,
        )
    except Exception as exc:
        raise HTTPException(502, "模型暂时不可用，请稍后重试，或直接手填关键词") from exc
    queries = queries_from_text(answer)
    if not queries:
        raise HTTPException(502, "模型没有给出可用关键词，请直接手填，例如「上海 武康路 拍照」")
    return {"queries": queries, "source": "ai",
            "notice": "关键词由模型生成，链接仍由搜索引擎返回；搜到后请自己确认内容。"}
