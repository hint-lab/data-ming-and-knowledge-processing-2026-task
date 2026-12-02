"""按用途限制本机每日搜索次数；计数文件不包含任何密钥。"""
from __future__ import annotations

import json
import os
import threading
from datetime import date
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
BUDGET_PATH = ROOT / "data" / "search_budget.json"
_LOCK = threading.Lock()

KINDS: Dict[str, Dict[str, Any]] = {
    "auto_import": {"env": "SEARCH_DAILY_LIMIT", "default": 30, "label": "自动找机位"},
    "reputation": {"env": "REPUTATION_DAILY_LIMIT", "default": 60, "label": "地点口碑分析"},
}
DEFAULT_KIND = "auto_import"


def _limit(kind: str) -> int:
    spec = KINDS.get(kind, KINDS[DEFAULT_KIND])
    try:
        value = int(os.getenv(spec["env"], str(spec["default"])))
    except ValueError:
        return int(spec["default"])
    return max(0, value)


def _today() -> str:
    return date.today().isoformat()


def _read() -> Dict[str, Dict[str, Any]]:
    try:
        data = json.loads(BUDGET_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("entries"), dict):
        return {key: value for key, value in data["entries"].items() if isinstance(value, dict)}
    if data.get("date"):
        return {DEFAULT_KIND: {"date": data["date"], "count": int(data.get("count") or 0)}}
    return {}


def _used(entries: Dict[str, Dict[str, Any]], kind: str) -> int:
    entry = entries.get(kind) or {}
    if entry.get("date") != _today():
        return 0
    try:
        return max(0, int(entry.get("count") or 0))
    except (TypeError, ValueError):
        return 0


def status(kind: str = DEFAULT_KIND) -> Dict[str, Any]:
    used = _used(_read(), kind)
    limit = _limit(kind)
    return {"kind": kind, "label": KINDS.get(kind, KINDS[DEFAULT_KIND])["label"],
            "limit": limit, "used": used,
            "remaining": max(0, limit - used) if limit else -1}


def take(kind: str = DEFAULT_KIND) -> Dict[str, Any]:
    with _LOCK:
        entries = _read()
        state = status(kind)
        if state["limit"] and state["remaining"] <= 0:
            return {"allowed": False, **state}
        entries[kind] = {"date": _today(), "count": state["used"] + 1}
        BUDGET_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = BUDGET_PATH.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf-8")
            temp.replace(BUDGET_PATH)
        except OSError:
            temp.unlink(missing_ok=True)
        limit = state["limit"]
        used = state["used"] + 1
        return {"allowed": True, "kind": kind, "label": state["label"], "limit": limit,
                "used": used, "remaining": max(0, limit - used) if limit else -1}
