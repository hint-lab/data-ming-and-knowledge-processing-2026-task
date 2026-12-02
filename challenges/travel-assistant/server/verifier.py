"""Anti-hallucination verifier (design doc §8).

Rules enforced:
1. Skeleton/intent schemas never contain shop names, ratings, prices, distances
   (enforced structurally in schemas.py — those models simply have no such fields).
2. Every card must have non-empty source_urls (schemas.py raises otherwise;
   verify_card() double-checks before DB write).
3. Any "number + unit" in polished LLM text must appear in the numeric whitelist
   built from facts / code-computed durations; violating sentences are dropped.
4. Advice inputs: all durations/distances are summed by code; the model only
   returns qualitative judgments (orchestrator enforces this prompt shape).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set

# 数字+单位 模式（含分数如 4.6/5、时间 09:00、范围 10-15分钟）
_NUM_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:/\s*5|-?\s*\d+(?:\.\d+)?|分钟|分|min|小时|个小时|小时半|天|晚|日|km|公里|千米|米|m|元|块|人|位|次|站|个|折|颗|杯|:?\d{2})"
)

_UNITS_WITH_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def facts_whitelist(facts: Iterable[Dict[str, Any]], extra_numbers: Iterable[str] = ()) -> Set[str]:
    """Build the numeric whitelist: every number token found in facts values plus
    code-computed numbers (durations, distances) supplied by the caller."""
    tokens: Set[str] = set()
    for fact in facts:
        for key in ("v", "k"):
            val = str(fact.get(key, ""))
            for m in _UNITS_WITH_NUMBER.finditer(val):
                tokens.add(m.group(0))
    for extra in extra_numbers:
        for m in _UNITS_WITH_NUMBER.finditer(str(extra)):
            tokens.add(m.group(0))
    return tokens


def extract_numbers(text: str) -> List[str]:
    """Return the leading numeric token of each number+unit occurrence."""
    out: List[str] = []
    for m in _NUM_UNIT_RE.finditer(text):
        lead = re.match(r"\d+(?:\.\d+)?", m.group(0))
        if lead:
            out.append(lead.group(0))
    return out


def sanitize_text(text: str, whitelist: Set[str]) -> str:
    """Drop any sentence containing a number not present in the whitelist."""
    sentences = re.split(r"(?<=[。！？!?；;\n])", text)
    kept: List[str] = []
    for s in sentences:
        if not s.strip():
            continue
        nums = extract_numbers(s)
        if all(n in whitelist for n in nums):
            kept.append(s.strip())
    return "".join(kept)


def verify_card_payload(card: Dict[str, Any]) -> None:
    """Final gate before a card reaches the DB. Raises ValueError on violation."""
    urls = card.get("source_urls") or []
    if not [u for u in urls if isinstance(u, str) and u.strip()]:
        raise ValueError(f"card {card.get('title')!r} has empty source_urls — refusing to save")
    if card.get("type") not in ("hotel", "attraction", "meal"):
        raise ValueError(f"card {card.get('title')!r} has invalid type {card.get('type')!r}")
    if not str(card.get("title", "")).strip():
        raise ValueError("card title must be non-empty")
