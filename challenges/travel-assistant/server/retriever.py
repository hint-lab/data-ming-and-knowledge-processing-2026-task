"""RAG retriever over ChromaDB (design doc Task 10).

Indexes cards / messages / routes per plan. Queries first hit the same plan's
memories, then global history. Uses the local Qwen3-Embedding model; falls back
to a deterministic hash embedding if the model cannot load (doc §2.4 允许 mock embedding 顶替).
"""
from __future__ import annotations

import hashlib
import threading
from typing import Any, Dict, List, Optional

from . import llm
from .llm import BASE_DIR

CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "travel_memory"
MOCK_DIM = 384

_client: Any = None
_collection: Any = None
_init_lock = threading.Lock()


def _hash_embed(texts: List[str]) -> List[List[float]]:
    out: List[List[float]] = []
    for t in texts:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        vec = []
        for i in range(MOCK_DIM):
            vec.append(((h[i % len(h)] << 8 | h[(i + 7) % len(h)]) & 0xFFFF) / 65535.0 - 0.5)
        out.append(vec)
    return out


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    try:
        return llm.embed_sync(texts)
    except Exception:
        return _hash_embed(texts)


def _get_col() -> Any:
    global _client, _collection
    with _init_lock:
        if _collection is None:
            import chromadb  # lazy: keeps app import light

            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            _collection = _client.get_or_create_collection(
                COLLECTION, metadata={"hnsw:space": "cosine"}
            )
        return _collection


def _doc_id(kind: str, ref_id: str) -> str:
    return f"{kind}:{ref_id}"


def index(kind: str, ref_id: str, plan_id: str, text: str, meta: Optional[Dict[str, Any]] = None) -> None:
    """kind: card / message / route / preference."""
    text = (text or "").strip()
    if not text:
        return
    col = _get_col()
    vec = embed_texts([text])[0]
    payload = {"kind": kind, "plan_id": plan_id, **(meta or {})}
    try:
        col.upsert(ids=[_doc_id(kind, ref_id)], documents=[text], embeddings=[vec], metadatas=[payload])
    except Exception:
        pass


def remove(kind: str, ref_id: str) -> None:
    try:
        _get_col().delete(ids=[_doc_id(kind, ref_id)])
    except Exception:
        pass


def delete_plan(plan_id: str) -> None:
    try:
        col = _get_col()
        got = col.get(where={"plan_id": plan_id}, include=[])
        if got and got.get("ids"):
            col.delete(ids=got["ids"])
    except Exception:
        pass


def query(text: str, plan_id: Optional[str] = None, k: int = 4) -> List[Dict[str, Any]]:
    """Top-K recall: same-plan memories first, then cross-plan global history."""
    text = (text or "").strip()
    if not text:
        return []
    col = _get_col()
    vec = embed_texts([text])[0]
    results: List[Dict[str, Any]] = []
    seen: set = set()
    try:
        if plan_id:
            same = col.query(query_embeddings=[vec], n_results=k, where={"plan_id": plan_id})
            for i, doc_id in enumerate(same["ids"][0]):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                meta = same["metadatas"][0][i] or {}
                results.append({"id": doc_id, "text": same["documents"][0][i], "plan_id": meta.get("plan_id"), "kind": meta.get("kind"), "scope": "same_plan"})
    except Exception:
        pass
    try:
        glob = col.query(query_embeddings=[vec], n_results=k + 2)
        for i, doc_id in enumerate(glob["ids"][0]):
            if doc_id in seen or len(results) >= k + 2:
                break
            meta = glob["metadatas"][0][i] or {}
            if meta.get("plan_id") == plan_id:
                continue
            seen.add(doc_id)
            results.append({"id": doc_id, "text": glob["documents"][0][i], "plan_id": meta.get("plan_id"), "kind": meta.get("kind"), "scope": "global"})
    except Exception:
        pass
    return results


def format_context(items: List[Dict[str, Any]]) -> str:
    if not items:
        return ""
    lines = []
    for it in items:
        scope = "本计划" if it.get("scope") == "same_plan" else "历史记录"
        lines.append(f"[{scope}/{it.get('kind', '')}] {it['text'][:200]}")
    return "\n".join(lines)
