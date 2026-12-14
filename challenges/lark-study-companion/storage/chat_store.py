from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from typing import Any, Dict, List

from core.config import CHAT_DB_PATH
from core.utils import normalize_timestamp_to_china


_DB_LOCK = threading.RLock()


def _connect() -> sqlite3.Connection:
    CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(CHAT_DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def init_chat_store() -> None:
    """Initialize SQLite tables required by the study room and material library."""
    with _DB_LOCK, _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS study_sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                profile_id TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                subject TEXT DEFAULT '',
                prompt_seed TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_study_sessions_user
            ON study_sessions(user_id, updated_at)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS study_messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_study_messages_session
            ON study_messages(session_id, created_at)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS study_files (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                file_name TEXT NOT NULL,
                mime_type TEXT NOT NULL DEFAULT '',
                file_size INTEGER NOT NULL DEFAULT 0,
                file_category TEXT NOT NULL DEFAULT 'document',
                file_type TEXT NOT NULL DEFAULT '',
                topics_json TEXT NOT NULL DEFAULT '[]',
                extracted_text TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                storage_path TEXT NOT NULL DEFAULT '',
                thumb_path TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_study_files_session
            ON study_files(session_id, created_at)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS study_file_chunks (
                id TEXT PRIMARY KEY,
                file_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                file_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                location TEXT NOT NULL DEFAULT '',
                page_num INTEGER NOT NULL DEFAULT 1,
                section_title TEXT NOT NULL DEFAULT '',
                topics_json TEXT NOT NULL DEFAULT '[]',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_study_chunks_session
            ON study_file_chunks(session_id, file_id, chunk_index)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS study_session_files (
                session_id TEXT NOT NULL,
                file_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                linked_at TEXT NOT NULL,
                PRIMARY KEY (session_id, file_id)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_study_session_files_session
            ON study_session_files(session_id, user_id)
            """
        )


def create_study_session(user_id: str, profile_id: str, title: str, subject: str = "", prompt_seed: str = "") -> Dict:
    init_chat_store()
    session_id = str(uuid.uuid4())
    ts = normalize_timestamp_to_china("")
    with _DB_LOCK, _connect() as connection:
        connection.execute(
            """
            INSERT INTO study_sessions (id, user_id, profile_id, title, subject, prompt_seed, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, user_id, profile_id, title, subject, prompt_seed, ts, ts),
        )
    return {
        "id": session_id,
        "user_id": user_id,
        "profile_id": profile_id,
        "title": title,
        "subject": subject,
        "prompt_seed": prompt_seed,
        "created_at": ts,
        "updated_at": ts,
    }


def list_study_sessions(user_id: str, profile_id: str = "") -> List[Dict]:
    init_chat_store()
    clause = "AND profile_id = ?" if profile_id else ""
    params = [user_id, profile_id] if profile_id else [user_id]
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT id, user_id, profile_id, title, subject, prompt_seed, created_at, updated_at
            FROM study_sessions
            WHERE user_id = ? {clause}
            ORDER BY updated_at DESC
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def get_study_session(user_id: str, session_id: str) -> Dict | None:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        row = connection.execute(
            "SELECT * FROM study_sessions WHERE user_id = ? AND id = ?",
            (user_id, session_id),
        ).fetchone()
        return dict(row) if row else None


def delete_study_session(user_id: str, session_id: str) -> bool:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        existing = connection.execute(
            "SELECT id FROM study_sessions WHERE user_id = ? AND id = ?",
            (user_id, session_id),
        ).fetchone()
        if not existing:
            return False
        connection.execute(
            "DELETE FROM study_messages WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        )
        connection.execute(
            "DELETE FROM study_session_files WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        )
        connection.execute(
            "DELETE FROM study_sessions WHERE user_id = ? AND id = ?",
            (user_id, session_id),
        )
        return True


def add_study_message(session_id: str, user_id: str, role: str, content: str, meta: Dict | None = None) -> Dict:
    init_chat_store()
    msg_id = str(uuid.uuid4())
    ts = normalize_timestamp_to_china("")
    meta_dict = meta if isinstance(meta, dict) else {}
    meta_json = json.dumps(meta_dict, ensure_ascii=False)
    with _DB_LOCK, _connect() as connection:
        connection.execute(
            """
            INSERT INTO study_messages (id, session_id, user_id, role, content, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (msg_id, session_id, user_id, role, content, meta_json, ts),
        )
        connection.execute(
            "UPDATE study_sessions SET updated_at = ? WHERE id = ?",
            (ts, session_id),
        )
    return {
        "id": msg_id,
        "session_id": session_id,
        "user_id": user_id,
        "role": role,
        "content": content,
        "meta": meta_dict,
        "created_at": ts,
    }


def list_study_messages(session_id: str) -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            "SELECT id, session_id, user_id, role, content, meta_json, created_at FROM study_messages WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()
        items: List[Dict] = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
            except Exception:
                d["meta"] = {}
            items.append(d)
        return items


def _deserialize_file_row(row: Any, linked_ids: set[str] | None = None) -> Dict:
    d = dict(row)
    try:
        d["topics"] = json.loads(d.pop("topics_json", "[]") or "[]")
    except Exception:
        d["topics"] = []
    storage_path = str(d.pop("storage_path", "") or "")
    thumb_path = str(d.pop("thumb_path", "") or "")
    d["has_original"] = bool(storage_path)
    d["has_thumb"] = bool(thumb_path)
    if linked_ids is not None:
        d["linked"] = d["id"] in linked_ids
    return d


def _deserialize_chunk_row(row: Any) -> Dict:
    d = dict(row)
    try:
        d["topics"] = json.loads(d.pop("topics_json", "[]") or "[]")
    except Exception:
        d["topics"] = []
    if not d.get("location"):
        d["location"] = f"片段 {int(d.get('chunk_index', 0)) + 1}"
    return d


def save_library_file(
    *,
    user_id: str,
    file_name: str,
    mime_type: str,
    file_size: int,
    file_category: str,
    file_type: str,
    extracted_text: str,
    chunks: List[Dict],
    topics: List[str],
    session_id: str = "",
    file_id: str = "",
    storage_path: str = "",
    thumb_path: str = "",
) -> Dict:
    init_chat_store()
    file_id = (file_id or "").strip() or str(uuid.uuid4())
    ts = normalize_timestamp_to_china("")
    summary = (extracted_text or "").strip().replace("\n", " ")[:180]
    topics_json = json.dumps(topics or [], ensure_ascii=False)
    with _DB_LOCK, _connect() as connection:
        connection.execute(
            """
            INSERT INTO study_files (
                id, session_id, user_id, file_name, mime_type, file_size,
                file_category, file_type, topics_json, extracted_text, summary,
                chunk_count, storage_path, thumb_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                file_id,
                session_id or "",
                user_id,
                file_name,
                mime_type,
                int(file_size or 0),
                file_category,
                file_type or file_category,
                topics_json,
                extracted_text or "",
                summary,
                len(chunks),
                storage_path or "",
                thumb_path or "",
                ts,
            ),
        )
        for idx, ch in enumerate(chunks):
            if isinstance(ch, str):
                ch_content = ch
                ch_loc = f"片段 {idx + 1}"
                ch_page = idx + 1
                ch_title = file_name
                ch_topics: List[str] = []
                ch_index = idx
            else:
                ch_content = str(ch.get("content") or "")
                ch_loc = str(ch.get("location") or f"片段 {idx + 1}")
                ch_page = int(ch.get("page_num") or (idx + 1))
                ch_title = str(ch.get("section_title") or file_name)
                ch_topics = list(ch.get("topics") or [])
                ch_index = int(ch.get("chunk_index", idx))
            connection.execute(
                """
                INSERT INTO study_file_chunks (
                    id, file_id, session_id, user_id, file_name, chunk_index,
                    location, page_num, section_title, topics_json, content, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    file_id,
                    session_id or "",
                    user_id,
                    file_name,
                    ch_index,
                    ch_loc,
                    ch_page,
                    ch_title,
                    json.dumps(ch_topics, ensure_ascii=False),
                    ch_content,
                    ts,
                ),
            )
        if session_id:
            connection.execute(
                """
                INSERT OR IGNORE INTO study_session_files (session_id, file_id, user_id, linked_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, file_id, user_id, ts),
            )
            connection.execute("UPDATE study_sessions SET updated_at = ? WHERE id = ?", (ts, session_id))
    return {
        "id": file_id,
        "session_id": session_id or "",
        "file_name": file_name,
        "mime_type": mime_type,
        "file_size": int(file_size or 0),
        "file_category": file_category,
        "file_type": file_type or file_category,
        "topics": topics or [],
        "summary": summary,
        "chunk_count": len(chunks),
        "has_original": bool(storage_path),
        "has_thumb": bool(thumb_path),
        "linked": bool(session_id),
        "created_at": ts,
    }


def list_library_files(user_id: str, session_id: str = "") -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        linked_ids: set[str] | None = None
        if session_id:
            lrows = connection.execute(
                "SELECT file_id FROM study_session_files WHERE user_id = ? AND session_id = ?",
                (user_id, session_id),
            ).fetchall()
            linked_ids = {r["file_id"] for r in lrows}
        rows = connection.execute(
            """
            SELECT id, session_id, file_name, mime_type, file_size, file_category,
                   file_type, topics_json, summary, chunk_count, storage_path, thumb_path, created_at
            FROM study_files
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()
        return [_deserialize_file_row(r, linked_ids) for r in rows]


def get_library_file(user_id: str, file_id: str) -> Dict | None:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        row = connection.execute(
            """
            SELECT id, user_id, file_name, mime_type, file_size, file_category,
                   file_type, storage_path, thumb_path, created_at
            FROM study_files
            WHERE user_id = ? AND id = ?
            """,
            (user_id, file_id),
        ).fetchone()
        return dict(row) if row else None


def list_session_linked_files(user_id: str, session_id: str) -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            """
            SELECT f.id, f.session_id, f.file_name, f.mime_type, f.file_size, f.file_category,
                   f.file_type, f.topics_json, f.summary, f.chunk_count, f.storage_path, f.thumb_path, f.created_at
            FROM study_files f
            INNER JOIN study_session_files ssf
              ON ssf.file_id = f.id AND ssf.user_id = f.user_id
            WHERE ssf.user_id = ? AND ssf.session_id = ?
            ORDER BY ssf.linked_at DESC
            """,
            (user_id, session_id),
        ).fetchall()
        out = []
        for r in rows:
            item = _deserialize_file_row(r)
            item["linked"] = True
            out.append(item)
        return out


def set_session_file_link(user_id: str, session_id: str, file_id: str, linked: bool) -> bool:
    init_chat_store()
    ts = normalize_timestamp_to_china("")
    with _DB_LOCK, _connect() as connection:
        exists = connection.execute(
            "SELECT 1 FROM study_files WHERE id = ? AND user_id = ?",
            (file_id, user_id),
        ).fetchone()
        if not exists:
            return False
        if linked:
            connection.execute(
                """
                INSERT OR IGNORE INTO study_session_files (session_id, file_id, user_id, linked_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, file_id, user_id, ts),
            )
        else:
            connection.execute(
                "DELETE FROM study_session_files WHERE session_id = ? AND file_id = ? AND user_id = ?",
                (session_id, file_id, user_id),
            )
        connection.execute("UPDATE study_sessions SET updated_at = ? WHERE id = ?", (ts, session_id))
        return True


def set_session_linked_files(user_id: str, session_id: str, file_ids: List[str]) -> List[Dict]:
    init_chat_store()
    ts = normalize_timestamp_to_china("")
    clean_ids = list(dict.fromkeys(str(fid).strip() for fid in (file_ids or []) if str(fid).strip()))
    with _DB_LOCK, _connect() as connection:
        connection.execute(
            "DELETE FROM study_session_files WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        )
        for fid in clean_ids:
            exists = connection.execute(
                "SELECT 1 FROM study_files WHERE id = ? AND user_id = ?",
                (fid, user_id),
            ).fetchone()
            if exists:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO study_session_files (session_id, file_id, user_id, linked_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, fid, user_id, ts),
                )
        connection.execute("UPDATE study_sessions SET updated_at = ? WHERE id = ?", (ts, session_id))
    return list_session_linked_files(user_id, session_id)


def get_session_linked_chunks(user_id: str, session_id: str) -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.file_id, c.file_name, c.chunk_index,
                   c.location, c.page_num, c.section_title, c.topics_json, c.content
            FROM study_file_chunks c
            INNER JOIN study_session_files ssf
              ON ssf.file_id = c.file_id AND ssf.user_id = c.user_id
            WHERE ssf.user_id = ? AND ssf.session_id = ?
            ORDER BY ssf.linked_at ASC, c.file_id ASC, c.chunk_index ASC
            """,
            (user_id, session_id),
        ).fetchall()
        return [_deserialize_chunk_row(r) for r in rows]


def get_library_file_chunks(user_id: str, file_id: str) -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, file_id, file_name, chunk_index,
                   location, page_num, section_title, topics_json, content
            FROM study_file_chunks
            WHERE user_id = ? AND file_id = ?
            ORDER BY chunk_index ASC
            """,
            (user_id, file_id),
        ).fetchall()
        return [_deserialize_chunk_row(r) for r in rows]


def delete_library_file(user_id: str, file_id: str) -> bool:
    init_chat_store()
    from storage.library_files import delete_upload_files

    with _DB_LOCK, _connect() as connection:
        existing = connection.execute(
            "SELECT storage_path, thumb_path FROM study_files WHERE id = ? AND user_id = ?",
            (file_id, user_id),
        ).fetchone()
        cur = connection.execute(
            "DELETE FROM study_files WHERE id = ? AND user_id = ?",
            (file_id, user_id),
        )
        connection.execute(
            "DELETE FROM study_file_chunks WHERE file_id = ? AND user_id = ?",
            (file_id, user_id),
        )
        connection.execute(
            "DELETE FROM study_session_files WHERE file_id = ? AND user_id = ?",
            (file_id, user_id),
        )
        if existing:
            delete_upload_files(existing["storage_path"], existing["thumb_path"])
        return cur.rowcount > 0


def list_user_library_chunks(user_id: str) -> List[Dict]:
    init_chat_store()
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, file_id, file_name, chunk_index, location, page_num, section_title, topics_json, content
            FROM study_file_chunks
            WHERE user_id = ?
            ORDER BY created_at DESC, chunk_index ASC
            """,
            (user_id,),
        ).fetchall()
        return [_deserialize_chunk_row(r) for r in rows]


def get_library_chunks_by_ids(user_id: str, chunk_ids: List[str]) -> List[Dict]:
    init_chat_store()
    clean_ids = [str(cid).strip() for cid in (chunk_ids or []) if str(cid).strip()]
    if not clean_ids:
        return []
    placeholders = ",".join("?" for _ in clean_ids)
    with _DB_LOCK, _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT id, file_id, file_name, chunk_index, location, page_num, section_title, topics_json, content
            FROM study_file_chunks
            WHERE user_id = ? AND id IN ({placeholders})
            """,
            [user_id, *clean_ids],
        ).fetchall()
        by_id = {str(r["id"]): _deserialize_chunk_row(r) for r in rows}
        return [by_id[cid] for cid in clean_ids if cid in by_id]
