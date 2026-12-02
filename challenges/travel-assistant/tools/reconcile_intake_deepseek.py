from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import intake_semantics, planning_intake, storage


def read_conversation(conversation_id: str):
    uri = storage.DB_PATH.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        conversation = db.execute(
            "SELECT conversation_id, plan_id FROM conversations WHERE conversation_id=?", (conversation_id,),
        ).fetchone()
        if not conversation:
            raise ValueError("conversation not found")
        plan_row = db.execute("SELECT * FROM plans WHERE plan_id=?", (conversation["plan_id"],)).fetchone()
        messages = db.execute(
            "SELECT content FROM messages WHERE conversation_id=? AND role='user' ORDER BY created_at, rowid",
            (conversation_id,),
        ).fetchall()
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE plan_id=?", (conversation["plan_id"],)).fetchone()[0]
            for table in ("cards", "routecards", "canvasnodes", "canvasedges")
        }
    values = dict(plan_row)
    for field in ("quality_preferences", "budget_policy", "base_stops", "day_windows"):
        values[field] = json.loads(values[field]) if isinstance(values[field], str) else values[field]
    plan = storage.Plan(**values)
    texts = [json.loads(row["content"]) for row in messages]
    return plan, texts, counts


async def replay(plan, texts):
    state = {}
    used = []
    for index, text in enumerate(texts, 1):
        analysis = await intake_semantics.analyze(text, state, [])
        if not analysis.available:
            raise RuntimeError(f"第 {index} 条用户消息无法由 DeepSeek 录入：{analysis.error}")
        intent, sources = planning_intake.merge_with_sources(state, analysis.intent, plan)
        working = {**state, "field_sources": sources}
        intent, working = planning_intake.apply_budget_candidates(intent, working, analysis.budget_candidates)
        current_fields = set(analysis.intent.explicit_fields) | {
            "budget_amount" for candidate in analysis.budget_candidates
            if candidate["relation"] not in {"dispute", "unclear"}
        }
        state = planning_intake.pending_state(
            working, intent, text, working.get("field_sources"), current_fields)
        used.append({
            "index": index, "fields": sorted(analysis.intent.explicit_fields),
            "budget_candidates": analysis.budget_candidates,
            "has_conflict": bool(state.get("budget_conflict")),
        })
    return state, used


def write_state(conversation_id: str, state, expected_counts):
    backup_dir = storage.DATA_DIR / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"travel_before_deepseek_intake_{stamp}.db"
    with sqlite3.connect(storage.DB_PATH) as source, sqlite3.connect(backup) as target:
        source.backup(target)
    state = {
        **state,
        "status": "pending",
        "reconciled_at": datetime.now(timezone.utc).isoformat(),
    }
    with storage._session() as session:
        conversation = session.get(storage.Conversation, conversation_id)
        if not conversation:
            raise ValueError("conversation not found")
        conversation.intake_state = state
        session.add(conversation)
        session.add(storage.BehaviorEvent(
            plan_id=conversation.plan_id,
            conversation_id=conversation_id,
            kind="intake_reconciliation",
            source="deepseek",
            details={
                "budget_conflict": state.get("budget_conflict"),
                "semantic_source": "deepseek",
                "backup": backup.name,
            },
        ))
        session.commit()
    _, _, after = read_conversation_counts(conversation_id)
    if after != expected_counts:
        raise RuntimeError(f"行程实体数量发生变化：{expected_counts} -> {after}")
    return backup


def read_conversation_counts(conversation_id: str):
    uri = storage.DB_PATH.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        plan_id = db.execute("SELECT plan_id FROM conversations WHERE conversation_id=?", (conversation_id,)).fetchone()[0]
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE plan_id=?", (plan_id,)).fetchone()[0]
            for table in ("cards", "routecards", "canvasnodes", "canvasedges")
        }
    return None, None, counts


async def main():
    parser = argparse.ArgumentParser(description="用 DeepSeek 重放用户原文并重建单个会话的 intake_state")
    parser.add_argument("conversation_id")
    parser.add_argument("--apply", action="store_true", help="备份后写入目标会话；默认仅输出拟写状态")
    parser.add_argument("--expect-conflict", action="store_true", help="要求最终必须存在预算冲突，否则不写入")
    args = parser.parse_args()
    plan, texts, counts = read_conversation(args.conversation_id)
    state, used = await replay(plan, texts)
    result = {
        "conversation_id": args.conversation_id,
        "messages": used,
        "intent": state.get("intent"),
        "budget_conflict": state.get("budget_conflict"),
        "field_sources": state.get("field_sources"),
        "entity_counts": counts,
        "applied": False,
    }
    if args.expect_conflict and not state.get("budget_conflict"):
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise RuntimeError("未识别到预期预算冲突，拒绝写入")
    if args.apply:
        backup = write_state(args.conversation_id, state, counts)
        result["applied"] = True
        result["backup"] = str(backup)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
