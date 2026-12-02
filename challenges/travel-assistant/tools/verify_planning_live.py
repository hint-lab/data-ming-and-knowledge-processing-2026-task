import asyncio
import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlmodel import create_engine

os.environ["MOCK_MODE"] = "false"
os.environ["LLM_DISABLE"] = "0"
os.environ["LLM_PROVIDER"] = "api"

from server import amap, card_images, inspiration_storage, itinerary_quality, llm, orchestrator, retriever, searcher, storage


REQUEST = "去海南玩，4天，第一天只住宿，第四天午饭后返程。预算1.5万"
LEGACY_PLAN_ID = "plan_2c1d547b59d1"
TABLES = ("plans", "conversations", "messages", "cards", "routecards", "canvasnodes", "canvasedges", "behavior_events")


def counts(connection):
    result = {}
    for table in TABLES:
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        result[table] = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] if exists else 0
    return result


@contextlib.contextmanager
def temporary_runtime():
    with tempfile.TemporaryDirectory(prefix="planning-live-") as directory:
        try:
            yield Path(directory)
        finally:
            storage.engine.dispose()
            client = retriever._client
            if client and callable(getattr(client, "close", None)):
                client.close()
            retriever._client = None
            retriever._collection = None


def text_of(events):
    return "".join(event["data"] for event in events if event["event"] == "token")


async def generate(plan, conversation, text):
    return [event async for event in orchestrator.handle_message(plan, conversation, text)]


async def main():
    report = {"status": "running", "checks": [], "legacy": {}, "live": {}}

    def check(name, passed, detail=None):
        report["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name, flush=True)

    if not searcher.AMAP_KEY or not llm._api_configured() or llm.MOCK_MODE:
        check("真实模型与高德配置可用", False, "missing live configuration")
        report["status"] = "blocked"
        return report

    original_path = storage.DB_PATH
    assert inspiration_storage.Record.__tablename__ == "inspiration_entities"
    with temporary_runtime() as root:
        source = sqlite3.connect(f"file:{original_path.as_posix()}?mode=ro", uri=True)
        before = counts(source)
        legacy_path = root / "legacy.db"
        legacy = sqlite3.connect(legacy_path)
        source.backup(legacy)
        legacy.close()
        source.close()

        storage.DATA_DIR = root
        storage.DB_PATH = legacy_path
        storage.engine = create_engine(f"sqlite:///{legacy_path}", connect_args={"check_same_thread": False})
        storage.init_db()
        storage.init_db()
        legacy_plan = storage.get_plan(LEGACY_PLAN_ID)
        check("只读副本包含既有海南计划", legacy_plan is not None)
        if legacy_plan:
            active = itinerary_quality.active_cards(legacy_plan.plan_id)
            review_plan = orchestrator._plan_with_requirements(legacy_plan)
            review = itinerary_quality.requirement_differences(review_plan, active)
            report["legacy"] = {
                "plan_id": legacy_plan.plan_id,
                "requirements": review["requirements"],
                "differences": review["differences"],
                "cards": len(active),
                "counts": before,
            }
            check("旧计划要求与实际差异可确定计算", bool(review["requirements"]))
        storage.engine.dispose()

        isolated_path = root / "isolated.db"
        storage.DB_PATH = isolated_path
        storage.engine = create_engine(f"sqlite:///{isolated_path}", connect_args={"check_same_thread": False})
        storage.DATA_DIR = root / "runtime"
        retriever.CHROMA_DIR = storage.DATA_DIR / "chroma"
        card_images.MEDIA_DIR = storage.DATA_DIR / "media"
        amap.MEDIA_DIR = card_images.MEDIA_DIR / "route_maps"
        card_images.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        storage.init_db()
        plan = storage.create_plan({"name": "海南需求确认真实隔离验收", "destination": "海南"})
        conversation = storage.create_conversation(plan.plan_id)

        first = await generate(plan, conversation, REQUEST)
        first_text = text_of(first)
        check("真实首轮进入 intake", bool(first) and first[0]["data"].get("action") == "intake")
        check("真实首轮人数保持未知", "人数：未知" in first_text)
        check("真实首轮零卡片路线画板", not storage.list_cards(plan.plan_id)
              and not storage.list_routes(plan.plan_id) and not storage.get_canvas(plan.plan_id)["nodes"])
        intake_ok = all(item["passed"] for item in report["checks"][-3:])
        if not intake_ok:
            report["live"] = {"first_text": first_text[-1200:]}
            report["status"] = "issues_found"
            return report

        plan = storage.get_plan(plan.plan_id)
        conversation = storage.get_conversation(conversation.conversation_id)
        second = await generate(plan, conversation, "确认需求")
        second_text = text_of(second)
        saved = storage.get_plan(plan.plan_id)
        cards = sorted(storage.list_cards(plan.plan_id), key=lambda card: (card.day or 1, card.slot_index or 0))
        routes = storage.list_routes(plan.plan_id)
        preview = next((event["data"] for event in second if event["event"] == "preview"), None)
        report["live"] = {
            "action": second[0]["data"].get("action") if second else None,
            "cards": len(cards),
            "routes": len(routes),
            "party_size": saved.party_size,
            "travel_mates": saved.travel_mates,
            "preview_quality": (preview or {}).get("quality"),
            "summary_tail": second_text[-1200:],
        }
        check("真实确认后生成行程", bool(cards))
        first_day = [card for card in cards if card.day == 1]
        last_day = [card for card in cards if card.day == 4]
        check("真实第一天只有住宿", len(first_day) == 1 and first_day[0].type == "hotel")
        check("真实第四天午饭后结束", bool(last_day) and last_day[-1].type == "meal"
              and all(card.type in {"attraction", "meal"} for card in last_day))
        check("真实人数和同行关系未擅自补默认", saved.party_size is None and saved.travel_mates is None)
        check("真实住宿不含设施词", not any(card.type == "hotel" and any(
            term in card.title for term in ("大堂", "前台", "接待中心", "礼宾部")) for card in cards))
        violations = itinerary_quality.constraint_violations(saved, cards)
        report["live"]["violations"] = violations
        check("真实首尾日与餐饮半径均合规", not violations, violations)
        check("真实摘要不错误宣称已执行", not violations and "首尾日要求已按实际卡片逐项执行" in second_text)

        source = sqlite3.connect(f"file:{original_path.as_posix()}?mode=ro", uri=True)
        after = counts(source)
        source.close()
        check("原始数据库行数保持不变", before == after, {"before": before, "after": after})
        report["status"] = "passed" if all(item["passed"] for item in report["checks"]) else "issues_found"
        return report


if __name__ == "__main__":
    output = ROOT / "work" / "planning-live-result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = asyncio.run(main())
    except Exception as exc:
        result = {"status": "error", "error_type": type(exc).__name__}
        if isinstance(exc, PermissionError):
            result["traceback"] = traceback.format_exc()
        print("ERROR " + type(exc).__name__, flush=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINISHED " + str(output), flush=True)
    raise SystemExit(0 if result.get("status") == "passed" else 1)
