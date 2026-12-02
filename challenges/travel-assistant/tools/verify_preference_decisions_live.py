import asyncio
import json
import os
import sqlite3
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["MOCK_MODE"] = "false"
os.environ["LLM_DISABLE"] = "0"
os.environ["LLM_PROVIDER"] = "api"

from sqlmodel import create_engine

from server import amap, candidates, card_images, interests, itinerary_quality, llm, orchestrator, retriever, searcher, storage, travel_bases
from tools.verify_planning_live import counts, temporary_runtime, text_of


FIRST = "去海南玩，2天，第一天只晚上住宿，第2天晚饭后返程。预算1万"
SECOND = "情侣2人。每人每餐50~300元，想吃的类型你应该列出类型让我选而不是让我自己想。住宿每天300~2000预算，要连锁大牌、或四星级、五星级酒店"
THIRD = "玩法按照你说的"
FOURTH = "餐饮选海鲜和本地特色"
COMPLAINT = "你这酒店靠谱吗？而且我喜欢玩的，你居然给我推荐博物馆和公园"


async def main():
    report = {"status": "running", "checks": [], "messages": {}, "cards": []}

    def check(name, passed, detail=None):
        report["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name, flush=True)

    if not searcher.AMAP_KEY or not llm._api_configured() or llm.MOCK_MODE:
        check("真实模型与高德配置可用", False, "missing live configuration")
        report["status"] = "blocked"
        return report
    original_path = storage.DB_PATH
    source = sqlite3.connect(f"file:{original_path.as_posix()}?mode=ro", uri=True)
    before = counts(source)
    source.close()
    with temporary_runtime() as root:
        isolated_path = root / "isolated.db"
        storage.DATA_DIR = root / "runtime"
        storage.DB_PATH = isolated_path
        storage.engine = create_engine(f"sqlite:///{isolated_path}", connect_args={"check_same_thread": False})
        retriever.CHROMA_DIR = root / "chroma"
        candidates.CACHE_DIR = root / "candidates"
        card_images.MEDIA_DIR = root / "media"
        amap.MEDIA_DIR = card_images.MEDIA_DIR / "route_maps"
        card_images.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        storage.init_db()
        plan = storage.create_plan({"name": "DeepSeek偏好决策真实隔离验收", "destination": "海南"})
        conversation = storage.create_conversation(plan.plan_id)
        for label, text in (("first", FIRST), ("second", SECOND), ("third", THIRD)):
            events = [event async for event in orchestrator.handle_message(plan, conversation, text)]
            report["messages"][label] = {
                "action": events[0]["data"].get("action") if events else None,
                "text": text_of(events)[-1600:],
            }
            conversation = storage.get_conversation(conversation.conversation_id)
        state = conversation.intake_state
        third = report["messages"]["third"]
        check("字段级玩法委托仍停留 intake", third["action"] == "intake", third["action"])
        check("餐饮待选项阻止提前生成", bool(state.get("pending_choices"))
              and not storage.list_cards(plan.plan_id) and not storage.get_canvas(plan.plan_id)["nodes"])
        check("助手默认玩法单独标源", (state.get("intent") or {}).get("activity_ratio_source") == "assistant_default",
              (state.get("intent") or {}).get("activity_ratio_source"))
        if not all(item["passed"] for item in report["checks"]):
            report["status"] = "issues_found"
            return report
        events = [event async for event in orchestrator.handle_message(plan, conversation, FOURTH)]
        conversation = storage.get_conversation(conversation.conversation_id)
        intake_event = next((event["data"] for event in events if event["event"] == "intake"), {})
        report["messages"]["fourth"] = {"action": events[0]["data"].get("action"), "text": text_of(events)[-1200:]}
        check("餐饮选择后允许确认但未自动生成", intake_event.get("can_generate") is True
              and not storage.list_cards(plan.plan_id))
        check("DeepSeek 已清空餐饮待选项", not conversation.intake_state.get("pending_choices"))
        if not all(item["passed"] for item in report["checks"][-2:]):
            report["status"] = "issues_found"
            return report
        events = [event async for event in orchestrator.handle_message(plan, conversation, "确认并生成")]
        conversation = storage.get_conversation(conversation.conversation_id)
        plan = storage.get_plan(plan.plan_id)
        report["messages"]["generate"] = {
            "action": events[0]["data"].get("action"), "text": text_of(events)[-1800:],
        }
        latest_content = next(
            message for message in reversed(storage.list_messages(conversation.conversation_id))
            if message.role == "assistant"
        ).content
        if isinstance(latest_content, dict) and latest_content.get("generation_failure"):
            failure = latest_content["generation_failure"]
            report["generation_failure"] = {
                "quality": failure.get("quality"), "missing_slots": failure.get("missing_slots"),
                "attempts": failure.get("attempts"), "repairs": failure.get("repairs"),
            }
        cards = storage.list_cards(plan.plan_id)
        report["cards"] = [{"title": card.title, "type": card.type, "facts": card.facts} for card in cards]
        check("真实生成五张完整卡片", len(cards) == 5, len(cards))
        hotels = [card for card in cards if card.type == "hotel"]
        check("真实酒店满足品牌或星级要求", bool(hotels) and all(
            travel_bases.lodging_requirement_status(card, plan.quality_preferences) == "match" for card in hotels
        ))
        attractions = [card for card in cards if card.type == "attraction"]
        check("真实行程包含游乐或体验类景点", any(
            "entertainment" in interests.text_tags(card.title + card.subtitle + str(card.facts)) for card in attractions
        ), [card.title for card in attractions])
        check("已选餐饮类型进入计划", len((plan.quality_preferences or {}).get("food_preferences") or []) >= 2)
        check("真实卡片覆盖全部已选餐饮类型", not travel_bases.missing_food_preferences(
            cards, plan.quality_preferences,
        ), travel_bases.missing_food_preferences(cards, plan.quality_preferences))
        if not cards:
            report["status"] = "issues_found"
            return report
        before_canvas = storage.get_canvas(plan.plan_id)
        events = [event async for event in orchestrator.handle_message(plan, conversation, COMPLAINT)]
        plan = storage.get_plan(plan.plan_id)
        report["messages"]["complaint"] = {
            "action": events[0]["data"].get("action"), "text": text_of(events)[-1600:],
        }
        check("负反馈保持只读聊天", events[0]["data"].get("action") == "chat", events[0]["data"].get("action"))
        check("抱怨未学成正向历史文化", "历史文化" not in (plan.quality_preferences or {}).get("interests", []))
        check("抱怨未改变画板", storage.get_canvas(plan.plan_id) == before_canvas)
        complaint_text = report["messages"]["complaint"]["text"]
        factual_reply = (
            "我却给你排了博物馆和公园" not in complaint_text
            and "把博物馆和公园换掉" not in complaint_text
            and (any(card.title in complaint_text for card in attractions)
                 or ("当前" in complaint_text and "符合" in complaint_text))
        )
        check("负反馈回复以当前卡片为事实", factual_reply, complaint_text[-500:])
        check("真实结果没有确定性违规", not itinerary_quality.constraint_violations(plan, cards))
        source = sqlite3.connect(f"file:{original_path.as_posix()}?mode=ro", uri=True)
        after = counts(source)
        source.close()
        check("原始数据库行数保持不变", before == after, {"before": before, "after": after})
        report["status"] = "passed" if all(item["passed"] for item in report["checks"]) else "issues_found"
        return report


if __name__ == "__main__":
    output = ROOT / "work" / "preference-decisions-live-result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = asyncio.run(main())
    except Exception as exc:
        result = {"status": "error", "error_type": type(exc).__name__, "traceback": traceback.format_exc()}
        print("ERROR " + type(exc).__name__, flush=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINISHED " + str(output), flush=True)
    raise SystemExit(0 if result.get("status") == "passed" else 1)
