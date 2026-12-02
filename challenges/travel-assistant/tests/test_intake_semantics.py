import json
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import intake_semantics, llm, orchestrator, planning_intake, storage
from server.intake_semantics import IntakeAnalysis
from server.schemas import Intent


FIRST = "去海南玩，2天，第一天只晚上住宿，第二天晚饭后返程。预算1.5万"
SECOND = "两人出行，每餐50~300元每人。住宿要大牌连锁，靠谱的，或者是4星、五星级酒店。每晚预算300~2000。"
THIRD = "我啥时候和你说人均预算三百块了？游玩更多游乐，更少看风景。还有你这些要确认的事情一次性和我问完，不要挤牙膏"


def analysis(updates=None, evidence=None, budgets=None, confirmation="chat"):
    return IntakeAnalysis(
        Intent.model_validate({**(updates or {}), "explicit_fields": list(updates or {})}),
        confirmation, budgets or [],
    )


class SemanticValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_records_ranges_without_inventing_total_budget(self):
        payload = {
            "updates": {
                "party_size": 2, "meal_per_person_min": 50, "meal_per_person_max": 300,
                "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5,
                "hotel_per_night_min": 300, "hotel_per_night_max": 2000,
                "budget_level": "expensive",
            },
            "evidence": {
                "party_size": "两人出行", "meal_per_person_min": "每餐50~300元每人",
                "meal_per_person_max": "每餐50~300元每人", "hotel_chain": "大牌连锁",
                "hotel_star_min": "4星、五星级酒店", "hotel_star_max": "4星、五星级酒店",
                "hotel_per_night_min": "每晚预算300~2000", "hotel_per_night_max": "每晚预算300~2000",
                "budget_level": "不存在于原文的豪华",
            },
            "budget_candidates": [], "confirmation": "chat",
        }
        with patch.object(llm, "llm_ready", return_value=True), \
             patch.object(llm, "chat", new=AsyncMock(return_value=json.dumps(payload, ensure_ascii=False))):
            result = await intake_semantics.analyze(SECOND, {})
        self.assertEqual(result.intent.party_size, 2)
        self.assertEqual((result.intent.meal_per_person_min, result.intent.meal_per_person_max), (50, 300))
        self.assertEqual((result.intent.hotel_per_night_min, result.intent.hotel_per_night_max), (300, 2000))
        self.assertIsNone(result.intent.budget_level)
        self.assertIsNone(result.intent.budget_amount)
        self.assertNotIn("budget_level", result.intent.explicit_fields)

    async def test_invalid_evidence_and_unavailable_service_fail_closed(self):
        payload = {"updates": {"days": 3, "party_size": 1}, "evidence": {"days": "历史三天", "party_size": "历史一人"}, "budget_candidates": []}
        with patch.object(llm, "llm_ready", return_value=True), \
             patch.object(llm, "chat", new=AsyncMock(return_value=json.dumps(payload))):
            result = await intake_semantics.analyze("其他都可以", {})
        self.assertIsNone(result.intent.days)
        self.assertIsNone(result.intent.party_size)
        with patch.object(llm, "llm_ready", return_value=False):
            unavailable = await intake_semantics.analyze(FIRST, {})
        self.assertFalse(unavailable.available)
        self.assertEqual(unavailable.intent.explicit_fields, [])

    async def test_natural_tone_cannot_add_amounts_or_questions(self):
        with patch.object(llm, "llm_ready", return_value=True), \
             patch.object(llm, "chat", new=AsyncMock(return_value="总预算600，我再问你7个问题？")):
            text = await orchestrator._natural_intake_tone("其他都可以")
        self.assertEqual(text, "")


class BudgetConflictTests(unittest.TestCase):
    def setUp(self):
        self.intent = Intent.model_validate({
            "destination": "海南", "days": 2, "party_size": 2,
            "budget_amount": 15000, "budget_scope": "total",
            "explicit_fields": ["destination", "days", "party_size", "budget_amount"],
        })
        self.state = {
            "intent": self.intent.model_dump(),
            "field_sources": {
                "destination": {"source": "current_explicit", "evidence": FIRST},
                "budget_amount": {"source": "current_explicit", "evidence": "预算1.5万"},
            },
            "user_texts": [FIRST],
        }

    def test_disputed_wrong_amount_does_not_replace_original(self):
        intent, state = planning_intake.apply_budget_candidates(self.intent, self.state, [{
            "amount": 300, "scope": "per_person", "relation": "dispute", "evidence": "人均预算三百块",
        }])
        self.assertEqual(intent.budget_amount, 15000)
        self.assertIsNone(state.get("budget_conflict"))

    def test_new_different_budget_blocks_generation_and_preserves_evidence(self):
        intent, state = planning_intake.apply_budget_candidates(self.intent, self.state, [{
            "amount": 600, "scope": "total", "relation": "new", "evidence": "总预算600",
        }])
        self.assertIsNone(intent.budget_amount)
        self.assertEqual([item["amount"] for item in state["budget_conflict"]["candidates"]], [15000, 600])
        self.assertFalse(planning_intake.can_generate(intent, state))
        self.assertEqual(len(planning_intake.questions(intent, state)), 1)
        summary = planning_intake.summary(intent, [FIRST, "总预算600"], state)
        self.assertIn("15000", summary)
        self.assertIn("600", summary)
        pending = planning_intake.pending_state(
            state, intent, "谁和你说人均300了，我不是一开始就和你说总预算600吗？",
            state["field_sources"], {"budget_amount"},
        )
        self.assertEqual(pending["field_sources"]["destination"]["evidence"], FIRST)
        self.assertEqual(pending["field_sources"]["budget_amount"]["source"], "disputed")

    def test_explicit_correction_replaces_and_clears_conflict(self):
        intent, state = planning_intake.apply_budget_candidates(self.intent, self.state, [{
            "amount": 600, "scope": "total", "relation": "new", "evidence": "总预算600",
        }])
        intent, state = planning_intake.apply_budget_candidates(intent, state, [{
            "amount": 15000, "scope": "total", "relation": "correction", "evidence": "更正为1.5万",
        }])
        self.assertEqual(intent.budget_amount, 15000)
        self.assertIsNone(state.get("budget_conflict"))
        self.assertTrue(planning_intake.can_generate(intent, state))
        self.assertEqual(state["field_sources"]["budget_amount"]["evidence"], "更正为1.5万")


class OrchestratorUsesSemanticNotRegexTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "语义录入", "destination": "海南"})
        self.conv = storage.create_conversation(self.plan.plan_id)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_nightly_hotel_budget_does_not_become_per_person_total(self):
        first = analysis(
            {"destination": "海南", "days": 2},
            budgets=[{"amount": 15000, "scope": "total", "relation": "new", "evidence": "预算1.5万"}],
        )
        second = analysis({
            "party_size": 2, "meal_per_person_min": 50, "meal_per_person_max": 300,
            "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5,
            "hotel_per_night_min": 300, "hotel_per_night_max": 2000,
        })
        with patch.object(orchestrator.intake_semantics, "analyze", new=AsyncMock(side_effect=[first, second])), \
             patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False):
            [event async for event in orchestrator.handle_message(self.plan, self.conv, FIRST)]
            self.conv = storage.get_conversation(self.conv.conversation_id)
            [event async for event in orchestrator.handle_message(self.plan, self.conv, SECOND)]
        state = storage.get_conversation(self.conv.conversation_id).intake_state
        intent = state["intent"]
        self.assertEqual(intent["budget_amount"], 15000)
        self.assertEqual(intent["budget_scope"], "total")
        self.assertEqual(intent["hotel_per_night_min"], 300)
        self.assertEqual(intent["hotel_per_night_max"], 2000)
        self.assertNotEqual(intent["budget_amount"], 300)
        self.assertEqual(state["field_sources"]["budget_amount"]["evidence"], "预算1.5万")


if __name__ == "__main__":
    unittest.main()
