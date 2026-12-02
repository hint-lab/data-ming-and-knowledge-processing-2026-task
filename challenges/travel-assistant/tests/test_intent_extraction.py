"""Regression tests for robust natural-language trip extraction and hybrid fallback."""
import unittest
from unittest.mock import AsyncMock, patch

from server import llm, orchestrator
from server.schemas import Intent


class RegexIntentTests(unittest.TestCase):
    def test_extracts_chinese_days_people_budget_and_preferences(self):
        intent = orchestrator._regex_intent(
            "帮我安排杭州两天一晚，两个人，预算1500元，喜欢美食、风景拍照，不吃香菜，尽量坐地铁"
        )
        self.assertTrue(intent["wants_itinerary"])
        self.assertEqual(intent["destination"], "杭州")
        self.assertEqual(intent["days"], 2)
        self.assertEqual(intent["party_size"], 2)
        self.assertEqual(intent["budget_amount"], 1500)
        self.assertIn("美食", intent["interests"])
        self.assertIn("拍照打卡", intent["interests"])
        self.assertIn("不吃香菜", intent["food_preferences"])
        self.assertEqual(intent["transit_preference"], "transit")

    def test_trip_intent_without_explicit_days(self):
        intent = orchestrator._regex_intent("我准备去杭州，喜欢拍照和自然风景")
        self.assertTrue(intent["wants_itinerary"])
        self.assertEqual(intent["destination"], "杭州")
        self.assertIn("自然风景", intent["interests"])

    def test_weekend_and_family_detection(self):
        intent = orchestrator._regex_intent("周末带孩子去苏州玩，想看古建筑")
        self.assertTrue(intent["wants_itinerary"])
        self.assertEqual(intent["days"], 2)
        self.assertEqual(intent["travel_mates"], "family_with_kids")
        self.assertIn("历史文化", intent["interests"])


class IntentValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_false_does_not_erase_rule_detected_itinerary(self):
        with patch.object(llm, "llm_ready", return_value=True), patch.object(
            llm, "chat", new=AsyncMock(return_value='{"wants_itinerary":false,"destination":null,"days":null}')
        ):
            intent = await orchestrator.parse_intent("帮我规划杭州2天行程", [])
        self.assertTrue(intent.wants_itinerary)
        self.assertEqual(intent.destination, "杭州")
        self.assertEqual(intent.days, 2)

    async def test_unavailable_model_uses_validated_rule_fallback(self):
        with patch.object(llm, "llm_ready", return_value=False):
            intent = await orchestrator.parse_intent("成都3天，三个人，喜欢美食", [])
        self.assertIsInstance(intent, Intent)
        self.assertEqual(intent.destination, "成都")
        self.assertEqual(intent.days, 3)
        self.assertEqual(intent.party_size, 3)
        self.assertIn("美食", intent.interests)


if __name__ == "__main__":
    unittest.main()
