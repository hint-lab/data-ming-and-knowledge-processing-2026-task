import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import budgeting, conversation_actions, inspiration_storage, itinerary_versions, llm, modifications, orchestrator, storage
from server.schemas import Intent


USER_MESSAGES = [
    "想去海南玩儿。玩一个礼拜。看海+玩水和偏休闲（吃海鲜、逛小镇）都要。预算1.5万以内，出行非自驾。2人出游",
    "你这个景点之间路途太遥远了，要近一点。",
    "你为啥不肯换一些地方、新建一些卡片？为啥推荐的店好像都不是很大牌",
    "为啥你不能和我正常对话，只能按照固定格式＋卡片回复",
    "你应该根据我的预算调整，玩的、吃的、住的，我都预算一万五了，我不说天天住五星级，你应该至少都搞点连锁店吧，整点靠谱的",
]


class ConversationRoutingTests(unittest.TestCase):
    def test_original_conversation_routes_to_safe_actions(self):
        expected = ["generate", "optimize_route", "chat", "chat", "adjust_budget"]
        for index, (text, action) in enumerate(zip(USER_MESSAGES, expected)):
            with self.subTest(message=index + 1):
                intent = Intent(wants_itinerary=index in (1, 2), budget_amount=15000 if index == 4 else None)
                self.assertEqual(conversation_actions.classify(text, intent, index > 0).action, action)

    def test_original_first_message_extracts_trip_constraints(self):
        intent = orchestrator._regex_intent(USER_MESSAGES[0])
        self.assertEqual(intent["days"], 7)
        self.assertEqual(intent["party_size"], 2)
        self.assertEqual(intent["budget_amount"], 15000)
        self.assertEqual(intent["transit_preference"], "transit")
        self.assertIn("海鲜", intent["food_preferences"])
        self.assertIn("海滨活动", intent["interests"])
        self.assertEqual(orchestrator._regex_intent(USER_MESSAGES[4])["budget_amount"], 15000)

    def test_budget_allocation_is_complete_and_not_a_price_quote(self):
        policy = budgeting.allocation(15000, 7, 2)
        self.assertEqual(sum(policy["categories"].values()), 15000)
        self.assertEqual(policy["kind"], "planning_caps")
        self.assertEqual(policy["party_size"], 2)
        self.assertGreater(policy["hotel_per_room_night"], 0)
        self.assertGreater(policy["meal_per_person"], 0)

    def test_tier_estimates_are_separate_from_unknown_prices(self):
        cards = [
            storage.Card(plan_id="fixture", title="餐", type="meal", price_level="中等"),
            storage.Card(plan_id="fixture", title="住", type="hotel", price_level="中档"),
            storage.Card(plan_id="fixture", title="景", type="attraction"),
        ]
        coverage = budgeting.price_coverage(cards, party_size=2)
        self.assertEqual(coverage["tier_estimate"], (300, 740))
        self.assertEqual(coverage["unknown"], ["景"])
        self.assertEqual(coverage["priced"], [])


class ConversationSafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({
            "name": "隔离海南", "destination": "海南", "budget_amount": 15000, "party_size": 2,
            "day_windows": [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 8)],
        })
        self.conv = storage.create_conversation(self.plan.plan_id)
        self.card = storage.create_card({"plan_id": self.plan.plan_id, "title": "原有景点", "type": "attraction", "day": 1})
        storage.save_canvas(self.plan.plan_id, [{"node_id": "old-node", "card_id": self.card.card_id, "x": 0, "y": 0}], [])

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_question_with_model_itinerary_flag_never_generates_or_adds(self):
        before = storage.get_canvas(self.plan.plan_id)
        prompts = []

        async def stream(messages, **kwargs):
            prompts.extend(messages)
            yield "可以换地点，已有行程会先预览，确认后才会更新。"

        intent = Intent(wants_itinerary=True, destination="海南")
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=intent)), \
             patch.object(orchestrator.assembler, "build_itinerary", new=AsyncMock()) as build, \
             patch.object(modifications, "propose", new=AsyncMock()) as propose, \
             patch.object(llm, "llm_ready", return_value=True), \
             patch.object(llm, "chat_stream", new=stream):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, USER_MESSAGES[2])]
        self.assertEqual(before, storage.get_canvas(self.plan.plan_id))
        self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 1)
        build.assert_not_awaited()
        propose.assert_not_awaited()
        self.assertIn("不得声称自己不能换地点", prompts[0]["content"])
        self.assertEqual(storage.latest_action(self.plan.plan_id).details["action"], "chat")
        self.assertEqual(events[0]["data"]["action"], "chat")

    async def test_generated_preview_defers_card_canvas_and_plan_changes(self):
        preview_cards = [
            storage.Card(plan_id=self.plan.plan_id, title="预览新地点1", type="attraction",
                         day=1, slot_index=0, source_urls=["https://example.com/preview"]),
            storage.Card(plan_id=self.plan.plan_id, title="预览新地点2", type="attraction",
                         day=2, slot_index=0, source_urls=["https://example.com/preview"]),
            storage.Card(plan_id=self.plan.plan_id, title="预览酒店", type="hotel", city="海口",
                         day=1, end_day=2, slot_index=4, source_urls=["https://example.com/preview"]),
        ]
        report = {"rows": [{"interest_data": {"poi_id": f"new-poi-{index}", "source": "fixture"}} for index in range(3)],
                  "missing_slots": [], "warnings": []}
        intent = Intent(wants_itinerary=True, destination="海口", days=2)
        before = storage.get_canvas(self.plan.plan_id)
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=intent)), \
             patch.object(orchestrator.assembler, "build_itinerary", new=AsyncMock(return_value=(preview_cards, [], report))) as build, \
             patch.object(llm, "llm_ready", return_value=False):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, "重新规划海口2天")]
        self.assertTrue(any(event["event"] == "preview" for event in events))
        self.assertFalse(any(event["event"] in {"cards", "canvas"} for event in events))
        self.assertEqual(build.await_args.kwargs["persist"], False)
        self.assertEqual(before, storage.get_canvas(self.plan.plan_id))
        self.assertEqual(len(storage.list_cards(self.plan.plan_id, include_archived=True)), 1)
        self.assertEqual(storage.get_plan(self.plan.plan_id).destination, "海南")
        self.assertEqual(len(storage.get_plan(self.plan.plan_id).day_windows), 7)
        preview = next(event["data"] for event in events if event["event"] == "preview")
        with patch.object(orchestrator.retriever, "index"):
            result = itinerary_versions.apply(self.plan.plan_id, preview["message_id"])
        self.assertEqual(len(result["canvas"]["nodes"]), 3)
        self.assertEqual(storage.get_card(self.card.card_id).status, "archived")
        self.assertEqual(storage.get_plan(self.plan.plan_id).destination, "海口")
        self.assertEqual(len(storage.get_plan(self.plan.plan_id).day_windows), 2)

    async def test_budget_feedback_saves_requirements_without_candidate(self):
        before = storage.get_canvas(self.plan.plan_id)
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(llm, "llm_ready", return_value=False):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, USER_MESSAGES[4])]
        plan = storage.get_plan(self.plan.plan_id)
        self.assertEqual(before, storage.get_canvas(self.plan.plan_id))
        self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 1)
        self.assertEqual(len(storage.list_cards(self.plan.plan_id, status="candidate")), 0)
        self.assertEqual(plan.budget_amount, 15000)
        self.assertEqual(plan.party_size, 2)
        self.assertTrue(plan.quality_preferences["hotel_chain"])
        self.assertTrue(plan.quality_preferences["reliable_food"])
        self.assertEqual(sum(plan.budget_policy["categories"].values()), 15000)
        text = "".join(event["data"] for event in events if event["event"] == "token")
        self.assertIn("画板没有改变", text)
        self.assertIn("价格未知", text)
        self.assertEqual(storage.latest_action(self.plan.plan_id).details["action"], "adjust_budget")


class ItineraryVersionTests(unittest.TestCase):
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "版本隔离"})
        self.conv = storage.create_conversation(self.plan.plan_id)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def card(self, poi_id, title, day=1, slot=0):
        return storage.create_card({"plan_id": self.plan.plan_id, "title": title, "type": "attraction",
                                    "day": day, "slot_index": slot, "lat": 30.0 + slot, "lng": 120.0,
                                    "interest_data": {"poi_id": poi_id, "source": "fixture"}})

    def preview(self):
        first = self.card("poi-a", "保留地点", slot=0)
        old = self.card("poi-old", "待归档地点", slot=1)
        storage.save_canvas(self.plan.plan_id, [
            {"node_id": "n1", "card_id": first.card_id, "x": 0, "y": 0},
            {"node_id": "n2", "card_id": old.card_id, "x": 0, "y": 340},
        ], [])
        cards = []
        for preview_id, poi_id, title, slot in (("preview-a", "poi-a", "保留地点", 0), ("preview-b", "poi-b", "新增地点", 1)):
            raw = {**orchestrator._card_out(first), "card_id": preview_id, "title": title,
                   "slot_index": slot, "interest_data": {"poi_id": poi_id, "source": "fixture"}}
            cards.append(raw)
        routes = [{"from_card_id": "preview-a", "to_card_id": "preview-b", "mode": "walk",
                   "distance_km": 1.0, "duration_min": 10, "source_urls": ["https://example.com/route"]}]
        content = {"text": "预览", "version": 2,
                   "itinerary_preview": {"base": modifications.signature(storage.get_canvas(self.plan.plan_id)),
                                         "cards": cards, "routes": routes}}
        message = storage.add_message(self.conv.conversation_id, "assistant", content)
        return first, old, message

    def test_confirm_reuses_poi_archives_old_and_is_idempotent(self):
        first, old, message = self.preview()
        with patch.object(orchestrator.retriever, "index"):
            result = itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertEqual(len(result["canvas"]["nodes"]), 2)
        self.assertIn(first.card_id, {card["card_id"] for card in result["cards"]})
        self.assertEqual(storage.get_card(old.card_id).status, "archived")
        self.assertEqual(len(storage.list_cards(self.plan.plan_id, include_archived=True)), 3)
        self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 2)
        count = len(storage.list_routes(self.plan.plan_id))
        again = itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertTrue(again["applied"])
        self.assertEqual(len(storage.list_routes(self.plan.plan_id)), count)
        self.assertEqual(len(storage.list_cards(self.plan.plan_id, include_archived=True)), 3)

    def test_stale_preview_has_no_side_effects(self):
        _, _, message = self.preview()
        storage.save_canvas(self.plan.plan_id, [], [])
        before = storage.list_cards(self.plan.plan_id, include_archived=True)
        with self.assertRaisesRegex(ValueError, "画板在预览后发生变化"):
            itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertEqual([card.card_id for card in before],
                         [card.card_id for card in storage.list_cards(self.plan.plan_id, include_archived=True)])


if __name__ == "__main__":
    unittest.main()
