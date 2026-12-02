"""Regression for the real Hangzhou compose-day conversation."""
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, card_images, conversation_actions, day_composer, deepseek_decisions,
    inspiration_storage, itinerary_quality, itinerary_versions, mapview, mock_data, orchestrator, searcher, storage,
)
from server.schemas import Intent


FIRST = "杭州一日游，早上去从杭州站出，玩一个景点，吃完中饭玩两个景点，再吃晚饭，然后返程回到杭州站。你帮我顺路找两家靠谱的餐厅，再按照顺路把这三个景点和两个餐厅串起来"


class DayCompositionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.original_engine = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({
            "name": "杭州周末游", "destination": "杭州",
            "day_windows": [{"day": 1, "start": "09:00", "end": "20:00"}],
        })
        rows = [
            ("太子湾公园", "B023B02074", 30.225470, 120.142177, 120),
            ("西溪国家湿地公园", "B023B06P06", 30.255079, 120.061159, 150),
            ("南宋御街", "B0M269GYFT", 30.240775, 120.171025, 120),
        ]
        self.cards = [storage.create_card({
            "plan_id": self.plan.plan_id, "type": "attraction", "title": title,
            "city": "杭州市", "lat": lat, "lng": lng, "stay_minutes": stay,
            "source_urls": [f"https://www.amap.com/place/{poi_id}"],
            "interest_data": {"poi_id": poi_id, "typecode": "110101", "source": "amap", "coord_system": "gcj02"},
        }) for title, poi_id, lat, lng, stay in rows]
        self.canvas = storage.save_canvas(self.plan.plan_id, [
            {"node_id": f"node-{index}", "card_id": card.card_id, "x": index * 300, "y": 0}
            for index, card in enumerate(self.cards)
        ], [])
        self.conv = storage.create_conversation(self.plan.plan_id)
        anchor = {
            "poi_id": "hangzhou-station", "title": "杭州站", "type": "station", "city": "杭州市",
            "typecode": "150300", "lat": 30.246, "lng": 120.169, "stay_minutes": 15,
            "facts": [], "tips": [], "source_urls": ["https://www.amap.com/place/hangzhou-station"],
            "data_source": "amap", "coord_system": "gcj02", "photo_urls": [],
        }
        self.patches = [
            patch.object(orchestrator.retriever, "index", lambda *args, **kwargs: None),
            patch.object(orchestrator.retriever, "query", return_value=[]),
            patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=Intent(
                wants_itinerary=True, asks_advice=True, destination="杭州", action_hint="chat",
            ))),
            patch.object(orchestrator.deepseek_decisions, "analyze_feedback",
                         new=AsyncMock(return_value=deepseek_decisions.FeedbackAnalysis())),
            patch.object(day_composer.searcher, "MOCK_MODE", True),
            patch.object(day_composer.searcher, "search_place_candidates", new=AsyncMock(return_value={
                "pois": [anchor], "failures": [],
            })),
            patch.object(day_composer.searcher, "search_meals_around", new=AsyncMock(side_effect=self.meal_search)),
            patch.object(day_composer.amap, "compute_route", new=AsyncMock(side_effect=self.route)),
            patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})),
            patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})),
            patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=lambda rows: rows)),
            patch.object(mapview, "ROUTE_ENABLED", False),
        ]
        for item in self.patches:
            item.start()

    async def asyncTearDown(self):
        for item in reversed(self.patches):
            item.stop()
        storage.engine.dispose()
        storage.engine = self.original_engine

    async def meal_search(self, destination, lat, lng, **kwargs):
        suffix = f"{lat:.4f}-{lng:.4f}"
        return {"pois": [{
            "poi_id": f"meal-{suffix}", "title": f"近邻餐厅{suffix}", "type": "meal",
            "typecode": "050100", "city": "杭州", "lat": lat + 0.0001, "lng": lng + 0.0001,
            "stay_minutes": 75, "facts": [{"k": "高德分类", "v": "餐饮服务"}],
            "tips": [], "source_urls": [f"https://example.test/{suffix}"], "photo_urls": [],
            "data_source": "amap",
        }], "failures": []}

    async def route(self, origin, target, mode, strict=False):
        distance = max(0.1, mock_data.haversine_km(origin["lat"], origin["lng"], target["lat"], target["lng"]))
        return {
            "distance_km": round(distance, 2), "duration_min": max(1, round(distance * 3)),
            "mode": mode, "provenance": "amap", "source_urls": ["https://example.test/route"],
            "steps_text": [], "map_image_local": None,
        }

    async def collect(self, text):
        return [event async for event in orchestrator.handle_message(self.plan, self.conv, text)]

    async def test_original_request_generates_real_preview_then_confirmation_applies(self):
        async def scenario():
            before_plan = storage.get_plan(self.plan.plan_id)
            events = await self.collect(FIRST)
            self.assertIn("compose_day", [event["data"].get("action") for event in events if event["event"] == "meta"])
            preview_event = next(event for event in events if event["event"] == "preview")
            preview_data = preview_event["data"]
            regular = [card for card in preview_data["cards"] if not card.get("is_anchor")]
            anchors = [card for card in preview_data["cards"] if card.get("is_anchor")]
            self.assertEqual([card["type"] for card in regular], ["attraction", "meal", "attraction", "attraction", "meal"])
            self.assertEqual(len(anchors), 1)
            self.assertEqual(anchors[0]["title"], "杭州站")
            self.assertEqual(len(preview_data["routes"]), 6)
            self.assertTrue(preview_data["quality"]["can_apply"], preview_data["quality"]["reasons"])
            self.assertEqual(len(preview_data["diff"]["add"]), 2)
            self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 3)
            self.assertEqual(len(storage.get_canvas(self.plan.plan_id)["nodes"]), 3)
            self.assertEqual(len(storage.get_canvas(self.plan.plan_id)["edges"]), 0)
            self.assertEqual(storage.get_plan(self.plan.plan_id).quality_preferences, before_plan.quality_preferences)
            message = itinerary_versions.get_message(self.plan.plan_id, preview_data["message_id"])
            full_preview = message.content["itinerary_preview"]
            self.assertEqual(full_preview["routes"][0]["from_card_id"], anchors[0]["card_id"])
            self.assertEqual(full_preview["routes"][-1]["to_card_id"], anchors[0]["card_id"])

            confirmed = await self.collect("确认")
            self.assertIn("apply_preview", [event["data"].get("action") for event in confirmed if event["event"] == "meta"])
            latest_content = storage.list_messages(self.conv.conversation_id)[-1].content
            self.assertNotIn("apply_error", latest_content, latest_content)
            canvas = storage.get_canvas(self.plan.plan_id)
            self.assertEqual(len(canvas["nodes"]), 5)
            self.assertEqual(len(canvas["edges"]), 4)
            saved_cards = storage.list_cards(self.plan.plan_id)
            self.assertEqual(len(saved_cards), 6)
            self.assertEqual(sum(itinerary_quality.is_anchor_card(card) for card in saved_cards), 1)
            self.assertNotIn(anchors[0]["card_id"], {node["card_id"] for node in canvas["nodes"]})
            self.assertEqual(len(storage.list_routes(self.plan.plan_id)), 6)
            self.assertEqual(len(itinerary_quality.active_routes(self.plan.plan_id)), 6)
            self.assertIn("day_anchors", storage.get_plan(self.plan.plan_id).quality_preferences)
            message = itinerary_versions.get_message(self.plan.plan_id, preview_data["message_id"])
            self.assertTrue(message.content["applied"])
            map_data = await mapview.build_map(self.plan.plan_id)
            self.assertEqual(len(map_data["points"]), 7)
            self.assertEqual(map_data["points"][0]["title"], "杭州站")
            self.assertEqual(map_data["points"][-1]["title"], "杭州站")
            self.assertEqual(map_data["points"][0]["stay_minutes"], 0)
        await scenario()

    async def test_overrun_is_blocked_without_preview_or_writes(self):
        async def scenario():
            async def slow_route(origin, target, mode, strict=False):
                return {"distance_km": 10, "duration_min": 200, "mode": mode,
                        "provenance": "amap", "source_urls": ["https://example.test/route"]}
            with patch.object(day_composer.amap, "compute_route", new=AsyncMock(side_effect=slow_route)):
                events = await self.collect(FIRST)
            self.assertFalse(any(event["event"] == "preview" for event in events))
            self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 3)
            self.assertEqual(len(storage.get_canvas(self.plan.plan_id)["nodes"]), 3)
            self.assertEqual(len(storage.list_routes(self.plan.plan_id)), 0)
            messages = storage.list_messages(self.conv.conversation_id)
            self.assertIn("generation_failure", messages[-1].content, messages[-1].content)
            failure = messages[-1].content["generation_failure"]
            self.assertFalse(failure["quality"]["can_apply"])
            self.assertTrue(any("超过当天时间窗" in reason for reason in failure["quality"]["reasons"]))
            self.assertIn("pending_compose", storage.get_conversation(self.conv.conversation_id).intake_state)
        await scenario()

    async def test_pending_compose_follow_up_does_not_fall_back_to_empty_promises(self):
        async def scenario():
            first = await self.collect("帮我找两家餐厅，把这三个景点串起来")
            second = await self.collect("去检索吧")
            for events in (first, second):
                self.assertIn("compose_day", [event["data"].get("action") for event in events if event["event"] == "meta"])
                self.assertFalse(any(event["event"] == "preview" for event in events))
            self.assertIn("相同的出发点和结束点", storage.list_messages(self.conv.conversation_id)[-1].content["text"])
            self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 3)
        await scenario()

    async def test_execution_claim_guard_accepts_old_promises_but_not_explicit_negations(self):
        self.assertTrue(conversation_actions.has_unbacked_execution_claim("好，我现在按两个位置去检索顺路餐厅。"))
        self.assertTrue(conversation_actions.has_unbacked_execution_claim("先看这份预览，确认后我再写进画板。"))
        self.assertFalse(conversation_actions.has_unbacked_execution_claim("目前没有生成预览，也没有修改画板。"))
        self.assertFalse(conversation_actions.has_unbacked_execution_claim("可以告诉你当前有哪些卡片。"))


if __name__ == "__main__":
    unittest.main()
