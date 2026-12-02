import unittest
from unittest.mock import AsyncMock, patch

import httpx
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, budgeting, conversation_actions, inspiration_storage, itinerary_quality,
    itinerary_versions, orchestrator, planner, preferences, searcher, storage, travel_bases,
)
from server.schemas import Intent, Skeleton


NEW_MESSAGES = [
    "我没那么喜欢看风景看名胜，我就喜欢玩儿。你给我推荐一些好玩的",
    "你这怎么只剩吃和睡了，没有玩的项目了吗。还有怎么搞青年旅社啊，太不方便了吧",
    "这轮怎么又没有住宿了？唉",
    "你这最后两天怎么又没卡了。。。",
]


class RoutingAndPreferenceTests(unittest.TestCase):
    def test_new_conversation_does_not_trigger_full_regeneration(self):
        for text in NEW_MESSAGES:
            with self.subTest(text=text):
                decision = conversation_actions.classify(text, Intent(wants_itinerary=True), True, 4)
                self.assertNotEqual(decision.action, "generate")
        decision = conversation_actions.classify(NEW_MESSAGES[0], Intent(wants_itinerary=True), True, 4)
        self.assertEqual(decision.action, "refine")
        self.assertEqual(decision.target_types, ("attraction",))
        self.assertTrue(decision.exclude_current)

    def test_explicit_repair_is_scoped(self):
        decision = conversation_actions.classify("第3天换城去三亚，补齐后两天，不要青旅", Intent(wants_itinerary=True), True, 4)
        self.assertEqual(decision.action, "repair")
        self.assertEqual(decision.target_days, (3, 4))
        self.assertIn("hotel", decision.target_types)

    def test_weak_negative_overrides_model_and_removes_old_interest(self):
        text = NEW_MESSAGES[0]
        feedback = preferences.validated_feedback(text, [
            {"tag": "nature", "direction": 1, "evidence": "喜欢看风景看名胜"},
            {"tag": "entertainment", "direction": 1, "evidence": "我就喜欢玩儿"},
        ])
        values = {row["tag"]: row["direction"] for row in feedback}
        self.assertEqual(values["nature"], -1)
        self.assertEqual(values["entertainment"], 1)
        quality = budgeting.quality_from_text(text, {"interests": ["自然风景", "海滨活动"]})
        self.assertIn("自然风景", quality["negative_interests"])
        self.assertEqual(quality["activity_preferences"], ["游乐体验"])

    def test_lodging_rejection_is_explicit_not_brand_guessing(self):
        quality = budgeting.quality_from_text(NEW_MESSAGES[1])
        self.assertIn("青年旅舍", quality["excluded_hotel_terms"])
        self.assertIn("青旅", quality["excluded_hotel_terms"])
        self.assertTrue(travel_bases.lodging_excluded({"title": "某青年旅舍"}, quality))
        self.assertFalse(travel_bases.lodging_excluded({"title": "某连锁酒店"}, quality))


class SearchResilienceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        searcher._AMAP_CACHE.clear()
        self.original_interval = searcher.AMAP_MIN_INTERVAL
        searcher.AMAP_MIN_INTERVAL = 0

    def tearDown(self):
        searcher.AMAP_MIN_INTERVAL = self.original_interval

    async def test_keyword_failure_keeps_base_results_and_uses_cache(self):
        original = httpx.AsyncClient
        calls = []
        def handler(request):
            calls.append(request.url.params)
            keyword = request.url.params.get("keywords")
            if keyword == "bad":
                return httpx.Response(200, json={"status": "0", "info": "temporary", "infocode": "10021"})
            poi_id = "base" if not keyword else "hint"
            return httpx.Response(200, json={"status": "1", "pois": [{
                "id": poi_id, "name": "游乐项目", "typecode": "080301", "location": "120.1,30.2", "cityname": "杭州市"}]})
        with patch.object(searcher, "MOCK_MODE", False), patch.object(searcher, "AMAP_KEY", "fixture"), \
             patch.object(searcher.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)):
            result = await searcher._amap_search("杭州", "attraction", 12, "bad good", details=True)
            self.assertEqual({poi["poi_id"] for poi in result["pois"]}, {"base", "hint"})
            self.assertTrue(result["failures"])
            self.assertFalse(any(failure["fatal"] for failure in result["failures"]))
            count = len(calls)
            cached = await searcher._amap_search("杭州", "attraction", 12, "bad good", details=True)
            self.assertTrue(cached["pois"])
            self.assertEqual(len(calls), count + 2)

    async def test_base_failure_is_explicitly_fatal(self):
        original = httpx.AsyncClient
        def handler(request):
            return httpx.Response(200, json={"status": "0", "info": "temporary", "infocode": "10021"})
        with patch.object(searcher, "MOCK_MODE", False), patch.object(searcher, "AMAP_KEY", "fixture"), \
             patch.object(searcher.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)):
            result = await searcher.search_pois_result("杭州", "hotel")
        self.assertEqual(result["pois"], [])
        self.assertTrue(any(failure["fatal"] for failure in result["failures"]))


def make_poi(city, kind, index):
    return {
        "poi_id": f"{city}-{kind}-{index}", "title": f"{city}{kind}{index}", "type": kind,
        "city": city, "typecode": {"attraction": "110000", "meal": "050100", "hotel": "100100"}[kind],
        "lat": 30.0 + index * 0.002, "lng": 120.0 + index * 0.002, "stay_minutes": 60,
        "facts": [], "tips": [], "source_urls": ["https://example.com/poi"], "brand": "全季" if kind == "hotel" else None,
    }


class IsolatedItineraryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({
            "name": "七项隔离", "destination": "杭州", "party_size": 2,
            "day_windows": [{"day": day, "start": "09:00", "end": "20:00"} for day in (1, 2)],
        })

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def card(self, title, kind, day, slot, end_day=None, city="杭州"):
        return storage.create_card({
            "plan_id": self.plan.plan_id, "title": title, "type": kind, "city": city,
            "day": day, "end_day": end_day, "slot_index": slot, "lat": 30.0, "lng": 120.0,
            "source_urls": ["https://example.com/existing"],
            "interest_data": {"poi_id": "existing-" + title, "source": "fixture"},
        })

    async def build(self, **kwargs):
        async def search(city, kind, **options):
            count = 5 if kind != "hotel" else 2
            return {"pois": [make_poi(city, kind, index) for index in range(count)], "failures": []}
        async def route(*args):
            return {"distance_km": 1.0, "duration_min": 10, "source_urls": ["https://example.com/route"]}
        with patch.object(assembler.searcher, "search_pois_result", new=AsyncMock(side_effect=search)), \
             patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=lambda rows: rows)), \
             patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.amap, "compute_route", new=AsyncMock(side_effect=route)), \
             patch.object(assembler.retriever, "index"):
            return await assembler.build_itinerary(self.plan.plan_id, persist=False, details=True, **kwargs)

    async def test_base_stops_and_continuous_lodging(self):
        skeleton = planner.build_skeleton(4, [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 5)])
        self.assertEqual(sum(slot.slot_type == "hotel" for slot in skeleton.slots), 3)
        stops = travel_bases.parse_stops("海口2天+三亚2天", 4)
        self.assertEqual([(stop["city"], stop["start_day"], stop["end_day"]) for stop in stops],
                         [("海口", 1, 2), ("三亚", 3, 4)])
        cards, _, report = await self.build(skeleton=skeleton, destination="海南", base_stops=stops)
        hotels = [card for card in cards if card.type == "hotel"]
        self.assertEqual(len(hotels), 2)
        self.assertEqual([(hotel.city, hotel.day, hotel.end_day) for hotel in hotels], [("海口", 1, 3), ("三亚", 3, 4)])
        self.assertEqual(report["missing_slots"], [])

    async def test_local_repair_preserves_unrelated_cards(self):
        original_attraction = self.card("旧景点", "attraction", 1, 0)
        meal = self.card("保留餐饮", "meal", 1, 1)
        hotel = self.card("保留酒店", "hotel", 1, 4, end_day=2)
        skeleton = planner.build_skeleton(2, self.plan.day_windows)
        cards, _, _ = await self.build(
            skeleton=skeleton, destination="杭州", base_stops=travel_bases.single_stop("杭州", 2),
            existing_cards=[original_attraction, meal, hotel], target_types={"attraction"})
        self.assertIn("保留餐饮", {card.title for card in cards})
        self.assertIn("保留酒店", {card.title for card in cards})
        self.assertNotIn("旧景点", {card.title for card in cards})
        self.assertEqual(len([card for card in cards if card.type == "hotel"]), 1)
        self.assertEqual(next(card for card in cards if card.type == "hotel").end_day, 2)

    async def test_route_optimize_preserves_every_existing_poi(self):
        existing = []
        for day in (1, 2):
            for slot, kind in enumerate(("attraction", "meal", "attraction", "meal")):
                existing.append(self.card(f"{day}-{kind}-{slot}", kind, day, slot))
        existing.append(self.card("原酒店", "hotel", 1, 4, end_day=2))
        skeleton = planner.build_skeleton(2, self.plan.day_windows)
        cards, _, report = await self.build(
            skeleton=skeleton, destination="杭州", base_stops=travel_bases.single_stop("杭州", 2),
            existing_cards=existing, route_optimize=True)
        self.assertEqual({card.title for card in cards}, {card.title for card in existing})
        self.assertEqual(report["missing_slots"], [])

    async def test_rejected_lodging_does_not_replace_good_hotel(self):
        good = self.card("合格酒店", "hotel", 1, 4, end_day=2)
        bad = self.card("某青年旅舍", "hotel", 1, 4, end_day=2)
        skeleton = planner.build_skeleton(2, self.plan.day_windows)
        cards, _, _ = await self.build(
            skeleton=skeleton, destination="杭州", base_stops=travel_bases.single_stop("杭州", 2),
            existing_cards=[good, bad], target_types={"hotel"}, target_card_ids={bad.card_id})
        self.assertIn("合格酒店", {card.title for card in cards})
        self.assertNotIn("某青年旅舍", {card.title for card in cards})
        self.assertEqual(len([card for card in cards if card.type == "hotel"]), 1)

    async def test_quality_gate_rejects_worse_preview_and_fatal_search(self):
        cards = []
        for day in (1, 2):
            for index, kind in enumerate(("attraction", "meal", "attraction", "meal")):
                cards.append(self.card(f"{day}-{kind}-{index}", kind, day, index))
        hotel = self.card("酒店", "hotel", 1, 4, end_day=2)
        cards.append(hotel)
        nodes = [{"node_id": f"n{index}", "card_id": card.card_id, "x": 0, "y": index * 300}
                 for index, card in enumerate(cards)]
        route = storage.create_route({"plan_id": self.plan.plan_id, "from_card_id": cards[0].card_id,
                                      "to_card_id": cards[1].card_id, "distance_km": 100, "duration_min": 60})
        storage.save_canvas(self.plan.plan_id, nodes, [{"edge_id": "e1", "from_node_id": "n0", "to_node_id": "n1", "route_id": route.route_id}])
        new_route = storage.RouteCard(plan_id=self.plan.plan_id, from_card_id=cards[0].card_id,
                                      to_card_id=cards[1].card_id, distance_km=200, duration_min=120)
        quality = itinerary_quality.evaluate(self.plan, cards, [new_route])
        self.assertFalse(quality["can_apply"])
        self.assertTrue(any("增加到" in reason for reason in quality["reasons"]))
        quality = itinerary_quality.evaluate(self.plan, cards, [], [{"fatal": True, "poi_type": "hotel"}])
        self.assertFalse(quality["can_apply"])

    async def test_backend_apply_rejects_failed_search_without_side_effects(self):
        from server import modifications
        current = self.card("现有景点", "attraction", 1, 0)
        storage.save_canvas(self.plan.plan_id, [{"node_id": "n1", "card_id": current.card_id, "x": 0, "y": 0}], [])
        conversation = storage.create_conversation(self.plan.plan_id)
        raw = orchestrator._card_out(current)
        raw["interest_data"] = {"poi_id": "existing-现有景点", "source": "fixture"}
        preview = {"base": modifications.signature(storage.get_canvas(self.plan.plan_id)), "plan_patch": {},
                   "cards": [raw], "routes": [], "search_failures": [{"fatal": True, "poi_type": "hotel"}]}
        message = storage.add_message(conversation.conversation_id, "assistant", {"text": "失败预览", "itinerary_preview": preview})
        before = storage.get_canvas(self.plan.plan_id)
        with self.assertRaisesRegex(ValueError, "质量检查"):
            itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertEqual(storage.get_canvas(self.plan.plan_id), before)

    async def test_state_contains_daily_coverage_nights_and_actual_routes(self):
        hotel = self.card("连续酒店", "hotel", 1, 4, end_day=3)
        attraction = self.card("景点", "attraction", 1, 0)
        storage.save_canvas(self.plan.plan_id, [{"node_id": "n1", "card_id": hotel.card_id, "x": 0, "y": 0},
                                                {"node_id": "n2", "card_id": attraction.card_id, "x": 300, "y": 0}], [])
        state = orchestrator._plan_state(self.plan)
        self.assertIn("第1天[景点1/餐饮0/住宿覆盖1]", state)
        self.assertIn("连续酒店（杭州，第1至2天，2晚）", state)
        self.assertIn("当前实际连线=", state)


if __name__ == "__main__":
    unittest.main()
