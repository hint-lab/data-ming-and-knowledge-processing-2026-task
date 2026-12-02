import unittest
from unittest.mock import AsyncMock, patch

import httpx
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, candidates, conversation_actions, itinerary_quality, itinerary_versions, orchestrator, planner,
    planning_rules, searcher, storage, travel_bases,
)
from server.intake_semantics import IntakeAnalysis
from server.schemas import Intent, Skeleton, Slot


REQUEST = "去海南玩，2天，第一天只晚上住宿，第二天晚饭后返程。预算1.5万"
CONTINUE_REPAIR = "质量不过关你不是应该在后台继续努力改进，最后给一份过关的吗？你咋就把半成品贴出来了呢。"


def make_poi(city, kind, index=0, lat=None, lng=None):
    return {
        "poi_id": f"{city}-{kind}-{index}", "cid": f"{kind[0].upper()}{index + 1:02d}",
        "title": f"{city}{kind}{index}", "type": kind, "city": city,
        "typecode": {"attraction": "110000", "meal": "050100", "hotel": "100100"}[kind],
        "lat": 20.0 + index * 0.0001 if lat is None else lat,
        "lng": 110.3 + index * 0.0001 if lng is None else lng,
        "stay_minutes": 60, "facts": [], "tips": [],
        "source_urls": ["https://example.com/poi"], "photo_urls": [],
    }


def constrained_windows(days=2):
    return planning_rules.apply_day_constraints(
        [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, days + 1)],
        REQUEST, days,
    )


def itinerary_cards(plan, include_dinner=True):
    skeleton = planner.build_skeleton(len(plan.day_windows), plan.day_windows)
    cards = []
    for slot in skeleton.slots:
        if not include_dinner and slot.day == 2 and slot.slot_type == "meal" and slot.start >= "15:00":
            continue
        poi = make_poi("海口", slot.slot_type, slot.slot_index + slot.day * 10)
        cards.append(storage.Card(
            plan_id=plan.plan_id, title=poi["title"], type=slot.slot_type, city="海口",
            day=slot.day, end_day=slot.day + 1 if slot.slot_type == "hotel" else None,
            slot_index=slot.slot_index, lat=poi["lat"], lng=poi["lng"], stay_minutes=60,
            facts=[], tips=[], source_urls=["https://example.com/poi"],
        ))
    return cards


def report_for(plan, cards, include_dinner=True):
    missing = []
    if not include_dinner:
        missing.append({"day": 2, "type": "meal", "slot_index": 3, "start": "17:30",
                        "reason": "下午景点 5 公里内无合格餐饮"})
    return {
        "rows": [{"interest_data": {}} for _ in cards], "missing_slots": missing,
        "warnings": [], "search_failures": [], "base_stops": travel_bases.single_stop("海口", 2),
        "top_ups": [],
    }


class IsolatedGenerationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({
            "name": "海南2日游", "destination": "海南", "day_windows": constrained_windows(),
        })
        self.conv = storage.create_conversation(self.plan.plan_id)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def confirm_intake(self):
        intent = Intent.model_validate(orchestrator._regex_intent(REQUEST))
        storage.save_intake_state(self.conv.conversation_id, {
            "status": "confirmed", "intent": intent.model_dump(), "user_texts": [REQUEST],
        })
        self.conv = storage.get_conversation(self.conv.conversation_id)

    def generation_patches(self, build, extend):
        gathered = AsyncMock(return_value={
            "candidates": {"attraction": [], "meal": [], "hotel": []},
            "meta": {"destination": "海南", "targets": {}, "counts": {}, "slots": {}, "failures": []},
        })
        scheduled = AsyncMock(return_value={
            "selection": {}, "meta": {"source": "fallback", "from_model": 0, "dropped": 0},
        })
        return (
            patch.object(orchestrator.retriever, "index"),
            patch.object(orchestrator.retriever, "query", return_value=[]),
            patch.object(orchestrator.llm, "llm_ready", return_value=False),
            patch.object(orchestrator.candidates, "gather", new=gathered),
            patch.object(orchestrator.scheduler, "schedule", new=scheduled),
            patch.object(orchestrator.assembler, "build_itinerary", new=build),
            patch.object(orchestrator.candidates, "extend_missing_meals", new=extend),
        )

    async def test_provided_pool_is_topped_up_for_selected_base_city(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45"),
        ])
        pool = {
            "attraction": [make_poi("海口", "attraction")],
            "meal": [make_poi("三亚", "meal", lat=18.3, lng=109.7)],
            "hotel": [],
        }
        search = AsyncMock(return_value={"pois": [make_poi("海口", "meal", index=1)], "failures": []})
        with patch.object(assembler.searcher, "search_pois_result", new=search), \
             patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=lambda rows: rows)), \
             patch.object(assembler.preferences, "rank", side_effect=lambda rows, _profile: rows), \
             patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.amap, "compute_route", new=AsyncMock(return_value={
                 "distance_km": 1.0, "duration_min": 10, "source_urls": [],
             })):
            cards, _, report = await assembler.build_itinerary(
                self.plan.plan_id, skeleton, "海南", persist=False, details=True,
                base_stops=travel_bases.single_stop("海口", 1), pool=pool,
            )
        self.assertEqual(search.await_count, 1)
        self.assertEqual(search.await_args.args[:2], ("海口", "meal"))
        self.assertEqual({card.city for card in cards}, {"海口"})
        self.assertEqual(report["missing_slots"], [])
        self.assertEqual(report["top_ups"][0]["city"], "海口")
        self.assertTrue(all(card.title != "三亚meal0" for card in cards))

    async def test_missing_meal_uses_its_activity_anchor_and_dedupes(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45"),
            Slot(day=1, slot_index=2, slot_type="attraction", start="13:30", end="16:30"),
            Slot(day=1, slot_index=3, slot_type="meal", start="17:30", end="18:45"),
        ])
        rows = [
            dict(make_poi("海口", "attraction", 0), day=1, slot_index=0),
            dict(make_poi("海口", "attraction", 1), day=1, slot_index=2),
        ]
        missing = [{"day": 1, "type": "meal", "slot_index": 1, "start": "11:30"}]
        nearby = AsyncMock(return_value={"pois": [make_poi("海口", "meal", 8)], "failures": []})
        pool = {"attraction": [], "meal": [], "hotel": []}
        with patch.object(candidates.searcher, "search_meals_around", new=nearby):
            first = await candidates.extend_missing_meals(
                skeleton, missing, rows, pool, base_stops=travel_bases.single_stop("海口", 1),
            )
            second = await candidates.extend_missing_meals(
                skeleton, missing, rows, pool, base_stops=travel_bases.single_stop("海口", 1),
                previous_queries=first["queries"],
            )
        self.assertEqual(first["added"], 1)
        self.assertEqual(second["added"], 0)
        self.assertEqual(len(pool["meal"]), 1)
        self.assertEqual(nearby.await_count, 1)
        self.assertEqual(nearby.await_args.args[0], "海口")
        self.assertEqual(nearby.await_args.kwargs["radius_km"], 5.0)

    async def test_first_model_confirmation_cannot_skip_presented_summary(self):
        analysis = IntakeAnalysis(
            Intent.model_validate({
                "destination": "海南", "days": 2, "notes": "第一天只晚上住宿，第二天晚饭后返程",
                "explicit_fields": ["destination", "days", "notes"],
            }),
            confirmation="confirm",
            budget_candidates=[{"amount": 15000, "scope": "total", "relation": "new", "evidence": "预算1.5万"}],
        )
        build = AsyncMock()
        with patch.object(orchestrator.intake_semantics, "analyze", new=AsyncMock(return_value=analysis)), \
             patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False), \
             patch.object(orchestrator.assembler, "build_itinerary", new=build):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, REQUEST)]
        self.assertEqual(events[0]["data"]["action"], "intake")
        build.assert_not_awaited()
        state = storage.get_conversation(self.conv.conversation_id).intake_state
        self.assertEqual(state["status"], "pending")
        self.assertTrue(state["awaiting_confirmation"])
        self.assertFalse(any(event["event"] in {"preview", "cards", "canvas"} for event in events))

    def test_first_generation_any_missing_slot_blocks_instead_of_looking_improved(self):
        cards = [
            card for card in itinerary_cards(self.plan)
            if not (card.day == 2 and card.slot_index == 1)
        ]
        quality = itinerary_quality.evaluate(self.plan, cards, [], [])
        self.assertFalse(quality["can_apply"])
        self.assertTrue(any("首次行程仍有 1 个必需槽位" in reason for reason in quality["reasons"]))

    async def test_failed_first_attempt_is_repaired_before_final_result(self):
        self.confirm_intake()
        invalid = itinerary_cards(self.plan, include_dinner=False)
        valid = itinerary_cards(self.plan)
        build = AsyncMock(side_effect=[
            (invalid, [], report_for(self.plan, invalid, include_dinner=False)),
            (valid, [], report_for(self.plan, valid)),
        ])
        extend = AsyncMock(return_value={
            "added": 1, "queries": [{"day": 2, "slot_index": 3, "added": 1}], "failures": [],
        })
        patches = self.generation_patches(build, extend)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, REQUEST)]
        self.assertEqual(build.await_count, 2)
        self.assertEqual(extend.await_count, 1)
        self.assertFalse(any(event["event"] == "preview" for event in events))
        self.assertTrue(any(event["event"] == "stage" and event["data"].get("stage") == "repair" for event in events))
        self.assertEqual(len(storage.list_cards(self.plan.plan_id)), 5)
        self.assertEqual(len(storage.get_canvas(self.plan.plan_id)["nodes"]), 5)
        applied = storage.list_messages(self.conv.conversation_id)[-1].content
        self.assertTrue(applied["applied"])
        self.assertEqual(applied["itinerary_preview"]["attempts"], 2)

    async def test_final_failure_has_no_cards_and_complaint_continues_original_requirements(self):
        self.confirm_intake()
        invalid = itinerary_cards(self.plan, include_dinner=False)
        build = AsyncMock(return_value=(invalid, [], report_for(self.plan, invalid, include_dinner=False)))
        extend = AsyncMock(return_value={"added": 0, "queries": [], "failures": []})
        patches = self.generation_patches(build, extend)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            first = [event async for event in orchestrator.handle_message(self.plan, self.conv, REQUEST)]
            self.assertFalse(any(event["event"] == "preview" for event in first))
            first_message = storage.list_messages(self.conv.conversation_id)[-1].content
            self.assertIn("generation_failure", first_message)
            self.assertNotIn("itinerary_preview", first_message)
            self.assertIn("没有展示半成品", first_message["text"])
            self.assertNotIn("已为", first_message["text"])
            second = [event async for event in orchestrator.handle_message(self.plan, self.conv, CONTINUE_REPAIR)]
        self.assertEqual(second[0]["data"]["action"], "generate")
        second_message = storage.list_messages(self.conv.conversation_id)[-1].content
        self.assertIn("generation_failure", second_message)
        self.assertNotIn("几位", second_message["text"])
        self.assertNotIn("天数按", second_message["text"])
        self.assertEqual(build.await_count, 2)
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])
        self.assertEqual(storage.list_routes(self.plan.plan_id), [])
        self.assertEqual(storage.get_canvas(self.plan.plan_id)["nodes"], [])
        self.assertEqual(len(storage.get_plan(self.plan.plan_id).day_windows), 2)

    async def test_complaint_without_failed_generation_remains_read_only(self):
        decision = conversation_actions.classify(CONTINUE_REPAIR, Intent(), False, 2, has_failed_generation=False)
        self.assertEqual(decision.action, "chat")


class NearbySearchContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_amap_nearby_search_uses_around_endpoint_and_radius(self):
        seen = []

        def respond(request):
            seen.append(request)
            return httpx.Response(200, json={"status": "1", "pois": [{
                "id": "nearby", "name": "近邻餐厅", "type": "餐饮服务;中餐厅",
                "typecode": "050100", "location": "110.3001,20.0001", "cityname": "海口市",
            }]})

        original = searcher.httpx.AsyncClient
        with patch.object(searcher, "MOCK_MODE", False), patch.object(searcher, "AMAP_KEY", "fixture"), \
             patch.dict(searcher._AMAP_CACHE, {}, clear=True), \
             patch.object(searcher.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw)):
            result = await searcher.search_meals_around("海口", 20.0, 110.3, radius_km=5)
            await searcher.search_meals_around("海口", 20.0, 110.3, radius_km=5, hint="海鲜")
        self.assertEqual(len(result["pois"]), 1)
        self.assertEqual(seen[1].url.params["keywords"], "海鲜")
        self.assertEqual(seen[0].url.path, "/v3/place/around")
        self.assertEqual(seen[0].url.params["radius"], "5000")
        self.assertEqual(seen[0].url.params["location"], "110.300000,20.000000")


if __name__ == "__main__":
    unittest.main()
