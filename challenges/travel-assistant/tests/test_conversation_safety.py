import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, budgeting, conversation_actions, inspiration_storage, itinerary_quality, itinerary_versions, llm, modifications, orchestrator,
    planner, planning_intake, planning_rules, searcher, storage, travel_bases,
)
from server.schemas import Intent
from tests.semantic_fixtures import legacy_semantic


FIRST = "去海南玩，2天，第一天只晚上住宿，第二天晚饭后返程。预算1.5万"
PREFERENCES = "你应该第一次出预览之前就把所有问清楚呀。1 人均每餐50~300吧，想吃本地菜。2 晚上住连锁酒店，大牌的，四星级或者五星级，住的地方根据行程顺路就行。玩更喜欢游乐体验，占7成吧"
COMPLAINT = "你这价格差太多了，你说每人每餐四五百，实际这个参考价才几十。你应该问清楚我想吃得咋样，住得咋样，喜欢玩儿景点还是看风景之类的。而且我说第一天只住宿，你还给我找了玩的"
REAL_MESSAGES = [
    FIRST,
    "两人",
    "准确",
    "你咋一定要回复这个呢？",
    "还有，你说话别按照固定写死的说啊，可以自由一点",
    "确认需求",
    COMPLAINT,
    "这咋第二天的都去掉了。。",
    PREFERENCES,
    "你不要按照关键词来做决策。你这数据都不对啊。而且你说话都是按照范式说，一点也不自然。一点也不好",
]


class CurrentMessageExtractionTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_first_message_and_preference_message_do_not_drift(self):
        with patch.object(llm, "llm_ready", return_value=False):
            first = await orchestrator.parse_intent(FIRST, [])
            preferences = await orchestrator.parse_intent(PREFERENCES, [])
        self.assertEqual(first.days, 2)
        self.assertEqual(first.budget_amount, 15000)
        self.assertIsNone(first.party_size)
        self.assertEqual(planning_rules.extract_day_constraints(FIRST, 2), {
            1: {"lodging_only": True}, 2: {"end_after_dinner": True},
        })
        self.assertIsNone(preferences.days)
        self.assertIsNone(preferences.party_size)
        self.assertIsNone(preferences.budget_amount)
        self.assertEqual((preferences.meal_per_person_min, preferences.meal_per_person_max), (50, 300))
        self.assertEqual((preferences.hotel_star_min, preferences.hotel_star_max), (4, 5))
        self.assertTrue(preferences.hotel_chain)
        self.assertEqual(preferences.activity_ratio, 0.7)
        self.assertIn("本地特色美食", preferences.food_preferences)

    async def test_model_cannot_copy_core_fields_from_history(self):
        stale = '{"action_hint":"refine","destination":"海南","days":1,"party_size":1,"budget_amount":30000}'
        history = [{"role": "user", "content": "海南2天，两人，预算1.5万"}]
        with patch.object(llm, "llm_ready", return_value=True), \
             patch.object(llm, "chat", new=AsyncMock(return_value=stale)):
            intent = await orchestrator.parse_intent("准确", history)
        self.assertIsNone(intent.destination)
        self.assertIsNone(intent.days)
        self.assertIsNone(intent.party_size)
        self.assertIsNone(intent.budget_amount)
        self.assertNotIn("days", intent.explicit_fields)
        self.assertTrue(planning_intake.is_confirmation("准确"))

    def test_natural_confirmation_and_read_only_questions(self):
        for text in ("准确", "对", "对，就是这样", "没问题", "可以", "确认需求"):
            with self.subTest(text=text):
                self.assertTrue(planning_intake.is_confirmation(text))
        for text in ("你咋一定要回复这个呢？", "不准确", "先别生成", "还有，你说话别按照固定写死的说啊"):
            with self.subTest(text=text):
                self.assertFalse(planning_intake.is_confirmation(text))

    def test_real_complaints_never_trigger_local_rebuild(self):
        for text in (COMPLAINT, "这咋第二天的都去掉了。。", "你不要按照关键词来做决策。你这数据都不对啊。而且你说话都是按照范式说，一点也不自然。一点也不好"):
            with self.subTest(text=text):
                decision = conversation_actions.classify(
                    text, Intent(wants_itinerary=True, action_hint="refine", interests=["自然风景"]), True, 2)
                self.assertEqual(decision.action, "chat")


class ScopeAndBudgetSafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({
            "name": "安全回归", "destination": "海南", "party_size": 2, "budget_amount": 15000,
            "day_windows": [{"day": day, "start": "09:00", "end": "20:00"} for day in (1, 2)],
        })

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_assembler_freezes_non_target_days_types_and_empty_slots(self):
        existing = []
        for title, kind, day, slot in (
            ("旧景点", "attraction", 1, 0), ("保留午餐", "meal", 1, 1),
            ("保留酒店", "hotel", 1, 4), ("第二天景点", "attraction", 2, 0),
            ("第二天午餐", "meal", 2, 1),
        ):
            existing.append(storage.create_card({
                "plan_id": self.plan.plan_id, "title": title, "type": kind, "city": "三亚",
                "day": day, "end_day": day + 1 if kind == "hotel" else None, "slot_index": slot,
                "lat": 18.2, "lng": 109.5, "source_urls": ["https://example.com/existing"],
                "interest_data": {"poi_id": "existing-" + title, "source": "fixture"},
            }))

        async def search(city, kind, **kwargs):
            return {"pois": [{
                "poi_id": "new-attraction", "title": "新游乐", "type": "attraction", "city": "三亚",
                "lat": 18.2, "lng": 109.5, "stay_minutes": 90, "facts": [], "tips": [],
                "source_urls": ["https://example.com/new"],
            }], "failures": []}

        async def route(*args):
            return {"distance_km": 1.0, "duration_min": 10, "source_urls": ["https://example.com/route"]}

        skeleton = planner.build_skeleton(2, self.plan.day_windows)
        with patch.object(assembler.searcher, "search_pois_result", new=AsyncMock(side_effect=search)), \
             patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=lambda rows: rows)), \
             patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.amap, "compute_route", new=AsyncMock(side_effect=route)):
            cards, _, report = await assembler.build_itinerary(
                self.plan.plan_id, skeleton, "海南", persist=False, details=True,
                base_stops=travel_bases.single_stop("三亚", 2), existing_cards=existing,
                target_types={"attraction"}, target_days={1}, target_card_ids={existing[0].card_id},
            )
        second_day = [card for card in cards if card.day == 2]
        self.assertEqual({card.title for card in second_day}, {"第二天景点", "第二天午餐"})
        self.assertIn("保留午餐", {card.title for card in cards})
        self.assertIn("保留酒店", {card.title for card in cards})
        self.assertNotIn("旧景点", {card.title for card in cards})
        source_ids = {row.get("_source_card_id") for row in report["rows"]}
        self.assertIn(existing[3].card_id, source_ids)
        self.assertIn(existing[4].card_id, source_ids)

    def test_date_and_type_scope_is_intersection_and_preservation_is_rechecked(self):
        day_one_hotel = storage.Card(card_id="h1", plan_id=self.plan.plan_id, title="一店", type="hotel", day=1)
        day_two_hotel = storage.Card(card_id="h2", plan_id=self.plan.plan_id, title="二店", type="hotel", day=2)
        day_two_meal = storage.Card(card_id="m2", plan_id=self.plan.plan_id, title="二餐", type="meal", day=2)
        self.assertTrue(conversation_actions.card_matches_scope(day_two_hotel, {"hotel"}, {2}))
        self.assertFalse(conversation_actions.card_matches_scope(day_one_hotel, {"hotel"}, {2}))
        self.assertFalse(conversation_actions.card_matches_scope(day_two_meal, {"hotel"}, {2}))
        scope = {
            "action": "repair", "target_types": ["hotel"], "target_days": [2], "days_before": 2,
            "preserve_cards": [{"card_id": "h1", "title": "一店"}, {"card_id": "m2", "title": "二餐"}],
        }
        reasons = itinerary_quality.scope_violations(self.plan, [
            {"card_id": "new", "title": "新酒店", "type": "hotel", "day": 2},
            {"card_id": "bad", "title": "越界餐饮", "type": "meal", "day": 1},
        ], scope)
        self.assertTrue(any("非目标卡片被移除" in reason for reason in reasons))
        self.assertTrue(any("不在本次修改范围" in reason for reason in reasons))
        shorter = self.plan.model_copy(update={"day_windows": self.plan.day_windows[:1]})
        self.assertTrue(any("不得改变总天数" in reason for reason in itinerary_quality.scope_violations(shorter, [], scope)))

    async def test_preferences_keep_confirmed_core_fields_and_do_not_persist_early(self):
        with patch.object(llm, "llm_ready", return_value=False):
            intent = await orchestrator.parse_intent(PREFERENCES, [])
        candidate = budgeting.save_requirements(self.plan, intent, PREFERENCES, persist=False)
        current = storage.get_plan(self.plan.plan_id)
        self.assertEqual(candidate.party_size, 2)
        self.assertEqual(candidate.budget_amount, 15000)
        self.assertEqual(len(candidate.day_windows), 2)
        self.assertEqual(candidate.quality_preferences["meal_per_person_min"], 50)
        self.assertEqual(candidate.quality_preferences["hotel_star_max"], 5)
        self.assertEqual(candidate.quality_preferences["activity_ratio"], 0.7)
        self.assertEqual(current.budget_amount, 15000)
        self.assertNotIn("meal_per_person_min", current.quality_preferences)
        description = budgeting.describe(candidate)
        self.assertNotIn("餐饮每人每餐控制", description)
        self.assertIn("每人每餐 ¥50～300", description)

    async def test_only_current_per_person_budget_can_be_multiplied(self):
        with patch.object(llm, "llm_ready", return_value=False):
            explicit = await orchestrator.parse_intent("人均预算1000元，两人", [])
        candidate = budgeting.save_requirements(self.plan, explicit, "人均预算1000元，两人", persist=False)
        self.assertEqual(candidate.budget_amount, 2000)
        self.plan.budget_amount = None
        self.plan.quality_preferences = {"per_person_budget": 1000, "budget_scope": "per_person"}
        with patch.object(llm, "llm_ready", return_value=False):
            later = await orchestrator.parse_intent("住连锁酒店", [])
        unchanged = budgeting.save_requirements(self.plan, later, "住连锁酒店", persist=False)
        self.assertIsNone(unchanged.budget_amount)


class PreferenceEvidenceTests(unittest.TestCase):
    def test_activity_ratio_and_hotel_evidence_affect_ranking(self):
        entertainment = {"title": "水上乐园", "interest_tags": {"entertainment": 1.0}}
        scenery = {"title": "自然风景区", "interest_tags": {"nature": 1.0}}
        requirements = {"activity_ratio": 0.7}
        self.assertGreater(
            travel_bases.activity_preference_score(entertainment, requirements),
            travel_bases.activity_preference_score(scenery, requirements),
        )
        matched = {"brand": "全季", "hotel_stars": [4]}
        unknown = {"brand": "全季", "hotel_stars": []}
        mismatched = {"brand": "未知", "hotel_stars": [2]}
        requirements = {"hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5}
        self.assertLess(
            travel_bases.lodging_preference_penalty(matched, requirements),
            travel_bases.lodging_preference_penalty(unknown, requirements),
        )
        self.assertGreater(
            travel_bases.lodging_preference_penalty(mismatched, requirements),
            travel_bases.lodging_preference_penalty(unknown, requirements),
        )

    def test_star_clue_comes_from_explicit_field_or_name_not_rating(self):
        poi = searcher._amap_to_poi({
            "id": "H1", "name": "某四星级酒店", "type": "住宿服务;宾馆酒店;四星级",
            "typecode": "100100", "location": "109.5,18.2", "cityname": "三亚市",
            "biz_ext": {"rating": "4.9"},
        }, "hotel")
        self.assertEqual(poi["hotel_stars"], [4])
        self.assertNotEqual(poi["hotel_stars"], [4, 9])
        self.assertTrue(any(fact["k"] == "星级线索" for fact in poi["facts"]))


class DinnerConstraintTests(unittest.TestCase):
    def test_lodging_alias_and_dinner_return_shape_and_quality(self):
        windows = planning_rules.apply_day_constraints(
            [{"day": 1, "start": "09:00", "end": "20:00"}, {"day": 2, "start": "09:00", "end": "20:00"}],
            FIRST, 2,
        )
        skeleton = planner.build_skeleton(2, windows)
        first = [slot for slot in skeleton.slots if slot.day == 1]
        second = [slot for slot in skeleton.slots if slot.day == 2]
        self.assertEqual([slot.slot_type for slot in first], ["hotel"])
        self.assertEqual([slot.slot_type for slot in second], ["attraction", "meal", "attraction", "meal"])
        plan = storage.Plan(name="约束", day_windows=windows)
        cards = [
            storage.Card(plan_id="p", title=slot.slot_type, type=slot.slot_type, day=slot.day,
                         end_day=slot.day + 1 if slot.slot_type == "hotel" else None, slot_index=slot.slot_index)
            for slot in skeleton.slots
        ]
        self.assertEqual(itinerary_quality.constraint_violations(plan, cards), [])


class FullConversationReplayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "海南完整对话", "destination": "海南"})
        self.conv = storage.create_conversation(self.plan.plan_id)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_ten_real_messages_and_bad_eight_to_one_preview(self):
        pool = {"attraction": [], "meal": [], "hotel": []}
        for kind, count in (("attraction", 3), ("meal", 3), ("hotel", 1)):
            for index in range(count):
                title = ("水上乐园" if index == 0 else "自然风景" if kind == "attraction" else "本地菜") + str(index)
                if kind == "hotel":
                    title = "全季酒店"
                pool[kind].append({
                    "poi_id": f"{kind}-{index}", "cid": f"{kind[0].upper()}{index}", "title": title,
                    "type": kind, "city": "三亚", "typecode": "100100" if kind == "hotel" else "110000",
                    "lat": 18.2 + index * 0.0001, "lng": 109.5 + index * 0.0001,
                    "stay_minutes": 90, "facts": [], "tips": [], "source_urls": ["https://example.com/poi"],
                    "brand": "全季" if kind == "hotel" else None, "hotel_stars": [4] if kind == "hotel" else [],
                })

        async def gather(destination, skeleton, **kwargs):
            return {"candidates": pool, "meta": {
                "destination": destination, "targets": {}, "counts": {key: len(value) for key, value in pool.items()},
                "queries": {}, "slots": {}, "failures": [],
            }}

        async def schedule(*args, **kwargs):
            return {"selection": {}, "meta": {"source": "fallback", "from_model": 0, "dropped": 0}}

        async def route(*args):
            return {"distance_km": 1.0, "duration_min": 10, "source_urls": ["https://example.com/route"]}

        async def enrich(rows):
            for row in rows:
                row["interest_tags"] = {"entertainment": 1.0} if "水上" in row["title"] else {"nature": 1.0}
            return rows

        actions = []
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False), \
             patch.object(orchestrator.intake_semantics, "analyze", new=legacy_semantic), \
             patch.object(orchestrator.candidates, "gather", new=AsyncMock(side_effect=gather)) as gathered, \
             patch.object(orchestrator.scheduler, "schedule", new=AsyncMock(side_effect=schedule)), \
             patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=enrich)), \
             patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.amap, "compute_route", new=AsyncMock(side_effect=route)):
            for index, text in enumerate(REAL_MESSAGES):
                before_canvas = storage.get_canvas(self.plan.plan_id)
                events = [event async for event in orchestrator.handle_message(self.plan, self.conv, text)]
                action = next(event["data"]["action"] for event in events if event["event"] == "meta")
                actions.append(action)
                if index < 2:
                    self.assertFalse(any(event["event"] in {"cards", "preview", "canvas"} for event in events))
                    self.assertEqual(storage.list_cards(self.plan.plan_id), [])
                if index in {6, 7, 9}:
                    self.assertEqual(storage.get_canvas(self.plan.plan_id), before_canvas)
            self.assertEqual(gathered.await_count, 1)

        self.assertEqual(actions, [
            "intake", "intake", "generate", "chat", "chat", "chat", "chat", "chat", "adjust_budget", "chat",
        ])
        saved = storage.get_plan(self.plan.plan_id)
        cards = storage.list_cards(self.plan.plan_id)
        self.assertEqual(len(saved.day_windows), 2)
        self.assertEqual(saved.party_size, 2)
        self.assertEqual(saved.budget_amount, 15000)
        self.assertEqual(len(cards), 5)
        self.assertEqual([card.type for card in cards if card.day == 1], ["hotel"])
        self.assertEqual([card.type for card in cards if card.day == 2], ["attraction", "meal", "attraction", "meal"])
        self.assertEqual(saved.quality_preferences["meal_per_person_max"], 300)
        self.assertEqual(saved.quality_preferences["hotel_star_min"], 4)
        self.assertEqual(saved.quality_preferences["activity_ratio"], 0.7)

        current_canvas = storage.get_canvas(self.plan.plan_id)
        preserved = [card for card in cards if card.day == 2]
        hotel = next(card for card in cards if card.type == "hotel")
        raw_hotel = {**orchestrator._card_out(hotel), "interest_data": {"poi_id": "hotel-0"}, "source_card_id": hotel.card_id}
        bad_preview = {
            "base": modifications.signature(current_canvas),
            "plan_base": itinerary_versions.plan_signature(saved),
            "plan_patch": {"party_size": 1, "budget_amount": 30000, "day_windows": saved.day_windows[:1]},
            "scope": {
                "action": "refine", "target_types": ["attraction"], "target_days": [], "days_before": 2,
                "preserve_cards": [{"card_id": card.card_id, "title": card.title} for card in preserved],
            },
            "cards": [raw_hotel], "routes": [], "search_failures": [],
        }
        bad_message = storage.add_message(self.conv.conversation_id, "assistant", {
            "text": "错误 5→1 预览", "version": 2, "itinerary_preview": bad_preview,
        })
        with self.assertRaisesRegex(ValueError, "质量检查"):
            itinerary_versions.apply(self.plan.plan_id, bad_message.message_id)
        self.assertEqual(storage.get_canvas(self.plan.plan_id), current_canvas)
        self.assertEqual(storage.get_plan(self.plan.plan_id).party_size, 2)
        self.assertEqual(storage.get_plan(self.plan.plan_id).budget_amount, 15000)


class LegacyRestoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        windows = planning_rules.apply_day_constraints(
            [{"day": 1, "start": "09:00", "end": "20:00"}, {"day": 2, "start": "09:00", "end": "20:00"}],
            FIRST, 2,
        )
        self.plan = storage.create_plan({
            "name": "海南恢复回归", "destination": "海南", "party_size": 1, "budget_amount": 30000,
            "day_windows": windows[:1], "budget_policy": budgeting.allocation(30000, 1, 1),
        })
        self.conv = storage.create_conversation(self.plan.plan_id)
        intent = Intent.model_validate({**orchestrator._regex_intent(FIRST), "party_size": 2})
        storage.save_intake_state(self.conv.conversation_id, {
            "status": "confirmed", "intent": intent.model_dump(), "user_texts": [FIRST, "两人"],
        })
        storage.add_message(self.conv.conversation_id, "user", FIRST)
        storage.add_message(self.conv.conversation_id, "user", "两人")
        self.original_cards = []
        for title, kind, day, slot in (
            ("首日酒店", "hotel", 1, 0),
            ("第二天上午", "attraction", 2, 0), ("第二天午餐", "meal", 2, 1),
            ("第二天下午", "attraction", 2, 2), ("第二天晚餐", "meal", 2, 3),
        ):
            card = storage.create_card({
                "plan_id": self.plan.plan_id, "title": title, "type": kind, "city": "三亚",
                "day": day, "end_day": 2 if kind == "hotel" else None, "slot_index": slot,
                "source_urls": ["https://example.com/" + title],
                "interest_data": {"poi_id": "poi-" + title, "source": "fixture"},
            })
            self.original_cards.append(card)
        self.previous_canvas = {
            "nodes": [
                {"node_id": f"n{index}", "card_id": card.card_id, "x": 40, "y": index * 300,
                 "children_expanded": False}
                for index, card in enumerate(self.original_cards)
            ],
            "edges": [],
        }
        self.original_routes = []
        for index in range(1, 4):
            route = storage.create_route({
                "plan_id": self.plan.plan_id,
                "from_card_id": self.original_cards[index].card_id,
                "to_card_id": self.original_cards[index + 1].card_id,
                "mode": "walk", "distance_km": 1.0, "duration_min": 10,
                "source_urls": ["https://example.com/route"],
            })
            self.original_routes.append(route)
            self.previous_canvas["edges"].append({
                "edge_id": f"e{index}", "from_node_id": f"n{index}", "to_node_id": f"n{index + 1}",
                "route_id": route.route_id,
            })
        storage.save_canvas(self.plan.plan_id, self.previous_canvas["nodes"][:1], [])
        for card in self.original_cards[1:]:
            storage.update_card(card.card_id, {"status": "archived"})
        self.bad_version = storage.add_message(self.conv.conversation_id, "assistant", {
            "text": "错误局部重建", "action": "refine", "version": 2, "applied": True,
            "card_ids": [self.original_cards[0].card_id], "route_ids": [],
            "previous_canvas": self.previous_canvas,
        })

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_legacy_restore_recovers_second_day_and_confirmed_fields(self):
        before = storage.get_canvas(self.plan.plan_id)
        message, preview = itinerary_versions.propose_restore(
            self.plan.plan_id, self.bad_version.message_id, target_days=(2,))
        self.assertTrue(preview["quality"]["can_apply"], preview["quality"]["reasons"])
        self.assertEqual(len(preview["cards"]), 5)
        self.assertEqual(len([card for card in preview["cards"] if card["day"] == 2]), 4)
        self.assertEqual(preview["plan_patch"]["party_size"], 2)
        self.assertEqual(preview["plan_patch"]["budget_amount"], 15000)
        self.assertEqual(len(preview["plan_patch"]["day_windows"]), 2)
        self.assertEqual(storage.get_canvas(self.plan.plan_id), before)
        self.assertEqual(storage.get_plan(self.plan.plan_id).party_size, 1)
        with patch.object(orchestrator.retriever, "index"):
            result = itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertEqual(len(result["canvas"]["nodes"]), 5)
        restored = storage.get_plan(self.plan.plan_id)
        self.assertEqual(restored.party_size, 2)
        self.assertEqual(restored.budget_amount, 15000)
        self.assertEqual(len(restored.day_windows), 2)
        self.assertTrue(restored.day_windows[1]["end_after_dinner"])
        self.assertEqual(len([card for card in storage.list_cards(self.plan.plan_id) if card.day == 2]), 4)
        saved_message = itinerary_versions.get_message(self.plan.plan_id, message.message_id)
        self.assertIn("previous_plan", saved_message.content)

    async def test_explicit_restore_chat_creates_only_preview(self):
        before = storage.get_canvas(self.plan.plan_id)
        intent = Intent(action_hint="restore", wants_itinerary=True)
        with patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=intent)), \
             patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, "恢复第二天")]
        self.assertTrue(any(event["event"] == "preview" for event in events))
        self.assertEqual(storage.get_canvas(self.plan.plan_id), before)
        self.assertEqual(storage.latest_action(self.plan.plan_id).details["action"], "restore")


if __name__ == "__main__":
    unittest.main()
