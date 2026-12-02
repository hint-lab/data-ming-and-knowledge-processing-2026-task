import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, candidates, conversation_actions, deepseek_decisions,
    intake_semantics, inspiration_storage, interests, itinerary_quality, orchestrator, preferences, scheduler,
    storage, travel_bases,
)
from server.deepseek_decisions import FeedbackAnalysis
from server.intake_semantics import IntakeAnalysis
from server.schemas import Intent, Skeleton, Slot


FIRST = "去海南玩，2天，第一天只晚上住宿，第2天晚饭后返程。预算1万"
SECOND = "情侣2人。每人每餐50~300元，想吃的类型你应该列出类型让我选而不是让我自己想。住宿每天300~2000预算，要连锁大牌、或四星级、五星级酒店"
THIRD = "玩法按照你说的"
FOURTH = "餐饮选海鲜和本地特色"
COMPLAINT = "你这酒店靠谱吗？而且我喜欢玩的，你居然给我推荐博物馆和公园"


def make_intent(updates):
    return Intent.model_validate({**updates, "explicit_fields": list(updates)})


def make_poi(title, kind, cid, **extra):
    poi = {
        "poi_id": cid, "cid": cid, "title": title, "type": kind, "city": "海口",
        "poi_type": "住宿服务;宾馆酒店" if kind == "hotel" else "风景名胜",
        "typecode": "100100" if kind == "hotel" else "110000",
        "lat": 20.0, "lng": 110.3, "stay_minutes": 60,
        "facts": [], "tips": [], "source_urls": ["https://example.com/poi"],
    }
    poi.update(extra)
    return poi


class IsolatedStorage:
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        SQLModel.metadata.create_all(storage.engine)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original


class IntakeChoiceTests(IsolatedStorage, unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_marks_field_delegation_and_pending_food_choice(self):
        payload = {
            "updates": {"activity_ratio": 0.7, "activity_ratio_source": "explicit"},
            "evidence": {
                "activity_ratio": "玩法按照你说的", "activity_ratio_source": "玩法按照你说的",
            },
            "budget_candidates": [], "confirmation": "accept_defaults",
            "confirmation_scope": "field", "default_fields": ["activity_ratio"],
            "pending_choices": [{
                "field": "food_preferences", "options": ["本地特色", "海鲜"],
                "question": "餐饮类型想选哪些？",
            }],
        }
        with patch.object(intake_semantics.llm, "llm_ready", return_value=True), \
             patch.object(intake_semantics.llm, "chat", new=AsyncMock(return_value=json.dumps(payload, ensure_ascii=False))):
            result = await intake_semantics.analyze(THIRD, {})
        self.assertEqual(result.confirmation_scope, "field")
        self.assertEqual(result.default_fields, ["activity_ratio"])
        self.assertEqual(result.intent.activity_ratio_source, "assistant_default")
        self.assertEqual(result.pending_choices[0]["field"], "food_preferences")

    async def test_play_delegation_does_not_generate_before_food_selection(self):
        self.plan = storage.create_plan({"name": "海南选择确认", "destination": "海南"})
        self.conv = storage.create_conversation(self.plan.plan_id)
        food_choice = [{
            "field": "food_preferences", "options": ["本地特色", "海鲜", "火锅"],
            "question": "餐饮类型想选哪些？也可以说由你推荐。",
        }]
        analyses = [
            IntakeAnalysis(
                make_intent({"destination": "海南", "days": 2, "notes": "第一天只晚上住宿，第2天晚饭后返程"}),
                budget_candidates=[{"amount": 10000, "scope": "total", "relation": "new", "evidence": "预算1万"}],
            ),
            IntakeAnalysis(make_intent({
                "party_size": 2, "meal_per_person_min": 50, "meal_per_person_max": 300,
                "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5,
                "hotel_per_night_min": 300, "hotel_per_night_max": 2000,
            }), pending_choices=food_choice),
            IntakeAnalysis(
                make_intent({"activity_ratio": 0.7, "activity_ratio_source": "explicit"}),
                confirmation="accept_defaults", confirmation_scope="field",
                default_fields=["activity_ratio"], pending_choices=food_choice,
            ),
            IntakeAnalysis(
                make_intent({"food_preferences": ["海鲜", "本地特色美食"]}),
                pending_choices=[],
            ),
        ]
        build = AsyncMock()
        with patch.object(orchestrator.intake_semantics, "analyze", new=AsyncMock(side_effect=analyses)), \
             patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False), \
             patch.object(orchestrator.assembler, "build_itinerary", new=build):
            for text in (FIRST, SECOND, THIRD):
                events = [event async for event in orchestrator.handle_message(self.plan, self.conv, text)]
                self.conv = storage.get_conversation(self.conv.conversation_id)
                self.assertEqual(events[0]["data"]["action"], "intake")
                last_assistant_id = next(
                    event["data"]["message_id"] for event in events if event["event"] == "done"
                )
            state = self.conv.intake_state
            self.assertEqual(state["intent"]["activity_ratio_source"], "assistant_default")
            self.assertEqual(state["field_sources"]["activity_ratio"]["source"], "assistant_default")
            self.assertEqual(state["pending_choices"][0]["field"], "food_preferences")
            latest = next(
                message for message in storage.list_messages(self.conv.conversation_id)
                if message.message_id == last_assistant_id
            ).content
            self.assertFalse(latest["intake_can_generate"])
            self.assertIn("餐饮类型想选哪些", latest["text"])
            self.assertIn("完成后才能确认生成", latest["text"])
            self.assertEqual(storage.list_cards(self.plan.plan_id), [])
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, FOURTH)]
        last_assistant_id = next(event["data"]["message_id"] for event in events if event["event"] == "done")
        latest = next(
            message for message in storage.list_messages(self.conv.conversation_id)
            if message.message_id == last_assistant_id
        ).content
        self.assertTrue(latest["intake_can_generate"])
        self.assertEqual(events[0]["data"]["action"], "intake")
        self.assertEqual(storage.get_conversation(self.conv.conversation_id).intake_state["pending_choices"], [])
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])
        build.assert_not_awaited()


class CandidatePreferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_query_plan_includes_model_and_safe_fallback(self):
        requirements = {"activity_ratio": 0.7, "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5}
        model = AsyncMock(return_value={
            "attraction": ["游乐园", "水上乐园"], "meal": ["海鲜"], "hotel": ["连锁酒店", "四星级酒店"],
        })
        with patch.object(candidates.searcher, "MOCK_MODE", False), \
             patch.object(candidates.deepseek_decisions, "search_queries", new=model):
            plan, source = await candidates.query_plan("海南", {"attraction": 8}, requirements, [], [])
        self.assertEqual(source, "deepseek")
        self.assertIn("景点", plan["attraction"])
        self.assertIn("游乐园", plan["attraction"])
        self.assertIn("主题乐园", plan["attraction"])
        self.assertIn("四星级酒店", plan["hotel"])
        self.assertTrue(any("四星" in query and "五星" in query for query in plan["hotel"]))

    async def test_missing_meal_tries_generic_and_preference_queries(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45"),
        ])
        anchor = make_poi("三亚千古情", "attraction", "A01", city="三亚")
        nearby = AsyncMock(return_value={"pois": [], "failures": []})
        with patch.object(candidates.searcher, "search_meals_around", new=nearby):
            result = await candidates.extend_missing_meals(
                skeleton, [{"day": 1, "type": "meal", "slot_index": 1, "start": "11:30"}],
                [dict(anchor, day=1, slot_index=0)], {"attraction": [], "meal": [], "hotel": []},
                base_stops=[{"city": "三亚", "start_day": 1, "end_day": 1}],
                preference_queries=["三亚 海鲜餐厅", "三亚 海南菜"],
            )
        self.assertEqual(result["added"], 0)
        self.assertEqual(nearby.await_count, 3)
        self.assertEqual([call.kwargs["hint"] for call in nearby.await_args_list], ["", "海鲜餐厅", "海南菜"])

    def test_live_show_counts_as_entertainment(self):
        self.assertIn("entertainment", interests.text_tags("三亚千古情实景演出"))

    def test_hotel_or_rule_and_unknown_suggestion_rejection(self):
        requirements = {"hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5}
        unknown = make_poi("普通宾馆", "hotel", "H01")
        chain = make_poi("全季酒店", "hotel", "H02", brand="全季")
        starred = make_poi("凯威大酒店", "hotel", "H03", poi_type="住宿服务;四星级宾馆")
        self.assertEqual(travel_bases.lodging_requirement_status(chain, requirements), "match")
        self.assertEqual(travel_bases.lodging_requirement_status(starred, requirements), "match")
        self.assertEqual(travel_bases.lodging_requirement_status(unknown, requirements), "unknown")
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="hotel", start="19:30", end="20:00")])
        selected, missing = assembler._select_slots(
            skeleton, {"attraction": [], "meal": [], "hotel": [unknown, chain]}, requirements,
            preferred_by_slot={(1, 0): unknown},
        )
        self.assertEqual(selected[0][1]["cid"], "H02")
        self.assertEqual(missing, [])
        selected, missing = assembler._select_slots(
            skeleton, {"attraction": [], "meal": [], "hotel": [unknown]}, requirements,
        )
        self.assertIsNone(selected[0][1])
        self.assertEqual(len(missing), 1)

    def test_missing_attraction_does_not_break_meal_coverage(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45"),
        ])
        seafood = make_poi("林姐香味海鲜", "meal", "M01", poi_type="餐饮服务;海鲜酒楼")
        selected, _ = assembler._select_slots(
            skeleton, {"attraction": [], "meal": [seafood], "hotel": []},
            {"food_preferences": ["海鲜", "本地特色"]},
        )
        self.assertIsNone(selected[0][1])
        self.assertEqual(selected[1][1]["title"], "林姐香味海鲜")

    def test_meal_preferences_must_be_covered_before_final_slot(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="meal", start="11:30", end="12:45"),
            Slot(day=1, slot_index=1, slot_type="meal", start="17:30", end="18:45"),
        ])
        seafood = make_poi("林姐香味海鲜", "meal", "M01", poi_type="餐饮服务;海鲜酒楼")
        seafood_two = make_poi("小海豚海鲜", "meal", "M02", poi_type="餐饮服务;海鲜酒楼")
        local = make_poi("年年乐琼菜老味坊", "meal", "M03", poi_type="餐饮服务;中餐厅")
        requirements = {"food_preferences": ["海鲜", "本地特色"]}
        selected, _ = assembler._select_slots(
            skeleton, {"attraction": [], "meal": [seafood, seafood_two, local], "hotel": []}, requirements,
            preferred_by_slot={(1, 0): seafood, (1, 1): seafood_two},
        )
        self.assertEqual(selected[0][1]["title"], "林姐香味海鲜")
        self.assertEqual(selected[1][1]["title"], "年年乐琼菜老味坊")
        plan = SimpleNamespace(quality_preferences=requirements)
        self.assertTrue(any("本地特色" in reason for reason in itinerary_quality.preference_violations(
            plan, [SimpleNamespace(**seafood), SimpleNamespace(**seafood_two)],
        )))
        self.assertEqual(itinerary_quality.preference_violations(
            plan, [SimpleNamespace(**seafood), SimpleNamespace(**local)],
        ), [])

    def test_model_cannot_fill_all_scenic_slots_when_entertainment_exists(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="attraction", start="13:30", end="16:30"),
        ])
        museum = make_poi("海南省博物馆", "attraction", "A01")
        park = make_poi("万绿园", "attraction", "A02")
        water = make_poi("亚特兰蒂斯水世界", "attraction", "A03")
        selected, _ = assembler._select_slots(
            skeleton, {"attraction": [museum, park, water], "meal": [], "hotel": []},
            {"activity_ratio": 0.7},
            preferred_by_slot={(1, 0): museum, (1, 1): park},
        )
        self.assertEqual(selected[0][1]["title"], "亚特兰蒂斯水世界")
        self.assertEqual(selected[1][1]["title"], "万绿园")

    def test_quality_rejects_unknown_hotel_and_activity_inversion(self):
        requirements = {
            "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5, "activity_ratio": 0.7,
        }
        plan = SimpleNamespace(quality_preferences=requirements)
        unknown = SimpleNamespace(title="普通宾馆", type="hotel", subtitle="", facts=[])
        museum = SimpleNamespace(title="海南省博物馆", type="attraction", subtitle="博物馆", facts=[])
        park = SimpleNamespace(title="万绿园", type="attraction", subtitle="公园", facts=[])
        reasons = itinerary_quality.preference_violations(plan, [unknown, museum, park])
        self.assertEqual(len(reasons), 2)
        self.assertTrue(any("未核验" in reason for reason in reasons))
        self.assertTrue(any("没有任何游乐" in reason for reason in reasons))
        chain = SimpleNamespace(
            title="全季酒店", type="hotel", subtitle="",
            facts=[{"k": "品牌线索", "v": "全季（待核实）"}],
        )
        water = SimpleNamespace(title="水上乐园", type="attraction", subtitle="游乐场", facts=[])
        self.assertEqual(itinerary_quality.preference_violations(plan, [chain, water]), [])

    def test_scheduler_receives_full_preferences_and_candidate_clues(self):
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="hotel", start="19:30", end="20:00")])
        hotel = make_poi("全季酒店", "hotel", "H01", brand="全季", hotel_stars=[4])
        prompt = scheduler._prompt(skeleton, {"attraction": [], "meal": [], "hotel": [hotel]}, {
            "destination": "海南", "days": 1,
            "requirements": {"hotel_chain": True, "hotel_star_min": 4, "activity_ratio": 0.7},
        })
        self.assertIn("完整住宿、餐饮和玩法偏好", prompt)
        self.assertIn("activity_ratio", prompt)
        self.assertIn("品牌线索:全季", prompt)
        self.assertIn("连锁品牌或四/五星是或关系", prompt)

    async def test_deepseek_base_choice_must_be_from_real_pool(self):
        pool = {
            "attraction": [
                make_poi("海口水上乐园", "attraction", "A01", city="海口"),
                make_poi("澄迈湿地公园", "attraction", "A02", city="澄迈"),
            ],
            "meal": [make_poi("海口海鲜餐厅", "meal", "M01", city="海口")],
            "hotel": [make_poi("海口全季酒店", "hotel", "H01", city="海口", brand="全季")],
        }
        answer = json.dumps({"city": "海口", "reason": "餐饮和住宿覆盖更完整"}, ensure_ascii=False)
        with patch.object(deepseek_decisions.llm, "llm_ready", return_value=True), \
             patch.object(deepseek_decisions.llm, "chat", new=AsyncMock(return_value=answer)):
            stops = await deepseek_decisions.choose_base("海南", pool, 2, {"activity_ratio": 0.7}, ["游乐园"])
        self.assertEqual(stops, [{"city": "海口", "start_day": 1, "end_day": 2}])

    async def test_deepseek_review_only_adds_violations(self):
        answer = {
            "pass": False,
            "violations": [{"code": "activity_preference", "message": "两张景点都不是游乐体验"}],
            "search_queries": {"attraction": ["游乐园"], "hotel": []}, "summary": "需补搜",
        }
        plan = SimpleNamespace(quality_preferences={"activity_ratio": 0.7})
        card = SimpleNamespace(title="博物馆", type="attraction", day=2, subtitle="", facts=[])
        with patch.object(deepseek_decisions.llm, "llm_ready", return_value=True), \
             patch.object(deepseek_decisions.llm, "chat", new=AsyncMock(return_value=json.dumps(answer, ensure_ascii=False))):
            quality = await deepseek_decisions.review_itinerary(
                plan, [card], {"can_apply": False, "reasons": ["代码硬约束"]},
            )
        self.assertFalse(quality["can_apply"])
        self.assertIn("代码硬约束", quality["reasons"])
        self.assertTrue(any("DeepSeek 偏好复核" in reason for reason in quality["reasons"]))
        self.assertEqual(quality["preference_queries"]["attraction"], ["游乐园"])
        self.assertEqual(quality["deepseek_review"]["status"], "completed")

    async def test_review_cannot_reject_verified_hotel_or_soft_activity_preference(self):
        answer = {
            "pass": False,
            "violations": [
                {"code": "hotel_preference", "message": "五星级仍待核实"},
                {"code": "activity_preference", "message": "游乐占比不足"},
                {"code": "meal_preference", "message": "本地特色证据不足"},
            ],
            "search_queries": {"attraction": ["游乐园"], "hotel": ["五星级酒店"]},
        }
        plan = SimpleNamespace(quality_preferences={
            "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5, "activity_ratio": 0.7,
            "food_preferences": ["本地特色"],
        })
        cards = [
            SimpleNamespace(
                title="三亚黎客国际酒店", type="hotel", day=1, subtitle="住宿服务;五星级宾馆",
                facts=[{"k": "高德分类", "v": "住宿服务;五星级宾馆"}],
            ),
            SimpleNamespace(title="三亚千古情", type="attraction", day=2, subtitle="实景演出", facts=[]),
            SimpleNamespace(title="年年乐琼菜", type="meal", day=2, subtitle="中餐厅", facts=[]),
        ]
        with patch.object(deepseek_decisions.llm, "llm_ready", return_value=True), \
             patch.object(deepseek_decisions.llm, "chat", new=AsyncMock(return_value=json.dumps(answer, ensure_ascii=False))):
            quality = await deepseek_decisions.review_itinerary(plan, cards, {"can_apply": True, "reasons": []})
        self.assertTrue(quality["can_apply"])
        self.assertEqual(quality["reasons"], [])
        self.assertEqual(quality["deepseek_review"]["ignored_contradictory_violations"], 3)
        self.assertTrue(quality["deepseek_review"]["model_pass"])


class FeedbackTests(IsolatedStorage, unittest.IsolatedAsyncioTestCase):
    async def test_complaint_removes_negative_interests_and_preserves_canvas(self):
        self.plan = storage.create_plan({
            "name": "海南负反馈", "destination": "海南",
            "quality_preferences": {"interests": ["历史文化"]},
        })
        self.conv = storage.create_conversation(self.plan.plan_id)
        card = storage.create_itinerary_card({
            "plan_id": self.plan.plan_id, "type": "attraction", "title": "海南省博物馆",
            "day": 2, "slot_index": 0, "facts": [], "tips": [], "source_urls": [],
        })
        storage.save_canvas(self.plan.plan_id, [{
            "node_id": "node-1", "card_id": card.card_id, "x": 0, "y": 0,
            "stay_minutes_override": None,
        }], [])
        before = storage.get_canvas(self.plan.plan_id)
        bad_intent = Intent.model_validate({
            "action_hint": "chat", "interests": ["历史文化"], "explicit_fields": ["interests"],
        })
        feedback = FeedbackAnalysis(
            available=True, read_only=True, action_hint="chat",
            interest_updates=[
                {"label": "历史文化", "direction": -1, "evidence": "博物馆"},
                {"label": "自然风景", "direction": -1, "evidence": "公园"},
                {"label": "游乐体验", "direction": 1, "evidence": "我喜欢玩的"},
            ],
            preference_feedback=[
                {"tag": "history", "direction": -1, "evidence": "居然给我推荐博物馆和公园"},
                {"tag": "entertainment", "direction": 1, "evidence": "我喜欢玩的"},
            ],
            response_focus="承认酒店未核验，并提供局部替换预览入口",
        )
        with patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=bad_intent)), \
             patch.object(orchestrator.deepseek_decisions, "analyze_feedback", new=AsyncMock(return_value=feedback)), \
             patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False):
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, COMPLAINT)]
        self.assertEqual(events[0]["data"]["action"], "chat")
        saved = storage.get_plan(self.plan.plan_id)
        self.assertNotIn("历史文化", saved.quality_preferences["interests"])
        self.assertIn("游乐体验", saved.quality_preferences["interests"])
        self.assertIn("历史文化", saved.quality_preferences["negative_interests"])
        self.assertIn("自然风景", saved.quality_preferences["negative_interests"])
        self.assertEqual(storage.get_canvas(self.plan.plan_id), before)
        profile = preferences.profile(self.plan.plan_id)["dimensions"]
        self.assertLess(profile["history"]["weight"], 0)
        self.assertGreater(profile["entertainment"]["weight"], 0)

    def test_complaint_is_read_only_even_with_positive_interest_hallucination(self):
        intent = Intent.model_validate({
            "action_hint": "chat", "interests": ["历史文化"], "explicit_fields": ["interests"],
        })
        decision = conversation_actions.classify(COMPLAINT, intent, True, 2)
        self.assertEqual(decision.action, "chat")
        self.assertNotEqual(decision.action, "adjust_budget")

    async def test_deepseek_feedback_requires_current_evidence(self):
        answer = {
            "read_only": True, "action_hint": "chat",
            "interest_updates": [
                {"label": "历史文化", "direction": 1, "evidence": "博物馆"},
                {"label": "游乐体验", "direction": 1, "evidence": "我喜欢玩的"},
                {"label": "自然风景", "direction": -1, "evidence": "历史里的公园"},
            ],
            "preference_feedback": [], "response_focus": "先解释",
        }
        with patch.object(deepseek_decisions.llm, "llm_ready", return_value=True), \
             patch.object(deepseek_decisions.llm, "chat", new=AsyncMock(return_value=json.dumps(answer, ensure_ascii=False))):
            result = await deepseek_decisions.analyze_feedback(COMPLAINT, [], [])
        self.assertTrue(result.available)
        self.assertEqual(result.interest_updates, [{
            "label": "游乐体验", "direction": 1, "evidence": "我喜欢玩的",
        }])
        self.assertEqual(len(result.interest_updates), 1)


if __name__ == "__main__":
    unittest.main()
