import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import (
    assembler, budgeting, candidates, inspiration_storage, itinerary_quality, itinerary_versions, modifications, orchestrator,
    planner, planning_intake, planning_rules, searcher, storage, travel_bases,
)
from server.schemas import Intent
from server.schemas import Skeleton, Slot
from tests.semantic_fixtures import legacy_semantic


ORIGINAL_REQUEST = "去海南玩，4天，第一天只住宿，第四天午饭后返程。预算1.5万"


class IntakeContractTests(unittest.TestCase):
    def test_original_request_is_structured_without_inventing_party(self):
        intent = orchestrator._regex_intent(ORIGINAL_REQUEST)
        self.assertEqual(intent["destination"], "海南")
        self.assertEqual(intent["days"], 4)
        self.assertEqual(intent["budget_amount"], 15000)
        self.assertIsNone(intent["party_size"])
        self.assertIsNone(intent["travel_mates"])
        constraints = planning_rules.extract_day_constraints(ORIGINAL_REQUEST, 4)
        self.assertEqual(constraints, {
            1: {"lodging_only": True},
            4: {"end_after_lunch": True},
        })
        merged = planning_intake.merge_intent({}, Intent.model_validate(intent), storage.Plan(name=" fixture "))
        reply = planning_intake.reply(merged, {"user_texts": [ORIGINAL_REQUEST]})
        self.assertIn("人数：未知", reply)
        self.assertIn("第1天只住宿", reply)
        self.assertIn("第4天午饭后返程", reply)
        self.assertIn("几位出行", reply)
        self.assertFalse(planning_intake.is_confirmation("先不要生成"))
        self.assertTrue(planning_intake.is_confirmation("按默认生成"))

    def test_unknown_party_budget_does_not_assume_one_person_or_couple(self):
        policy = budgeting.allocation(15000, 4, None)
        self.assertIsNone(policy["party_size"])
        self.assertIsNone(policy["rooms_assumed"])
        self.assertIsNone(policy["hotel_per_room_night"])
        self.assertIsNone(policy["meal_per_person"])
        self.assertEqual(policy["estimate_status"], "party_unknown")
        self.assertEqual(sum(policy["categories"].values()), 15000)
        plan = storage.Plan(
            name="未知人数", budget_amount=15000, party_size=None, travel_mates=None,
            budget_policy=policy,
            day_windows=[{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 5)],
        )
        text = budgeting.describe(plan, [storage.Card(plan_id="p", title="酒店", type="hotel", price_level="中档")])
        self.assertIn("人数未知", text)
        self.assertIn("暂不计算", text)
        self.assertNotIn("按 1 人", text)
        self.assertNotIn("1 间房", text)

    def test_constrained_skeleton_has_only_lodging_first_and_lunch_last(self):
        windows = planning_rules.apply_day_constraints(
            [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 5)],
            ORIGINAL_REQUEST,
        )
        skeleton = planner.build_skeleton(4, windows)
        self.assertEqual([(slot.slot_type, slot.slot_index) for slot in skeleton.slots if slot.day == 1], [("hotel", 0)])
        self.assertEqual([(slot.slot_type, slot.slot_index) for slot in skeleton.slots if slot.day == 4],
                         [("attraction", 0), ("meal", 1)])
        self.assertEqual(sum(slot.slot_type == "hotel" for slot in skeleton.slots), 3)

    def test_lodging_facilities_are_rejected_at_search_and_assembly(self):
        for title in ("天域度假酒店二区大堂", "某酒店前台", "某酒店接待中心", "某酒店礼宾部"):
            with self.subTest(title=title):
                poi = {"poi_id": title, "title": title, "typecode": "100100"}
                self.assertTrue(travel_bases.lodging_excluded(poi, {}))
                self.assertFalse(searcher.suitable_poi(poi, "hotel"))
        self.assertFalse(travel_bases.lodging_excluded({"title": "天域度假酒店二区"}, {}))


class MealSelectionTests(unittest.TestCase):
    def skeleton(self):
        return Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45"),
            Slot(day=1, slot_index=2, slot_type="attraction", start="13:30", end="16:30"),
            Slot(day=1, slot_index=3, slot_type="meal", start="17:30", end="18:45"),
            Slot(day=1, slot_index=4, slot_type="hotel", start="19:30", end="20:00"),
        ])

    def poi(self, poi_id, kind, lat, lng, district=""):
        return {
            "poi_id": poi_id, "title": poi_id, "type": kind, "lat": lat, "lng": lng,
            "district": district, "city": "海南",
        }

    def test_lunch_and_dinner_use_their_own_activity_anchor_and_district(self):
        pool = {
            "attraction": [
                self.poi("morning", "attraction", 30.0, 120.0, "上午商圈"),
                self.poi("afternoon", "attraction", 30.2, 120.2, "下午商圈"),
            ],
            "meal": [
                self.poi("lunch-other", "meal", 30.001, 120.001, "其他商圈"),
                self.poi("lunch-same", "meal", 30.003, 120.003, "上午商圈"),
                self.poi("dinner-other", "meal", 30.201, 120.201, "其他商圈"),
                self.poi("dinner-same", "meal", 30.203, 120.203, "下午商圈"),
            ],
            "hotel": [self.poi("hotel", "hotel", 30.204, 120.204)],
        }
        selected, missing = assembler._select_slots(self.skeleton(), pool, {})
        by_slot = {(slot.day, slot.slot_index): poi for slot, poi in selected}
        self.assertEqual(by_slot[(1, 1)]["poi_id"], "lunch-same")
        self.assertEqual(by_slot[(1, 3)]["poi_id"], "dinner-same")
        self.assertEqual(missing, [])

    def test_over_radius_meal_is_missing_instead_of_inserted(self):
        pool = {
            "attraction": [
                self.poi("morning", "attraction", 30.0, 120.0),
                self.poi("afternoon", "attraction", 30.2, 120.2),
            ],
            "meal": [self.poi("far-meal", "meal", 30.2, 120.2)],
            "hotel": [self.poi("hotel", "hotel", 30.2, 120.2)],
        }
        selected, missing = assembler._select_slots(self.skeleton(), pool, {})
        by_slot = {(slot.day, slot.slot_index): poi for slot, poi in selected}
        self.assertIsNone(by_slot[(1, 1)])
        self.assertEqual(by_slot[(1, 3)]["poi_id"], "far-meal")
        self.assertEqual(len(missing), 1)
        self.assertIn("上午景点 5 公里内无合格餐饮", missing[0]["reason"])
        self.assertIn("未用远端餐饮补位", missing[0]["reason"])

    def test_quality_gate_also_rejects_existing_over_radius_meal(self):
        plan = storage.Plan(
            plan_id="quality-fixture", name="餐饮门禁",
            day_windows=[{"day": 1, "start": "09:00", "end": "20:00"}],
        )
        cards = [
            storage.Card(plan_id=plan.plan_id, title="上午景点", type="attraction", day=1, slot_index=0,
                         lat=30.0, lng=120.0),
            storage.Card(plan_id=plan.plan_id, title="远餐", type="meal", day=1, slot_index=1,
                         lat=30.2, lng=120.2),
        ]
        reasons = itinerary_quality.constraint_violations(plan, cards)
        self.assertTrue(any("超过 5 公里上限" in reason for reason in reasons))


class IsolatedPlanningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record_model = inspiration_storage.Record
        self.original = storage.engine
        storage.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "海南固定回归"})
        self.conv = storage.create_conversation(self.plan.plan_id)

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def poi(self, city, kind, index):
        title = "天域度假酒店二区大堂" if kind == "hotel" and index == 0 else f"{city}{kind}{index}"
        return {
            "poi_id": f"{city}-{kind}-{index}", "title": title, "type": kind, "city": city,
            "typecode": {"attraction": "110000", "meal": "050100", "hotel": "100100"}[kind],
            "lat": 18.2 + index * 0.0005, "lng": 109.5 + index * 0.0005,
            "stay_minutes": 60, "facts": [], "tips": [], "source_urls": ["https://example.com/poi"],
        }

    async def test_original_request_waits_for_confirmation_then_generates_valid_days(self):
        async def search(city, kind, **kwargs):
            count = 10 if kind == "attraction" else 8 if kind == "meal" else 4
            return {"pois": [self.poi(city, kind, index) for index in range(count)], "failures": []}

        async def route(*args):
            return {"distance_km": 1.0, "duration_min": 10, "source_urls": ["https://example.com/route"]}

        async def gather(destination, skeleton, **kwargs):
            pool = {
                kind: [dict(self.poi(destination, kind, index), cid=f"{kind[0].upper()}{index + 1:02d}")
                       for index in range(10 if kind == "attraction" else 8 if kind == "meal" else 4)]
                for kind in ("attraction", "meal", "hotel")
            }
            counts = {kind: len(rows) for kind, rows in pool.items()}
            return {"candidates": pool, "meta": {
                "destination": destination, "targets": candidates.target_counts(skeleton),
                "counts": counts, "slots": candidates.slot_counts(skeleton), "queries": {}, "failures": [],
            }}

        async def schedule(skeleton, pool, **kwargs):
            return {"selection": {}, "meta": {
                "source": "fallback", "from_model": 0, "dropped": 0,
                "prompt_chars": 0, "slots": len(skeleton.slots),
            }}

        build = AsyncMock(wraps=assembler.build_itinerary)
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False), \
             patch.object(orchestrator.intake_semantics, "analyze", new=legacy_semantic), \
             patch.object(orchestrator.candidates, "gather", new=AsyncMock(side_effect=gather)), \
             patch.object(orchestrator.scheduler, "schedule", new=AsyncMock(side_effect=schedule)), \
             patch.object(orchestrator.assembler, "build_itinerary", new=build), \
             patch.object(assembler.searcher, "search_pois_result", new=AsyncMock(side_effect=search)), \
             patch.object(assembler.poi_features, "enrich", new=AsyncMock(side_effect=lambda rows: rows)), \
             patch.object(assembler.preferences, "rank", side_effect=lambda rows, _profile: rows), \
             patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.amap, "compute_route", new=AsyncMock(side_effect=route)):
            first = [event async for event in orchestrator.handle_message(self.plan, self.conv, ORIGINAL_REQUEST)]
            self.assertEqual(first[0]["data"]["action"], "intake")
            self.assertFalse(any(event["event"] in {"cards", "routes", "canvas", "preview"} for event in first))
            build.assert_not_awaited()
            self.assertEqual(storage.list_cards(self.plan.plan_id), [])
            self.assertEqual(storage.list_routes(self.plan.plan_id), [])
            self.assertEqual(storage.get_canvas(self.plan.plan_id)["nodes"], [])
            first_text = "".join(event["data"] for event in first if event["event"] == "token")
            self.assertIn("人数：未知", first_text)
            self.assertEqual(storage.get_conversation(self.conv.conversation_id).intake_state["status"], "pending")

            self.plan = storage.get_plan(self.plan.plan_id)
            self.conv = storage.get_conversation(self.conv.conversation_id)
            second = [event async for event in orchestrator.handle_message(self.plan, self.conv, "确认需求")]

        self.assertEqual(second[0]["data"]["action"], "generate")
        self.assertTrue(any(event["event"] == "cards" for event in second))
        self.assertTrue(any(event["event"] == "canvas" for event in second))
        saved = storage.get_plan(self.plan.plan_id)
        cards = storage.list_cards(self.plan.plan_id)
        self.assertIsNone(saved.party_size)
        self.assertIsNone(saved.travel_mates)
        self.assertTrue(saved.day_windows[0]["lodging_only"])
        self.assertTrue(saved.day_windows[3]["end_after_lunch"])
        ordered = sorted(cards, key=lambda card: (card.day or 1, card.slot_index or 0))
        self.assertEqual([card.type for card in ordered if card.day == 1], ["hotel"])
        self.assertEqual([card.type for card in ordered if card.day == 4], ["attraction", "meal"])
        self.assertFalse(any("大堂" in card.title for card in cards if card.type == "hotel"))
        self.assertEqual(itinerary_quality.constraint_violations(saved, cards), [])
        second_text = "".join(event["data"] for event in second if event["event"] == "token")
        self.assertIn("人数未知", second_text)
        self.assertIn("首尾日要求已按实际卡片逐项执行", second_text)
        self.assertEqual(storage.get_conversation(self.conv.conversation_id).intake_state["status"], "confirmed")

    async def test_confirmed_but_invalid_first_itinerary_never_persists_cards(self):
        intent = orchestrator._regex_intent(ORIGINAL_REQUEST)
        storage.save_intake_state(self.conv.conversation_id, {
            "status": "confirmed", "intent": intent, "user_texts": [ORIGINAL_REQUEST],
        })
        self.conv = storage.get_conversation(self.conv.conversation_id)
        cards = [
            storage.Card(plan_id=self.plan.plan_id, title="首日酒店", type="hotel", day=1, end_day=2,
                         slot_index=0, source_urls=["https://example.com/hotel"]),
            storage.Card(plan_id=self.plan.plan_id, title="末日上午", type="attraction", day=4,
                         slot_index=0, source_urls=["https://example.com/attraction"]),
        ]
        report = {
            "rows": [{"interest_data": {}}, {"interest_data": {}}],
            "missing_slots": [{"day": 4, "type": "meal", "start": "11:30"}],
            "warnings": [], "search_failures": [],
        }
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator.llm, "llm_ready", return_value=False), \
             patch.object(orchestrator.assembler, "build_itinerary", new=AsyncMock(return_value=(cards, [], report))) as build:
            events = [event async for event in orchestrator.handle_message(self.plan, self.conv, ORIGINAL_REQUEST)]
        self.assertEqual(build.await_args.kwargs["persist"], False)
        self.assertFalse(any(event["event"] in {"cards", "routes", "canvas"} for event in events))
        self.assertFalse(any(event["event"] == "preview" for event in events))
        failure = storage.list_messages(self.conv.conversation_id)[-1].content["generation_failure"]
        self.assertFalse(failure["quality"]["can_apply"])
        self.assertIn("没有展示半成品", storage.list_messages(self.conv.conversation_id)[-1].content["text"])
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])
        self.assertEqual(storage.list_routes(self.plan.plan_id), [])
        self.assertEqual(storage.get_canvas(self.plan.plan_id)["nodes"], [])

    async def test_invalid_constraint_preview_is_rejected_without_side_effects(self):
        windows = planning_rules.apply_day_constraints(
            [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 5)],
            ORIGINAL_REQUEST,
        )
        storage.update_plan(self.plan.plan_id, {"day_windows": windows})
        self.plan = storage.get_plan(self.plan.plan_id)
        invalid = [
            storage.Card(plan_id=self.plan.plan_id, title="首日景点", type="attraction", day=1, slot_index=1),
            storage.Card(plan_id=self.plan.plan_id, title="首日酒店", type="hotel", day=1, end_day=2, slot_index=0),
            storage.Card(plan_id=self.plan.plan_id, title="末日上午", type="attraction", day=4, slot_index=0),
            storage.Card(plan_id=self.plan.plan_id, title="末日午餐", type="meal", day=4, slot_index=1),
            storage.Card(plan_id=self.plan.plan_id, title="末日晚餐", type="meal", day=4, slot_index=3),
        ]
        quality = itinerary_quality.evaluate(self.plan, invalid, [])
        self.assertFalse(quality["can_apply"])
        self.assertTrue(any("只住宿" in reason for reason in quality["reasons"]))
        self.assertTrue(any("末日晚餐" in reason for reason in quality["reasons"]))
        raw_cards = [{**orchestrator._card_out(card), "interest_data": {}} for card in invalid]
        message = storage.add_message(self.conv.conversation_id, "assistant", {
            "text": "违规预览",
            "itinerary_preview": {
                "base": modifications.signature(storage.get_canvas(self.plan.plan_id)),
                "plan_patch": {}, "cards": raw_cards, "routes": [], "search_failures": [],
            },
        })
        with self.assertRaisesRegex(ValueError, "质量检查"):
            itinerary_versions.apply(self.plan.plan_id, message.message_id)
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])
        self.assertEqual(storage.get_canvas(self.plan.plan_id)["nodes"], [])

    async def test_plan_state_reports_difference_instead_of_claiming_execution(self):
        windows = planning_rules.apply_day_constraints(
            [{"day": day, "start": "09:00", "end": "20:00"} for day in range(1, 5)],
            ORIGINAL_REQUEST,
        )
        storage.update_plan(self.plan.plan_id, {"day_windows": windows})
        card = storage.create_card({
            "plan_id": self.plan.plan_id, "title": "误排景点", "type": "attraction", "day": 1,
            "slot_index": 1, "source_urls": ["https://example.com/poi"],
        })
        storage.save_canvas(self.plan.plan_id, [{"node_id": "n1", "card_id": card.card_id, "x": 0, "y": 0}], [])
        state = orchestrator._plan_state(storage.get_plan(self.plan.plan_id))
        self.assertIn("原始首尾日要求=['第1天只住宿', '第4天午饭后返程']", state)
        self.assertIn("第1天要求只住宿，但实际有1张景点或餐饮卡", state)
        self.assertNotIn("无，已按实际卡片逐项满足", state)


class OldDatabaseMigrationTests(unittest.TestCase):
    def test_old_rows_survive_repeated_incremental_migration(self):
        original = storage.DATA_DIR, storage.DB_PATH, storage.engine
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.db"
            connection = sqlite3.connect(path)
            connection.executescript("""
                CREATE TABLE plans (
                    plan_id TEXT PRIMARY KEY, name TEXT NOT NULL, destination TEXT NOT NULL,
                    budget_level TEXT NOT NULL, transit_preference TEXT, travel_mates TEXT NOT NULL,
                    day_windows TEXT, created_at TIMESTAMP NOT NULL, budget_amount INTEGER,
                    party_size INTEGER NOT NULL DEFAULT 1, quality_preferences TEXT NOT NULL,
                    budget_policy TEXT NOT NULL, base_stops TEXT NOT NULL
                );
                CREATE TABLE conversations (
                    conversation_id TEXT PRIMARY KEY, plan_id TEXT, title TEXT, created_at TIMESTAMP,
                    FOREIGN KEY(plan_id) REFERENCES plans(plan_id)
                );
            """)
            connection.execute(
                "INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("old", "旧计划", "海南", "moderate", None, "couple",
                 json.dumps([{"day": 1, "start": "09:00", "end": "20:00"}]), "2026-01-01 00:00:00",
                 15000, 1, "{}", "{}", "[]"),
            )
            connection.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?)",
                ("conv-old", "old", "旧对话", "2026-01-01 00:00:00"),
            )
            connection.commit()
            connection.close()
            try:
                storage.DATA_DIR = Path(directory)
                storage.DB_PATH = path
                storage.engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
                storage.init_db()
                storage.init_db()
                connection = sqlite3.connect(path)
                plan_columns = {row[1]: row for row in connection.execute("PRAGMA table_info(plans)")}
                conversation_columns = {row[1] for row in connection.execute("PRAGMA table_info(conversations)")}
                self.assertEqual(plan_columns["party_size"][3], 0)
                self.assertEqual(plan_columns["travel_mates"][3], 0)
                self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertIn("intake_state", conversation_columns)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM plans").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM conversations").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT name, travel_mates FROM plans WHERE plan_id='old'").fetchone(),
                                 ("旧计划", "couple"))
                connection.close()
                old = storage.get_plan("old")
                self.assertEqual(old.party_size, 1)
                self.assertEqual(old.travel_mates, "couple")
                self.assertEqual(storage.get_conversation("conv-old").intake_state, {})
                new = storage.create_plan({"name": "新计划"})
                self.assertIsNone(new.party_size)
                self.assertIsNone(new.travel_mates)
            finally:
                storage.engine.dispose()
                storage.DATA_DIR, storage.DB_PATH, storage.engine = original


class FeatureStorageTests(unittest.TestCase):
    def test_photo_and_reputation_tables_cascade_with_plan(self):
        original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        try:
            plan = storage.create_plan({"name": "新增模块迁移"})
            card = storage.create_card({"plan_id": plan.plan_id, "title": "测试公园", "type": "attraction"})
            spot = storage.create_photo_spot(plan.plan_id, {"title": "测试机位", "card_id": card.card_id})
            payload = {"score": 80, "label": "推荐", "confidence": 0.8, "opinions": 4, "sources": 2, "engine": "reputation-v2"}
            storage.save_reputation(plan.plan_id, card.card_id, payload)
            self.assertEqual(storage.get_photo_spot(spot.spot_id).card_id, card.card_id)
            self.assertEqual(storage.get_reputation(card.card_id).score, 80)
            self.assertTrue(storage.delete_plan(plan.plan_id))
            self.assertEqual(storage.list_photo_spots(plan.plan_id), [])
            self.assertIsNone(storage.get_reputation(card.card_id))
        finally:
            storage.engine.dispose()
            storage.engine = original


if __name__ == "__main__":
    unittest.main()
