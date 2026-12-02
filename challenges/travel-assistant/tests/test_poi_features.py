"""Offline integration with sourced real places and separately marked synthetic edge cases."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import llm, mapview, orchestrator, poi_features, preferences, searcher, storage

FIXTURE = json.loads((Path(__file__).parent / "fixtures/amap_public_pois.json").read_text(encoding="utf-8"))


class PoiFeatureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "测试", "destination": "杭州"})

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    async def test_fixed_real_candidates_rank_changes_without_model_calls(self):
        pois = [searcher._amap_to_poi(row, "attraction") for row in FIXTURE["pois"]]
        with patch.object(llm, "chat", new=AsyncMock()) as model:
            tagged = await poi_features.enrich(pois)
        model.assert_not_awaited()
        before = preferences.rank(tagged, preferences.profile(self.plan.plan_id))
        self.assertEqual(before[0]["poi_id"], "B023B05MLT")
        preferences.record_statement(self.plan.plan_id, "m1", "c1", "我喜欢艺术，不喜欢购物")
        profile = preferences.profile(self.plan.plan_id)
        self.assertEqual(profile["dimensions"]["art"]["preference"], 0.65)
        self.assertEqual(profile["dimensions"]["shopping"]["preference"], 0.35)
        after = preferences.rank(tagged, profile)
        self.assertEqual(after[0]["poi_id"], "B023B0BMJ6")
        self.assertAlmostEqual(after[0]["profile_score"], 0.09)
        self.assertEqual({p["poi_id"] for p in before}, {p["poi_id"] for p in after})
        self.assertIn("高德分类", after[0]["recommendation_reason"])

    async def test_batch_model_grounding_validation_and_persistent_cache(self):
        # Synthetic broad-class inputs deliberately have no claimed real POI IDs.
        pois = [{"poi_id": "fixture_" + str(i), "title": "艺术展馆" + str(i),
                 "poi_type": "文化场所", "typecode": "140000", "data_source": "amap"} for i in range(2)]
        async def classify(messages, **kwargs):
            inputs = json.loads(messages[0]["content"].split("输入：", 1)[1])
            return json.dumps({"results": [{"ref": p["ref"], "tags": [
                {"tag": "art", "value": 0.8, "evidence": "艺术"},
                {"tag": "nature", "value": 1, "evidence": "森林"},
                {"tag": "shopping", "value": 99, "evidence": "艺术"},
                {"tag": "invented", "value": 1, "evidence": "艺术"}]} for p in inputs]})
        with patch.object(llm, "llm_ready", return_value=True), patch.object(llm, "chat", new=AsyncMock(side_effect=classify)) as model:
            first = await poi_features.enrich(pois)
            second = await poi_features.enrich(pois)
        self.assertEqual(model.await_count, 1)
        self.assertEqual(first, second)
        self.assertTrue(all(p["interest_tags"] == {"art": 0.8} for p in first))

    async def test_unknown_and_web_pages_do_not_gain_invented_tags(self):
        pois = [{"poi_id": "fixture_unknown", "title": "某处", "poi_type": "风景名胜", "typecode": "110000", "data_source": "amap"},
                {"title": "十大艺术景点攻略", "data_source": "web"}]
        with patch.object(llm, "llm_ready", return_value=True), patch.object(llm, "chat", new=AsyncMock()) as model:
            result = await poi_features.enrich(pois)
        model.assert_not_awaited()
        self.assertTrue(all(p["interest_tags"] == {} for p in result))

    async def test_forest_evidence_in_real_name_is_accepted(self):
        poi = {"poi_id": "fixture_forest", "title": "森林公园", "typecode": "110202", "data_source": "amap"}
        async def classify(messages, **kwargs):
            item = json.loads(messages[0]["content"].split("输入：", 1)[1])[0]
            return json.dumps({"results": [{"ref": item["ref"], "tags": [
                {"tag": "nature", "value": 0.9, "evidence": "森林"},
                {"tag": "history", "value": 0.9, "evidence": "古迹"}]}]})
        with patch.object(llm, "llm_ready", return_value=True), patch.object(llm, "chat", new=AsyncMock(side_effect=classify)):
            result = await poi_features.enrich([poi])
        self.assertEqual(result[0]["interest_tags"], {"nature": 0.9})
        self.assertEqual(result[0]["tag_source"], "llm_grounded")

    async def test_model_failure_is_unknown_and_does_not_poison_cache(self):
        pois = [{"poi_id": "fixture", "title": "艺术中心", "typecode": "140000", "data_source": "amap"}]
        with patch.object(llm, "llm_ready", return_value=True), patch.object(llm, "chat", new=AsyncMock(side_effect=RuntimeError("offline"))):
            result = await poi_features.enrich(pois)
        self.assertEqual(result[0]["interest_tags"], {})

    async def test_search_adapter_real_identity_coordinates_city_limit_and_dedupe(self):
        response = MagicMock()
        response.json.return_value = {"status": "1", "pois": [*FIXTURE["pois"], FIXTURE["pois"][0], {"id": "bad", "name": "bad", "location": "NaN,0"}]}
        client = AsyncMock()
        client.get.return_value = response
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(return_value=client)
        manager.__aexit__ = AsyncMock(return_value=False)
        with patch.object(searcher.httpx, "AsyncClient", return_value=manager):
            pois = await searcher._amap_search("杭州", "attraction", 8)
        self.assertEqual(len(pois), 2)
        self.assertEqual(pois[0]["coord_system"], "gcj02")
        self.assertEqual(client.get.call_args.kwargs["params"]["citylimit"], "true")
        self.assertEqual(client.get.call_args.kwargs["params"]["city"], "杭州")

    async def test_existing_intent_call_extracts_validated_strong_feedback(self):
        reply = json.dumps({"wants_itinerary": False, "preference_feedback": [
            {"tag": "art", "direction": 1, "evidence": "我热爱艺术"},
            {"tag": "shopping", "direction": -1, "evidence": "不存在的证据"}]})
        with patch.object(llm, "llm_ready", return_value=True), patch.object(llm, "chat", new=AsyncMock(return_value=reply)) as model:
            intent = await orchestrator.parse_intent("我热爱艺术", [])
        self.assertEqual(model.await_count, 1)
        self.assertEqual([r["tag"] for r in intent.preference_feedback], ["art"])

    def test_art_addition_ema_remove_neutral_and_no_duplicate_learning(self):
        card = storage.create_card({"plan_id": self.plan.plan_id, "title": "艺术场馆", "type": "attraction",
            "interest_data": {"poi_id": "fixture_art", "features": {"art": 1}, "source": "amap_typecode"}})
        node = {"node_id": "n1", "card_id": card.card_id, "x": 0, "y": 0}
        storage.save_canvas(self.plan.plan_id, [node], [], event_source="canvas")
        storage.save_canvas(self.plan.plan_id, [node], [], event_source="canvas")
        storage.save_canvas(self.plan.plan_id, [], [], event_source="canvas")
        profile = preferences.profile(self.plan.plan_id)
        self.assertEqual(profile["dimensions"]["art"]["preference"], 0.55)
        self.assertEqual(profile["dimensions"]["art"]["evidence"], 0.1)
        storage.save_canvas(self.plan.plan_id, [node], [], event_source="canvas")
        self.assertEqual(preferences.profile(self.plan.plan_id)["dimensions"], profile["dimensions"])

    def test_profile_persists_after_reopening_sqlite_and_events_are_idempotent(self):
        memory_engine = storage.engine
        try:
            with tempfile.TemporaryDirectory() as directory:
                url = "sqlite:///" + str(Path(directory) / "profile.db")
                storage.engine = create_engine(url)
                SQLModel.metadata.create_all(storage.engine)
                plan = storage.create_plan({"name": "持久化测试"})
                preferences.record_statement(plan.plan_id, "m1", "c1", "喜欢艺术")
                before = preferences.profile(plan.plan_id)
                storage.engine.dispose()
                storage.engine = create_engine(url)
                preferences.record_statement(plan.plan_id, "m1", "c1", "喜欢艺术")
                self.assertEqual(preferences.profile(plan.plan_id), before)
                storage.engine.dispose()
        finally:
            storage.engine = memory_engine

    def test_undo_and_redo_deletion_do_not_cancel_original_add_learning(self):
        card = storage.create_card({"plan_id": self.plan.plan_id, "title": "艺术场馆", "type": "attraction",
            "interest_data": {"features": {"art": 1}, "source": "amap_typecode"}})
        node = {"node_id": "n1", "card_id": card.card_id, "x": 0, "y": 0}
        storage.save_canvas(self.plan.plan_id, [node], [], event_source="canvas")
        storage.save_canvas(self.plan.plan_id, [], [], event_source="canvas")
        storage.save_canvas(self.plan.plan_id, [node], [], event_source="undo")
        storage.save_canvas(self.plan.plan_id, [], [], event_source="redo")
        self.assertEqual(preferences.profile(self.plan.plan_id)["dimensions"]["art"]["preference"], 0.55)

    async def test_demo_tags_are_labeled_and_never_call_model(self):
        pois = searcher.search_mock("attraction", destination="杭州", k=8)
        with patch.object(llm, "chat", new=AsyncMock()) as model:
            tagged = await poi_features.enrich(pois)
        model.assert_not_awaited()
        self.assertTrue(any(p["interest_tags"].get("shopping") for p in tagged))
        self.assertTrue(all(p["tag_source"] == "demo_annotation" for p in tagged))

    def test_repeated_explicit_messages_use_ema_and_constraints_stay_out(self):
        for i in range(2):
            preferences.record_statement(self.plan.plan_id, f"m{i}", "conversation", "我喜欢艺术")
        profile = preferences.profile(self.plan.plan_id)
        self.assertEqual(profile["dimensions"]["art"]["preference"], 0.755)
        self.assertEqual(profile["dimensions"]["art"]["evidence"], 0.51)
        preferences.record_statement(self.plan.plan_id, "constraint", "conversation", "因为去过美术馆且时间不够所以删除，预算500元带老人")
        self.assertEqual(preferences.profile(self.plan.plan_id), profile)

    async def test_amap_card_coordinates_are_converted_for_map(self):
        card = storage.create_card({"plan_id": self.plan.plan_id, "title": "点位", "type": "attraction",
            "lat": 30.231049, "lng": 120.156894,
            "interest_data": {"features": {}, "source": "amap_typecode", "coord_system": "gcj02"}})
        with patch.object(mapview, "TILE_COORD", "wgs84"), patch.object(mapview, "ROUTE_ENABLED", False):
            result = await mapview.build_map(self.plan.plan_id)
        expected = mapview.gcj02_to_wgs84(card.lat, card.lng)
        self.assertAlmostEqual(result["points"][0]["lat"], expected[0], places=5)


if __name__ == "__main__":
    unittest.main()
