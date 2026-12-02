"""Isolated SQLite tests; no model, external API, or user database writes."""
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import assembler, preferences, storage
from server.schemas import Skeleton, Slot


class PreferenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "偏好测试", "destination": "杭州"})
        self.pid = self.plan.plan_id
        self.card = storage.create_card({"plan_id": self.pid, "title": "商业街", "type": "attraction", "day": 1, "interest_data": {"features": {"shopping": 1}, "source": "amap_typecode"}})
        self.node = {"node_id": "node_test", "card_id": self.card.card_id, "x": 0, "y": 0}

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def statement(self, text, key="message_1"):
        return preferences.record_statement(self.pid, key, None, text)

    def test_explicit_rejection_changes_ranking_and_correction_overrides(self):
        pois = [{"title": "商业街", "interest_tags": {"shopping": 1}}, {"title": "公园", "interest_tags": {"nature": 1}}]
        self.assertEqual(preferences.rank(pois, preferences.profile(self.pid))[0]["title"], "商业街")
        self.statement("我不喜欢商业街")
        result = preferences.rank(pois, preferences.profile(self.pid))
        self.assertEqual(result[0]["title"], "公园")
        self.assertIn("明确表达", result[1]["recommendation_reason"])
        self.statement("纠正一下，我喜欢购物", "message_2")
        self.assertEqual(preferences.rank(pois, preferences.profile(self.pid))[0]["title"], "商业街")

    def test_mixed_sentiment_neutral_correction_and_idempotency(self):
        self.statement("喜欢自然不喜欢购物")
        self.statement("喜欢自然不喜欢购物")
        profile = preferences.profile(self.pid)
        self.assertEqual(profile["event_count"], 1)
        self.assertEqual(profile["dimensions"]["nature"]["weight"], 0.09)
        self.assertEqual(profile["dimensions"]["shopping"]["weight"], -0.09)
        self.statement("不是不喜欢购物，只是太远", "message_2")
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], 0)

    def test_unexplained_removal_and_undo_do_not_create_preference(self):
        storage.save_canvas(self.pid, [self.node], [])  # automatic generation
        storage.save_canvas(self.pid, [], [], event_source="canvas")
        self.assertTrue(all(d["evidence"] == 0 for d in preferences.profile(self.pid)["dimensions"].values()))
        self.assertEqual(storage.get_card(self.card.card_id).status, "candidate")
        storage.save_canvas(self.pid, [self.node], [], event_source="history")
        self.assertEqual(storage.get_card(self.card.card_id).status, "planned")
        self.assertTrue(all(d["evidence"] == 0 for d in preferences.profile(self.pid)["dimensions"].values()))

    def test_add_is_weak_move_neutral_retry_and_history_do_not_accumulate(self):
        storage.save_canvas(self.pid, [self.node], [], event_source="canvas")
        storage.save_canvas(self.pid, [self.node], [], event_source="canvas")
        self.assertEqual(preferences.profile(self.pid)["event_count"], 1)
        moved = {**self.node, "y": 100}
        storage.save_canvas(self.pid, [moved], [], event_source="canvas")
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], 0.01)
        storage.save_canvas(self.pid, [], [], event_source="history")
        self.assertTrue(all(d["evidence"] == 0 for d in preferences.profile(self.pid)["dimensions"].values()))
        storage.save_canvas(self.pid, [moved], [], event_source="history")
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], 0.01)
        self.statement("不喜欢购物")
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], -0.09)

    def test_same_timestamp_history_uses_insertion_order_not_random_ids(self):
        timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with storage._session() as session:
            for event_id, kind, source in (("z-event", "add", "canvas"), ("y-event", "remove", "history"), ("x-event", "add", "history")):
                session.add(storage.BehaviorEvent(
                    event_id=event_id, plan_id=self.pid, card_id=self.card.card_id,
                    kind=kind, source=source, created_at=timestamp,
                    details={"tags": {"shopping": 1}, "title": self.card.title, "poi_id": "same-poi"},
                ))
            session.commit()
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], 0.01)

    def test_clear_isolation_and_plan_deletion(self):
        self.statement("喜欢艺术")
        other = storage.create_plan({"name": "另一个计划"})
        self.assertTrue(all(d["evidence"] == 0 for d in preferences.profile(other.plan_id)["dimensions"].values()))
        preferences.clear(self.pid)
        self.assertEqual(preferences.profile(self.pid)["event_count"], 0)
        self.statement("喜欢艺术", "message_2")
        storage.delete_plan(self.pid)
        self.assertEqual(preferences.profile(self.pid)["event_count"], 0)

    def test_foreign_card_rejected_without_events(self):
        other = storage.create_plan({"name": "另一个计划"})
        with self.assertRaises(ValueError):
            storage.save_canvas(other.plan_id, [self.node], [], event_source="canvas")
        self.assertEqual(preferences.profile(other.plan_id)["event_count"], 0)

    def test_api_correct_clear_and_canvas_history(self):
        from fastapi.testclient import TestClient
        from server.main import app
        # No lifespan: never run production database initialization or model warmup.
        with patch("server.llm.warmup"), patch("server.llm.llm_ready", return_value=False), patch("server.main._auto_backup"):
            client = TestClient(app)
            url = f"/api/plans/{self.pid}/preferences"
            self.assertEqual(client.get(url).status_code, 200)
            self.assertEqual(client.post(url, json={"content": "不喜欢商业街"}).json()["dimensions"]["shopping"]["weight"], -0.09)
            self.assertEqual(client.post(url, json={"content": "随便说说"}).status_code, 400)
            self.assertEqual(client.get("/api/plans/missing/preferences").status_code, 404)
            canvas_url = f"/api/plans/{self.pid}/canvas"
            self.assertEqual(client.put(canvas_url, json={"nodes": [self.node], "edges": []}).status_code, 200)
            client.put(canvas_url, json={"nodes": [], "edges": []})
            client.put(canvas_url, json={"nodes": [self.node], "edges": [], "source": "history"})
            self.assertEqual(storage.get_card(self.card.card_id).status, "planned")
            self.assertEqual(client.delete(url).status_code, 200)
            self.assertEqual(client.get(url).json()["event_count"], 0)
            client.close()

    async def test_conversation_records_and_acknowledges_preferences(self):
        from server import orchestrator
        from server.schemas import Intent
        conv = storage.create_conversation(self.pid)
        with patch.object(orchestrator.retriever, "index"), \
             patch.object(orchestrator.retriever, "query", return_value=[]), \
             patch.object(orchestrator, "parse_intent", new=AsyncMock(return_value=Intent(wants_itinerary=False))):
            events = [e async for e in orchestrator.handle_message(self.plan, conv, "我不喜欢商业街")]
        self.assertEqual(preferences.profile(self.pid)["dimensions"]["shopping"]["weight"], -0.09)
        self.assertTrue(any(e["event"] == "token" and "已更新本计划偏好" in e["data"] for e in events))

    async def test_actual_generation_uses_profile_and_persists_explanation(self):
        pois = [{"title": title, "poi_id": "fixture_" + code, "typecode": code, "data_source": "amap", "source_urls": ["https://example.com/test"]}
                for title, code in (("商业街", "060100"), ("城市公园", "110101"))]
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00")])
        with patch.object(assembler.searcher, "search_pois_result", new=AsyncMock(return_value={"pois": pois, "failures": []})), \
             patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
             patch.object(assembler.retriever, "index"):
            before, _ = await assembler.build_itinerary(self.pid, skeleton, "杭州")
            self.assertEqual(before[0].title, "商业街")
            self.statement("不喜欢商业街，喜欢自然")
            after, _ = await assembler.build_itinerary(self.pid, skeleton, "杭州")
            self.assertEqual(after[0].title, "城市公园")
            self.assertTrue(any("偏好排序依据" in f["k"] for f in after[0].facts))


if __name__ == "__main__":
    unittest.main()
