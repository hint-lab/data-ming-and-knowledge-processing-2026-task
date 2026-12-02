"""Isolated SQLite tests for card children and per-node expansion state."""
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlmodel import SQLModel, create_engine, select

from server import storage
from server.main import app
from server.schemas import CardCreate


class CardChildTests(unittest.TestCase):
    def setUp(self):
        self.original_engine = storage.engine
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "card_children.db"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"
        storage.engine = self.make_engine()
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "子卡片测试"})
        self.other_plan = storage.create_plan({"name": "其他计划"})
        self.card = storage.create_card({
            "plan_id": self.plan.plan_id,
            "title": "餐厅",
            "type": "meal",
        })
        self.second_card = storage.create_card({
            "plan_id": self.plan.plan_id,
            "title": "景点",
            "type": "attraction",
        })
        self.other_card = storage.create_card({
            "plan_id": self.other_plan.plan_id,
            "title": "其他卡片",
            "type": "attraction",
        })
        # No lifespan: never initialize the user database, warm models, or run backups.
        self.client = TestClient(app)

    def make_engine(self):
        return create_engine(self.db_url, connect_args={"check_same_thread": False})

    def tearDown(self):
        self.client.close()
        storage.engine.dispose()
        storage.engine = self.original_engine
        self.temp.cleanup()

    def child_data(self, **overrides):
        data = {
            "kind": "generic",
            "title": "用户手工内容",
            "details": "无需外部来源",
            "source_urls": [],
            "order_index": 2,
        }
        data.update(overrides)
        return data

    def node(self, node_id="node_1", card_id=None):
        return {
            "node_id": node_id,
            "card_id": card_id or self.card.card_id,
            "x": 10,
            "y": 20,
        }

    def test_child_api_crud_and_plan_map(self):
        response = self.client.post(
            f"/api/cards/{self.card.card_id}/children",
            json=self.child_data(image_local="media/manual.png"),
        )
        self.assertEqual(response.status_code, 200, response.text)
        first = response.json()
        self.assertEqual(first["plan_id"], self.plan.plan_id)
        self.assertEqual(first["card_id"], self.card.card_id)
        self.assertEqual(first["source_urls"], [])
        self.assertIn("created_at", first)

        response = self.client.post(
            f"/api/cards/{self.card.card_id}/children",
            json=self.child_data(
                kind="activity",
                title="先显示的项目",
                order_index=0,
                source_urls=["  https://example.com/guide  "],
            ),
        )
        self.assertEqual(response.status_code, 200, response.text)
        second = response.json()
        self.assertEqual(second["source_urls"], ["https://example.com/guide"])
        response = self.client.post(
            f"/api/cards/{self.second_card.card_id}/children",
            json=self.child_data(kind="dish", title="另一张卡的菜品"),
        )
        self.assertEqual(response.status_code, 200, response.text)

        response = self.client.get(f"/api/plans/{self.plan.plan_id}/card-children")
        self.assertEqual(response.status_code, 200, response.text)
        grouped = response.json()
        self.assertEqual(set(grouped), {self.card.card_id, self.second_card.card_id})
        self.assertEqual(
            [row["child_id"] for row in grouped[self.card.card_id]],
            [second["child_id"], first["child_id"]],
        )
        self.assertEqual(self.client.get(f"/api/plans/{self.other_plan.plan_id}/card-children").json(), {})
        self.assertIsNotNone(storage.get_child(first["child_id"], self.plan.plan_id, self.card.card_id))
        self.assertIsNone(storage.get_child(first["child_id"], self.plan.plan_id, self.second_card.card_id))

        response = self.client.patch(
            f"/api/children/{first['child_id']}",
            json={
                "kind": "package",
                "title": "修改后的套餐",
                "details": "",
                "image_local": None,
                "source_urls": [],
                "order_index": 7,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()
        self.assertEqual(updated["kind"], "package")
        self.assertEqual(updated["title"], "修改后的套餐")
        self.assertEqual(updated["details"], "")
        self.assertIsNone(updated["image_local"])
        self.assertEqual(updated["order_index"], 7)

        response = self.client.delete(f"/api/children/{first['child_id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"ok": True, "child_id": first["child_id"]})
        self.assertIsNone(storage.get_child(first["child_id"]))
        self.assertEqual(self.client.delete(f"/api/children/{first['child_id']}").status_code, 404)
        self.assertEqual(self.client.get("/api/plans/missing/card-children").status_code, 404)
        self.assertEqual(self.client.post("/api/cards/missing/children", json=self.child_data()).status_code, 404)

    def test_children_and_expansion_survive_engine_reopen(self):
        child = self.client.post(
            f"/api/cards/{self.card.card_id}/children",
            json=self.child_data(source_urls=["http://example.com/manual"]),
        ).json()
        child_id = child["child_id"]
        response = self.client.patch(f"/api/children/{child_id}", json={"title": "刷新后仍在"})
        self.assertEqual(response.status_code, 200, response.text)
        storage.save_canvas(self.plan.plan_id, [self.node()], [])
        storage.set_children_expanded("node_1", True)

        storage.engine.dispose()
        storage.engine = self.make_engine()

        response = self.client.get(f"/api/plans/{self.plan.plan_id}/card-children")
        self.assertEqual(response.status_code, 200, response.text)
        restored = response.json()[self.card.card_id][0]
        self.assertEqual(restored["child_id"], child_id)
        self.assertEqual(restored["title"], "刷新后仍在")
        self.assertEqual(restored["source_urls"], ["http://example.com/manual"])
        response = self.client.get(f"/api/plans/{self.plan.plan_id}/canvas")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["nodes"][0]["children_expanded"])

    def test_child_validation_and_main_card_source_rule(self):
        invalid = [
            {"title": ""},
            {"title": "x" * 201},
            {"details": "x" * 5001},
            {"kind": "hotel"},
            {"order_index": -1},
            {"source_urls": ["ftp://example.com/file"]},
            {"source_urls": ["/relative/path"]},
            {"source_urls": [""]},
            {"kind": None},
            {"title": None},
            {"details": None},
            {"source_urls": None},
            {"order_index": None},
        ]
        for patch in invalid:
            with self.subTest(action="create", patch=patch):
                response = self.client.post(
                    f"/api/cards/{self.card.card_id}/children",
                    json=self.child_data(**patch),
                )
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(storage.list_children(self.plan.plan_id), [])

        response = self.client.post(f"/api/cards/{self.card.card_id}/children", json=self.child_data())
        self.assertEqual(response.status_code, 200, response.text)
        child_id = response.json()["child_id"]
        for patch in invalid:
            with self.subTest(action="update", patch=patch):
                response = self.client.patch(f"/api/children/{child_id}", json=patch)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(storage.get_child(child_id).title, "用户手工内容")
        with self.assertRaises(ValidationError):
            CardCreate(type="attraction", title="主卡来源仍需必填", source_urls=[])

    def test_cross_plan_and_parent_scope_rejected(self):
        child = storage.create_child(self.plan.plan_id, self.card.card_id, self.child_data())
        with self.assertRaises(ValueError):
            storage.create_child(self.other_plan.plan_id, self.card.card_id, self.child_data())
        with self.assertRaises(ValueError):
            storage.create_child(self.plan.plan_id, self.other_card.card_id, self.child_data())
        with self.assertRaises(ValueError):
            storage.create_child(
                self.plan.plan_id,
                self.card.card_id,
                self.child_data(plan_id=self.other_plan.plan_id),
            )
        self.assertEqual(storage.list_children(self.other_plan.plan_id, self.card.card_id), [])
        self.assertEqual(storage.list_children(self.plan.plan_id, self.other_card.card_id), [])
        self.assertIsNone(storage.get_child(child.child_id, self.other_plan.plan_id))
        self.assertIsNone(storage.get_child(child.child_id, self.plan.plan_id, self.second_card.card_id))
        self.assertIsNone(storage.update_child(
            child.child_id,
            {"title": "越权修改"},
            plan_id=self.other_plan.plan_id,
        ))
        self.assertIsNone(storage.update_child(
            child.child_id,
            {"title": "越权修改"},
            card_id=self.second_card.card_id,
        ))
        self.assertFalse(storage.delete_child(child.child_id, plan_id=self.other_plan.plan_id))
        self.assertFalse(storage.delete_child(child.child_id, card_id=self.second_card.card_id))
        with self.assertRaises(ValueError):
            storage.update_child(child.child_id, {"card_id": self.second_card.card_id})
        self.assertEqual(storage.get_child(child.child_id).title, "用户手工内容")
        response = self.client.patch(
            f"/api/children/{child.child_id}",
            json={"card_id": self.second_card.card_id},
        )
        self.assertEqual(response.status_code, 422, response.text)
        response = self.client.patch(
            f"/api/children/{child.child_id}",
            json={"plan_id": self.other_plan.plan_id},
        )
        self.assertEqual(response.status_code, 422, response.text)
        self.assertTrue(storage.delete_child(
            child.child_id,
            plan_id=self.plan.plan_id,
            card_id=self.card.card_id,
        ))

    def test_children_state_default_restore_and_legacy_canvas(self):
        child = storage.create_child(self.plan.plan_id, self.card.card_id, self.child_data())
        legacy_node = self.node()
        response = self.client.put(
            f"/api/plans/{self.plan.plan_id}/canvas",
            json={"nodes": [legacy_node], "edges": []},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["nodes"][0]["children_expanded"])
        self.assertEqual(self.client.put(
            "/api/canvas/nodes/missing/children-state",
            json={"expanded": True},
        ).status_code, 404)

        response = self.client.put(
            "/api/canvas/nodes/node_1/children-state",
            json={"expanded": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["children_expanded"])
        legacy_node["x"] = 99
        response = self.client.put(
            f"/api/plans/{self.plan.plan_id}/canvas",
            json={"nodes": [legacy_node], "edges": []},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["nodes"][0]["x"], 99)
        self.assertTrue(response.json()["nodes"][0]["children_expanded"])

        response = self.client.put(
            f"/api/plans/{self.plan.plan_id}/canvas",
            json={"nodes": [{**legacy_node, "children_expanded": False}], "edges": []},
        )
        self.assertFalse(response.json()["nodes"][0]["children_expanded"])
        storage.set_children_expanded("node_1", True)
        storage.save_canvas(self.plan.plan_id, [], [])
        self.assertIsNotNone(storage.get_child(child.child_id))
        with storage._session() as session:
            views = session.exec(select(storage.CanvasNodeView)).all()
        self.assertEqual(views, [])

        restored = storage.save_canvas(self.plan.plan_id, [self.node()], [])
        self.assertFalse(restored["nodes"][0]["children_expanded"])
        explicit = storage.save_canvas(
            self.plan.plan_id,
            [{**self.node(), "children_expanded": True}],
            [],
        )
        self.assertTrue(explicit["nodes"][0]["children_expanded"])

    def test_delete_plan_cleans_children_and_views(self):
        child = storage.create_child(self.plan.plan_id, self.card.card_id, self.child_data())
        other_child = storage.create_child(
            self.other_plan.plan_id,
            self.other_card.card_id,
            self.child_data(),
        )
        storage.save_canvas(self.plan.plan_id, [self.node()], [])
        storage.set_children_expanded("node_1", True)
        storage.save_canvas(self.other_plan.plan_id, [self.node("other_node", self.other_card.card_id)], [])
        storage.set_children_expanded("other_node", True)

        self.assertTrue(storage.delete_plan(self.plan.plan_id))
        with storage._session() as session:
            self.assertEqual(session.exec(select(storage.CardChild).where(
                storage.CardChild.plan_id == self.plan.plan_id,
            )).all(), [])
            self.assertEqual(session.exec(select(storage.CanvasNodeView).where(
                storage.CanvasNodeView.plan_id == self.plan.plan_id,
            )).all(), [])
            remaining_children = session.exec(select(storage.CardChild)).all()
            remaining_views = session.exec(select(storage.CanvasNodeView)).all()
        self.assertEqual([row.child_id for row in remaining_children], [other_child.child_id])
        self.assertEqual([row.node_id for row in remaining_views], ["other_node"])
        self.assertIsNone(storage.get_child(child.child_id))
        self.assertIsNotNone(storage.get_child(other_child.child_id))


if __name__ == "__main__":
    unittest.main()
