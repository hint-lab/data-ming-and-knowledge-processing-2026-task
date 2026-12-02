import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Row
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import orchestrator as o


class ResetTest(unittest.TestCase):
    def test_latest_round_replaces_old_layout(self):
        cards = [Row(card_id=k, status="planned", day=1, slot_index=i)
                 for i, k in enumerate(["old", "new-a", "new-b"])]
        messages = [Row(role="assistant", content={"card_ids": ["old"]}, created_at=1),
                    Row(role="assistant", content={"card_ids": ["new-a", "new-b"]}, created_at=2)]
        with patch.multiple(o.storage,
            list_cards=lambda _: cards,
            list_conversations=lambda _: [Row(conversation_id="conv")],
            list_messages=lambda _: messages,
            get_canvas=lambda _: self.fail("Old canvas must not be reused"),
            get_plan=lambda _: Row(transit_preference="walk"),
            find_route=lambda *args: Row(route_id="new-route"),
            save_canvas=lambda _, nodes, edges: {"nodes": nodes, "edges": edges}):
            for _ in range(2):
                result = o.canvas_init("plan")
                self.assertEqual([n["card_id"] for n in result["nodes"]], ["new-a", "new-b"])
                self.assertEqual([n["y"] for n in result["nodes"]], [40, 380])
                self.assertEqual(len(result["edges"]), 1)
            result = o.canvas_init("plan", [cards[2]])
            self.assertEqual([n["card_id"] for n in result["nodes"]], ["new-b"])
            self.assertEqual(result["edges"], [])


if __name__ == "__main__":
    unittest.main()
