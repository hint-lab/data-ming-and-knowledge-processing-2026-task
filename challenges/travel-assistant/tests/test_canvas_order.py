import unittest
from types import SimpleNamespace

from server.canvas_order import order_day_nodes


def make_nodes(*node_ids):
    return [
        {"node_id": node_id, "card_id": f"card-{node_id}", "x": i * 100, "y": i * 100}
        for i, node_id in enumerate(node_ids)
    ]


def make_cards(nodes, slots=None):
    slots = slots or {}
    return {
        node["card_id"]: SimpleNamespace(slot_index=slots.get(node["node_id"]))
        for node in nodes
    }


def make_edge(edge_id, source, target):
    return {
        "edge_id": edge_id,
        "from_node_id": source,
        "to_node_id": target,
        "route_id": f"route-{edge_id}",
    }


def signature(steps):
    return (
        [node["node_id"] for node, _ in steps],
        [edge["edge_id"] if edge else None for _, edge in steps],
    )


class CanvasOrderTests(unittest.TestCase):
    def test_coordinate_swap_does_not_change_order(self):
        nodes = make_nodes("n0", "n1")
        cards = make_cards(nodes)
        edges = [make_edge("forward", "n0", "n1")]
        expected = signature(order_day_nodes(nodes, edges, cards))
        swapped = [
            {**nodes[0], "x": 1000, "y": 1000},
            {**nodes[1], "x": -1000, "y": -1000},
        ]
        self.assertEqual(expected, (["n0", "n1"], [None, "forward"]))
        self.assertEqual(signature(order_day_nodes(swapped, edges, cards)), expected)

    def test_reverse_edge_is_followed(self):
        nodes = make_nodes("n0", "n1")
        edges = [make_edge("reverse", "n1", "n0")]
        steps = order_day_nodes(nodes, edges, make_cards(nodes))
        self.assertEqual(signature(steps), (["n1", "n0"], [None, "reverse"]))

    def test_no_indegree_starts_use_slot_then_node_id(self):
        nodes = make_nodes("d", "c", "b", "a")
        edges = [make_edge("bd", "b", "d"), make_edge("ac", "a", "c")]
        by_slot = make_cards(nodes, {"a": 2, "b": 1})
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, by_slot)),
            (["b", "d", "a", "c"], [None, "bd", None, "ac"]),
        )
        by_node_id = make_cards(nodes)
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, by_node_id)),
            (["a", "c", "b", "d"], [None, "ac", None, "bd"]),
        )

    def test_cycle_start_and_visited_stop_are_deterministic(self):
        nodes = make_nodes("c", "a", "b")
        edges = [
            make_edge("ab", "a", "b"),
            make_edge("bc", "b", "c"),
            make_edge("ca", "c", "a"),
        ]
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, make_cards(nodes))),
            (["a", "b", "c"], [None, "ab", "bc"]),
        )
        cards = make_cards(nodes, {"b": -1})
        expected = (["b", "c", "a"], [None, "bc", "ca"])
        self.assertEqual(signature(order_day_nodes(nodes, edges, cards)), expected)
        self.assertEqual(signature(order_day_nodes(nodes[::-1], edges[::-1], cards)), expected)

    def test_branch_uses_destination_slot_then_node_id_then_edge_id(self):
        nodes = make_nodes("c", "b", "a")
        edges = [make_edge("a-first", "a", "c"), make_edge("z-last", "a", "b")]
        cards = make_cards(nodes, {"b": 1, "c": 2})
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, cards)),
            (["a", "b", "c"], [None, "z-last", None]),
        )
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, make_cards(nodes))),
            (["a", "b", "c"], [None, "z-last", None]),
        )
        duplicate_nodes = make_nodes("a", "b")
        duplicates = [make_edge("e2", "a", "b"), make_edge("e1", "a", "b")]
        duplicate_cards = make_cards(duplicate_nodes)
        self.assertEqual(
            signature(order_day_nodes(duplicate_nodes, duplicates, duplicate_cards)),
            (["a", "b"], [None, "e1"]),
        )

    def test_isolated_nodes_and_disconnected_chains_are_not_lost(self):
        nodes = make_nodes("isolated", "b", "d", "a", "c")
        edges = [make_edge("bd", "b", "d"), make_edge("ac", "a", "c")]
        steps = order_day_nodes(nodes, edges, make_cards(nodes))
        self.assertEqual(
            signature(steps),
            (["a", "c", "b", "d", "isolated"], [None, "ac", None, "bd", None]),
        )
        self.assertEqual(len({node["node_id"] for node, _ in steps}), len(nodes))

    def test_unselected_branch_does_not_break_remaining_chain(self):
        nodes = make_nodes("root", "selected", "branch", "pre")
        edges = [
            make_edge("root-selected", "root", "selected"),
            make_edge("root-branch", "root", "branch"),
            make_edge("pre-branch", "pre", "branch"),
        ]
        cards = make_cards(nodes, {"selected": -1, "root": 0, "branch": 0, "pre": 9})
        self.assertEqual(
            signature(order_day_nodes(nodes, edges, cards)),
            (["root", "selected", "pre", "branch"], [None, "root-selected", None, "pre-branch"]),
        )


if __name__ == "__main__":
    unittest.main()
