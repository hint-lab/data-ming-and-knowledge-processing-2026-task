"""Deterministic directed-edge ordering for one day's canvas nodes."""
from __future__ import annotations

from typing import Any


def order_day_nodes(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    cards: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Return (node, selected incoming edge) steps; chain starts have no edge."""
    by_id = {node["node_id"]: node for node in nodes}

    def node_key(node_id: str) -> tuple[int, str]:
        card = cards.get(by_id[node_id]["card_id"])
        return getattr(card, "slot_index", None) or 0, str(node_id)

    outgoing: dict[str, list[dict[str, Any]]] = {node_id: [] for node_id in by_id}
    incoming: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    for edge in edges:
        source, target = edge["from_node_id"], edge["to_node_id"]
        if source not in by_id or target not in by_id:
            continue
        outgoing[source].append(edge)
        incoming[target].add(source)
    for choices in outgoing.values():
        choices.sort(key=lambda edge: (*node_key(edge["to_node_id"]), str(edge.get("edge_id") or "")))

    remaining = set(by_id)
    steps = []
    while remaining:
        starts = [node_id for node_id in remaining if not incoming[node_id] & remaining]
        current = min(starts or remaining, key=node_key)
        selected_incoming = None
        while True:
            steps.append((by_id[current], selected_incoming))
            remaining.remove(current)
            choices = outgoing[current]
            if not choices:
                break
            selected = choices[0]
            target = selected["to_node_id"]
            if target not in remaining:
                break
            selected_incoming = selected
            current = target
    return steps
