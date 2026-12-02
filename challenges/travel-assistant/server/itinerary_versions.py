from copy import deepcopy

from sqlmodel import select

from . import itinerary_quality, modifications, storage


_CARD_FIELDS = {
    "plan_id", "type", "title", "subtitle", "city", "stay_minutes", "image_local", "lat", "lng",
    "price_level", "opening_hours", "facts", "tips", "links", "source_urls", "status", "day", "end_day",
    "slot_index", "interest_data",
}


_PLAN_FIELDS = (
    "destination", "budget_level", "budget_amount", "party_size", "quality_preferences",
    "budget_policy", "base_stops", "transit_preference", "travel_mates", "day_windows",
)


def _plan_snapshot(plan) -> dict:
    return {key: deepcopy(getattr(plan, key)) for key in _PLAN_FIELDS}


def plan_signature(plan) -> str:
    return modifications.signature(_plan_snapshot(plan))


def evaluate_preview(plan_id: str, preview):
    plan = storage.get_plan(plan_id)
    if preview.get("plan_patch"):
        plan = plan.model_copy(update=preview["plan_patch"])
    cards = [storage.Card(**{key: deepcopy(value) for key, value in raw.items()
                            if key in _CARD_FIELDS and key != "interest_data"})
             for raw in preview["cards"] if not raw.get("is_anchor")]
    routes = [storage.RouteCard(**{key: value for key, value in raw.items() if key in {
        "plan_id", "from_card_id", "to_card_id", "from_name", "to_name", "mode", "mode_user_confirmed",
        "distance_km", "duration_min", "map_image_local", "steps_text", "source_urls"}})
              for raw in preview["routes"]]
    return itinerary_quality.evaluate(
        plan, cards, routes, preview.get("search_failures", []),
        scope=preview.get("scope"), preview_cards=preview["cards"],
    )


def change_summary(plan_id: str, preview_cards):
    preview_cards = [card for card in preview_cards if not card.get("is_anchor")]
    canvas = storage.get_canvas(plan_id)
    active = {card.card_id: card for card in storage.list_cards(plan_id, include_archived=True)}
    current = [active[node["card_id"]] for node in canvas["nodes"] if node["card_id"] in active]
    with storage._session() as session:
        rows = session.exec(select(storage.CardInterest).where(storage.CardInterest.plan_id == plan_id)).all()
    poi_by_card = {row.card_id: row.poi_id for row in rows if row.poi_id}
    def key(title, poi_id=None):
        return poi_id or "title:" + " ".join(str(title).split()).casefold()
    current_keys = {key(card.title, poi_by_card.get(card.card_id)) for card in current}
    preview_keys = {key(card["title"], (card.get("interest_data") or {}).get("poi_id")) for card in preview_cards}
    return {
        "keep": [card["title"] for card in preview_cards
                 if key(card["title"], (card.get("interest_data") or {}).get("poi_id")) in current_keys],
        "add": [card["title"] for card in preview_cards
                if key(card["title"], (card.get("interest_data") or {}).get("poi_id")) not in current_keys],
        "remove": [card.title for card in current if key(card.title, poi_by_card.get(card.card_id)) not in preview_keys],
    }


def supersede_previews(plan_id: str, keep_message_id: str):
    conversation_ids = [conv.conversation_id for conv in storage.list_conversations(plan_id)]
    with storage._session() as session:
        rows = session.exec(select(storage.Message).where(storage.Message.conversation_id.in_(conversation_ids))).all() if conversation_ids else []
        for row in rows:
            if row.message_id != keep_message_id and isinstance(row.content, dict) and row.content.get("itinerary_preview") and not row.content.get("applied"):
                row.content = {**row.content, "superseded": True}
                session.add(row)
        session.commit()


def get_message(plan_id: str, message_id: str):
    with storage._session() as session:
        message = session.get(storage.Message, message_id)
        if not message or message.role != "assistant":
            return None
        conversation = session.get(storage.Conversation, message.conversation_id)
        return message if conversation and conversation.plan_id == plan_id else None


def next_version(plan_id: str) -> int:
    rows = [m for conv in storage.list_conversations(plan_id) for m in storage.list_messages(conv.conversation_id)
            if m.role == "assistant" and isinstance(m.content, dict) and m.content.get("version")]
    return max([int(m.content["version"]) for m in rows] or [0]) + 1


def result(plan_id: str, message_id: str):
    message = get_message(plan_id, message_id)
    if not message:
        return None
    content = message.content
    ids = set(content.get("card_ids", []))
    route_ids = set(content.get("route_ids", []))
    return {
        "cards": [c for c in storage.list_cards(plan_id, include_archived=True) if c.card_id in ids],
        "routes": [r for r in storage.list_routes(plan_id) if r.route_id in route_ids],
        "canvas": storage.get_canvas(plan_id),
        "applied": bool(content.get("applied")),
    }


def _serialized_result(plan_id: str, message_id: str):
    from . import orchestrator
    message = get_message(plan_id, message_id)
    output = result(plan_id, message_id)
    return {
        "cards": [orchestrator._card_out(card) for card in output["cards"]],
        "routes": [orchestrator._route_out(route) for route in output["routes"]],
        "canvas": output["canvas"], "applied": True,
        "version": message.content.get("applied_version") or message.content.get("version"),
        "archived_card_ids": message.content.get("archived_card_ids", []),
    }


def apply(plan_id: str, message_id: str):
    message = get_message(plan_id, message_id)
    if not message or not isinstance(message.content, dict) or not message.content.get("itinerary_preview"):
        return None
    if message.content.get("applied"):
        return _serialized_result(plan_id, message_id)
    if message.content.get("superseded"):
        raise ValueError("已有更新的行程预览，请使用最新预览。")
    preview = message.content["itinerary_preview"]
    previous_canvas = storage.get_canvas(plan_id)
    previous_plan = _plan_snapshot(storage.get_plan(plan_id))
    if modifications.signature(previous_canvas) != preview["base"]:
        raise ValueError("画板在预览后发生变化，请重新生成预览；当前行程未改变。")
    if preview.get("plan_base") and plan_signature(storage.get_plan(plan_id)) != preview["plan_base"]:
        raise ValueError("计划配置在预览后发生变化，请重新生成预览；当前行程未改变。")
    quality = evaluate_preview(plan_id, preview)
    if not quality["can_apply"]:
        raise ValueError("预览未通过质量检查：" + "；".join(quality["reasons"]))
    previous_ids = [node["card_id"] for node in previous_canvas["nodes"]]
    card_map = {}
    route_ids = []
    with storage._session() as session:
        saved_message = session.get(storage.Message, message_id)
        if saved_message.content.get("applied"):
            return _serialized_result(plan_id, message_id)
        if saved_message.content.get("superseded"):
            raise ValueError("已有更新的行程预览，请使用最新预览。")
        conversation_ids = [conv.conversation_id for conv in storage.list_conversations(plan_id)]
        messages = session.exec(select(storage.Message).where(storage.Message.conversation_id.in_(conversation_ids))).all() if conversation_ids else []
        for row in messages:
            if not isinstance(row.content, dict):
                continue
            if row.message_id != message_id and row.content.get("itinerary_preview") and not row.content.get("applied"):
                row.content = {**row.content, "superseded": True}
                session.add(row)
            if row.content.get("proposal") and not row.content.get("applied"):
                row.content = {**row.content, "superseded": True}
                session.add(row)
        plan_row = session.get(storage.Plan, plan_id)
        for key, value in preview.get("plan_patch", {}).items():
            setattr(plan_row, key, deepcopy(value))
        if "day_windows" in preview.get("plan_patch", {}) and plan_row.budget_amount:
            from . import budgeting
            plan_row.budget_policy = budgeting.allocation(plan_row.budget_amount, len(plan_row.day_windows), plan_row.party_size)
        session.add(plan_row)
        for raw in preview["cards"]:
            data = {key: deepcopy(value) for key, value in raw.items() if key in _CARD_FIELDS}
            data.update(plan_id=plan_id, status="planned")
            card = storage._save_itinerary_card(session, data)
            card_map[raw["card_id"]] = card
        used_ids = {card.card_id for card in card_map.values()}
        for card_id in previous_ids:
            if card_id not in used_ids:
                old = session.get(storage.Card, card_id)
                if old:
                    old.status = "archived"
                    session.add(old)
        routes_by_pair = {}
        for raw in preview["routes"]:
            origin, target = card_map.get(raw["from_card_id"]), card_map.get(raw["to_card_id"])
            if not origin or not target:
                continue
            route = session.exec(select(storage.RouteCard).where(
                storage.RouteCard.plan_id == plan_id,
                storage.RouteCard.from_card_id == origin.card_id,
                storage.RouteCard.to_card_id == target.card_id,
                storage.RouteCard.mode == raw["mode"],
            )).first()
            if route is None:
                route = storage.RouteCard(
                    plan_id=plan_id, from_card_id=origin.card_id, to_card_id=target.card_id,
                    from_name=origin.title, to_name=target.title, mode=raw["mode"],
                    mode_user_confirmed=raw.get("mode_user_confirmed", False),
                    distance_km=raw.get("distance_km", 0), duration_min=raw.get("duration_min", 0),
                    map_image_local=raw.get("map_image_local"), steps_text=raw.get("steps_text", []),
                    source_urls=raw.get("source_urls", []),
                )
                session.add(route)
                session.flush()
            routes_by_pair[(raw["from_card_id"], raw["to_card_id"])] = route
            route_ids.append(route.route_id)
        for model in (storage.CanvasEdge, storage.CanvasNodeView, storage.CanvasNode):
            for row in session.exec(select(model).where(model.plan_id == plan_id)).all():
                session.delete(row)
        session.flush()
        node_map = {}
        days = {}
        anchor_preview_ids = {raw["card_id"] for raw in preview["cards"] if raw.get("is_anchor")}
        for preview_id, card in card_map.items():
            if preview_id in anchor_preview_ids:
                continue
            days.setdefault(card.day or 1, []).append((preview_id, card))
        for day, pairs in days.items():
            for index, (preview_id, card) in enumerate(sorted(pairs, key=lambda pair: (pair[1].slot_index or 0, pair[0]))):
                layout = preview.get("layout", {}).get(preview_id, {})
                node = storage.CanvasNode(
                    plan_id=plan_id, card_id=card.card_id,
                    x=layout.get("x", (day - 1) * 340.0 + 40),
                    y=layout.get("y", index * 340.0 + 40),
                )
                session.add(node)
                session.flush()
                node_map[preview_id] = node
                session.add(storage.CanvasNodeView(
                    plan_id=plan_id, node_id=node.node_id,
                    children_expanded=bool(layout.get("children_expanded")),
                ))
        for day, pairs in days.items():
            ordered = [preview_id for preview_id, _ in sorted(pairs, key=lambda pair: (pair[1].slot_index or 0, pair[0]))]
            for before, after in zip(ordered, ordered[1:]):
                route = routes_by_pair.get((before, after))
                if route:
                    session.add(storage.CanvasEdge(plan_id=plan_id, from_node_id=node_map[before].node_id,
                                                   to_node_id=node_map[after].node_id, route_id=route.route_id))
        version = int(saved_message.content.get("version") or next_version(plan_id))
        saved_message.content = {
            **saved_message.content,
            "text": saved_message.content.get("text", "").replace(
                "以下是行程预览，尚未改变当前画板。确认后才会替换并归档不再使用的旧卡。",
                "该预览已确认应用；不再使用的旧卡已归档。"),
            "applied": True, "card_ids": [card.card_id for card in card_map.values()],
            "route_ids": route_ids, "archived_card_ids": [card_id for card_id in previous_ids if card_id not in used_ids],
            "previous_canvas": previous_canvas, "previous_plan": previous_plan, "applied_version": version,
        }
        session.add(saved_message)
        session.add(storage.BehaviorEvent(plan_id=plan_id, conversation_id=saved_message.conversation_id,
                    kind="itinerary_version", source="confirmed_preview",
                    details={"version": version, "previous_card_ids": previous_ids, "card_ids": list(used_ids)}))
        session.commit()
    from . import orchestrator, retriever
    output = result(plan_id, message_id)
    for card in output["cards"]:
        retriever.index("card", card.card_id, plan_id, f"{card.title}（{card.type}）")
    return _serialized_result(plan_id, message_id)


def _messages_for_plan(plan_id: str):
    return [
        message
        for conversation in storage.list_conversations(plan_id)
        for message in storage.list_messages(conversation.conversation_id)
        if message.role == "assistant" and isinstance(message.content, dict)
    ]


def latest_restorable(plan_id: str, target_days=()):
    targets = {int(day) for day in target_days or ()}
    messages = sorted(
        (message for message in _messages_for_plan(plan_id)
         if message.content.get("applied") and (message.content.get("previous_canvas") or {}).get("nodes")),
        key=lambda message: (message.created_at, message.message_id), reverse=True,
    )
    for message in messages:
        if not targets:
            return message
        previous = message.content["previous_canvas"]
        card_ids = {node["card_id"] for node in previous["nodes"]}
        cards = [card for card in storage.list_cards(plan_id, include_archived=True) if card.card_id in card_ids]
        if all(any((card.day or 1) == day for card in cards) for day in targets):
            return message
    return None


def _legacy_restore_plan(plan, message, cards):
    previous = message.content.get("previous_plan")
    if previous:
        return deepcopy(previous)
    from . import budgeting, planning_rules, travel_bases
    from .schemas import Intent

    conversation = storage.get_conversation(message.conversation_id)
    state = (conversation.intake_state or {}) if conversation else {}
    intent_data = state.get("intent") or {}
    intent = Intent.model_validate(intent_data) if intent_data and state.get("status") == "confirmed" else None
    inferred_days = max([card.day or 1 for card in cards] or [len(plan.day_windows) or 1])
    days = intent.days if intent and intent.days else inferred_days
    windows = [deepcopy(window) for window in plan.day_windows[:days]]
    while len(windows) < days:
        windows.append({"day": len(windows) + 1, "start": "09:00", "end": "20:00"})
    texts = [
        row.content for conv in storage.list_conversations(plan.plan_id)
        for row in storage.list_messages(conv.conversation_id)
        if row.role == "user" and isinstance(row.content, str)
    ]
    windows = planning_rules.apply_day_constraints(windows, texts, days)
    patch = {"day_windows": windows}
    amount = plan.budget_amount
    party_size = plan.party_size
    if intent:
        values = {
            "destination": intent.destination,
            "party_size": intent.party_size,
            "travel_mates": intent.travel_mates,
            "budget_level": intent.budget_level or plan.budget_level,
            "transit_preference": intent.transit_preference,
        }
        party_size = intent.party_size
        amount = intent.budget_amount
        if intent.budget_scope == "per_person":
            amount = intent.budget_amount * party_size if intent.budget_amount and party_size else None
        values["budget_amount"] = amount
        patch.update(values)
    stops = plan.base_stops or []
    valid_stops = stops and min(int(stop["start_day"]) for stop in stops) == 1 and max(
        int(stop["end_day"]) for stop in stops) == days
    if not valid_stops:
        stops = travel_bases.stops_from_cards(cards, days)
    patch["base_stops"] = stops
    patch["budget_policy"] = budgeting.allocation(amount, days, party_size) if amount else {}
    return {
        key: value for key, value in patch.items()
        if key in _PLAN_FIELDS and getattr(plan, key) != value
    }


def propose_restore(plan_id: str, message_id: str, target_days=()):
    from . import canvas_order, modifications, orchestrator

    message = get_message(plan_id, message_id)
    if not message or not message.content.get("applied"):
        return None
    previous = message.content.get("previous_canvas") or {}
    if not previous.get("nodes"):
        raise ValueError("该历史版本之前没有可恢复的画板卡片。")
    plan = storage.get_plan(plan_id)
    cards = {
        card.card_id: card for card in storage.list_cards(plan_id, include_archived=True)
    }
    if target_days:
        available_days = {(cards[node["card_id"]].day or 1) for node in previous["nodes"] if node["card_id"] in cards}
        missing = [day for day in target_days if day not in available_days]
        if missing:
            raise ValueError("该历史版本没有可恢复的第" + "、".join(map(str, missing)) + "天卡片。")
    with storage._session() as session:
        interest_rows = session.exec(select(storage.CardInterest).where(storage.CardInterest.plan_id == plan_id)).all()
    interests = {row.card_id: row for row in interest_rows}
    routes = {route.route_id: route for route in storage.list_routes(plan_id)}
    preview_cards = []
    preview_routes = []
    layout = {}
    seen_routes = set()
    nodes_by_day = {}
    for node in previous["nodes"]:
        card = cards.get(node["card_id"])
        if card:
            nodes_by_day.setdefault(card.day or 1, []).append(node)
    for day in sorted(nodes_by_day):
        day_nodes = nodes_by_day[day]
        node_ids = {node["node_id"] for node in day_nodes}
        day_edges = [edge for edge in previous.get("edges", [])
                     if edge["from_node_id"] in node_ids and edge["to_node_id"] in node_ids]
        steps = canvas_order.order_day_nodes(day_nodes, day_edges, cards)
        for index, (node, incoming) in enumerate(steps):
            card = cards[node["card_id"]]
            raw = orchestrator._card_out(card)
            raw["slot_index"] = index
            raw["source_card_id"] = None
            interest = interests.get(card.card_id)
            raw["interest_data"] = {
                "poi_id": interest.poi_id if interest else None,
                "typecode": interest.typecode if interest else None,
                "features": interest.features if interest else {},
                "source": interest.source if interest else "unknown",
                "coord_system": interest.coord_system if interest else None,
            }
            preview_cards.append(raw)
            layout[card.card_id] = {
                "x": node.get("x", 40), "y": node.get("y", index * 340 + 40),
                "children_expanded": bool(node.get("children_expanded")),
            }
            if incoming and incoming.get("route_id") in routes and incoming["route_id"] not in seen_routes:
                preview_routes.append(orchestrator._route_out(routes[incoming["route_id"]]))
                seen_routes.add(incoming["route_id"])
    target_cards = [cards[raw["card_id"]] for raw in preview_cards]
    plan_patch = _legacy_restore_plan(plan, message, target_cards)
    candidate_plan = plan.model_copy(update=plan_patch)
    preview = {
        "base": modifications.signature(storage.get_canvas(plan_id)),
        "plan_base": plan_signature(plan),
        "plan_patch": plan_patch,
        "cards": preview_cards,
        "routes": preview_routes,
        "layout": layout,
        "restore_from": {"message_id": message.message_id, "version": message.content.get("version")},
        "field_source": "previous_plan" if message.content.get("previous_plan") else "confirmed_intake_and_archived_cards",
    }
    preview["quality"] = evaluate_preview(plan_id, preview)
    preview["diff"] = change_summary(plan_id, preview_cards)
    version = next_version(plan_id)
    quality = preview["quality"]
    if quality["can_apply"]:
        text = (
            f"已根据版本 {message.content.get('version')} 的历史卡片和路线生成恢复预览，"
            "尚未改变当前画板。确认后会恢复这些卡片，当前不再使用的卡片会归档。"
        )
    else:
        text = "恢复预览未通过质量检查，确认已禁用，当前画板没有改变：" + "；".join(quality["reasons"]) + "。"
    text += f"\n恢复内容：{len(preview_cards)} 张卡片、{len(preview_routes)} 条路线，共 {len(candidate_plan.day_windows)} 天。"
    content = {
        "text": text, "action": "restore", "version": version,
        "itinerary_preview": preview,
    }
    restored = storage.add_message(message.conversation_id, "assistant", content)
    supersede_previews(plan_id, restored.message_id)
    payload = {
        **preview, "message_id": restored.message_id, "version": version,
        "diff": preview["diff"], "quality": quality,
    }
    return restored, payload
