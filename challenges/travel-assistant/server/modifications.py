"""Persist local insertion proposals in messages; apply only after confirmation."""
import hashlib
import json
import re
from copy import deepcopy

from . import amap, card_images, storage, searcher, poi_features, preferences


def signature(canvas):
    return hashlib.sha256(json.dumps(canvas, sort_keys=True).encode()).hexdigest()


def latest(plan_id):
    rows = [m for conv in storage.list_conversations(plan_id)
            for m in storage.list_messages(conv.conversation_id)
            if m.role == "assistant" and isinstance(m.content, dict)
            and (m.content.get("proposal") or m.content.get("card_ids"))]
    row = max(rows, key=lambda m: m.created_at) if rows else None
    return row if row and row.content.get("proposal") else None


def pending(plan_id):
    row = latest(plan_id)
    return bool(row and not row.content.get("applied") and not row.content.get("superseded") and
                (searcher.MOCK_MODE or row.content["proposal"].get("data_source") == "amap"))


def minutes(value):
    h, m = value.split(":")
    return int(h) * 60 + int(m)


def clock(value):
    return f"{value // 60:02d}:{value % 60:02d}"


async def propose(plan, text):
    if "预算" in text or any(word in text for word in ("连锁", "大牌", "靠谱")):
        return None, "这属于预算或吃住标准调整，不应默认添加景点；行程和候选均未改变。"
    canvas = storage.get_canvas(plan.plan_id)
    cards = {c.card_id: c for c in storage.list_cards(plan.plan_id)}
    if not canvas["nodes"]:
        return None, "请先生成行程并初始化画板，再添加项目。"
    if any(w in text for w in ["替换", "换掉", "删除", "移除"]):
        return None, "当前局部修改支持添加项目；替换或删除请先在画板操作，不会重新生成整份行程。"
    coffee = "咖啡" in text or "下午茶" in text
    kind = "meal" if coffee or any(w in text for w in ["餐厅", "吃饭", "午餐", "晚餐", "吃的", "餐饮", "美食"]) else "attraction"
    category = ("shopping" if any(w in text for w in ["购物", "商场", "逛街", "商城", "买东西"]) else
                "coffee" if coffee else "meal" if kind == "meal" else
                "museum" if any(w in text for w in ["博物馆", "美术馆", "艺术馆"]) else
                "park" if "公园" in text else "attraction")
    used = {cards[n["card_id"]].title for n in canvas["nodes"]}
    pool = [p for p in await searcher.insertion_pois(plan.destination, kind, category) if p["title"] not in used]
    if not pool:
        return None, "未查到符合本次要求且尚未加入的地点，或地点接口暂不可用；没有改用其他类别，原行程保持不变。"
    pool = preferences.rank(await poi_features.enrich(pool), preferences.profile(plan.plan_id))[:3]
    match = re.search(r"第?\s*([0-9一二三四五六七八九十]+)\s*天", text)
    day_filter = None
    if match:
        raw = match.group(1)
        day_filter = int(raw) if raw.isdigit() else "一二三四五六七八九十".find(raw) + 1
    groups = {}
    for node in canvas["nodes"]:
        groups.setdefault(cards[node["card_id"]].day or 1, []).append(node)
    routes = {}
    async def route(a, b):
        key = (a["title"], b["title"])
        if key not in routes:
            routes[key] = await amap.compute_route({**a, "city": plan.destination}, {**b, "city": plan.destination}, plan.transit_preference or "auto")
        return routes[key]
    def poi(node):
        c = cards[node["card_id"]]
        return {"title": c.title, "lat": c.lat, "lng": c.lng}
    def stay(node):
        value = node.get("stay_minutes_override")
        return int(value if value is not None else cards[node["card_id"]].stay_minutes)
    choices = []
    for day, nodes in groups.items():
        if day_filter is not None and day != day_filter:
            continue
        nodes.sort(key=lambda n: (n["y"], n["x"], n["node_id"]))
        window = next((w for w in plan.day_windows if int(w["day"]) == day), {"start": "09:00", "end": "20:00"})
        start, end = minutes(window["start"]), minutes(window["end"])
        legs = []
        for a, b in zip(nodes, nodes[1:]):
            edge = next((e for e in canvas["edges"] if e["from_node_id"] == a["node_id"] and e["to_node_id"] == b["node_id"]), None)
            saved = storage.get_route(edge["route_id"]) if edge else None
            legs.append({"duration_min": saved.duration_min, "estimated": str(saved.map_image_local or '').endswith('.svg')} if saved else await route(poi(a), poi(b)))
        total = sum(stay(n) for n in nodes) + sum(r["duration_min"] for r in legs)
        for candidate in pool:
            for i in range(len(nodes) + 1):
                if i and cards[nodes[i - 1]["card_id"]].type == "hotel":
                    continue
                before, after = nodes[i - 1] if i else None, nodes[i] if i < len(nodes) else None
                r1 = await route(poi(before), candidate) if before else None
                r2 = await route(candidate, poi(after)) if after else None
                old = legs[i - 1]["duration_min"] if before and after else 0
                extra = sum(r["duration_min"] for r in [r1, r2] if r) - old
                arrival = start + sum(stay(n) for n in nodes[:i]) + sum(r["duration_min"] for r in legs[:max(0, i - 1)]) + (r1["duration_min"] if r1 else 0)
                if "下午" in text and not 12 * 60 <= arrival < 18 * 60:
                    continue
                if "上午" in text and arrival >= 12 * 60:
                    continue
                if coffee and not 9 * 60 <= arrival <= 20 * 60 - candidate["stay_minutes"]:
                    continue
                finish = start + total + extra + candidate["stay_minutes"]
                if finish > end:
                    continue
                choices.append((extra, arrival, day, i, candidate, nodes, r1, r2, finish, end))
    if not choices:
        return None, "按当前停留时间、交通估算和指定时段，没有足够空闲时间加入新项目。请先缩短停留时间或放宽当天时间窗；原行程不变。"
    extra, arrival, day, i, candidate, nodes, r1, r2, finish, end = min(choices, key=lambda x: (x[0], x[1]))
    row = {k: v for k, v in candidate.items() if k in {"title", "type", "lat", "lng", "subtitle", "stay_minutes", "opening_hours", "price_level", "facts", "tips", "source_urls"}}
    row["interest_data"] = {"poi_id": candidate.get("poi_id"), "typecode": candidate.get("typecode"),
        "features": candidate.get("interest_tags", {}), "source": candidate.get("tag_source", "unknown"),
        "coord_system": candidate.get("coord_system")}
    image = (await card_images.images_for_pois([candidate])).get(candidate.get("poi_id"))
    if image:
        row["image_local"] = image
    card = storage.create_card({**row, "plan_id": plan.plan_id, "status": "candidate", "day": day, "slot_index": i})
    before = nodes[i - 1]["node_id"] if i else None
    after = nodes[i]["node_id"] if i < len(nodes) else None
    proposal = {"card_id": card.card_id, "day": day, "before": before, "after": after,
                "data_source": candidate.get("data_source"),
                "base": signature(canvas), "route_before": r1, "route_after": r2,
                "mode": plan.transit_preference or "auto"}
    position = (f"「{cards[nodes[i - 1]['card_id']].title}」之后" if i else "当天第一个项目")
    if after:
        position += f"、在「{cards[nodes[i]['card_id']].title}」之前"
    evidence = "地点来自高德实时查询；交通按已保存路线和本次查询计算，停留时长为可修改的规划值。" if candidate.get("data_source") == "amap" else "以上使用演示地点。"
    if any(r.get("estimated") for r in routes.values()):
        evidence += "部分交通查询失败，使用了明确标注的估算耗时，请核实。"
    text = (f"建议添加「{card.title}」：第 {day} 天，{position}，预计 {clock(arrival)} 开始，停留 {card.stay_minutes} 分钟。"
            f"与原路线相比，交通估算增加 {extra} 分钟；当天预计 {clock(finish)} 结束，比时间窗结束早 {end - finish} 分钟。"
            "已在符合类别的候选中比较插入位置并优先选择绕路较少的位置。" + evidence + "点击“一键修改”才会加入画板。")
    return (card, proposal), text


def apply(plan_id):
    row = latest(plan_id)
    if not row:
        return None
    if row.content.get("applied"):
        return storage.get_canvas(plan_id)
    if row.content.get("superseded"):
        raise ValueError("这条局部建议已被新的行程版本取代，请重新提出添加请求。")
    p = row.content["proposal"]
    if not searcher.MOCK_MODE and p.get("data_source") != "amap":
        raise ValueError("这条旧建议使用演示地点，已停止应用；请重新发送添加请求，获取符合类别的真实地点。")
    canvas = storage.get_canvas(plan_id)
    if signature(canvas) != p["base"]:
        raise ValueError("画板已改变，请重新提出添加请求以重新计算位置。")
    nodes, edges = deepcopy(canvas["nodes"]), deepcopy(canvas["edges"])
    by_id = {n["node_id"]: n for n in nodes}
    anchor = by_id.get(p["after"]) or by_id.get(p["before"])
    y = anchor["y"] if p["after"] else anchor["y"] + 340
    for node in nodes:
        c = storage.get_card(node["card_id"])
        if c.day == p["day"] and node["y"] >= y:
            node["y"] += 340
    node = {"node_id": storage.new_id("node"), "card_id": p["card_id"], "x": anchor["x"], "y": y, "stay_minutes_override": None}
    nodes.append(node)
    edges = [e for e in edges if not (e["from_node_id"] == p["before"] and e["to_node_id"] == p["after"])]
    by_id[node["node_id"]] = node
    for src, dst, info in [(p["before"], node["node_id"], p["route_before"]), (node["node_id"], p["after"], p["route_after"])]:
        if not src or not dst:
            continue
        a, b = storage.get_card(by_id[src]["card_id"]), storage.get_card(by_id[dst]["card_id"])
        route = storage.create_route({"plan_id": plan_id, "from_card_id": a.card_id, "to_card_id": b.card_id,
            "from_name": a.title, "to_name": b.title, "mode": info.get("mode", p["mode"]),
            **{k: info[k] for k in ["duration_min", "distance_km", "map_image_local", "steps_text", "source_urls"] if k in info}})
        edges.append({"edge_id": storage.new_id("edge"), "from_node_id": src, "to_node_id": dst, "route_id": route.route_id})
    result = storage.save_canvas(plan_id, nodes, edges, event_source="confirmed_insertion")
    storage.update_card(p["card_id"], {"status": "planned"})
    with storage._session() as session:
        saved = session.get(storage.Message, row.message_id)
        saved.content = {**saved.content, "applied": True}
        session.add(saved)
        session.commit()
    return result
