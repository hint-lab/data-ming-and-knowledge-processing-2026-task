"""模型只输出候选编号；最终可行性由当前排程与质量门禁复核。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from . import llm, planning_rules

TYPE_LABEL = {"attraction": "景点", "meal": "餐饮", "hotel": "住宿"}
MAX_PROMPT_CANDIDATES = 30


def _candidate_lines(items: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for item in items:
        bits = [f"[{item['cid']}] {item['title']}"]
        category = (item.get("poi_type") or "").split(";")[-1] or ""
        if category:
            bits.append(category)
        if item.get("brand"):
            bits.append(f"品牌线索:{item['brand']}")
        if item.get("hotel_stars"):
            bits.append("星级线索:" + "/".join(str(value) for value in item["hotel_stars"]))
        if item.get("matched_queries"):
            bits.append("匹配检索:" + "/".join(item["matched_queries"][:3]))
        if item.get("rating"):
            bits.append(f"评分{item['rating']:g}")
        if item.get("cost"):
            bits.append(f"人均{item['cost']:g}元")
        if item.get("district"):
            bits.append(item["district"])
        if item.get("opening_hours"):
            bits.append(item["opening_hours"][:24])
        lines.append("｜".join(bits))
    return lines


def _skeleton_lines(skeleton: Any) -> List[str]:
    by_day: Dict[int, List[Any]] = {}
    for slot in getattr(skeleton, "slots", []):
        by_day.setdefault(slot.day, []).append(slot)
    lines = []
    for day in sorted(by_day):
        parts = [f"#{s.slot_index} {TYPE_LABEL.get(s.slot_type, s.slot_type)} {s.start}-{s.end}"
                 for s in sorted(by_day[day], key=lambda s: s.slot_index)]
        lines.append(f"第{day}天：" + "；".join(parts))
    return lines


def _prompt(skeleton: Any, pool: Dict[str, List[Dict[str, Any]]], constraints: Dict[str, Any]) -> str:
    blocks = []
    for poi_type in ("attraction", "meal", "hotel"):
        items = (pool.get(poi_type) or [])[:MAX_PROMPT_CANDIDATES]
        if not items:
            continue
        blocks.append(f"{TYPE_LABEL[poi_type]}候选（只能用这些编号）：\n" + "\n".join(_candidate_lines(items)))
    interests = "、".join(constraints.get("interests") or []) or "无特别偏好"
    foods = "、".join(constraints.get("food_preferences") or []) or "无特殊要求"
    hard_constraints = "；".join(planning_rules.day_constraint_labels(constraints.get("day_windows") or [])) or "无"
    preferences_json = json.dumps(constraints.get("requirements") or {}, ensure_ascii=False)
    return (
        "你是行程排程器。下面是从高德搜到的真实地点候选，以及每天的时间槽位。"
        "请从候选里为每个槽位挑一个最合适的地点，输出 JSON，不要解释、不要 Markdown。\n"
        f"城市：{constraints.get('destination', '')}；天数：{constraints.get('days', 0)}；"
        f"同伴：{constraints.get('mates_label', '未确认')}；预算：{constraints.get('budget_label', '中等')}；"
        f"交通：{constraints.get('transit_label', '不限')}；兴趣：{interests}；饮食：{foods}\n"
        f"首尾日硬约束：{hard_constraints}\n"
        f"完整住宿、餐饮和玩法偏好：{preferences_json}\n\n"
        "槽位（每个都要填，type 必须对应上面同类的候选）：\n" + "\n".join(_skeleton_lines(skeleton)) +
        "\n\n规则：\n"
        "1. 只能使用候选清单里的编号；不要写地点名、评分、价格，也不要编造清单外的地点。\n"
        "2. 景点（attraction）整趟行程不重复；餐厅（meal）同一天内不重复；住宿（hotel）可连住。\n"
        "3. 同一天的景点和餐厅尽量在同一片区域；午餐靠上午景点，晚餐靠下午景点，住宿靠活动区域。\n"
        "4. 住宿默认连住同一家，除非用户明确要求换酒店；首尾日硬约束不可改变。\n"
        "5. 你要逐槽判断偏好适配，不能只按评分选择。连锁品牌或四/五星是或关系，未知不能当作满足；游乐为主时优先真实游乐和体验类候选。\n"
        "6. 每个槽位给一个 cid；没有合格候选就留空数组项，不要用不匹配地点凑数。\n"
        '输出格式：{"plan":[{"day":1,"slots":[{"slot_index":0,"cid":"A01"}]}]}\n\n'
        + "\n\n".join(blocks)
    )


def _parse_plan(data: Any) -> List[Dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    plan = data.get("plan")
    if not isinstance(plan, list):
        return []
    rows: List[Dict[str, Any]] = []
    for day_block in plan:
        if not isinstance(day_block, dict):
            continue
        try:
            day = int(day_block.get("day"))
        except (TypeError, ValueError):
            continue
        slots = day_block.get("slots")
        if not isinstance(slots, list):
            continue
        for row in slots:
            if not isinstance(row, dict):
                continue
            try:
                slot_index = int(row.get("slot_index"))
            except (TypeError, ValueError):
                continue
            cid = row.get("cid")
            if isinstance(cid, str) and cid.strip():
                rows.append({"day": day, "slot_index": slot_index, "cid": cid.strip()})
    return rows


def _apply(skeleton: Any, pool: Dict[str, List[Dict[str, Any]]], rows: List[Dict[str, Any]]
           ) -> Tuple[Dict[Tuple[int, int], Dict[str, Any]], int]:
    by_cid: Dict[str, Dict[str, Any]] = {}
    for items in pool.values():
        for item in items:
            by_cid[item["cid"]] = item
    slots = {(s.day, s.slot_index): s for s in getattr(skeleton, "slots", [])}
    used_attractions: set = set()
    used_meals_by_day: Dict[int, set] = {}
    selection: Dict[Tuple[int, int], Dict[str, Any]] = {}
    dropped = 0
    for row in rows:
        key = (row["day"], row["slot_index"])
        slot = slots.get(key)
        item = by_cid.get(row["cid"])
        if not slot or not item:
            dropped += 1
            continue
        if key in selection or item["type"] != slot.slot_type:
            dropped += 1
            continue
        if slot.slot_type == "attraction":
            if item["cid"] in used_attractions:
                dropped += 1
                continue
            used_attractions.add(item["cid"])
        if slot.slot_type == "meal":
            day_meals = used_meals_by_day.setdefault(row["day"], set())
            if item["cid"] in day_meals:
                dropped += 1
                continue
            day_meals.add(item["cid"])
        selection[key] = item
    return selection, dropped


async def schedule(
    skeleton: Any,
    pool: Dict[str, List[Dict[str, Any]]],
    *,
    destination: str,
    days: int,
    mates_label: str = "未确认",
    budget_label: str = "中等",
    transit_label: str = "不限",
    interests: Optional[List[str]] = None,
    food_preferences: Optional[List[str]] = None,
    day_windows: Optional[List[Dict[str, Any]]] = None,
    requirements: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    constraints = {"destination": destination, "days": days, "mates_label": mates_label,
                   "budget_label": budget_label, "transit_label": transit_label,
                   "interests": interests or [], "food_preferences": food_preferences or [],
                   "day_windows": day_windows or [], "requirements": requirements or {}}
    selection: Dict[Tuple[int, int], Dict[str, Any]] = {}
    source, dropped, prompt_chars = "fallback", 0, 0
    if llm.llm_ready() and any(pool.values()):
        prompt = _prompt(skeleton, pool, constraints)
        prompt_chars = len(prompt)
        try:
            raw = await llm.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=1800)
            rows = _parse_plan(llm.extract_json(raw))
            if rows:
                selection, dropped = _apply(skeleton, pool, rows)
                source = "llm"
        except Exception:
            source = "fallback"
    return {
        "selection": selection,
        "meta": {"source": source, "from_model": len(selection), "dropped": dropped,
                 "prompt_chars": prompt_chars, "slots": len(getattr(skeleton, "slots", []))},
    }
