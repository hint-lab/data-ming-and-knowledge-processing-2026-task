"""Event-derived EMA profile, shared POI dimensions, and deterministic reranking."""
import re
from sqlalchemy import text
from sqlmodel import select
from . import interests, storage

CUES = r"没那么喜欢|不太喜欢|不是很喜欢|不是不喜欢|并非不喜欢|不讨厌|无所谓|没有偏好|不再喜欢|不喜欢|讨厌|不想去|不要推荐|不要安排|别推荐|居然|喜欢|偏爱|爱逛|想看"
NEUTRAL = {"不是不喜欢", "并非不喜欢", "不讨厌", "无所谓", "没有偏好"}
NEGATIVE = {"没那么喜欢", "不太喜欢", "不是很喜欢", "不再喜欢", "不喜欢", "讨厌", "不想去", "不要推荐", "不要安排", "别推荐", "居然"}


def explicit_feedback(text):
    changes = {}
    for clause in re.split(r"[，。；！？,;!?\n]|但是|不过|而是|但", text):
        if any(word in clause for word in ("如果", "假如", "是否", "你喜欢", "去过", "时间不够", "太远", "预算不足")):
            continue
        matches = list(re.finditer(CUES, clause))
        for i, match in enumerate(matches):
            cue = match.group()
            subject = clause[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(clause)]
            direction = 0 if cue in NEUTRAL else -1 if cue in NEGATIVE else 1
            evidence = clause[match.start():matches[i + 1].start() if i + 1 < len(matches) else len(clause)].strip()
            for tag in interests.text_tags(subject):
                changes[tag] = {"tag": tag, "direction": direction, "evidence": evidence}
    return list(changes.values())


def validated_feedback(text, feedback):
    """Model evidence must quote this message, never history or inferred constraints."""
    valid = {}
    for row in feedback if isinstance(feedback, list) else []:
        if not isinstance(row, dict):
            continue
        tag, direction, evidence = row.get("tag"), row.get("direction"), row.get("evidence")
        if not isinstance(tag, str) or tag not in interests.LABELS or type(direction) is not int or direction not in (-1, 0, 1):
            continue
        if not isinstance(evidence, str) or not evidence or evidence not in text:
            continue
        if any(w in evidence for w in ("如果", "假如", "去过", "时间不够", "太远", "预算不足")):
            continue
        if not re.search(CUES + r"|热爱|厌恶|感兴趣|没兴趣|不感兴趣", evidence):
            continue
        valid[tag] = {"tag": tag, "direction": direction, "evidence": evidence}
    valid.update({row["tag"]: row for row in explicit_feedback(text)})
    return list(valid.values())


def record_statement(plan_id, message_id, conversation_id, text, feedback=None):
    rows = validated_feedback(text, feedback or [])
    changes = {row["tag"]: row["direction"] for row in rows}
    if not changes:
        return changes
    with storage._session() as session:
        event_id = "preference_" + message_id
        if not session.get(storage.BehaviorEvent, event_id):
            session.add(storage.BehaviorEvent(event_id=event_id, plan_id=plan_id,
                kind="preference", source="conversation" if conversation_id else "correction",
                conversation_id=conversation_id, details={"values": changes, "evidence": rows,
                    "reason": text[:300], "reset": conversation_id is None or "纠正" in text}))
            session.commit()
    return changes


def canvas_events(session, plan_id, before, after, source):
    old = {n["card_id"]: n for n in before}
    new = {n["card_id"]: n for n in after}
    for card_id in sorted(old.keys() | new.keys()):
        kind = "add" if card_id not in old else "remove" if card_id not in new else "move"
        if kind == "move" and all(old[card_id].get(k) == new[card_id].get(k)
                                  for k in ("node_id", "x", "y", "stay_minutes_override")):
            continue
        card = session.get(storage.Card, card_id)
        feature = session.get(storage.CardInterest, card_id)
        session.add(storage.BehaviorEvent(plan_id=plan_id, card_id=card_id,
            kind=kind, source=source, details={"tags": feature.features if feature else {},
                "tag_source": feature.source if feature else "unknown", "poi_id": feature.poi_id if feature else None,
                "title": card.title, "day": card.day, "type": card.type,
                "before": old.get(card_id), "after": new.get(card_id)}))


def profile(plan_id):
    with storage._session() as session:
        events = session.exec(select(storage.BehaviorEvent).where(
            storage.BehaviorEvent.plan_id == plan_id).order_by(
                storage.BehaviorEvent.created_at, text("behavior_events.rowid"))).all()
    # One positive signal per POI/card. Ordinary removal is not negative feedback.
    additions, applied, undo, redo, legacy_active = {}, set(), {}, {}, {}
    inverse = {"add": "remove", "remove": "add", "move": "move"}
    for event in events:
        if event.kind not in inverse:
            continue
        cid = event.card_id
        if event.source == "history":
            if event.kind in ("add", "remove"):
                legacy_active[cid] = event.kind == "add"
            continue
        if event.source in ("undo", "redo"):
            source_stack = undo.setdefault(cid, []) if event.source == "undo" else redo.setdefault(cid, [])
            if not source_stack:
                continue
            original = source_stack[-1]
            expected = inverse[original.kind] if event.source == "undo" else original.kind
            if event.kind != expected:
                continue
            source_stack.pop()
            target = redo.setdefault(cid, []) if event.source == "undo" else undo.setdefault(cid, [])
            target.append(original)
            if original.kind == "add":
                if event.source == "undo": applied.discard(original.event_id)
                else: applied.add(original.event_id)
            continue
        undo.setdefault(cid, []).append(event)
        redo[cid] = []
        if event.kind == "add":
            additions.setdefault(cid, []).append(event)
            applied.add(event.event_id)
    learning = set()
    for cid, added in additions.items():
        if legacy_active.get(cid, True):
            first = next((e for e in added if e.event_id in applied), None)
            if first: learning.add(first.event_id)
    dimensions = {tag: {"label": label, "preference": 0.5, "evidence": 0.0,
        "weight": 0.0, "confidence": "暂无证据", "reason": "尚未记录偏好"} for tag, label in interests.LABELS.items()}
    learned_pois = set()
    for event in events:
        if event.kind == "preference":
            updates, alpha = event.details.get("values", {}), 0.3
        elif event.event_id in learning:
            identity = event.details.get("poi_id") or event.card_id
            if identity in learned_pois:
                continue
            learned_pois.add(identity)
            updates, alpha = {tag: 1 for tag in event.details.get("tags", {})}, 0.1
        else:
            continue
        for tag, direction in updates.items():
            if tag not in dimensions:
                continue
            item = dimensions[tag]
            if event.kind == "preference" and (direction == 0 or event.details.get("reset")):
                item.update(preference=0.5, evidence=0.0)
            if direction:
                item["preference"] = (1 - alpha) * item["preference"] + alpha * (1 if direction > 0 else 0)
                item["evidence"] = 1 - (1 - item["evidence"]) * (1 - alpha)
            item["confidence"] = "明确表达" if event.kind == "preference" else "弱反馈"
            item["reason"] = event.details.get("reason") or "主动加入：" + event.details.get("title", "")
    for item in dimensions.values():
        item["weight"] = round(item["evidence"] * (2 * item["preference"] - 1), 6)
        item["preference"] = round(item["preference"], 6)
        item["evidence"] = round(item["evidence"], 6)
    return {"scope": "当前计划持久化；不跨计划共享", "dimensions": dimensions,
        "event_count": len(events), "events": [dict(event_id=e.event_id, kind=e.kind,
            card_id=e.card_id, source=e.source, created_at=e.created_at.isoformat(), details=e.details)
            for e in events[-30:]],
        "note": "偏好初始0.5，明确反馈α=0.3，主动添加α=0.1。删除、拖动和自动生成不更新兴趣；撤销取消对应学习。"}


def clear(plan_id):
    with storage._session() as session:
        for event in session.exec(select(storage.BehaviorEvent).where(storage.BehaviorEvent.plan_id == plan_id)).all():
            session.delete(event)
        session.commit()


def rank(pois, current_profile):
    from .poi_features import valid_features
    dimensions = current_profile["dimensions"]
    ranked = []
    for poi in pois:
        tags = valid_features(poi.get("interest_tags"))
        matched = [(tag, dimensions[tag]) for tag in tags if tag in dimensions and dimensions[tag]["weight"]]
        score = sum(item["weight"] * tags[tag] for tag, item in matched) / (sum(tags.values()) + 1e-9)
        reasons = [f"{interests.LABELS[tag]}：{'优先' if item['weight'] > 0 else '降低优先级'}（{item['confidence']}）" for tag, item in matched]
        if reasons:
            reasons.append("标签来源：" + {"amap_typecode": "高德分类", "llm_grounded": "模型依据原文推断",
                "demo_annotation": "演示标注，非实时数据"}.get(poi.get("tag_source"), "未知"))
        ranked.append((score, {**poi, "profile_score": round(score, 6), "recommendation_reason": "；".join(reasons)}))
    # Stable ties preserve the provider order. No fabricated scores for unknown tags.
    return [poi for _, poi in sorted(ranked, key=lambda pair: -pair[0])]

