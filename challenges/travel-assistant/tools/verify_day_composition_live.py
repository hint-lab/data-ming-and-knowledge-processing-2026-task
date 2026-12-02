"""Real AMap compose-day verification in an isolated database; never writes the source DB."""
import asyncio
import json
import sqlite3
import tempfile
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

from sqlmodel import SQLModel, create_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import (
    amap, assembler, card_images, conversation_actions, inspiration_storage, itinerary_versions,
    mapview, orchestrator, retriever, storage,
)

SOURCE_PLAN_ID = "plan_54a0f384b56e"
FIRST = "杭州一日游，早上去从杭州站出，玩一个景点，吃完中饭玩两个景点，再吃晚饭，然后返程回到杭州站。你帮我顺路找两家靠谱的餐厅，再按照顺路把这三个景点和两个餐厅串起来"
TABLES = ("plans", "conversations", "messages", "cards", "routecards", "canvasnodes", "canvasedges", "behavior_events")


def source_state():
    connection = sqlite3.connect("file:data/travel.db?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES}
        rows = connection.execute(
            "SELECT * FROM cards WHERE plan_id=? AND status='planned' AND type='attraction' ORDER BY created_at",
            (SOURCE_PLAN_ID,),
        ).fetchall()
        interests = {
            row["card_id"]: dict(row) for row in connection.execute(
                "SELECT * FROM card_interests WHERE plan_id=?", (SOURCE_PLAN_ID,),
            )
        }
        return counts, [dict(row) for row in rows], interests
    finally:
        connection.close()


async def main():
    before, rows, interests = source_state()
    if len(rows) != 3:
        raise RuntimeError(f"Expected three source attractions, found {len(rows)}")
    with tempfile.TemporaryDirectory(prefix="compose-live-") as directory:
        original = storage.DATA_DIR, storage.DB_PATH, storage.engine
        try:
            storage.DATA_DIR = Path(directory)
            storage.DB_PATH = storage.DATA_DIR / "travel.db"
            storage.engine = create_engine(f"sqlite:///{storage.DB_PATH}", connect_args={"check_same_thread": False})
            SQLModel.metadata.create_all(storage.engine)
            plan = storage.create_plan({
                "name": "杭州组合真实隔离验收", "destination": "杭州",
                "day_windows": [{"day": 1, "start": "09:00", "end": "22:00" if "--extend-window" in sys.argv else "20:00"}],
            })
            cards = []
            for row in rows:
                interest = interests.get(row["card_id"]) or {}
                cards.append(storage.create_card({
                    "card_id": row["card_id"], "plan_id": plan.plan_id, "type": row["type"],
                    "title": row["title"], "subtitle": row["subtitle"], "city": row["city"],
                    "stay_minutes": row["stay_minutes"], "lat": row["lat"], "lng": row["lng"],
                    "opening_hours": row["opening_hours"], "facts": json.loads(row["facts"]),
                    "tips": json.loads(row["tips"]), "links": json.loads(row["links"]),
                    "source_urls": json.loads(row["source_urls"]), "status": "planned",
                    "interest_data": {
                        "poi_id": interest.get("poi_id"), "typecode": interest.get("typecode"),
                        "features": json.loads(interest.get("features") or "{}"),
                        "source": interest.get("source") or "amap", "coord_system": interest.get("coord_system"),
                    },
                }))
            storage.save_canvas(plan.plan_id, [
                {"node_id": f"live-node-{index}", "card_id": card.card_id, "x": index * 300, "y": 0}
                for index, card in enumerate(cards)
            ], [])
            conv = storage.create_conversation(plan.plan_id)
            decision = conversation_actions.ActionDecision("compose_day", "真实隔离验收", ("meal",), (1,))
            with patch.object(amap, "MEDIA_DIR", Path(directory) / "route_maps"), \
                 patch.object(card_images, "MEDIA_DIR", Path(directory) / "media"), \
                 patch.object(assembler, "_polish_batch", new=AsyncMock(return_value={})), \
                 patch.object(assembler.card_images, "photos_for_pois", new=AsyncMock(return_value={})), \
                 patch.object(retriever, "index", lambda *args, **kwargs: None), \
                 patch.object(mapview, "ROUTE_ENABLED", False):
                events = [event async for event in orchestrator._handle_compose_day(plan, conv, decision, FIRST, {})]
                preview_event = next((event for event in events if event["event"] == "preview"), None)
                output = {"preview": bool(preview_event), "applied": False}
                if preview_event:
                    preview = preview_event["data"]
                    applied = itinerary_versions.apply(plan.plan_id, preview["message_id"])
                    canvas = storage.get_canvas(plan.plan_id)
                    map_data = await mapview.build_map(plan.plan_id)
                    assert len(applied["routes"]) == 6
                    assert len(canvas["nodes"]) == 5 and len(canvas["edges"]) == 4
                    assert len(map_data["points"]) == 7
                    output.update({
                        "applied": True, "cards": len(applied["cards"]), "routes": len(applied["routes"]),
                        "nodes": len(canvas["nodes"]), "edges": len(canvas["edges"]),
                        "timing": preview["quality"]["timing"],
                        "sequence": [card["title"] for card in preview["cards"]],
                    })
                else:
                    latest = storage.list_messages(conv.conversation_id)[-1].content
                    failure = latest.get("generation_failure") or {}
                    assert len(storage.list_cards(plan.plan_id)) == 3
                    assert len(storage.list_routes(plan.plan_id)) == 0
                    assert len(storage.get_canvas(plan.plan_id)["nodes"]) == 3
                    output.update({"blocked": latest["text"], "reasons": (failure.get("quality") or {}).get("reasons", [])})
            after, _, _ = source_state()
            assert before == after, {"before": before, "after": after}
            output["source_db_unchanged"] = True
            print(json.dumps(output, ensure_ascii=False, indent=2))
        finally:
            storage.engine.dispose()
            storage.DATA_DIR, storage.DB_PATH, storage.engine = original


if __name__ == "__main__":
    asyncio.run(main())
