"""SQLite persistence via sqlmodel (design doc §4). All CRUD lives here."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, Column, String, text
from sqlmodel import Field, Session, SQLModel, create_engine, select

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "travel.db"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ------------------------------------------------------------------ tables
class BehaviorEvent(SQLModel, table=True):
    __tablename__ = "behavior_events"
    event_id: str = Field(default_factory=lambda: new_id("event"), primary_key=True)
    plan_id: str = Field(index=True)
    conversation_id: Optional[str] = None
    card_id: Optional[str] = None
    kind: str
    source: str
    details: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_utcnow)


class PoiTagCache(SQLModel, table=True):
    __tablename__ = "poi_tag_cache"
    cache_key: str = Field(primary_key=True)
    features: Dict[str, float] = Field(default_factory=dict, sa_column=Column(JSON))
    source: str


class CardInterest(SQLModel, table=True):
    __tablename__ = "card_interests"
    card_id: str = Field(primary_key=True)
    plan_id: str = Field(index=True)
    poi_id: Optional[str] = None
    typecode: Optional[str] = None
    features: Dict[str, float] = Field(default_factory=dict, sa_column=Column(JSON))
    source: str = "unknown"
    coord_system: Optional[str] = None


class Plan(SQLModel, table=True):
    __tablename__ = "plans"
    plan_id: str = Field(default_factory=lambda: new_id("plan"), primary_key=True)
    name: str
    destination: str = ""
    budget_level: str = "moderate"
    budget_amount: Optional[int] = None
    party_size: Optional[int] = None
    quality_preferences: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    budget_policy: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    base_stops: List[Dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    transit_preference: Optional[str] = Field(default=None, sa_column=Column(String))
    travel_mates: Optional[str] = None
    day_windows: List[Dict[str, Any]] = Field(
        default_factory=lambda: [{"day": 1, "start": "09:00", "end": "20:00"}],
        sa_column=Column(JSON),
    )
    created_at: datetime = Field(default_factory=_utcnow)


class Conversation(SQLModel, table=True):
    __tablename__ = "conversations"
    conversation_id: str = Field(default_factory=lambda: new_id("conv"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    title: str = "新对话"
    intake_state: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_utcnow)


class Message(SQLModel, table=True):
    __tablename__ = "messages"
    message_id: str = Field(default_factory=lambda: new_id("msg"), primary_key=True)
    conversation_id: str = Field(foreign_key="conversations.conversation_id", index=True)
    role: str  # user / assistant
    content: Any = Field(sa_column=Column(JSON))  # user: str; assistant: {text, cards, routes, ...}
    created_at: datetime = Field(default_factory=_utcnow)


class Card(SQLModel, table=True):
    __tablename__ = "cards"
    card_id: str = Field(default_factory=lambda: new_id("card"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    type: str  # hotel / attraction / meal
    title: str
    subtitle: str = ""
    city: Optional[str] = Field(default=None, sa_column=Column(String))
    stay_minutes: int = 90
    image_local: Optional[str] = Field(default=None, sa_column=Column(String))
    lat: Optional[float] = None
    lng: Optional[float] = None
    price_level: Optional[str] = Field(default=None, sa_column=Column(String))
    opening_hours: Optional[str] = Field(default=None, sa_column=Column(String))
    facts: List[Dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    tips: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    links: List[Dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    source_urls: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    status: str = "planned"
    day: Optional[int] = None
    end_day: Optional[int] = None
    slot_index: Optional[int] = None
    created_at: datetime = Field(default_factory=_utcnow)


class CardChild(SQLModel, table=True):
    __tablename__ = "card_children"
    child_id: str = Field(default_factory=lambda: new_id("child"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    card_id: str = Field(foreign_key="cards.card_id", index=True)
    kind: str = "generic"
    title: str
    details: str = ""
    image_local: Optional[str] = Field(default=None, sa_column=Column(String))
    source_urls: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    order_index: int = 0
    created_at: datetime = Field(default_factory=_utcnow)


class RouteCard(SQLModel, table=True):
    __tablename__ = "routecards"
    route_id: str = Field(default_factory=lambda: new_id("route"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    from_card_id: str = Field(foreign_key="cards.card_id")
    to_card_id: str = Field(foreign_key="cards.card_id")
    from_name: str = ""
    to_name: str = ""
    mode: str = "walk"
    mode_user_confirmed: bool = False
    distance_km: float = 0.0
    duration_min: int = 0
    map_image_local: Optional[str] = Field(default=None, sa_column=Column(String))
    steps_text: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    source_urls: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=_utcnow)


class CanvasNode(SQLModel, table=True):
    __tablename__ = "canvasnodes"
    node_id: str = Field(default_factory=lambda: new_id("node"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    card_id: str = Field(foreign_key="cards.card_id")
    x: float = 0.0
    y: float = 0.0
    stay_minutes_override: Optional[int] = Field(default=None, sa_column=Column(String))


class CanvasNodeView(SQLModel, table=True):
    __tablename__ = "canvas_node_views"
    node_id: str = Field(primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    children_expanded: bool = False


class CanvasEdge(SQLModel, table=True):
    __tablename__ = "canvasedges"
    edge_id: str = Field(default_factory=lambda: new_id("edge"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    from_node_id: str
    to_node_id: str
    route_id: str


class PhotoSpot(SQLModel, table=True):
    __tablename__ = "photo_spots"
    spot_id: str = Field(default_factory=lambda: new_id("spot"), primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    card_id: Optional[str] = Field(default=None, sa_column=Column(String))
    title: str
    scene: str = "street"
    day: Optional[int] = None
    poi_id: Optional[str] = Field(default=None, sa_column=Column(String))
    lat: Optional[float] = None
    lng: Optional[float] = None
    best_time: str = ""
    angle: str = ""
    composition: str = ""
    tips: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    props: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    tags: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    source_urls: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    source: str = "rule"
    image_local: str = ""
    order_index: int = 0
    checked_at: Optional[datetime] = Field(default=None)
    note: str = ""
    created_at: datetime = Field(default_factory=_utcnow)


class PlaceReputation(SQLModel, table=True):
    __tablename__ = "place_reputations"
    card_id: str = Field(primary_key=True)
    plan_id: str = Field(foreign_key="plans.plan_id", index=True)
    score: float = 50.0
    label: str = ""
    confidence: float = 0.0
    opinions: int = 0
    sources: int = 0
    engine: str = "reputation-v1"
    payload: Dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    updated_at: datetime = Field(default_factory=_utcnow)


def _migrate_plan_nullability() -> None:
    raw = engine.raw_connection()
    try:
        columns = {row[1]: row for row in raw.execute("PRAGMA table_info(plans)").fetchall()}
        if not columns or (not columns["party_size"][3] and not columns["travel_mates"][3]):
            return
        foreign_keys = raw.execute("PRAGMA foreign_keys").fetchone()[0]
        auxiliary = raw.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE tbl_name='plans' AND type IN ('index', 'trigger') AND sql IS NOT NULL"
        ).fetchall()
        raw.execute("PRAGMA foreign_keys=OFF")
        try:
            raw.execute("BEGIN IMMEDIATE")
            raw.execute("""
                CREATE TABLE plans_new (
                    plan_id VARCHAR NOT NULL,
                    name VARCHAR NOT NULL,
                    destination VARCHAR NOT NULL,
                    budget_level VARCHAR NOT NULL,
                    transit_preference VARCHAR,
                    travel_mates VARCHAR,
                    day_windows JSON,
                    created_at DATETIME NOT NULL,
                    budget_amount INTEGER,
                    party_size INTEGER,
                    quality_preferences JSON NOT NULL DEFAULT '{}',
                    budget_policy JSON NOT NULL DEFAULT '{}',
                    base_stops JSON NOT NULL DEFAULT '[]',
                    PRIMARY KEY (plan_id)
                )
            """)
            names = (
                "plan_id, name, destination, budget_level, transit_preference, travel_mates, "
                "day_windows, created_at, budget_amount, party_size, quality_preferences, "
                "budget_policy, base_stops"
            )
            raw.execute(f"INSERT INTO plans_new ({names}) SELECT {names} FROM plans")
            raw.execute("DROP TABLE plans")
            raw.execute("ALTER TABLE plans_new RENAME TO plans")
            for _, _, statement in auxiliary:
                raw.execute(statement)
            violations = raw.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise RuntimeError(f"plan nullability migration broke foreign keys: {violations[:3]}")
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.execute(f"PRAGMA foreign_keys={foreign_keys}")
    finally:
        raw.close()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SQLModel.metadata.create_all(engine)
    migrations = {
        "plans": {
            "budget_amount": "INTEGER",
            "party_size": "INTEGER",
            "quality_preferences": "JSON NOT NULL DEFAULT '{}'",
            "budget_policy": "JSON NOT NULL DEFAULT '{}'",
            "base_stops": "JSON NOT NULL DEFAULT '[]'",
        },
        "conversations": {"intake_state": "JSON NOT NULL DEFAULT '{}'"},
        "cards": {"city": "VARCHAR", "end_day": "INTEGER"},
        "photo_spots": {"image_local": "VARCHAR DEFAULT ''"},
    }
    with engine.begin() as conn:
        for table, columns in migrations.items():
            existing = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")}
            for name, declaration in columns.items():
                if name not in existing:
                    conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
    _migrate_plan_nullability()


def _session() -> Session:
    return Session(engine)


# ------------------------------------------------------------------- plans
def create_plan(data: Dict[str, Any]) -> Plan:
    with _session() as s:
        plan = Plan(**data)
        s.add(plan)
        s.commit()
        s.refresh(plan)
        return plan


def list_plans() -> List[Plan]:
    with _session() as s:
        return list(s.exec(select(Plan).order_by(Plan.created_at.desc())).all())


def get_plan(plan_id: str) -> Optional[Plan]:
    with _session() as s:
        return s.get(Plan, plan_id)


def update_plan(plan_id: str, patch: Dict[str, Any]) -> Optional[Plan]:
    with _session() as s:
        plan = s.get(Plan, plan_id)
        if not plan:
            return None
        for k, v in patch.items():
            setattr(plan, k, v)
        s.add(plan)
        s.commit()
        s.refresh(plan)
        return plan


def delete_plan(plan_id: str) -> bool:
    with _session() as s:
        plan = s.get(Plan, plan_id)
        if not plan:
            return False
        from .inspiration_storage import remove_plan
        remove_plan(s, plan_id)
        for model, col in (
            (BehaviorEvent, BehaviorEvent.plan_id),
            (CardInterest, CardInterest.plan_id),
            (PhotoSpot, PhotoSpot.plan_id),
            (PlaceReputation, PlaceReputation.plan_id),
            (CardChild, CardChild.plan_id),
            (Message, Message.conversation_id),
            (Conversation, Conversation.plan_id),
            (CanvasEdge, CanvasEdge.plan_id),
            (CanvasNodeView, CanvasNodeView.plan_id),
            (CanvasNode, CanvasNode.plan_id),
            (RouteCard, RouteCard.plan_id),
            (Card, Card.plan_id),
        ):
            if model is Message:
                conv_ids = [c.conversation_id for c in s.exec(select(Conversation).where(Conversation.plan_id == plan_id)).all()]
                if conv_ids:
                    for m in s.exec(select(Message).where(Message.conversation_id.in_(conv_ids))).all():
                        s.delete(m)
            else:
                for row in s.exec(select(model).where(col == plan_id)).all():
                    s.delete(row)
        s.delete(plan)
        s.commit()
        return True


# ---------------------------------------------------------- conversations
def conversation_title(value: str, limit: int = 18) -> str:
    text = " ".join(str(value or "").split()) or "新对话"
    return text if len(text) <= limit else text[:limit - 1] + "…"


def create_conversation(plan_id: str, title: str = "新对话") -> Conversation:
    with _session() as s:
        conv = Conversation(plan_id=plan_id, title=conversation_title(title))
        s.add(conv)
        s.commit()
        s.refresh(conv)
        return conv


def list_conversations(plan_id: str) -> List[Conversation]:
    with _session() as s:
        return list(s.exec(select(Conversation).where(Conversation.plan_id == plan_id).order_by(Conversation.created_at)).all())


def get_conversation(conv_id: str) -> Optional[Conversation]:
    with _session() as s:
        return s.get(Conversation, conv_id)


def rename_conversation(conv_id: str, title: str) -> Optional[Conversation]:
    with _session() as s:
        conv = s.get(Conversation, conv_id)
        if not conv:
            return None
        conv.title = conversation_title(title)
        s.add(conv)
        s.commit()
        s.refresh(conv)
        return conv


def save_intake_state(conv_id: str, state: Dict[str, Any]) -> Optional[Conversation]:
    with _session() as s:
        conv = s.get(Conversation, conv_id)
        if not conv:
            return None
        conv.intake_state = state
        s.add(conv)
        s.commit()
        s.refresh(conv)
        return conv


def list_messages(conv_id: str) -> List[Message]:
    with _session() as s:
        return list(s.exec(select(Message).where(Message.conversation_id == conv_id).order_by(Message.created_at, Message.message_id)).all())


def add_message(conv_id: str, role: str, content: Any) -> Message:
    with _session() as s:
        msg = Message(conversation_id=conv_id, role=role, content=content)
        s.add(msg)
        s.commit()
        s.refresh(msg)
        return msg


def record_action(plan_id: str, conversation_id: str, action: str, reason: str, **details: Any) -> None:
    with _session() as s:
        s.add(BehaviorEvent(plan_id=plan_id, conversation_id=conversation_id, kind="conversation_action",
                            source="deterministic_router", details={"action": action, "reason": reason, **details}))
        s.commit()


def latest_action(plan_id: str) -> Optional[BehaviorEvent]:
    with _session() as s:
        return s.exec(select(BehaviorEvent).where(
            BehaviorEvent.plan_id == plan_id, BehaviorEvent.kind == "conversation_action",
        ).order_by(BehaviorEvent.created_at.desc(), text("behavior_events.rowid DESC"))).first()


# ------------------------------------------------------------------ cards
def create_card(data: Dict[str, Any]) -> Card:
    data = dict(data)
    interest = data.pop("interest_data", None)
    with _session() as s:
        card = Card(**data)
        s.add(card)
        if interest:
            s.add(CardInterest(card_id=card.card_id, plan_id=card.plan_id, **interest))
        s.commit()
        s.refresh(card)
        return card


def list_cards(plan_id: str, status: Optional[str] = None, include_archived: bool = False) -> List[Card]:
    with _session() as s:
        q = select(Card).where(Card.plan_id == plan_id).order_by(Card.day, Card.slot_index, Card.created_at)
        if status:
            q = q.where(Card.status == status)
        elif not include_archived:
            q = q.where(Card.status != "archived")
        return list(s.exec(q).all())


def _save_itinerary_card(s: Session, data: Dict[str, Any]) -> Card:
    data = dict(data)
    interest = data.pop("interest_data", None) or {}
    poi_id = interest.get("poi_id")
    title = " ".join(str(data.get("title", "")).split()).casefold()
    card = None
    if poi_id:
        card = s.exec(select(Card).join(CardInterest, CardInterest.card_id == Card.card_id).where(
            Card.plan_id == data["plan_id"], CardInterest.poi_id == poi_id,
        ).order_by(Card.created_at.desc())).first()
    if card is None:
        card = next((c for c in s.exec(select(Card).where(
            Card.plan_id == data["plan_id"], Card.type == data["type"],
        )).all() if " ".join(c.title.split()).casefold() == title), None)
    if card is None:
        card = Card(**data)
        s.add(card)
        s.flush()
    else:
        for key, value in data.items():
            if key not in {"card_id", "plan_id", "created_at"}:
                setattr(card, key, value)
        s.add(card)
        s.flush()
    if interest:
        saved = s.get(CardInterest, card.card_id)
        if saved is None:
            s.add(CardInterest(card_id=card.card_id, plan_id=card.plan_id, **interest))
        else:
            for key, value in interest.items():
                setattr(saved, key, value)
            s.add(saved)
    return card


def create_itinerary_card(data: Dict[str, Any]) -> Card:
    with _session() as s:
        card = _save_itinerary_card(s, data)
        s.commit()
        s.refresh(card)
        return card


def get_card(card_id: str) -> Optional[Card]:
    with _session() as s:
        return s.get(Card, card_id)


def update_card(card_id: str, patch: Dict[str, Any]) -> Optional[Card]:
    with _session() as s:
        card = s.get(Card, card_id)
        if not card:
            return None
        for k, v in patch.items():
            if v is not None:
                setattr(card, k, v)
        s.add(card)
        s.commit()
        s.refresh(card)
        return card


def soft_delete_card(card_id: str) -> Optional[Card]:
    return update_card(card_id, {"status": "candidate"})


# ---------------------------------------------------------- card children
_CHILD_FIELDS = {"kind", "title", "details", "image_local", "source_urls", "order_index"}


def list_children(plan_id: str, card_id: Optional[str] = None) -> List[CardChild]:
    with _session() as s:
        q = select(CardChild).join(Card, CardChild.card_id == Card.card_id).where(
            CardChild.plan_id == plan_id,
            Card.plan_id == plan_id,
        )
        if card_id is not None:
            q = q.where(CardChild.card_id == card_id)
        return list(s.exec(q.order_by(CardChild.order_index, CardChild.created_at, CardChild.child_id)).all())


def create_child(plan_id: str, card_id: str, data: Dict[str, Any]) -> CardChild:
    if set(data) - _CHILD_FIELDS:
        raise ValueError("invalid child field")
    with _session() as s:
        card = s.get(Card, card_id)
        if not s.get(Plan, plan_id) or not card or card.plan_id != plan_id:
            raise ValueError("card does not belong to plan")
        child = CardChild(plan_id=plan_id, card_id=card_id, **data)
        s.add(child)
        s.commit()
        s.refresh(child)
        return child


def _scoped_child(
    s: Session,
    child_id: str,
    plan_id: Optional[str] = None,
    card_id: Optional[str] = None,
) -> Optional[CardChild]:
    child = s.get(CardChild, child_id)
    if not child:
        return None
    card = s.get(Card, child.card_id)
    if not card or card.plan_id != child.plan_id:
        return None
    if plan_id is not None and child.plan_id != plan_id:
        return None
    if card_id is not None and child.card_id != card_id:
        return None
    return child


def get_child(
    child_id: str,
    plan_id: Optional[str] = None,
    card_id: Optional[str] = None,
) -> Optional[CardChild]:
    with _session() as s:
        return _scoped_child(s, child_id, plan_id, card_id)


def update_child(
    child_id: str,
    patch: Dict[str, Any],
    plan_id: Optional[str] = None,
    card_id: Optional[str] = None,
) -> Optional[CardChild]:
    if set(patch) - _CHILD_FIELDS:
        raise ValueError("invalid child field")
    with _session() as s:
        child = _scoped_child(s, child_id, plan_id, card_id)
        if not child:
            return None
        for key, value in patch.items():
            if key == "image_local" or value is not None:
                setattr(child, key, value)
        s.add(child)
        s.commit()
        s.refresh(child)
        return child


def delete_child(
    child_id: str,
    plan_id: Optional[str] = None,
    card_id: Optional[str] = None,
) -> bool:
    with _session() as s:
        child = _scoped_child(s, child_id, plan_id, card_id)
        if not child:
            return False
        s.delete(child)
        s.commit()
        return True


# ----------------------------------------------------------------- routes
def create_route(data: Dict[str, Any]) -> RouteCard:
    with _session() as s:
        route = RouteCard(**data)
        s.add(route)
        s.commit()
        s.refresh(route)
        return route


def get_route(route_id: str) -> Optional[RouteCard]:
    with _session() as s:
        return s.get(RouteCard, route_id)


def list_routes(plan_id: str) -> List[RouteCard]:
    with _session() as s:
        return list(s.exec(select(RouteCard).where(RouteCard.plan_id == plan_id)).all())


def find_route(plan_id: str, from_card_id: str, to_card_id: str, mode: str) -> Optional[RouteCard]:
    with _session() as s:
        q = select(RouteCard).where(
            RouteCard.plan_id == plan_id,
            RouteCard.from_card_id == from_card_id,
            RouteCard.to_card_id == to_card_id,
            RouteCard.mode == mode,
        )
        return s.exec(q).first()


# ----------------------------------------------------------------- canvas
def get_canvas(plan_id: str) -> Dict[str, List[Dict[str, Any]]]:
    with _session() as s:
        views = {
            v.node_id: v.children_expanded
            for v in s.exec(select(CanvasNodeView).where(CanvasNodeView.plan_id == plan_id)).all()
        }
        nodes = [
            {
                "node_id": n.node_id,
                "card_id": n.card_id,
                "x": n.x,
                "y": n.y,
                "stay_minutes_override": n.stay_minutes_override,
                "children_expanded": views.get(n.node_id, False),
            }
            for n in s.exec(select(CanvasNode).where(CanvasNode.plan_id == plan_id)).all()
        ]
        edges = [
            {
                "edge_id": e.edge_id,
                "from_node_id": e.from_node_id,
                "to_node_id": e.to_node_id,
                "route_id": e.route_id,
            }
            for e in s.exec(select(CanvasEdge).where(CanvasEdge.plan_id == plan_id)).all()
        ]
    return {"nodes": nodes, "edges": edges}


def save_canvas(plan_id: str, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], event_source: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    previous = get_canvas(plan_id)["nodes"]
    previous_states = {n["node_id"]: n["children_expanded"] for n in previous}
    node_states = {}
    prepared_nodes = []
    for node in nodes:
        row = {k: v for k, v in node.items() if k != "children_expanded"}
        expanded = node.get("children_expanded")
        node_states[row["node_id"]] = previous_states.get(row["node_id"], False) if expanded is None else expanded
        prepared_nodes.append(row)
    nodes = prepared_nodes
    before = previous if event_source else []
    with _session() as s:
        if event_source:
            from . import preferences
            for n in nodes:
                card = s.get(Card, n["card_id"])
                if card is None or card.plan_id != plan_id:
                    raise ValueError("画板卡片不属于当前计划")
            preferences.canvas_events(s, plan_id, before, nodes, event_source)
            # Restoring a node must also restore its planned status for the map.
            new_ids = {n["card_id"] for n in nodes}
            old_ids = {n["card_id"] for n in before}
            for card_id in new_ids | old_ids:
                card = s.get(Card, card_id)
                if card:
                    card.status = "planned" if card_id in new_ids else "candidate"
                    s.add(card)
        for e in s.exec(select(CanvasEdge).where(CanvasEdge.plan_id == plan_id)).all():
            s.delete(e)
        for n in s.exec(select(CanvasNode).where(CanvasNode.plan_id == plan_id)).all():
            s.delete(n)
        for view in s.exec(select(CanvasNodeView).where(CanvasNodeView.plan_id == plan_id)).all():
            s.delete(view)
        s.flush()
        for n in nodes:
            s.add(CanvasNode(plan_id=plan_id, **n))
            s.add(CanvasNodeView(
                node_id=n["node_id"],
                plan_id=plan_id,
                children_expanded=node_states[n["node_id"]],
            ))
        for e in edges:
            s.add(CanvasEdge(plan_id=plan_id, **e))
        s.commit()
    return get_canvas(plan_id)


def set_children_expanded(
    node_id: str,
    expanded: bool,
    plan_id: Optional[str] = None,
) -> Optional[CanvasNodeView]:
    with _session() as s:
        node = s.get(CanvasNode, node_id)
        if not node or (plan_id is not None and node.plan_id != plan_id):
            return None
        view = s.get(CanvasNodeView, node_id)
        if not view:
            view = CanvasNodeView(node_id=node_id, plan_id=node.plan_id)
        view.plan_id = node.plan_id
        view.children_expanded = expanded
        s.add(view)
        s.commit()
        s.refresh(view)
        return view


_SPOT_FIELDS = {"card_id", "title", "scene", "poi_id", "lat", "lng", "best_time", "angle",
                "composition", "tips", "props", "tags", "source_urls", "source", "order_index",
                "day", "checked_at", "note", "image_local"}


def list_photo_spots(plan_id: str) -> List[PhotoSpot]:
    with _session() as s:
        return list(s.exec(select(PhotoSpot).where(PhotoSpot.plan_id == plan_id)
                           .order_by(PhotoSpot.order_index, PhotoSpot.created_at, PhotoSpot.spot_id)).all())


def get_photo_spot(spot_id: str, plan_id: Optional[str] = None) -> Optional[PhotoSpot]:
    with _session() as s:
        spot = s.get(PhotoSpot, spot_id)
        if not spot or (plan_id is not None and spot.plan_id != plan_id):
            return None
        return spot


def create_photo_spot(plan_id: str, data: Dict[str, Any]) -> PhotoSpot:
    if set(data) - _SPOT_FIELDS:
        raise ValueError("invalid spot field")
    with _session() as s:
        if not s.get(Plan, plan_id):
            raise ValueError("plan not found")
        card_id = data.get("card_id")
        if card_id and (not (card := s.get(Card, card_id)) or card.plan_id != plan_id):
            raise ValueError("card does not belong to plan")
        row = dict(data)
        if not row.get("order_index"):
            row["order_index"] = len(s.exec(select(PhotoSpot).where(PhotoSpot.plan_id == plan_id)).all())
        spot = PhotoSpot(plan_id=plan_id, **row)
        s.add(spot)
        s.commit()
        s.refresh(spot)
        return spot


def update_photo_spot(spot_id: str, patch: Dict[str, Any], plan_id: Optional[str] = None) -> Optional[PhotoSpot]:
    if set(patch) - _SPOT_FIELDS:
        raise ValueError("invalid spot field")
    with _session() as s:
        spot = s.get(PhotoSpot, spot_id)
        if not spot or (plan_id is not None and spot.plan_id != plan_id):
            return None
        if patch.get("card_id") and (not (card := s.get(Card, patch["card_id"])) or card.plan_id != spot.plan_id):
            raise ValueError("card does not belong to plan")
        for key, value in patch.items():
            if value is not None or key in ("card_id", "poi_id", "checked_at", "day"):
                setattr(spot, key, value)
        s.add(spot)
        s.commit()
        s.refresh(spot)
        return spot


def delete_photo_spot(spot_id: str, plan_id: Optional[str] = None) -> bool:
    with _session() as s:
        spot = s.get(PhotoSpot, spot_id)
        if not spot or (plan_id is not None and spot.plan_id != plan_id):
            return False
        s.delete(spot)
        s.commit()
        return True


def get_reputation(card_id: str) -> Optional[PlaceReputation]:
    with _session() as s:
        return s.get(PlaceReputation, card_id)


def save_reputation(plan_id: str, card_id: str, payload: Dict[str, Any]) -> PlaceReputation:
    with _session() as s:
        card = s.get(Card, card_id)
        if not card or card.plan_id != plan_id:
            raise ValueError("card does not belong to plan")
        row = s.get(PlaceReputation, card_id) or PlaceReputation(card_id=card_id, plan_id=plan_id)
        row.plan_id = plan_id
        row.score = float(payload.get("score") or 0.0)
        row.label = str(payload.get("label") or "")
        row.confidence = float(payload.get("confidence") or 0.0)
        row.opinions = int(payload.get("opinions") or 0)
        row.sources = int(payload.get("sources") or 0)
        row.engine = str(payload.get("engine") or "reputation-v1")
        row.payload = payload
        row.updated_at = _utcnow()
        s.add(row)
        s.commit()
        s.refresh(row)
        return row


def delete_reputation(card_id: str) -> bool:
    with _session() as s:
        row = s.get(PlaceReputation, card_id)
        if not row:
            return False
        s.delete(row)
        s.commit()
        return True


def sync_photo_spots(plan_id: str, spots: List[Dict[str, Any]], source: str) -> List[PhotoSpot]:
    with _session() as s:
        existing = list(s.exec(select(PhotoSpot).where(PhotoSpot.plan_id == plan_id)).all())
        reusable = [row for row in existing if row.source == source]
        keep = set()
        for index, spot in enumerate(spots):
            data = {key: value for key, value in spot.items() if key in _SPOT_FIELDS}
            data["source"] = source
            data["order_index"] = index
            row = next((row for row in reusable
                        if row.spot_id not in keep
                        and ((data.get("card_id") and row.card_id == data["card_id"] and row.scene == data.get("scene"))
                             or row.title == data.get("title"))), None)
            if row is None:
                row = PhotoSpot(plan_id=plan_id, **data)
            else:
                for key, value in data.items():
                    if key not in ("checked_at", "note"):
                        setattr(row, key, value)
            keep.add(row.spot_id)
            s.add(row)
        for row in reusable:
            if row.spot_id not in keep:
                s.delete(row)
        s.commit()
        return list_photo_spots(plan_id)
