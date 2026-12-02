"""Pydantic schemas for API requests/responses and internal pipeline DTOs (design doc §4, §8)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

BUDGET_LEVELS = {"cheap", "moderate", "expensive"}
TRANSIT_MODES = {"walk", "transit", "drive", "bike"}
TRAVEL_MATES = {"solo", "couple", "family_with_kids", "elderly"}
CARD_TYPES = {"hotel", "attraction", "meal"}
CARD_STATUS = {"planned", "candidate", "archived"}
CHILD_KINDS = {"activity", "dish", "package", "generic"}
MESSAGE_ROLES = {"user", "assistant"}


def _check_enum(value: Optional[str], allowed: set, name: str, required: bool = False) -> Optional[str]:
    if value is None:
        if required:
            raise ValueError(f"{name} is required")
        return None
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


# ---------------------------------------------------------------- Plan
class DayWindow(BaseModel):
    day: int = Field(ge=1, le=30)
    start: str = Field(default="09:00", pattern=r"^\d{2}:\d{2}$")
    end: str = Field(default="20:00", pattern=r"^\d{2}:\d{2}$")
    lodging_only: bool = False
    end_after_lunch: bool = False
    end_after_dinner: bool = False


class PlanCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    destination: str = ""
    budget_level: str = "moderate"
    budget_amount: Optional[int] = Field(default=None, ge=1, le=10000000)
    party_size: Optional[int] = Field(default=None, ge=1, le=20)
    base_stops: List[Dict[str, Any]] = Field(default_factory=list)
    transit_preference: Optional[str] = None
    travel_mates: Optional[str] = None
    day_windows: List[DayWindow] = Field(default_factory=lambda: [DayWindow(day=1)])

    @field_validator("budget_level")
    @classmethod
    def _v_budget(cls, v: str) -> str:
        return _check_enum(v, BUDGET_LEVELS, "budget_level", required=True)

    @field_validator("transit_preference")
    @classmethod
    def _v_transit(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, TRANSIT_MODES, "transit_preference")

    @field_validator("travel_mates")
    @classmethod
    def _v_mates(cls, v: str) -> str:
        return _check_enum(v, TRAVEL_MATES, "travel_mates")


class PlanUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    destination: Optional[str] = None
    budget_level: Optional[str] = None
    budget_amount: Optional[int] = Field(default=None, ge=1, le=10000000)
    party_size: Optional[int] = Field(default=None, ge=1, le=20)
    base_stops: Optional[List[Dict[str, Any]]] = None
    transit_preference: Optional[str] = None
    travel_mates: Optional[str] = None
    day_windows: Optional[List[DayWindow]] = None

    @field_validator("budget_level")
    @classmethod
    def _v_budget(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, BUDGET_LEVELS, "budget_level")

    @field_validator("transit_preference")
    @classmethod
    def _v_transit(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, TRANSIT_MODES, "transit_preference")

    @field_validator("travel_mates")
    @classmethod
    def _v_mates(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, TRAVEL_MATES, "travel_mates")


class PlanOut(BaseModel):
    plan_id: str
    name: str
    destination: str
    budget_level: str
    budget_amount: Optional[int]
    party_size: Optional[int]
    quality_preferences: Dict[str, Any]
    budget_policy: Dict[str, Any]
    base_stops: List[Dict[str, Any]]
    transit_preference: Optional[str]
    travel_mates: Optional[str]
    day_windows: List[Dict[str, Any]]
    created_at: datetime


# ------------------------------------------------------- Conversation
class ConversationCreate(BaseModel):
    title: str = "新对话"


class ConversationOut(BaseModel):
    conversation_id: str
    plan_id: str
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    message_id: str
    conversation_id: str
    role: str
    content: Any
    created_at: datetime


# ---------------------------------------------------------------- Card
class CardCreate(BaseModel):
    type: str
    title: str = Field(min_length=1, max_length=200)
    subtitle: str = ""
    city: Optional[str] = None
    stay_minutes: int = Field(default=90, ge=15, le=720)
    image_local: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None
    price_level: Optional[str] = None
    opening_hours: Optional[str] = None
    facts: List[Dict[str, str]] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)
    links: List[Dict[str, str]] = Field(default_factory=list)
    source_urls: List[str] = Field(min_length=1)  # anti-hallucination rule #2
    status: str = "planned"
    day: Optional[int] = None
    end_day: Optional[int] = None
    slot_index: Optional[int] = None

    @field_validator("type")
    @classmethod
    def _v_type(cls, v: str) -> str:
        return _check_enum(v, CARD_TYPES, "type", required=True)

    @field_validator("status")
    @classmethod
    def _v_status(cls, v: str) -> str:
        return _check_enum(v, CARD_STATUS, "status", required=True)

    @field_validator("source_urls")
    @classmethod
    def _v_sources(cls, v: List[str]) -> List[str]:
        # Anti-hallucination rule #2: source_urls 必须非空，否则 pydantic 报错
        cleaned = [u.strip() for u in v if u and u.strip()]
        if not cleaned:
            raise ValueError("source_urls must be a non-empty list (anti-hallucination rule)")
        return cleaned


class PlaceCardCreate(BaseModel):
    query: str = Field(min_length=1, max_length=80)
    poi_id: str = Field(min_length=1, max_length=200)
    type: str
    stay_minutes: Optional[int] = Field(default=None, ge=15, le=720)
    subtitle: Optional[str] = Field(default=None, max_length=500)
    tip: str = Field(default="", max_length=1000)

    @field_validator("type")
    @classmethod
    def _v_type(cls, v: str) -> str:
        return _check_enum(v, CARD_TYPES, "type", required=True)

    @field_validator("query", "poi_id")
    @classmethod
    def _v_identity(cls, v: str) -> str:
        cleaned = " ".join(v.split()).strip()
        if not cleaned:
            raise ValueError("query and poi_id must be non-empty")
        return cleaned


class CardUpdate(BaseModel):
    stay_minutes: Optional[int] = Field(default=None, ge=15, le=720)
    status: Optional[str] = None
    subtitle: Optional[str] = None
    tips: Optional[List[str]] = None

    @field_validator("status")
    @classmethod
    def _v_status(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, CARD_STATUS, "status")


class CardOut(BaseModel):
    card_id: str
    plan_id: str
    type: str
    title: str
    subtitle: str
    city: Optional[str]
    stay_minutes: int
    image_local: Optional[str]
    lat: Optional[float]
    lng: Optional[float]
    price_level: Optional[str]
    opening_hours: Optional[str]
    facts: List[Dict[str, Any]]
    tips: List[str]
    links: List[Dict[str, Any]]
    source_urls: List[str]
    status: str
    day: Optional[int] = None
    end_day: Optional[int] = None
    slot_index: Optional[int] = None


# ----------------------------------------------------------- Card children
def _clean_child_sources(urls: List[str]) -> List[str]:
    cleaned = []
    for url in urls:
        url = url.strip()
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("source_urls must contain only absolute http/https URLs")
        cleaned.append(url)
    return cleaned


class ChildCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "generic"
    title: str = Field(min_length=1, max_length=200)
    details: str = Field(default="", max_length=5000)
    image_local: Optional[str] = None
    source_urls: List[str] = Field(default_factory=list)
    order_index: int = Field(default=0, ge=0)

    @field_validator("kind")
    @classmethod
    def _v_kind(cls, v: str) -> str:
        return _check_enum(v, CHILD_KINDS, "kind", required=True)

    @field_validator("source_urls")
    @classmethod
    def _v_sources(cls, v: List[str]) -> List[str]:
        return _clean_child_sources(v)


class ChildUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Optional[str] = None
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    details: Optional[str] = Field(default=None, max_length=5000)
    image_local: Optional[str] = None
    source_urls: Optional[List[str]] = None
    order_index: Optional[int] = Field(default=None, ge=0)

    @field_validator("title", "details", "source_urls", "order_index", mode="before")
    @classmethod
    def _v_not_null(cls, v):
        if v is None:
            raise ValueError("field cannot be null; omit it to leave the value unchanged")
        return v

    @field_validator("kind")
    @classmethod
    def _v_kind(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, CHILD_KINDS, "kind", required=True)

    @field_validator("source_urls")
    @classmethod
    def _v_sources(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_child_sources(v) if v is not None else None


# --------------------------------------------------------------- Route
class RouteRequest(BaseModel):
    plan_id: str
    from_card_id: str
    to_card_id: str
    mode: str = Field(default="auto")
    user_selected: bool = False

    @field_validator("mode")
    @classmethod
    def _v_mode(cls, v: str) -> str:
        return _check_enum(v, TRANSIT_MODES | {"auto"}, "mode", required=True)


class RouteOut(BaseModel):
    route_id: str
    plan_id: str
    from_card_id: str
    to_card_id: str
    from_name: str
    to_name: str
    mode: str
    mode_user_confirmed: bool
    distance_km: float
    duration_min: int
    map_image_local: Optional[str]
    steps_text: List[str]
    source_urls: List[str]


# -------------------------------------------------------------- Canvas
class CanvasNodeIn(BaseModel):
    node_id: str
    card_id: str
    x: float
    y: float
    stay_minutes_override: Optional[int] = Field(default=None, ge=15, le=720)
    children_expanded: Optional[bool] = None


class CanvasChildrenState(BaseModel):
    expanded: bool


class CanvasEdgeIn(BaseModel):
    edge_id: str
    from_node_id: str
    to_node_id: str
    route_id: str


class CanvasData(BaseModel):
    source: Literal["canvas", "history", "undo", "redo"] = "canvas"
    nodes: List[CanvasNodeIn]
    edges: List[CanvasEdgeIn]


# ----------------------------------------------------- LLM pipeline DTOs
class Intent(BaseModel):
    """Step 2 意图解析输出。商户事实不由模型编造；用户偏好与助手默认建议分开标源。"""

    wants_itinerary: bool = False
    asks_advice: bool = False
    destination: Optional[str] = None
    days: Optional[int] = Field(default=None, ge=1, le=30)
    party_size: Optional[int] = Field(default=None, ge=1, le=20)
    travel_mates: Optional[str] = None
    food_preferences: List[str] = Field(default_factory=list)
    interests: List[str] = Field(default_factory=list)
    preference_feedback: List[Dict[str, Any]] = Field(default_factory=list)
    budget_amount: Optional[int] = Field(default=None, ge=1, le=10000000)
    budget_level: Optional[str] = None
    transit_preference: Optional[str] = None
    notes: Optional[str] = None
    action_hint: Optional[Literal[
        "chat", "generate", "optimize_route", "refine", "repair", "add", "remove",
        "adjust_budget", "restore", "compose_day",
    ]] = None
    explicit_fields: List[str] = Field(default_factory=list)
    budget_scope: Optional[Literal["total", "per_person"]] = None
    meal_per_person_min: Optional[int] = Field(default=None, ge=1, le=100000)
    meal_per_person_max: Optional[int] = Field(default=None, ge=1, le=100000)
    hotel_star_min: Optional[int] = Field(default=None, ge=1, le=5)
    hotel_star_max: Optional[int] = Field(default=None, ge=1, le=5)
    hotel_chain: Optional[bool] = None
    hotel_brands: List[str] = Field(default_factory=list)
    hotel_per_night_min: Optional[int] = Field(default=None, ge=1, le=100000)
    hotel_per_night_max: Optional[int] = Field(default=None, ge=1, le=100000)
    activity_ratio: Optional[float] = Field(default=None, ge=0, le=1)
    activity_ratio_source: Optional[Literal["explicit", "qualitative", "assistant_default"]] = None

    @field_validator("budget_level")
    @classmethod
    def _v_budget_level(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, BUDGET_LEVELS, "budget_level")

    @field_validator("transit_preference")
    @classmethod
    def _v_transit_preference(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, TRANSIT_MODES, "transit_preference")

    @field_validator("travel_mates")
    @classmethod
    def _v_mates(cls, v: Optional[str]) -> Optional[str]:
        return _check_enum(v, TRAVEL_MATES, "travel_mates")


class Slot(BaseModel):
    day: int
    slot_index: int
    slot_type: str  # attraction / meal / hotel
    start: str
    end: str


class Skeleton(BaseModel):
    """Step 3 骨架。只有时间与类型，无任何店名（防幻觉规则 #1）。"""

    slots: List[Slot]

    @field_validator("slots")
    @classmethod
    def _v_types(cls, v: List[Slot]) -> List[Slot]:
        for s in v:
            if s.slot_type not in CARD_TYPES:
                raise ValueError(f"slot_type {s.slot_type!r} not allowed in skeleton")
        return v


class Suggestion(BaseModel):
    severity: str = "info"  # info / warn / high
    text: str
    action: Optional[Dict[str, Any]] = None  # {kind: swap|set_stay, ...}
