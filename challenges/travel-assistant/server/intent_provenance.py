from typing import Any, Dict, Iterable

from .schemas import Intent


CORE_FIELDS = (
    "destination", "days", "party_size", "travel_mates", "budget_amount", "budget_level",
    "transit_preference",
)
PREFERENCE_FIELDS = (
    "food_preferences", "interests", "meal_per_person_min", "meal_per_person_max",
    "hotel_star_min", "hotel_star_max", "hotel_chain", "hotel_brands", "activity_ratio",
)
_METADATA_FIELDS = {
    "wants_itinerary", "asks_advice", "preference_feedback", "action_hint", "notes",
    "explicit_fields", "budget_scope",
}


def _present(value: Any) -> bool:
    return value is not None and value != "" and value != []


def base_explicit_fields(base: Dict[str, Any]) -> list[str]:
    return [field for field in (*CORE_FIELDS, *PREFERENCE_FIELDS) if _present(base.get(field))]


def sanitize_model_data(text: str, base: Dict[str, Any], data: Dict[str, Any] | None) -> Dict[str, Any]:
    cleaned = dict(data or {})
    for field in ("days", "party_size", "budget_amount"):
        if not _present(base.get(field)):
            cleaned.pop(field, None)
    destination = cleaned.get("destination")
    if destination and str(destination).strip() not in text:
        cleaned.pop("destination", None)
    return cleaned


def with_provenance(
    text: str, intent: Intent, base: Dict[str, Any], model_data: Dict[str, Any] | None = None,
) -> Intent:
    explicit = list(intent.explicit_fields or [])
    explicit.extend(base_explicit_fields(base))
    for field, value in (model_data or {}).items():
        if field not in _METADATA_FIELDS and _present(value):
            explicit.append(field)
    explicit = list(dict.fromkeys(explicit))
    budget_scope = intent.budget_scope
    if _present(base.get("budget_amount")):
        budget_scope = "per_person" if "人均" in text or "每人" in text else "total"
    return intent.model_copy(update={"explicit_fields": explicit, "budget_scope": budget_scope})


def sources_for_fields(fields: Iterable[str], evidence: str) -> Dict[str, Dict[str, str]]:
    return {
        field: {"source": "current_explicit", "evidence": evidence}
        for field in fields
    }
