from server import orchestrator, planning_intake
from server.intake_semantics import IntakeAnalysis
from server.schemas import Intent


async def legacy_semantic(user_text, state, history=None):
    """Test-only DeepSeek double; production intake never calls this fixture."""
    if user_text == "情侣2人。每人每餐50~300元，想吃的类型你应该列出类型让我选而不是让我自己想。住宿每天300~2000预算，要连锁大牌、或四星级、五星级酒店":
        updates = {
            "party_size": 2, "travel_mates": "couple", "meal_per_person_min": 50,
            "meal_per_person_max": 300, "hotel_chain": True, "hotel_star_min": 4,
            "hotel_star_max": 5, "hotel_per_night_min": 300, "hotel_per_night_max": 2000,
        }
        choices = [{
            "field": "food_preferences", "options": ["本地特色", "海鲜", "火锅", "小吃甜品"],
            "question": "餐饮类型想选哪些？也可以说由你推荐。",
        }]
        return IntakeAnalysis(
            Intent.model_validate({**updates, "explicit_fields": list(updates)}),
            pending_choices=choices,
        )
    if user_text == "玩法按照你说的":
        updates = {"activity_ratio": 0.7, "activity_ratio_source": "assistant_default"}
        return IntakeAnalysis(
            Intent.model_validate({**updates, "explicit_fields": list(updates)}),
            confirmation="accept_defaults", confirmation_scope="field",
            default_fields=["activity_ratio"], pending_choices=state.get("pending_choices") or [],
        )
    if user_text == "餐饮选海鲜和本地特色":
        updates = {"food_preferences": ["海鲜", "本地特色美食"]}
        return IntakeAnalysis(
            Intent.model_validate({**updates, "explicit_fields": list(updates)}),
            pending_choices=[],
        )
    if user_text == "两人出行，每餐50~300元每人。住宿要大牌连锁，靠谱的，或者是4星、五星级酒店。每晚预算300~2000。":
        updates = {
            "party_size": 2, "meal_per_person_min": 50, "meal_per_person_max": 300,
            "hotel_chain": True, "hotel_star_min": 4, "hotel_star_max": 5,
            "hotel_per_night_min": 300, "hotel_per_night_max": 2000,
        }
        return IntakeAnalysis(Intent.model_validate({**updates, "explicit_fields": list(updates)}))
    if user_text.startswith("我啥时候和你说人均预算三百块了？"):
        updates = {"activity_ratio": 0.7, "activity_ratio_source": "qualitative", "interests": ["游乐体验", "自然风景"]}
        return IntakeAnalysis(Intent.model_validate({**updates, "explicit_fields": list(updates)}), budget_candidates=[{
            "amount": 300, "scope": "per_person", "relation": "dispute", "evidence": "人均预算三百块",
        }])
    if user_text.startswith("谁和你说人均300了？"):
        return IntakeAnalysis(Intent(), budget_candidates=[
            {"amount": 300, "scope": "per_person", "relation": "dispute", "evidence": "人均300"},
            {"amount": 600, "scope": "total", "relation": "new", "evidence": "总预算600"},
        ])
    if user_text == "把总预算明确更正为1.5万":
        return IntakeAnalysis(Intent(), budget_candidates=[{
            "amount": 15000, "scope": "total", "relation": "correction", "evidence": "更正为1.5万",
        }])
    base = orchestrator._regex_intent(user_text)
    candidates = []
    if base.get("budget_amount") is not None:
        candidates.append({
            "amount": base["budget_amount"],
            "scope": "per_person" if "人均" in user_text or "每人" in user_text else "total",
            "relation": "new", "evidence": user_text,
        })
    base["budget_amount"] = None
    base["budget_scope"] = None
    base["explicit_fields"] = [
        key for key, value in base.items()
        if key not in {"wants_itinerary", "asks_advice", "action_hint", "notes", "explicit_fields", "budget_scope"}
        and value is not None and value != "" and value != []
    ]
    confirmation = "confirm" if planning_intake.is_confirmation(user_text) else "chat"
    return IntakeAnalysis(Intent.model_validate(base), confirmation, candidates)
