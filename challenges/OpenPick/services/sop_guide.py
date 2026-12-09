"""Match a versioned SOP against an already selected Pick plan."""

from dataclasses import dataclass
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile

from packaging.version import Version

from services.technology_plan import PlanResult, TechnologyPlan


LOGGER = logging.getLogger(__name__)
TEMPLATE_DIRECTORY = Path(__file__).resolve().parents[1] / "knowledge_base" / "sop"
SAMPLE_TEMPLATE = ("pyramid-geoplot-point-map", "1.1.0")


@dataclass(frozen=True)
class GuideResult:
    status: Literal["no_selection", "coverage_gap", "no_template", "template_error", "ready"]
    plan: TechnologyPlan | None = None
    template: dict | None = None


def _text_fields(record, fields):
    if any(not isinstance(record[field], str) or not record[field].strip() for field in fields):
        raise ValueError("Empty or invalid SOP field")


def _text_list(values):
    if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("Invalid SOP text list")


def _validate(template):
    _text_fields(template, ("id", "version", "title", "reviewed_on", "review_status", "knowledge_gap"))
    _text_list(template["conditions"])
    match = template["match"]
    _text_fields(match, ("dataset_version", "scenario", "minimum_python", "implementation"))
    Version(match["minimum_python"])
    roles = match["roles"]
    if not roles or len({role["repository_id"] for role in roles}) != len(roles):
        raise ValueError("SOP repository IDs must be distinct")
    for role in roles:
        if type(role["repository_id"]) is not int or role["repository_id"] < 1:
            raise ValueError("Invalid SOP repository ID")
        _text_fields(role, ("full_name", "deployment"))
        _text_list(role["features"])
        _text_list(role["categories"])

    sources = template["sources"]
    for source in sources.values():
        _text_fields(source, ("title", "version", "url"))
        if not source["url"].startswith("https://"):
            raise ValueError("Invalid SOP source URL")
    prior_steps = set()
    example_steps = set()
    if not template["steps"]:
        raise ValueError("Empty SOP")
    for step in template["steps"]:
        _text_fields(step, ("id", "title", "goal", "applicability", "expected"))
        for field in ("tools", "operations", "acceptance", "sources"):
            _text_list(step[field])
        if (step["id"] in prior_steps or not isinstance(step["after"], list)
                or set(step["after"]) - prior_steps or set(step["sources"]) - sources.keys()):
            raise ValueError("Invalid SOP step links")
        prior_steps.add(step["id"])
        if "example" in step:
            _text_fields(step["example"], ("file", "language", "code", "validation"))
            example_steps.add(step["id"])
        if "notes" in step:
            _text_list(step["notes"])
    if "sample_run" in template:
        run = template["sample_run"]
        _text_fields(run, ("environment", "releases", "result", "scope"))
        _text_list(run["examples"])
        if (template["id"], template["version"]) != SAMPLE_TEMPLATE or set(run["examples"]) - example_steps:
            raise ValueError("Sample verification does not match the template version or examples")


def sample_reproduction_bundle(template):
    """Package the displayed template with the instructions for this sample run."""
    if (template["id"], template["version"]) != SAMPLE_TEMPLATE or "sample_run" not in template:
        raise ValueError("No reproduction bundle for this template")
    directory = TEMPLATE_DIRECTORY / template["id"]
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("template.json", json.dumps(template, ensure_ascii=False, indent=2) + "\n")
        for name in ("README.md", "requirements-web.txt", "requirements-plot.txt", "reproduce.py"):
            bundle.write(directory / name, name)
    return buffer.getvalue()


def load_template(path):
    template = json.loads(path.read_text(encoding="utf-8"))
    _validate(template)
    return template


def _matches(template, result, plan):
    scope = template["match"]
    request = result.request
    environment = request.environment
    if (scope["dataset_version"] != (result.provenance or {}).get("dataset_version")
            or scope["scenario"] != request.scenario or request.optional_groups
            or len(scope["roles"]) != len(result.roles)):
        return False
    if (environment.implementation_name
            and environment.implementation_name.strip().casefold() != scope["implementation"]):
        return False
    if (environment.target_python_version
            and Version(environment.target_python_version) < Version(scope["minimum_python"])):
        return False
    by_id = {role["repository_id"]: role for role in scope["roles"]}
    chosen_ids = set()
    for role, assignment in zip(result.roles, plan.assignments, strict=True):
        project = assignment.project
        repository_id = assignment.candidate.repository_id
        rule = by_id.get(repository_id)
        if (not rule or repository_id in chosen_ids or project["repository_id"] != repository_id
                or project["full_name"].casefold() != rule["full_name"].casefold()
                or role.role.category.casefold() not in map(str.casefold, rule["categories"])
                or role.role.feature.casefold() not in map(str.casefold, rule["features"])
                or rule["deployment"] not in {item["term"] for item in assignment.deployment}):
            return False
        chosen_ids.add(repository_id)
    return True


def generate_guide(result: PlanResult | None, plan_id: str | None, *, template_directory=None) -> GuideResult:
    """Return only steps applicable to the chosen assignments and request."""
    if result is None:
        return GuideResult("no_selection")
    plan = next((plan for plan in result.plans if plan.plan_id == plan_id), None)
    if plan is None:
        if not result.plans and any(role.status != "supported" for role in result.roles):
            return GuideResult("coverage_gap")
        return GuideResult("no_selection")
    if any(assignment is None for assignment in plan.assignments):
        return GuideResult("coverage_gap", plan)

    directory = TEMPLATE_DIRECTORY if template_directory is None else template_directory
    try:
        applicable = []
        for path in sorted(directory.iterdir()):
            if path.suffix != ".json":
                continue
            template = load_template(path)
            if _matches(template, result, plan):
                applicable.append(template)
        if len(applicable) > 1:
            raise ValueError("More than one SOP applies to the selected plan")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        LOGGER.exception("SOP template could not be loaded for plan %s", plan.plan_id)
        return GuideResult("template_error", plan)
    return GuideResult("ready", plan, applicable[0]) if applicable else GuideResult("no_template", plan)
