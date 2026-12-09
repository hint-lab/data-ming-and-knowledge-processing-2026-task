"""Versioned local acceptance records, separate from the repository snapshot."""

from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from algorithms.dependency_engine import Scenario
from database.pick_repository import read_plan_repositories
from services import recommendation as rec, technology_plan as plans
from services.requirement_analysis import RouteTask, TechnicalRole


OWNER = "local-acceptance"
VERSION = 1


def acceptance_directory(address):
    configured = os.environ.get("OPENPICK_ACCEPTANCE_PROJECTS")
    if not configured or address not in {"127.0.0.1", "::1"}:
        return None
    directory = Path(configured).resolve()
    if directory.parent != Path(tempfile.gettempdir()).resolve() or not directory.name.startswith("openpick-task11-"):
        return None
    return directory


def local_directory(address):
    if address not in {"127.0.0.1", "::1"}:
        return None
    if os.environ.get("OPENPICK_ACCEPTANCE_PROJECTS"):
        return acceptance_directory(address)
    configured = os.environ.get("OPENPICK_LOCAL_PROJECTS")
    if not configured:
        base = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path.home() / ".local" / "share"
        return base / "OpenPick" / "projects"
    if not Path(configured).is_absolute():
        return None
    directory = Path(configured).resolve()
    workspace = Path(__file__).resolve().parents[1]
    if directory == workspace or directory.is_relative_to(workspace) or workspace.is_relative_to(directory):
        return None
    return directory


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _fingerprints(snapshot):
    return {name: digest for name, _, digest in snapshot}


def payload(result, plan, questions, *, repair=False):
    request = result.request
    assignments = plan.assignments if plan else (None,) * len(result.roles)
    value = {
        "goal": request.goal,
        "roles": [{"feature": role.role.feature, "category": role.role.category,
                   "repository_id": match.candidate.repository_id if match else None,
                   "name": match.project["full_name"] if match else ""}
                  for role, match in zip(result.roles, assignments, strict=True)],
        "summary": plan.cooperation if plan else "按补齐步骤实施",
        "environment": asdict(request.environment),
        "scenario": str(request.scenario),
        "optional_groups": list(request.optional_groups),
        "questions": list(questions),
        "constraints": list(request.technical_constraints),
        "preferences": list(request.technology_preferences),
        "risks": list(plan.risks) if plan else [],
        "provenance": {key: result.provenance[key] for key in
                       ("dataset_version", "feature_version", "repository_count")},
        "snapshot": _fingerprints(result.snapshot),
    }
    if repair or request.project_route:
        value["repair"] = repair
        value["route"] = [asdict(task) for task in request.project_route]
    return value


def record_key(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def save(directory, value):
    directory.mkdir(parents=True, exist_ok=True)
    record_id = record_key(value)
    target = directory / f"{record_id}.json"
    if target.exists():
        read(directory, record_id)
        return record_id
    record = {"id": record_id, "owner": OWNER, "version": VERSION,
              "saved_at": datetime.now(timezone.utc).isoformat(), "plan": value}
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_encoded(record))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            try:
                os.link(temporary, target)
            except FileExistsError:
                read(directory, record_id)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    return record_id


def read(directory, record_id):
    if not re.fullmatch(r"[a-f0-9]{64}", record_id):
        raise ValueError("记录 ID 无效。")
    path = directory / f"{record_id}.json"
    if path.is_symlink():
        raise ValueError("记录路径无效。")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("owner") != OWNER or record.get("id") != record_id:
        raise ValueError("记录归属或标识无效。")
    return record


def restore(record, sources=plans.PlanSources()):
    if type(record.get("version")) is not int or record["version"] != VERSION:
        raise ValueError("记录格式版本不支持。")
    value = record["plan"]
    if hashlib.sha256(_encoded(value)).hexdigest() != record["id"]:
        raise ValueError("记录内容校验失败。")
    snapshot = plans.snapshot_stamp(sources)
    if value["snapshot"] != _fingerprints(snapshot) or not value["snapshot"].get("database"):
        raise ValueError("数据快照已变化，请返回 Pick 重新选型。")
    rows = value["roles"]
    ids = tuple(row["repository_id"] for row in rows)
    repair = value.get("repair") is True
    if not 1 <= len(rows) <= plans.ROLE_LIMIT or any(
        (type(pid) is not int or pid <= 0) and not (repair and pid is None) for pid in ids
    ):
        raise ValueError("记录中的仓库主键无效。")
    uri = sources.database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        projects = read_plan_repositories(db, (pid for pid in ids if pid is not None))
    if any(projects.get(pid, {}).get("full_name") != row["name"] for pid, row in zip(ids, rows) if pid is not None):
        raise ValueError("保存的仓库无法按原主键回查。")
    for key in ("questions", "constraints", "preferences", "risks", "optional_groups"):
        if not isinstance(value[key], list) or any(not isinstance(item, str) for item in value[key]):
            raise ValueError("记录中的列表字段无法解释。")
    if any(not isinstance(value[key], str) for key in ("goal", "summary")) or any(
            not isinstance(row[key], str) or not row[key].strip()
            for row in rows for key in ("feature", "category")):
        raise ValueError("记录中的目标、摘要或角色无法解释。")
    manifest = rec.read_json(sources.paths()["manifest"])
    provenance = value["provenance"]
    if (any(provenance[key] != manifest[key] for key in ("dataset_version", "feature_version"))
            or provenance["repository_count"] != len(manifest["repository_ids"])):
        raise ValueError("记录的数据版本与当前快照不一致。")
    roles = tuple(plans.RoleResult(TechnicalRole(row["feature"], row["category"], ""),
                                   "supported" if pid is not None else "uncovered", "")
                  for row, pid in zip(rows, ids))
    request = rec.RecommendationRequest(
        original="", request_id=record["id"], goal=value["goal"],
        required_features=tuple(role.role.feature for role in roles),
        technical_constraints=tuple(value["constraints"]), technology_preferences=tuple(value["preferences"]),
        environment=rec.TargetEnvironment(**value["environment"]), scenario=Scenario(value["scenario"]),
        optional_groups=tuple(value["optional_groups"]),
        project_route=tuple(RouteTask(**task) for task in value.get("route", ())),
    )
    if rec.validate(replace(request, original=request.goal or value["summary"])):
        raise ValueError("记录中的目标环境或依赖场景无法解释。")
    matches = []
    for role, pid in zip(roles, ids):
        if pid is None:
            matches.append(None)
            continue
        project = projects[pid]
        candidate = rec.Candidate(pid, project["full_name"], project["html_url"], project["description"],
                                  0, 0.0, (), {}, {}, {}, {}, {}, (), {}, {})
        matches.append(plans.match_role(role.role, candidate, project))
    plan = plans.TechnologyPlan(record["id"], tuple(matches), (), value["summary"], tuple(value["risks"]),
                                {"by_repository": {}, "shared_packages": ()}, {"status": "not_requested"})
    result = plans.PlanResult(request, roles, (plan,), "restored", provenance=value["provenance"], snapshot=snapshot)
    if snapshot != plans.snapshot_stamp(sources):
        raise ValueError("数据快照在读取期间发生变化。")
    return result, plan.plan_id, tuple(value["questions"])

