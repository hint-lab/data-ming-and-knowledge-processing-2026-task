"""Read-only composition of confirmed Pick roles over one recommendation snapshot."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from itertools import product
import json
import logging
from pathlib import Path, PurePosixPath
import re
import sqlite3

from packaging.utils import InvalidName, canonicalize_name

from algorithms.dependency_dataset import digest
from algorithms.dependency_engine import DependencyDeclaration, analyze_version_constraints
from database.pick_repository import read_plan_identities, read_plan_repositories
from services import recommendation as rec
from services.requirement_analysis import TechnicalRole


LOGGER = logging.getLogger(__name__)
POOL_LIMIT = 3
PLAN_LIMIT = 3
ROLE_LIMIT = 6

# Whole phrases only. A narrower requested feature still needs its own
# description evidence. Collection category metadata alone is insufficient.
ROLE_TERMS = (
    ("web framework", "网站框架", "web 框架", "网页框架"),
    ("data visualization", "数据可视化", "可视化"),
    ("data analysis", "数据分析"),
    ("machine learning", "机器学习"),
    ("database", "数据库"),
    ("geospatial data visualization", "地理数据可视化", "地理空间数据可视化"),
)
DEPLOYMENT_TERMS = {
    "asgi": "ASGI 接口",
    "wsgi": "WSGI 接口",
    "jupyter": "Jupyter 环境",
    "library": "库集成",
    "standalone application": "独立应用",
    "plugin": "宿主插件",
}
RUNTIME_FILTER = (
    "固定样本内 Python 仓库的 PyPI Runtime 声明。按扫描状态筛选 legacy 回退，"
    "规范化包名、仓库内去重，排除空事务。全局口径。"
)
PROVENANCE_KEYS = ("database", "database_sha256", "dataset_version", "feature_version",
                   "feature_manifest", "feature_manifest_sha256", "repository_count")


@dataclass(frozen=True)
class PlanSources:
    database: Path = rec.DB_PATH
    features: Path = rec.FEATURES
    clusters: Path = rec.CLUSTERS
    offline: Path = rec.OFFLINE
    rules: Path = rec.RULES
    runtime_snapshot: Path = rec.RULES.with_name("runtime_snapshot.json")

    def paths(self):
        group = "all_euclidean_k-means++_4_text"
        return {
            "database": self.database,
            "manifest": self.features / "feature_manifest.json",
            "index": self.features / "project_index.csv",
            "rules": self.rules,
            "runtime": self.runtime_snapshot,
            "versions": self.offline / "versions.json",
            "classification": self.offline / "classification.json",
            "checksums": self.offline / "SHA256SUMS",
            "clusters": self.clusters / "models" / f"{group}_71.json",
            "profiles": self.clusters / "cluster_profiles.csv",
            "review": self.clusters.parent / "cluster_profile_review.json",
        }


@dataclass(frozen=True)
class SharedInstallation:
    """Independently established co-installation, with repository-relative roots.

    The caller supplies a reference that establishes these manifests are used
    together. The Pick page does not infer a context from directory names.
    """

    roots: tuple[tuple[int, str], ...]
    source: str


@dataclass(frozen=True)
class RoleMatch:
    candidate: rec.Candidate
    project: dict
    function_phrase: str = ""
    tags: tuple[dict, ...] = ()
    deployment: tuple[dict, ...] = ()


@dataclass(frozen=True)
class RoleResult:
    role: TechnicalRole
    status: str
    reason: str
    matches: tuple[RoleMatch, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TechnologyPlan:
    plan_id: str
    assignments: tuple[RoleMatch | None, ...]
    tradeoffs: tuple[str, ...]
    cooperation: str
    risks: tuple[str, ...]
    dependency: dict
    association: dict


@dataclass(frozen=True)
class PlanResult:
    request: rec.RecommendationRequest
    roles: tuple[RoleResult, ...]
    plans: tuple[TechnologyPlan, ...] = ()
    status: str = "unavailable"
    message: str = ""
    provenance: dict | None = None
    snapshot: tuple = ()
    runtime_archive: dict | None = None


def _hash(path):
    try:
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def snapshot_stamp(sources=PlanSources()):
    return tuple((name, str(path.resolve()), _hash(path)) for name, path in sources.paths().items())


def _terms(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def _aliases(value):
    value = _terms(value)
    return next((tuple(map(_terms, group)) for group in ROLE_TERMS
                 if value in tuple(map(_terms, group))), (value,))


def _contains(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {text} "


def match_role(role, candidate, project):
    """Build role evidence from an already selected, read-back repository."""
    description = _terms(project["description"] or "")
    feature_terms, category_terms = _aliases(role.feature), _aliases(role.category)
    phrase = next((term for term in feature_terms if _contains(description, term)), "")
    tags = tuple(tag for tag in project["tags"] if _terms(tag["name"]) in (*feature_terms, *category_terms))
    deployment = []
    for term, label in DEPLOYMENT_TERMS.items():
        topic = next((tag for tag in project["tags"] if _terms(tag["name"]) == term), None)
        if _contains(description, term) or topic:
            deployment.append({"label": label, "term": term,
                               "description": _contains(description, term), "tag": topic})
    return RoleMatch(candidate, project, phrase if tags else "", tags, tuple(deployment))


def _role_result(role, result, projects):
    if result is None:
        return RoleResult(role, "unavailable", "本角色召回或数据快照不可用，可重试。")
    if result.status == "no_candidates":
        return RoleResult(role, "uncovered", result.message or "当前检索在样本中无命中。")
    matches, missing = [], []
    for candidate in result.candidates:
        project = projects.get(candidate.repository_id)
        if not project or any(project[key] != getattr(candidate, key)
                              for key in ("full_name", "description", "html_url")):
            missing.append(candidate.repository_id)
        else:
            matches.append(match_role(role, candidate, project))
    warnings = ((f"仓库主键回查不可用或字段不一致 · {', '.join(map(str, missing))}",)
                if missing else ())
    if any(match.function_phrase for match in matches):
        return RoleResult(role, "supported", "仓库简介与关联标签共同支持该角色。", tuple(matches), warnings)
    if missing:
        return RoleResult(role, "unavailable", "部分仓库证据不可用，当前无法确认角色覆盖。", tuple(matches), warnings)
    return RoleResult(role, "pending", "候选缺少同时支持所需功能的仓库简介和匹配标签。", tuple(matches))


def _valid_provenance(value, expected):
    return all(key in value and value[key] == expected[key] for key in PROVENANCE_KEYS)


def _recall(request, roles, recommend, provenance):
    results = []
    for i, role in enumerate(roles, 1):
        role_request = replace(request, request_id=f"{request.request_id}-role-{i}",
                               required_features=(role.feature,), search_description=role.search_text)
        try:
            result = recommend(role_request)
            if (result.request != role_request or result.status not in {"ok", "no_candidates"}
                    or not _valid_provenance(result.data_provenance, provenance)
                    or any(not _valid_provenance(c.data_provenance, provenance) for c in result.candidates)):
                LOGGER.warning("Plan role %d returned unavailable or mismatched evidence", i)
                result = None
        except Exception:
            LOGGER.exception("Plan role %d recall failed", i)
            result = None
        results.append(result)
    return results


def _identity_map(rows, projects):
    by_name, by_package = defaultdict(set), defaultdict(set)
    for name, package, technology, *_ in rows:
        try:
            if canonicalize_name(package, validate=True) != package:
                continue
        except InvalidName:
            continue
        by_name[name].add((package, technology))
        by_package[package].add((name, technology))
    return {
        pid: tuple({"package": package, "technology_id": technology, "github_identifier_id": github_id,
                    "github_source": github_source, "pypi_identifier_id": pypi_id, "pypi_source": pypi_source}
                   for name, package, technology, github_id, github_source, pypi_id, pypi_source in rows
                   if name == project["full_name"].casefold()
                   and by_name[name] == {(package, technology)}
                   and by_package[package] == {(name, technology)})
        for pid, project in projects.items()
    }


def load_runtime_archive(sources, provenance, hashes):
    versions = rec.read_json(sources.offline / "versions.json")
    inputs = versions["input_sha256"]
    if (versions["dataset"] != provenance["dataset_version"]
            or inputs["data\\openpick.db"] != provenance["database_sha256"]
            or inputs["data\\apriori_v4\\runtime_evidence.jsonl"] != hashes["rules"]):
        raise ValueError("Runtime 规则归档哈希或数据库快照版本不匹配")
    snapshot = rec.read_json(sources.runtime_snapshot)
    version = snapshot.pop("dataset_version")
    count = len(snapshot["transactions"])
    min_count = snapshot["min_count"]
    if (version != "sha256:" + digest(snapshot) or version not in versions["apriori_versions"]
            or count not in versions["apriori_transaction_counts"] or not count
            or snapshot["dataset_mode"] != "runtime" or snapshot["domain"] is not None
            or not snapshot["exclude_empty_transactions"]):
        raise ValueError("Runtime 事务快照版本、哈希或筛选口径不匹配")
    with sources.rules.open(encoding="utf-8-sig") as stream:
        rules = [json.loads(line) for line in stream]
    parameters = rules[0]["parameters"] if rules else None
    if any(rule["dataset_version"] != version or rule["transaction_count"] != count
           or rule["parameters"]["dataset_mode"] != "runtime" or rule["parameters"]["domain"] is not None
           or rule["parameters"] != parameters or not rule["antecedents"] or not rule["consequents"]
           or rule["snapshot_min_count"] != min_count for rule in rules):
        raise ValueError("Runtime 规则版本或事务口径不匹配")
    return {"status": "available", "dataset_version": version, "transaction_count": count,
            "parameters": parameters, "rule_count": len(rules),
            "minimum_occurrences": min_count, "filter": RUNTIME_FILTER, "rules": rules,
            "source": str(sources.rules), "snapshot_source": str(sources.runtime_snapshot)}


def _association(projects, identities, runtime):
    if runtime["status"] != "available":
        return {"status": "unavailable", "rules": ()}
    by_repository = identities or {}
    packages = {item["package"]: (pid, item) for pid in projects for item in by_repository.get(pid, ())}
    supporting, matched = [], []
    for rule in runtime["rules"]:
        items = set(rule["antecedents"]) | set(rule["consequents"])
        selected_support = tuple(p["repository_id"] for p in rule["projects"] if p["repository_id"] in projects)
        if items <= packages.keys() and len({packages[item][0] for item in items}) > 1:
            matched.append(rule | {"mapped_technologies": tuple(
                packages[item][1] | {"repository_id": packages[item][0]} for item in sorted(items))})
        elif selected_support:
            supporting.append(rule | {"selected_support": selected_support})
    unidentified = tuple(pid for pid in projects if not by_repository.get(pid))
    status = ("identity_unavailable" if identities is None else
              "matched" if matched else "identity_pending" if unidentified else "no_match")
    return {"status": status,
            "rules": tuple(matched), "support_only": tuple(supporting), "unidentified": unidentified}


def _installation_root(declaration):
    return str(PurePosixPath(declaration.source_file.replace("\\", "/")).parent) if declaration.source_file else None


def _literal_pypi_identity(declaration):
    return (declaration.status == "resolved" and declaration.ecosystem == "pypi"
            and declaration.original_package_name is not None
            and not (declaration.version_constraint or "").lstrip().startswith("@"))


def _shared_dependencies(projects, shared, request):
    rows_by_package = defaultdict(list)
    for match in projects.values():
        for row in match.candidate.dependency_evidence.get("declarations", ()):
            declaration = DependencyDeclaration(**row["declaration"])
            if (row["applicability_status"] != "not_applicable" and declaration.ecosystem == "pypi"
                    and declaration.canonical_package_name):
                rows_by_package[declaration.canonical_package_name].append(declaration)
    comparisons = []
    for package, rows in sorted(rows_by_package.items()):
        if len({row.repository_id for row in rows}) < 2:
            continue
        refs = tuple((row.repository_id, row.dependency_id, _installation_root(row)) for row in rows)
        checked = set()
        for context in shared:
            if not context.source.strip():
                continue
            selected = [row for row in rows if (row.repository_id, _installation_root(row)) in context.roots]
            if len({row.repository_id for row in selected}) < 2:
                continue
            original = {row.dependency_id: row for row in selected}
            checked.update(original)
            if any(not _literal_pypi_identity(row) for row in selected):
                comparisons.append({"package": package, "status": "unconfirmed",
                                    "reason": "声明缺少可确认的 PyPI 包身份或使用直接引用",
                                    "references": tuple(ref for ref in refs if ref[1] in original),
                                    "context": context.source, "conflicts": ()})
                continue
            diagnostics = analyze_version_constraints(
                (replace(row, repository_id=0, source_file="shared/" + PurePosixPath(
                    row.source_file.replace("\\", "/")).name) for row in selected),
                request.scenario, selected_optional_groups=request.optional_groups, **asdict(request.environment))
            for diagnostic in diagnostics:
                owners = {original[pid].repository_id for pid in diagnostic.declaration_ids}
                checked_refs = tuple(ref for ref in refs if ref[1] in diagnostic.declaration_ids)
                status, reason = diagnostic.status, diagnostic.reason
                if len(owners) < 2:
                    status, reason = "unconfirmed", "场景范围或环境条件缺少可共同判断的声明"
                elif status == "conflict" and len({
                        original[pid].repository_id for pid in diagnostic.conflict_declaration_ids}) < 2:
                    status, reason = "unconfirmed", "冲突证据位于单个仓库，见仓库内诊断"
                comparisons.append({"package": package, "status": status, "reason": reason, "references": checked_refs,
                                    "context": context.source, "conflicts": diagnostic.conflict_declaration_ids
                                    if status == "conflict" else ()})
        if any(dep_id not in checked for _, dep_id, _ in refs):
            comparisons.append({"package": package, "status": "unconfirmed",
                                "reason": "共同安装上下文未确认，包名重合仅供核对",
                                "references": refs, "context": None, "conflicts": ()})
    return tuple(comparisons)


def _dependencies(projects, identities, shared, request):
    direct = {pid: match.candidate.dependency_evidence for pid, match in projects.items()}
    links = []
    for source, evidence in direct.items():
        for row in evidence.get("declarations", ()):
            declaration = DependencyDeclaration(**row["declaration"])
            if not _literal_pypi_identity(declaration):
                continue
            for target, mappings in identities.items():
                if target == source or target not in projects:
                    continue
                for identity in mappings:
                    if declaration.canonical_package_name == identity["package"]:
                        links.append({"source_repository": source, "package": identity["package"],
                                      "target_repository": target, "identity": identity, "declaration": row})
    return {"by_repository": direct, "mapped_package_edges": tuple(links),
            "shared_packages": _shared_dependencies(projects, shared, request)}


def _tradeoffs(assignments):
    projects = {match.candidate.repository_id: match for match in assignments if match}
    contexts = tuple(tuple(item["label"] for item in match.deployment) if match else () for match in assignments)
    conflicts = tuple(sorted({group["normalized_package_name"] or group["package_name"]
                              for match in projects.values() for group in
                              match.candidate.dependency_evidence.get("version_intersections", ())
                              if group["status"] == "conflict"}))
    return len(projects), contexts, conflicts


def _different_tradeoff(left, right):
    left_count, left_contexts, left_conflicts = left
    right_count, right_contexts, right_conflicts = right
    return (left_count != right_count or left_conflicts != right_conflicts
            or any(a and b and a != b for a, b in zip(left_contexts, right_contexts)))


def _make_plans(request, roles, identities, runtime, shared, provenance, *, repair=False):
    pools = [tuple(dict.fromkeys(match.candidate.repository_id for match in role.matches if match.function_phrase))
             for role in roles]
    if not any(pools):
        return ()
    matches = [{match.candidate.repository_id: match for match in role.matches if match.function_phrase}
               for role in roles]
    combinations = product(*(pool[:POOL_LIMIT] or (None,) for pool in pools))
    plans, seen, axes = [], set(), []
    for ids in combinations:
        repository_set = frozenset(pid for pid in ids if pid is not None)
        if repository_set in seen:
            continue
        seen.add(repository_set)
        assignments = tuple(by_id.get(pid) for by_id, pid in zip(matches, ids))
        projects = {match.candidate.repository_id: match for match in assignments if match}
        tradeoff = _tradeoffs(assignments)
        if not repair and any(not _different_tradeoff(tradeoff, existing) for existing in axes):
            continue
        axes.append(tradeoff)
        count, contexts, conflicts = tradeoff
        tradeoffs = (f"{count} 个仓库承担 {sum(pid is not None for pid in ids)} 个已支持角色",
                     *(f"{role.role.category} · {' / '.join(context)}"
                       for role, context in zip(roles, contexts) if context),
                     *(f"仓库内静态冲突 · {package}" for package in conflicts))
        cooperation_steps = []
        for role, match in zip(roles, assignments):
            if not match:
                continue
            labels = {item["term"] for item in match.deployment}
            if "jupyter" in labels:
                action = "在 Jupyter 环境进行该角色的处理，先约定与其他组件交换的数据"
            elif "library" in labels:
                action = "由应用代码调用该角色的库接口，先核实输入格式与运行条件"
            elif labels & {"asgi", "wsgi"}:
                action = "按仓库所示接口组织 Web 服务，明确与其他角色的数据交接"
            else:
                action = "按该角色选用仓库能力，核实接口和数据格式后再集成"
            cooperation_steps.append(f"{role.role.category} · {action}")
        cooperation = "设计判断 · " + "。".join(cooperation_steps) + "。"
        risks = tuple(
            note for condition, note in (
                (any(pid is None for pid in ids), "存在尚未覆盖的角色"),
                (not all(asdict(request.environment).values()), "目标环境有未指定项"),
                (count > 1, "组件之间的实际集成和共同安装边界待验证"),
                (bool(request.technical_constraints or request.technology_preferences), "用户约束及技术偏好待逐项核实"),
            ) if condition
        )
        plans.append(TechnologyPlan(
            digest([request.request_id, provenance["dataset_version"], ids]), assignments, tradeoffs, cooperation, risks,
            _dependencies(projects, identities or {}, shared, request), _association(projects, identities, runtime)))
        if len(plans) == PLAN_LIMIT:
            break
    return tuple(plans)


def generate_plans(request, roles, *, sources=PlanSources(), shared_installations=(), recommend=None,
                   repair_roles=()):
    """Generate bounded alternatives for the roles already confirmed by the caller."""
    roles = tuple(roles)
    if (not 1 <= len(roles) <= ROLE_LIMIT or any(not isinstance(role, TechnicalRole)
            or not all(isinstance(field, str) and field.strip() for field in asdict(role).values()) for role in roles)):
        return PlanResult(request, (), status="invalid_request", message="请先确认 1 到 6 项技术角色。")
    message = rec.validate(request)
    if message:
        return PlanResult(request, (), status="invalid_request", message=message)
    stamp = snapshot_stamp(sources)
    hashes = {name: value for name, _, value in stamp}
    try:
        manifest_path = sources.features / "feature_manifest.json"
        manifest = rec.read_json(manifest_path)
        if not hashes["database"] or manifest["database_sha256"] != hashes["database"]:
            raise ValueError("Database does not match feature manifest")
        provenance = dict(database=str(sources.database.resolve()), database_sha256=hashes["database"],
                          dataset_version=manifest["dataset_version"], feature_version=manifest["feature_version"],
                          feature_manifest=str(manifest_path), feature_manifest_sha256=hashes["manifest"],
                          repository_count=len(manifest["repository_ids"]))
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.exception("Plan snapshot unavailable")
        return PlanResult(request, tuple(_role_result(role, None, {}) for role in roles),
                          message="数据快照无法核对，可重新生成。", snapshot=stamp)
    if recommend is None:
        recommend = rec.recommend if sources == PlanSources() else rec.RecommendationService(
            sources.database, sources.features,
            rec.EvidenceProviders(sources.clusters, sources.offline, sources.rules)).recommend
    results = _recall(request, roles, recommend, provenance)
    extra_searches = []
    for index in dict.fromkeys(repair_roles):
        role = roles[index]
        queries = dict.fromkeys((role.feature, role.category, *_aliases(role.feature)))
        for query in (value for value in queries if value and value.casefold() != role.search_text.casefold()):
            variant = replace(role, search_text=query)
            variant_request = replace(request, request_id=f"{request.request_id}-repair-{index}-{len(extra_searches)}")
            extra, = _recall(variant_request, (variant,), recommend, provenance)
            extra_searches.append((index, query, extra))
    identities, projects = None, {}
    try:
        with closing(sqlite3.connect(sources.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            projects = read_plan_repositories(db, (
                candidate.repository_id for result in (*results, *(extra for _, _, extra in extra_searches))
                if result for candidate in result.candidates))
            try:
                identities = _identity_map(read_plan_identities(db), projects)
            except (sqlite3.Error, ValueError, TypeError):
                LOGGER.exception("Plan package identities unavailable")
    except sqlite3.Error:
        LOGGER.exception("Plan repository evidence unavailable")
    role_results = [_role_result(role, result, projects) for role, result in zip(roles, results)]
    status_order = {"unavailable": 0, "uncovered": 1, "pending": 2, "supported": 3}
    for index, query, extra in extra_searches:
        current = role_results[index]
        alternative = _role_result(current.role, extra, projects)
        preferred = alternative if status_order[alternative.status] > status_order[current.status] else current
        matches = {match.candidate.repository_id: match for match in current.matches}
        for match in alternative.matches:
            matches.setdefault(match.candidate.repository_id, match)
        role_results[index] = replace(
            preferred, matches=tuple(sorted(matches.values(), key=lambda m: not m.function_phrase)),
            warnings=(*current.warnings, f"补查「{query}」 · {alternative.reason}", *alternative.warnings),
        )
    role_results = tuple(role_results)
    try:
        runtime = load_runtime_archive(sources, provenance, hashes)
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.exception("Plan Runtime archive unavailable")
        runtime = {"status": "unavailable", "filter": RUNTIME_FILTER}
    plans = _make_plans(request, role_results, identities, runtime, tuple(shared_installations), provenance,
                        repair=bool(repair_roles))
    if snapshot_stamp(sources) != stamp:
        return PlanResult(request, tuple(_role_result(role, None, {}) for role in roles),
                          message="生成期间数据快照发生变化，请重试。", snapshot=stamp)
    unavailable = any(role.status == "unavailable" for role in role_results)
    return PlanResult(
        request, role_results, plans, "ok" if plans else "unavailable" if unavailable else "no_plan",
        "" if plans else "当前没有足够的角色证据生成方案，可查看单角色候选或调整已确认需求。",
        provenance, stamp, {key: value for key, value in runtime.items() if key != "rules"},
    )
