"""Read-only candidate recommendation for Pick."""
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass, field
from ast import literal_eval
import csv
import json
import logging
from pathlib import Path
import sqlite3
from uuid import uuid4

from sklearn.metrics.pairwise import cosine_similarity

from algorithms import feature_engineering as fe
from algorithms.dependency_engine import Scenario, analyze_scenario, analyze_version_constraints, load_declarations
from algorithms.feature_engineering_final import get_feature_manifest
from algorithms.project_clustering import load_result
from database.db_manager import DB_PATH

DATA = DB_PATH.parent
FEATURES = DATA / "features/final/382aee9c07494fd6896782bdd417daa9"
CLUSTERS = DATA / "experiments/kmeans/20261127T170332Z-7af4a431"
OFFLINE = DATA / "experiments/offline_recommendation/20261128T141313Z-75b42d64"
RULES = DATA / "apriori_v4/runtime_evidence.jsonl"
LOGGER = logging.getLogger(__name__)
CLUSTER_NAMES = {
    0: "机器学习与模型开发及实验工具",
    1: "Web框架与应用开发",
    2: "数据分析与可视化",
    3: "数据库与SQL工具",
}


@dataclass(frozen=True)
class TargetEnvironment:
    target_python_version: str | None = None
    target_platform: str | None = None
    platform_machine: str | None = None
    implementation_name: str | None = None


@dataclass(frozen=True)
class RecommendationRequest:
    original: str
    request_id: str = field(default_factory=lambda: uuid4().hex)
    goal: str = ""
    required_features: tuple[str, ...] = ()
    optional_features: tuple[str, ...] = ()
    technical_constraints: tuple[str, ...] = ()
    technology_preferences: tuple[str, ...] = ()
    intended_purposes: tuple[str, ...] = ()
    search_description: str = ""
    environment: TargetEnvironment = field(default_factory=TargetEnvironment)
    scenario: Scenario = Scenario.PRODUCTION
    optional_groups: tuple[str, ...] = ()
    top_k: int = 5
    evidence: tuple[str, ...] = ("cluster", "classification", "association", "dependency")
    project_route: tuple = ()
    project_task_id: str = ""
    implementation_tasks: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    repository_id: int
    full_name: str
    html_url: str
    description: str | None
    retrieval_rank: int
    semantic_score: float
    matched_terms: tuple[str, ...]
    cluster_evidence: dict
    classification_evidence: dict
    association_evidence: dict
    dependency_evidence: dict
    explanation: dict
    uncertainty: tuple[str, ...]
    data_provenance: dict
    repository_metadata: dict


@dataclass(frozen=True)
class RecommendationResult:
    request: RecommendationRequest
    status: str
    candidates: tuple[Candidate, ...] = ()
    message: str = ""
    structured: dict = field(default_factory=dict)
    data_provenance: dict = field(default_factory=dict)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checked_digest(path, expected):
    digest = fe._sha256(path)
    if digest != expected:
        raise ValueError(f"归档校验失败：{path.name}")
    return digest


class EvidenceProviders:
    def __init__(self, clusters=CLUSTERS, offline=OFFLINE, rules=RULES):
        self.clusters = Path(clusters)
        self.offline = Path(offline)
        self.rules = Path(rules)

    def cluster(self, db, ids, provenance, request):
        group = "all_euclidean_k-means++_4_text"
        model_path = self.clusters / "models" / f"{group}_71.json"
        model = load_result(model_path)
        if model["feature_manifest_sha256"] != provenance["feature_manifest_sha256"]:
            raise ValueError("聚类与召回特征版本不匹配")
        profiles_path = self.clusters / "cluster_profiles.csv"
        profiles = {int(row["cluster"]): row for row in read_csv(profiles_path) if row["group"] == group}
        review_path = self.clusters.parent / "cluster_profile_review.json"
        review = read_json(review_path)
        version = f"{self.clusters.name}/{group}/71"
        if review["model_version"] != version or review["dataset_version"] != provenance["dataset_version"]:
            raise ValueError("聚类画像版本不匹配")
        archive_prefix = f"data\\experiments\\kmeans\\{self.clusters.name}\\"
        checked_digest(profiles_path, review["source_sha256"][archive_prefix + profiles_path.name])
        return {row["repository_id"]: dict(
            status="available", cluster_id=cluster, name=CLUSTER_NAMES[cluster],
            representative_features=literal_eval(profiles[cluster]["runtime_dependencies"]),
            profile=profiles[cluster]["description"], version=version,
            source=str(model_path), profile_source=str(profiles_path), review_source=str(review_path))
            for row in model["assignments"] if row["repository_id"] in ids
            for cluster in (row["cluster"],)}

    def classification(self, db, ids, provenance, request):
        versions = read_json(self.offline / "versions.json")
        if (versions["input_sha256"]["data\\openpick.db"] != provenance["database_sha256"]
                or versions["features"] != provenance["feature_version"]
                or versions["dataset"] != provenance["dataset_version"]):
            raise ValueError("分类归档与推荐快照不匹配")
        path = self.offline / "classification.json"
        checksums = dict(reversed(line.split(maxsplit=1)) for line in
                         (self.offline / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines())
        checked_digest(path, checksums[path.name])
        rows = read_json(path)
        purposes = set(request.intended_purposes)
        known_purposes = {row["truth"] for row in rows.values() if row["truth"]}
        request_gate = "insufficient_evidence"
        if purposes:
            request_gate = ("out_of_scope" if not purposes & known_purposes else
                            "needs_human_review" if len(purposes) > 1 else "eligible_for_auxiliary")
        return {pid: dict(status=row["status"], model="Linear SVM",
                          purpose=row["prediction"] if row["status"] == "accepted"
                          and request_gate == "eligible_for_auxiliary" else None,
                          request_gate=request_gate,
                          margin=row["margin"], threshold=row["threshold"], gate=row["gate"],
                          source=str(path), version=self.offline.name, labels=versions["labels"],
                          scope="归档留组项目用途判断，未验证本次需求的用途")
                for pid in ids if (row := rows.get(str(pid)))}

    def association(self, db, ids, provenance, request):
        versions = read_json(self.offline / "versions.json")
        if versions["input_sha256"]["data\\openpick.db"] != provenance["database_sha256"]:
            raise ValueError("Apriori 归档与推荐快照不匹配")
        digest = checked_digest(self.rules, versions["input_sha256"]["data\\apriori_v4\\runtime_evidence.jsonl"])
        by_project = defaultdict(list)
        with self.rules.open(encoding="utf-8-sig") as stream:
            for line in stream:
                rule = json.loads(line)
                rule["identity_status"] = "unverified"
                for project in rule["projects"]:
                    if project["repository_id"] in ids:
                        by_project[project["repository_id"]].append(rule)
        return {pid: dict(status="available" if by_project[pid] else "no_match",
                          rules=by_project[pid], source=str(self.rules), sha256=digest,
                          dataset_versions=versions["apriori_versions"],
                          transaction_counts=versions["apriori_transaction_counts"],
                          scope="固定样本内 Python 项目的 PyPI Runtime 共现观察") for pid in ids}

    def dependency(self, db, ids, provenance, request):
        grouped = defaultdict(list)
        for declaration in load_declarations(db):
            if declaration.repository_id in ids:
                grouped[declaration.repository_id].append(declaration)
        target = asdict(request.environment) | {"selected_optional_groups": request.optional_groups}
        evidence = {}
        for pid in ids:
            rows = grouped[pid]
            decisions = analyze_scenario(rows, request.scenario, **target)
            groups = analyze_version_constraints(rows, request.scenario, **target)
            evidence[pid] = dict(status="available" if rows else "insufficient_evidence",
                                 scenario=request.scenario, environment=target,
                                 declarations=[asdict(row) for row in decisions],
                                 version_intersections=[asdict(row) for row in groups],
                                 source="repo_dependencies", validation="static",
                                 pip_installation="unverified", transitive_dependencies="unverified")
        return evidence


def validate(request):
    if not isinstance(request, RecommendationRequest):
        raise TypeError("需要 RecommendationRequest")
    texts = (request.original, request.request_id, request.goal, request.search_description)
    if any(not isinstance(value, str) for value in texts) or not request.request_id.strip():
        return "请求标识和文本字段必须有效。"
    if not request.original.strip():
        return "请描述开发目标或所需功能。"
    if type(request.top_k) is not int or not 1 <= request.top_k <= 149:
        return "Top-K 必须是 1 到 149 之间的整数。"
    for values in (request.required_features, request.optional_features, request.technical_constraints,
                   request.technology_preferences, request.intended_purposes, request.optional_groups, request.evidence):
        if not isinstance(values, tuple) or any(not isinstance(v, str) or not v.strip() for v in values):
            return "列表字段必须是由非空字符串组成的元组。"
    if set(request.evidence) - {"cluster", "classification", "association", "dependency"}:
        return "未知证据类型。"
    if not isinstance(request.environment, TargetEnvironment) or any(
            value is not None and (not isinstance(value, str) or not value.strip())
            for value in asdict(request.environment).values()):
        return "目标环境字段必须为空或非空字符串。"
    try:
        analyze_scenario([], request.scenario, selected_optional_groups=request.optional_groups,
                         **asdict(request.environment))
    except (ValueError, TypeError) as error:
        return str(error)
    return ""


def explain(terms, evidence):
    cluster, classification, association, dependency = (
        evidence[key] for key in ("cluster", "classification", "association", "dependency"))
    rules = association.get("rules", ())
    groups = dependency.get("version_intersections", ())
    explanation = dict(
        retrieval="归档项目描述与需求检索文本的 TF-IDF 余弦相似度。",
        possible_fit_terms=terms, technical_profile=cluster.get("profile"),
        observed_associations=[{key: rule[key] for key in (
            "antecedents", "consequents", "support_count", "transaction_count", "rule_key")} for rule in rules],
        dependency_constraints=[{key: group[key] for key in group if key != "declarations"} for group in groups])
    uncertainty = ["描述词匹配仅供筛选，功能、技术偏好及约束仍需核实。"]
    uncertainty.extend(f"{name}: {value['status']}" for name, value in evidence.items()
                       if value["status"] not in {"available", "accepted"})
    if classification["status"] == "accepted":
        uncertainty.append("分类用途来自历史探索性结果，当前需求适配性待验证。")
    if rules:
        uncertainty.append("关联是样本共现观察，技术实体身份及安装要求待确认。")
    if dependency["status"] == "available":
        uncertainty.append("依赖结论来自直接声明的静态分析，实际 pip 安装和传递依赖待验证。")
    return explanation, tuple(uncertainty)


class RecommendationService:
    def __init__(self, database=DB_PATH, features=FEATURES, providers=None):
        self.database = Path(database)
        self.features = Path(features)
        self.providers = providers if providers is not None else EvidenceProviders()

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        message = validate(request)
        if message:
            result = RecommendationResult(request, "invalid_request", message=message)
        else:
            try:
                result = self._recommend(request)
            except (OSError, ValueError, sqlite3.Error, KeyError, TypeError):
                LOGGER.exception("Recommendation retrieval failed request_id=%r", request.request_id)
                result = RecommendationResult(request, "retrieval_unavailable", message="数据快照或召回不可用。")
        LOGGER.info("Recommendation request_id=%r status=%s candidates=%d provenance=%s",
                    request.request_id, result.status, len(result.candidates), result.data_provenance)
        return result

    def _recommend(self, request):
        manifest = get_feature_manifest(self.features)
        database_sha = checked_digest(self.database, manifest["database_sha256"])
        index_path = self.features / "project_index.csv"
        checked_digest(index_path, manifest["artifacts_sha256"][index_path.name])
        index = read_csv(index_path)
        ids = [int(row["repository_id"]) for row in index]
        if ids != manifest["repository_ids"] or len(ids) != len(set(ids)):
            raise ValueError("项目索引不匹配")
        provenance = dict(database=str(self.database.resolve()), database_sha256=database_sha,
                          dataset_version=manifest["dataset_version"], feature_version=manifest["feature_version"],
                          feature_manifest=str(self.features / "feature_manifest.json"),
                          feature_manifest_sha256=fe._sha256(self.features / "feature_manifest.json"),
                          repository_count=len(ids), retrieval="A: description TF-IDF cosine")
        query = request.search_description.strip() or " ".join(
            filter(None, (request.goal.strip(), *request.required_features))) or request.original.strip()
        query = fe.clean_description(query, "", "")
        structured = dict(
            explicit={key: getattr(request, key) for key in (
                "goal", "required_features", "optional_features", "technical_constraints", "technology_preferences",
                "intended_purposes")},
            retrieval_text=query, inferred={})
        with closing(sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            rows = {row["id"]: dict(row) for row in db.execute("SELECT * FROM repositories")}
            if rows.keys() != set(ids) or any(rows[int(entry["repository_id"])]["full_name"] != entry["full_name"]
                                               for entry in index):
                raise ValueError("数据库与项目索引不匹配")
            documents = [fe.clean_description(entry["original_description"], rows[pid]["name"], entry["full_name"])
                         for pid, entry in zip(ids, index)]
            vectorizer = fe.fit_description(documents)
            query_matrix = fe.transform_description(vectorizer, [query])
            if not query_matrix.nnz:
                return RecommendationResult(request, "no_candidates", structured=structured,
                                            data_provenance=provenance,
                                            message="检索文本缺少可匹配的描述词，可补充具体功能或英文技术关键词。")
            matrix = fe.transform_description(vectorizer, documents)
            scores = cosine_similarity(query_matrix, matrix)[0]
            positions = sorted((i for i, score in enumerate(scores) if score > 0),
                               key=lambda i: (-scores[i], ids[i]))[:request.top_k]
            if not positions:
                return RecommendationResult(request, "no_candidates", structured=structured,
                                            data_provenance=provenance, message="当前样本没有描述匹配的项目。")
            structured["inferred"]["retrieval_terms"] = vectorizer.inverse_transform(query_matrix)[0].tolist()
            selected = {ids[i] for i in positions}
            candidates = []
            sources = self._collect(db, selected, provenance, request)
            for rank, position in enumerate(positions, 1):
                pid = ids[position]
                row = rows[pid]
                terms = tuple(vectorizer.inverse_transform(query_matrix.multiply(matrix[position]))[0])
                evidence = {key: values[pid] for key, values in sources.items()}
                explanation, uncertainty = explain(terms, evidence)
                candidates.append(Candidate(
                    pid, row["full_name"], row["html_url"], row["description"], rank,
                    float(scores[position]), terms, evidence["cluster"], evidence["classification"],
                    evidence["association"], evidence["dependency"], explanation, uncertainty,
                    provenance | {"table": "repositories", "repository_id": pid}, row))
        return RecommendationResult(request, "ok", tuple(candidates), structured=structured, data_provenance=provenance)

    def _collect(self, db, ids, provenance, request):
        sources = {}
        for name in ("cluster", "classification", "association", "dependency"):
            fallback = {"status": "not_requested"}
            values = {}
            if name in request.evidence:
                fallback = {"status": "insufficient_evidence", "reason": "无该仓库的可用证据"}
                try:
                    values = getattr(self.providers, name)(db, ids, provenance, request)
                except Exception as error:
                    LOGGER.exception("Evidence failed request_id=%r source=%s", request.request_id, name)
                    fallback = {"status": "unavailable", "reason": str(error)}
            sources[name] = {pid: values.get(pid, fallback) for pid in ids}
        return sources


def recommend(request: RecommendationRequest) -> RecommendationResult:
    return RecommendationService().recommend(request)
