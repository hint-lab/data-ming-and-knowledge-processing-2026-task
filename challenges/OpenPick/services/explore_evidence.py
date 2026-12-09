"""Validate archived Explore evidence against the selected read-only snapshot."""

from collections import defaultdict
from pathlib import Path

from packaging.utils import canonicalize_name

from algorithms.dependency_engine import load_declarations
from algorithms.feature_engineering_final import get_feature_manifest
from algorithms.project_clustering import load_result
from database.explore_repository import open_snapshot, read_catalog, read_project
from services import recommendation as rec
from services.technology_plan import load_runtime_archive


GROUP = "all_euclidean_k-means++_4_text"
SEED = 71
DB_KEY = "data\\openpick.db"


def read_profiles(sources):
    paths = sources.paths()
    manifest = get_feature_manifest(sources.features)
    review = rec.read_json(paths["review"])
    versions = rec.read_json(paths["versions"])
    version = f"{sources.clusters.name}/{GROUP}/{SEED}"
    dataset = manifest["dataset_version"]
    if (review["model_version"] != version or review["dataset_version"] != dataset
            or versions["dataset"] != dataset or versions["features"] != manifest["feature_version"]):
        raise ValueError("画像模型、特征或数据快照版本不匹配")
    checksums = review["source_sha256"]
    database_sha = rec.checked_digest(sources.database, manifest["database_sha256"])
    if checksums[DB_KEY] != database_sha:
        raise ValueError("画像归档与数据库快照不匹配")

    model_path = paths["clusters"]
    rec.checked_digest(model_path, versions["input_sha256"][versions["cluster"]])
    model = load_result(model_path)
    rec.checked_digest(paths["manifest"], model["feature_manifest_sha256"])
    params = model["parameters"]
    if (model["dataset_version"] != dataset or params["geometry"] != "euclidean" or params["k"] != 4
            or params["blocks"] != ["text"] or params["random_state"] != SEED
            or params["init"] != "k-means++" or params["scope"] != "all"):
        raise ValueError("画像模型的版本或聚类配置不匹配")

    prefix = f"data\\experiments\\kmeans\\{sources.clusters.name}\\"
    profile_path = paths["profiles"]
    assignments_path = sources.clusters / "cluster_assignments.csv"
    for path in (profile_path, assignments_path):
        rec.checked_digest(path, checksums[prefix + path.name])
    profiles = {int(row["cluster"]): row for row in rec.read_csv(profile_path) if row["group"] == GROUP}
    archived = [(int(row["repository_id"]), row["full_name"], int(row["cluster"]))
                for row in rec.read_csv(assignments_path)
                if row["group"] == GROUP and int(row["seed"]) == SEED]
    members = [(row["repository_id"], row["full_name"], row["cluster"]) for row in model["assignments"]]
    ids = {pid for pid, _, _ in members}
    if (sorted(archived) != sorted(members) or len(ids) != len(members)
            or ids != set(manifest["repository_ids"]) or set(profiles) != set(rec.CLUSTER_NAMES)
            or {cluster for _, _, cluster in members} != set(profiles)):
        raise ValueError("画像成员主键、簇归属或特征索引不匹配")

    with open_snapshot(sources.database) as db:
        catalog, domains = read_catalog(db, "Stars")
    names = {row["id"]: row["full_name"] for row in catalog}
    if names.keys() - ids:
        raise ValueError("快照含未出现在画像特征索引中的仓库主键")
    grouped = defaultdict(list)
    for pid, name, cluster in members:
        grouped[cluster].append((pid, name, domains.get(pid, ())))
    for cluster, profile in profiles.items():
        projects = grouped[cluster]
        error = None
        if len(projects) != int(profile["projects"]):
            error = "画像成员计数与归档不匹配"
        elif any(names.get(pid) != name or pid not in names for pid, name, _ in projects):
            error = "画像成员主键或仓库名称无法在快照中回查"
        profiles[cluster] = {
            "name": rec.CLUSTER_NAMES[cluster], "description": profile["description"],
            "members": [] if error else projects, "error": error,
        }
    return {
        "profiles": profiles, "version": version, "dataset": dataset, "feature": manifest["feature_version"],
        "sources": (model_path, profile_path, assignments_path, paths["review"]),
    }


def read_runtime(sources):
    versions = rec.read_json(sources.offline / "versions.json")
    inputs = versions["input_sha256"]
    database = rec.checked_digest(sources.database, inputs[DB_KEY])
    rules = rec.checked_digest(sources.rules, inputs["data\\apriori_v4\\runtime_evidence.jsonl"])
    archive = load_runtime_archive(
        sources, {"database_sha256": database, "dataset_version": versions["dataset"]}, {"rules": rules},
    )
    archive["dataset"] = versions["dataset"]
    return archive


def verified_support(database, project, items):
    """Return only declarations whose archived fields match the original rows."""
    pid = project["repository_id"]
    with open_snapshot(Path(database)) as db:
        detail = read_project(db, pid)
        if detail is None or detail[0]["full_name"] != project["repository_full_name"]:
            return False, [], True
        rows = {row.dependency_id: row for row in load_declarations(db, repository_id=pid)}
    verified = []
    for entry in project["declarations"]:
        row = rows.get(entry["dependency_id"])
        if (row and row.ecosystem == "pypi" and row.dependency_scope == "runtime"
                and row.dependency_scope == entry["dependency_scope"] and row.source_file == entry["source_file"]
                and row.stored_package_name == entry["original_name"]
                and canonicalize_name(row.stored_package_name) == entry["canonical_name"]
                and entry["canonical_name"] in items):
            verified.append((entry, row.raw_declaration))
    incomplete = (len(verified) != len(project["declarations"])
                  or {entry["canonical_name"] for entry, _ in verified} != items)
    return True, verified, incomplete
