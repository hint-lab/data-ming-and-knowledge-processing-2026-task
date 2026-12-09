"""Reproduce the read-only OpenPick Feature Engineering Final acceptance experiment."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from uuid import uuid4
import warnings

import numpy as np
from packaging.utils import canonicalize_name
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             euclidean_distances, silhouette_score)
from threadpoolctl import threadpool_limits

from algorithms import feature_engineering_final as final


BASE = final.base
SEED = 20261128
SEEDS = list(range(SEED, SEED + 12))
KS = (2, 3, 4, 5, 6, 8)
MODES = ("text_only", "runtime_only", "text_runtime", "text_runtime_metadata")
WEIGHT_VARIANTS = {
    "default": final.WEIGHTS,
    "equal": dict.fromkeys(final.WEIGHTS, 1 / 3),
    "text_first": {"text": 0.7, "runtime": 0.2, "metadata": 0.1},
}


def counts(values):
    return dict(sorted(Counter(values).items()))


def top(columns, scores, limit=8):
    return [[columns[i], round(float(scores[i]), 6)]
            for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]


def sparse_scores(x, labels, distances):
    """Standard Euclidean DB and CH, with only k-by-d centers and n-by-k distances dense."""
    groups = np.unique(labels)
    centers = np.vstack([np.asarray(x[labels == group].mean(axis=0)).ravel() for group in groups])
    sizes = np.array([(labels == group).sum() for group in groups])
    point_distances = euclidean_distances(x, centers)
    intra = np.array([point_distances[labels == group, i].mean()
                      for i, group in enumerate(groups)])
    separation = euclidean_distances(centers)
    valid = ~np.isclose(separation, 0)
    ratios = np.divide(intra[:, None] + intra[None, :], separation,
                       out=np.zeros_like(separation), where=valid)
    db = 0.0 if np.allclose(intra, 0) else float(ratios.max(axis=1).mean())
    global_center = np.average(centers, weights=sizes, axis=0)
    between = np.sum(sizes[:, None] * (centers - global_center) ** 2)
    within = sum(np.square(point_distances[labels == group, i]).sum()
                 for i, group in enumerate(groups))
    ch = 1.0 if within == 0 else between * (len(labels) - len(groups)) / (within * (len(groups) - 1))
    return {"silhouette": float(silhouette_score(distances, labels, metric="precomputed")),
            "davies_bouldin": db, "calinski_harabasz": float(ch)}


def audit(database, features, archive, manifest):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        original = db.execute("SELECT id, full_name FROM repositories ORDER BY id").fetchall()
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = len(db.execute("PRAGMA foreign_key_check").fetchall())
        declarations = db.execute("""
            SELECT repository_id, dependency_scope, confidence, ecosystem, source_type,
                   dependency_name, python_condition, environment_marker
            FROM repo_dependencies
        """).fetchall()
        reports = {key: json.loads(report) for key, report in
                   db.execute("SELECT repository_id, report FROM dependency_scans")}
    observed = Counter()
    unknown = Counter()
    conditioned = set()
    for key, scope, confidence, ecosystem, source, package, python, marker in declarations:
        if scope == "unknown":
            unknown[key] += 1
        if (scope, confidence, ecosystem) == ("runtime", "high", "pypi") and source != "legacy":
            canonicalize_name(package, validate=True)
            observed[key] += 1
            if python or marker:
                conditioned.add(key)
    aligned = [(r["repository_id"], r["full_name"]) for r in features.projects]
    assert aligned == original and len(aligned) == len(set(aligned)) == 149
    raw = final.load_project_features(archive, screened=False)
    block_checks = {}
    for key, block in features.blocks.items():
        columns = block.tocsc()
        signatures = {(columns.indices[columns.indptr[i]:columns.indptr[i + 1]].tobytes(),
                       columns.data[columns.indptr[i]:columns.indptr[i + 1]].tobytes())
                      for i in range(block.shape[1])}
        assert block.shape[0] == len(aligned) and sparse.isspmatrix_csr(block)
        assert np.isfinite(block.data).all() and len(set(features.columns[key])) == block.shape[1]
        block_checks[key] = BASE._matrix_quality(block) | {
            "exact_duplicate_columns": block.shape[1] - len(signatures),
            "zero_rows": int((np.diff(block.indptr) == 0).sum()),
            "raw_shape": list(raw.blocks[key].shape),
        }
        assert list(block.shape) == manifest["dimensions"]["screened"][key]["shape"]
    strict, excluded_observed = [], []
    for (key, name), coverage in zip(aligned, features.coverage, strict=True):
        report = reports[key]
        clean = bool(report["files"] and not report["issues"] and report["reason"] is None)
        empty = bool(report["files"] and report["reason"] == "EMPTY_DEPENDENCIES"
                     and all(issue["reason"] == "EMPTY_DEPENDENCIES" for issue in report["issues"]))
        eligible = (clean or empty) and not unknown[key] and not coverage["runtime_excluded_declarations"]
        assert coverage["runtime_missing"] == (not eligible)
        assert coverage["runtime_eligible_declarations"] == observed[key]
        if eligible:
            strict.append(key)
        elif observed[key]:
            excluded_observed.append({"repository_id": key, "full_name": name,
                                      "unknown_scope": bool(unknown[key]), "scan_incomplete": not (clean or empty),
                                      "excluded_runtime": coverage["runtime_excluded_declarations"]})
    fused = final.build_feature_matrix(features, "runtime_only")
    mask_col = fused.columns.index("runtime:coverage:missing")
    assert set(fused.matrix[:, mask_col].nonzero()[0]) == {
        i for i, status in enumerate(features.coverage) if status["runtime_missing"]}
    adjusted = final.build_feature_matrix(features, "runtime_only", weights={"runtime": 1.0})
    np.testing.assert_allclose(adjusted.matrix.data, 2 * fused.matrix.data)
    return {"rows": len(aligned), "unique_ids": len({key for key, _ in aligned}),
            "integrity": integrity, "foreign_key_violations": foreign_keys, "blocks": block_checks,
            "runtime_status": counts(row["runtime_status"] for row in features.coverage),
            "strict_ids": strict, "strict_with_runtime": sum(bool(observed[key]) for key in strict),
            "conditional_runtime_projects": len(conditioned),
            "strict_conditional_runtime_projects": len(conditioned.intersection(strict)),
            "excluded_observed": excluded_observed, "weight_scaling_verified": True}


def profile_sample(features, archive, path):
    metadata = final._read_json(archive / "metadata_raw.json")
    provenance = final._read_json(archive / "runtime_provenance.json")
    positions = sorted(np.random.default_rng(SEED).choice(len(features.projects), 20, replace=False))
    rows = []
    for i in positions:
        project = features.projects[i]
        row = project | metadata[i] | {
            "text_terms": top(features.columns["text"], features.blocks["text"][i].toarray().ravel()),
            "runtime_packages": list(provenance[str(project["repository_id"])]),
            "runtime_screened_packages": [features.columns["runtime"][j]
                                          for j in features.blocks["runtime"][i].indices],
            "scaled_metadata": features.blocks["metadata"][i].toarray().ravel().tolist(),
            "runtime_status": features.coverage[i]["runtime_status"],
            "runtime_missing": features.coverage[i]["runtime_missing"],
            "scan_reason": features.coverage[i]["scan_reason"],
        }
        rows.append(row)
    write_rows(path, rows)


def write_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    BASE._csv(path, keys, ([row.get(key) for key in keys] for row in rows))


def distance_analysis(matrix, columns):
    rows = np.triu_indices(matrix.shape[0], k=1)
    components = {}
    for key in ("text", "runtime_packages", "runtime_mask", "metadata"):
        names = [i for i, column in enumerate(columns)
                 if ((column == "runtime:coverage:missing") if key == "runtime_mask" else
                     (column.startswith("runtime:") and column != "runtime:coverage:missing")
                     if key == "runtime_packages" else column.startswith(key + ":"))]
        if names:
            components[key] = euclidean_distances(matrix[:, names], squared=True)[rows]
    squared = sum(components.values())
    total = squared.sum()
    nonzero = squared > 1e-12
    return {"shape": list(matrix.shape), "pairs": len(squared),
            "zero_distance_pairs": int((~nonzero).sum()),
            "euclidean_quantiles_0_25_50_75_100": np.quantile(np.sqrt(squared), [0, .25, .5, .75, 1]).tolist(),
            "squared_distance_share": {key: float(values.sum() / total) for key, values in components.items()},
            "pairs_with_majority_contribution": {
                key: float((values[nonzero] > squared[nonzero] / 2).mean())
                for key, values in components.items()}}


def evaluate(x):
    distances = euclidean_distances(x)
    rows, representatives = [], {}
    for k in KS:
        fits, valid = [], []
        for seed in SEEDS:
            model = KMeans(n_clusters=k, n_init=1, random_state=seed, algorithm="lloyd",
                           max_iter=300, tol=1e-4)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                labels = model.fit_predict(x)
            k_actual = len(np.unique(labels))
            if k_actual == k:
                valid.append((model, seed, sparse_scores(x, labels, distances)))
            fits.append({"seed": seed, "inertia": float(model.inertia_), "k_actual": k_actual,
                         "warnings": [str(w.message) for w in captured],
                         "cluster_sizes": np.bincount(labels, minlength=k).tolist()})
        best = min(valid, key=lambda item: item[0].inertia_) if valid else None
        stability = [adjusted_rand_score(a[0].labels_, b[0].labels_)
                     for a, b in combinations(valid, 2)]
        record = {"k": k, "n_valid": len(valid), "min_inertia_all": min(f["inertia"] for f in fits),
                  "mean_inertia_all": float(np.mean([f["inertia"] for f in fits])),
                  "stability_mean_ari": float(np.mean(stability)) if stability else None,
                  "stability_min_ari": float(min(stability)) if stability else None}
        scores_by_seed = {seed: metrics for _, seed, metrics in valid}
        for fit in fits:
            fit.update(scores_by_seed.get(fit["seed"], {}))
        if best:
            model, seed, scores = best
            sizes = np.bincount(model.labels_, minlength=k)
            record.update(best_seed=seed, cluster_sizes=sizes.tolist(),
                          largest_fraction=float(sizes.max() / len(model.labels_)),
                          extreme_imbalance=bool(sizes.max() > .8 * len(model.labels_)
                                                 or sizes.min() == 1))
            for key, score in scores.items():
                sample = [item[2][key] for item in valid]
                optimum = min(sample) if key == "davies_bouldin" else max(sample)
                record.update({f"min_inertia_{key}": score, f"best_{key}": optimum,
                               f"mean_{key}": float(np.mean(sample))})
            representatives[k] = best
        rows.append((record, fits))
    return rows, representatives


def weak_validation(projects, labels, domains):
    membership = [{domain for domain in domains.get(p["repository_id"], ())} for p in projects]
    by_domain = {}
    for domain in final.DOMAINS:
        binary = [domain in entries for entries in membership]
        by_domain[domain] = {"support": sum(binary),
                             "nmi": float(normalized_mutual_info_score(binary, labels)) if any(binary) and not all(binary) else None,
                             "ari": float(adjusted_rand_score(binary, labels)) if any(binary) and not all(binary) else None}
    cross = {str(cluster): counts(domain for entries, label in zip(membership, labels)
                                 if label == cluster for domain in entries) for cluster in np.unique(labels)}
    return {"by_domain": by_domain, "cross_tab": cross,
            **{f"macro_{metric}": float(np.mean(scores)) if scores else None
               for metric in ("ari", "nmi")
               for scores in [[row[metric] for row in by_domain.values() if row[metric] is not None]]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-root", type=Path, default=BASE.ROOT / "data/experiments/feature_acceptance")
    args = parser.parse_args()
    database = BASE.ROOT / "data/openpick.db"
    before = BASE._sha256(database)
    manifest = final.get_feature_manifest(args.archive)
    assert before == manifest["database_sha256"]
    features = final.load_project_features(args.archive)
    checks = audit(database, features, args.archive, manifest)
    output = args.output_root / uuid4().hex
    output.mkdir(parents=True)
    profile_sample(features, args.archive, output / "feature_profile_audit.csv")
    domains = {}
    for label in final.load_project_labels(args.archive):
        domains.setdefault(label["repository_id"], set()).add(label["label"])
    experiment, assignments, profiles = [], [], []
    distances, init_runs, validation, chosen = {}, {}, {}, {}
    with threadpool_limits(limits=1):
        for cohort in ("full", "strict"):
            for mode in MODES:
                variants = WEIGHT_VARIANTS if mode == MODES[-1] else {"default": final.WEIGHTS}
                for variant, weights in variants.items():
                    key = f"{cohort}/{mode}/{variant}"
                    policy = "masked" if cohort == "full" else "complete_case"
                    result = final.build_feature_matrix(features, mode, missing=policy, weights=weights)
                    x, projects = result.matrix, result.projects
                    if cohort == "strict" and mode == "text_only":
                        strict = set(checks["strict_ids"])
                        selected = [i for i, p in enumerate(projects) if p["repository_id"] in strict]
                        x, projects = x[selected], [projects[i] for i in selected]
                    distances[key] = distance_analysis(x, result.columns) | {"weights": weights}
                    rows, fits = evaluate(x)
                    for record, runs in rows:
                        experiment.append({"group": key, "n": x.shape[0], "d": x.shape[1], **record})
                        init_runs[f"{key}/{record['k']}"] = runs
                    if not fits:
                        continue
                    # Select one descriptive profile per group using mean silhouette across valid starts.
                    selected_run = max((row for row, _ in rows if row["n_valid"]),
                                       key=lambda row: row["mean_silhouette"])
                    chosen[key] = selected_run["k"]
                    for k, (model, seed, _) in fits.items():
                        labels = model.labels_
                        external = weak_validation(projects, labels, domains)
                        validation[f"{key}/{k}"] = external
                        for project, label in zip(projects, labels):
                            assignments.append({"group": key, "k": k, "seed": seed,
                                                "repository_id": project["repository_id"],
                                                "full_name": project["full_name"], "cluster": int(label)})
                        if k != chosen[key]:
                            continue
                        center_distances = model.transform(x)
                        for label in range(k):
                            members = np.flatnonzero(labels == label)
                            closest = members[np.argsort(center_distances[members, label], kind="stable")[:4]]
                            rows_global = [projects[i]["row_index"] for i in members]
                            words = top(features.columns["text"], np.asarray(
                                features.blocks["text"][rows_global].mean(axis=0)).ravel())
                            packages = top(features.columns["runtime"], np.asarray(
                                features.blocks["runtime"][rows_global].mean(axis=0)).ravel())
                            status = counts(features.coverage[i]["runtime_status"] for i in rows_global)
                            flags = ["singleton"] if len(members) == 1 else []
                            if status.get("unknown", 0) > len(members) / 2:
                                flags.append("mostly_unknown_runtime")
                            if not packages and mode == "runtime_only":
                                flags.append("no_observed_screened_package")
                            profiles.append({"group": key, "k": k, "cluster": label, "size": len(members),
                                             "representatives": [projects[i]["full_name"] for i in closest],
                                             "text_terms": words, "runtime_package_fraction": packages,
                                             "runtime_status": status, "flags": flags,
                                             "domains": external["cross_tab"][str(label)]})
    write_rows(output / "kmeans_parameter_comparison.csv", experiment)
    write_rows(output / "cluster_assignments.csv", assignments)
    write_rows(output / "cluster_profiles.csv", profiles)
    BASE._json(output / "feature_distance_analysis.json", distances)
    BASE._json(output / "weak_label_validation.json", {
        "method": "one-vs-rest per domain; unweighted macro excluding constant labels",
        "results": validation})
    BASE._json(output / "initialization_runs.json", init_runs)
    BASE._json(output / "experiment_summary.json", {
        "quality": checks, "illustrative_k_by_mean_silhouette": chosen,
        "groups": len(distances), "configurations": len(experiment), "fits": len(experiment) * len(SEEDS),
        "valid_fits": sum(row["n_valid"] for row in experiment),
    })
    after = BASE._sha256(database)
    assert before == after
    BASE._json(output / "experiment_manifest.json", {
        "dataset_version": manifest["dataset_version"], "database_sha256_before": before,
        "database_sha256_after": after, "source_feature_manifest_sha256": BASE._sha256(args.archive / "feature_manifest.json"),
        "archive": args.archive.name, "fit_seed_list": SEEDS, "sample_seed": SEED, "k_values": KS,
        "weights": WEIGHT_VARIANTS, "modes": MODES, "cohort_sizes": {"full": 149, "strict": 12},
        "cohort_repository_ids": {"full": manifest["repository_ids"], "strict": checks["strict_ids"]},
        "kmeans": {"algorithm": "lloyd", "init": "k-means++", "n_init_per_seed": 1,
                   "max_iter": 300, "tol": 1e-4, "threads": 1, "metric": "euclidean"},
        "versions": manifest["versions"], "code_sha256": BASE._sha256(Path(__file__)),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts_sha256": {p.name: BASE._sha256(p) for p in sorted(output.iterdir())},
    })
    print(output)


if __name__ == "__main__":
    main()
