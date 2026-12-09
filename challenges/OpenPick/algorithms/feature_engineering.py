"""Build independently reusable OpenPick feature blocks from a read-only snapshot."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import tempfile
import unicodedata
from uuid import uuid4

import numpy as np
import packaging
from packaging.utils import InvalidName, canonicalize_name
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


TEXT_PARAMETERS = {"min_df": 2, "max_df": 0.95, "stop_words": "english",
                   "norm": "l2", "smooth_idf": True, "ngram_range": (1, 1)}
RUNTIME_MIN_DF = 2
NUMERIC_FIELDS = ("stars", "forks", "update_age_days")
BASELINE_VERSION = "openpick-149-v4-relations-20261126"
ROOT = Path(__file__).resolve().parents[1]


def clean_description(description, name, full_name):
    if not description or not description.strip():
        return ""
    value = unicodedata.normalize("NFKC", description).casefold()
    value = re.sub(r"(?:https?://|www\.)\S+", " ", value)
    for identifier in (full_name, name):
        if identifier:
            identifier = unicodedata.normalize("NFKC", identifier).casefold()
            value = re.sub(r"(?<![\w-])" + re.escape(identifier) + r"(?![\w-])", " ", value)
    return " ".join(value.split())


def fit_description(documents, **parameters):
    """Fit on cleaned training documents. None denotes an unavailable vocabulary."""
    vectorizer = TfidfVectorizer(**(TEXT_PARAMETERS | parameters), dtype=np.float32)
    try:
        return vectorizer.fit(documents)
    except ValueError as error:
        if not str(error).startswith(("empty vocabulary", "After pruning",
                                      "max_df corresponds to < documents than min_df")):
            raise
        return None


def transform_description(vectorizer, documents):
    if vectorizer is None or not len(documents):
        width = len(vectorizer.vocabulary_) if vectorizer else 0
        return sparse.csr_matrix((len(documents), width), dtype=np.float32)
    return vectorizer.transform(documents).tocsr()


def fit_runtime(package_sets, min_df=RUNTIME_MIN_DF):
    if min_df < 1:
        raise ValueError("min_df must be positive")
    counts = Counter(package for packages in package_sets for package in set(packages))
    return {package: index for index, package in
            enumerate(sorted(package for package, count in counts.items() if count >= min_df))}


def transform_runtime(vocabulary, package_sets):
    rows, columns = [], []
    for row, packages in enumerate(package_sets):
        for package in sorted(set(packages) & vocabulary.keys()):
            rows.append(row)
            columns.append(vocabulary[package])
    return sparse.csr_matrix((np.ones(len(rows), dtype=bool), (rows, columns)),
                             shape=(len(package_sets), len(vocabulary)))


def runtime_observations(declarations, report):
    eligible = defaultdict(list)
    counts = Counter()
    for declaration in declarations:
        scope = declaration["dependency_scope"]
        counts[scope] += 1
        if (scope != "runtime" or declaration["confidence"] != "high"
                or declaration["ecosystem"] != "pypi" or declaration["source_type"] == "legacy"):
            continue
        try:
            package = canonicalize_name(declaration["dependency_name"], validate=True)
        except InvalidName:
            continue
        eligible[package].append({key: declaration[key] for key in
                                  ("id", "source_file", "dependency_name")})

    reason = report.get("reason") if report else None
    issues = report.get("issues") if report else None
    scanned_files = report.get("files") if report else None
    excluded = counts["runtime"] - sum(map(len, eligible.values()))
    complete = bool(scanned_files and issues == [] and reason is None)
    if reason == "EMPTY_DEPENDENCIES":
        complete = bool(scanned_files and isinstance(issues, list) and all(
            isinstance(issue, dict) and issue.get("reason") == reason for issue in issues))
    absence_known = complete and not counts["unknown"] and not excluded
    state = "observed" if eligible else "no_runtime_declared" if absence_known else "unknown"
    return eligible, {
        "runtime_status": state,
        "runtime_absence_known_within_scan": absence_known,
        "scan_report_available": report is not None,
        "scan_reason": reason,
        "scan_issue_count": len(issues) if isinstance(issues, list) else None,
        "scan_file_count": len(scanned_files) if isinstance(scanned_files, list) else None,
        "declarations_by_scope": dict(sorted(counts.items())),
        "runtime_excluded_declarations": excluded,
        "runtime_eligible_declarations": counts["runtime"] - excluded,
        "runtime_unique_packages": len(eligible),
    }


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def numeric_values(repository):
    values = [repository[key] if type(repository[key]) is int and repository[key] >= 0 else np.nan
              for key in ("stars", "forks")]
    collected = _timestamp(repository["collected_at"])
    updated = _timestamp(repository["updated_at"])
    age = (collected - updated).total_seconds() / 86400 if collected and updated else np.nan
    return [*values, age if age >= 0 else np.nan]


def fit_metadata(values):
    """Fit log-scale medians and a scaler using training rows only."""
    logged = np.log1p(values)
    candidates = np.flatnonzero(np.isfinite(logged).any(axis=0))
    medians = np.array([np.nanmedian(logged[:, column]) for column in candidates])
    filled = np.where(np.isfinite(logged[:, candidates]), logged[:, candidates], medians)
    varying = np.ptp(filled, axis=0) > 0 if len(filled) else np.zeros(len(candidates), dtype=bool)
    scaler = StandardScaler().fit(filled[:, varying]) if varying.any() else None
    return candidates[varying], medians[varying], scaler


def transform_metadata(fitted, values):
    columns, medians, scaler = fitted
    if scaler is None or not len(values):
        return np.empty((len(values), len(columns)), dtype=np.float64)
    logged = np.log1p(np.asarray(values)[:, columns])
    return scaler.transform(np.where(np.isfinite(logged), logged, medians))


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_snapshot(path, *, include_labels=False):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        repositories = db.execute("""
            SELECT id, name, full_name, description, stars, forks, updated_at, collected_at
            FROM repositories ORDER BY id
        """).fetchall()
        dependencies = defaultdict(list)
        for row in db.execute("""
            SELECT id, repository_id, dependency_name, ecosystem, source_file,
                   dependency_scope, confidence, source_type
            FROM repo_dependencies ORDER BY id
        """):
            dependencies[row["repository_id"]].append(row)
        reports = {}
        for row in db.execute("SELECT repository_id, report FROM dependency_scans"):
            try:
                report = json.loads(row["report"])
            except (TypeError, ValueError):
                report = None
            reports[row["repository_id"]] = report if isinstance(report, dict) else None
        if include_labels:
            labels = db.execute("""
                SELECT rt.repository_id, t.id AS technology_id, t.name
                FROM repo_technologies rt JOIN technologies t ON t.id = rt.technology_id
                ORDER BY rt.repository_id, t.name
            """).fetchall()
            return repositories, dependencies, reports, labels
    return repositories, dependencies, reports


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _matrix_quality(matrix):
    nnz = matrix.nnz if sparse.issparse(matrix) else int(np.count_nonzero(matrix))
    size = matrix.shape[0] * matrix.shape[1]
    return {"shape": list(matrix.shape), "nnz": nnz, "sparsity": 1 - nnz / size if size else None}


def _write_features(destination, repositories, dependencies, reports, dataset_version, source_hash):
    ids = [row["id"] for row in repositories]
    names = [row["full_name"] for row in repositories]
    index = list(zip(range(len(ids)), ids, names))
    index_columns = ("row_index", "repository_id", "full_name")
    documents = [clean_description(row["description"], row["name"], row["full_name"])
                 for row in repositories]
    descriptions = fit_description(documents)
    text_matrix = transform_description(descriptions, documents)
    observations = [runtime_observations(dependencies.get(key, ()), reports.get(key)) for key in ids]
    package_sets = [set(packages) for packages, _ in observations]
    runtime_vocab = fit_runtime(package_sets)
    runtime_matrix = transform_runtime(runtime_vocab, package_sets)
    values = np.asarray([numeric_values(row) for row in repositories])
    metadata = fit_metadata(values)
    columns, medians, scaler = metadata
    numeric_matrix = transform_metadata(metadata, values)
    numeric_columns = [NUMERIC_FIELDS[column] for column in columns]
    for matrix in (text_matrix.data, runtime_matrix.data, numeric_matrix):
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite feature values")

    _csv(destination / "project_index.csv", (*index_columns, "original_description"),
         [(*entry, row["description"]) for entry, row in zip(index, repositories)])
    sparse.save_npz(destination / "description_tfidf.npz", text_matrix)
    sparse.save_npz(destination / "runtime_dependencies.npz", runtime_matrix)
    _json(destination / "description_vocabulary.json", {
        "available": descriptions is not None,
        "terms": [{"term": term, "column": column, "idf": float(descriptions.idf_[column])}
                  for column, term in enumerate(descriptions.get_feature_names_out())]
        if descriptions is not None else [],
    })
    _json(destination / "runtime_vocabulary.json", runtime_vocab)
    _csv(destination / "project_metadata.csv",
         (*index_columns, *(f"{field}_log1p_scaled" for field in numeric_columns)),
         [(*entry, *numeric) for entry, numeric in zip(index, numeric_matrix)])
    _json(destination / "runtime_provenance.json", {
        key: dict(sorted(packages.items())) for key, (packages, _) in zip(ids, observations)
    })

    coverage = []
    for row_index, repository in enumerate(repositories):
        original = repository["description"]
        text_nnz = int(text_matrix.indptr[row_index + 1] - text_matrix.indptr[row_index])
        runtime_nnz = int(runtime_matrix.indptr[row_index + 1] - runtime_matrix.indptr[row_index])
        packages, status = observations[row_index]
        coverage.append({
            "row_index": row_index, "repository_id": ids[row_index], "full_name": names[row_index],
            "description_missing": not original or not original.strip(),
            "description_cleaned_empty": not documents[row_index],
            "description_nnz": text_nnz,
            "runtime_nnz": runtime_nnz, "runtime_out_of_vocabulary": len(packages) - runtime_nnz,
            "metadata_missing": [field for field, value in zip(NUMERIC_FIELDS, values[row_index])
                                 if not np.isfinite(value)],
            **status,
        })
    _json(destination / "feature_quality_report.json", {
        "blocks": {key: _matrix_quality(matrix) for key, matrix in (
            ("description", text_matrix), ("runtime", runtime_matrix), ("metadata", numeric_matrix))},
        "missing": {"description": sum(row["description_missing"] for row in coverage),
                    **dict(zip(NUMERIC_FIELDS, (~np.isfinite(values)).sum(axis=0).tolist()))},
        "runtime_status_counts": dict(Counter(row["runtime_status"] for row in coverage)),
        "runtime_absence_known_within_scan_count": sum(
            row["runtime_absence_known_within_scan"] for row in coverage),
        "description_nonzero_rows": int(np.count_nonzero(np.diff(text_matrix.indptr))),
        "runtime_nonzero_rows": int(np.count_nonzero(np.diff(runtime_matrix.indptr))),
        "runtime_unknown_declarations": sum(row["declarations_by_scope"].get("unknown", 0)
                                            for row in coverage),
        "coverage": coverage,
    })
    _json(destination / "feature_manifest.json", {
        "feature_version": "1.0", "dataset_version": dataset_version, "database_sha256": source_hash,
        "rows": len(ids), "row_order": "repositories.id ascending", "fit_repository_ids": ids,
        "fit_scope": "full snapshot; refit on training partitions for supervised evaluation",
        "versions": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                     "numpy": np.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "packaging": packaging.__version__},
        "description": {"source": "repositories.description", "cleaning": "NFKC/casefold/strip URLs and repository identifiers/collapse whitespace",
                        "parameters": TEXT_PARAMETERS},
        "runtime": {"source": "repo_dependencies and dependency_scans",
                    "filter": "PyPI, runtime, high confidence, non-legacy, valid package name",
                    "normalization": "PyPI canonical name; binary per repository and package",
                    "min_df": RUNTIME_MIN_DF, "coverage_file": "feature_quality_report.json",
                    "zero_semantics": "no observed in-vocabulary declaration; consult row status and absence flag"},
        "metadata": {"source": ["repositories.stars", "repositories.forks",
                                 "repositories.collected_at", "repositories.updated_at"],
                     "age": "(collected_at - updated_at) in days",
                     "transform": "log1p, median imputation, StandardScaler; omit missing/constant columns",
                     "columns": numeric_columns, "log_medians": medians.tolist(),
                     "mean": scaler.mean_.tolist() if scaler else [],
                     "scale": scaler.scale_.tolist() if scaler else []},
        "artifacts_sha256": {path.name: _sha256(path) for path in sorted(destination.iterdir())},
    })


def build_snapshot(database, output_root, dataset_version=BASELINE_VERSION, expected_rows=149):
    database = Path(database).resolve()
    output_root = Path(output_root)
    wal = database.with_name(database.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Provide a standalone snapshot without an active WAL")
    source_hash = _sha256(database)
    repositories, dependencies, reports = _read_snapshot(database)
    if _sha256(database) != source_hash or (wal.exists() and wal.stat().st_size):
        raise ValueError("Input snapshot changed while reading")
    names = [row["full_name"] for row in repositories]
    if (not names or (expected_rows is not None and len(names) != expected_rows)
            or any(not name or not name.strip() for name in names) or len(set(names)) != len(names)):
        raise ValueError("Unexpected repository count or invalid full_name mapping")
    output_root.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    destination = output_root / run_name
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=output_root))
    try:
        _write_features(staging, repositories, dependencies, reports, dataset_version, source_hash)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "openpick.db")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "features")
    parser.add_argument("--dataset-version", default=BASELINE_VERSION)
    parser.add_argument("--expected-rows", type=int, default=149)
    args = parser.parse_args()
    print(build_snapshot(args.database, args.output_root, args.dataset_version, args.expected_rows))


if __name__ == "__main__":
    main()
