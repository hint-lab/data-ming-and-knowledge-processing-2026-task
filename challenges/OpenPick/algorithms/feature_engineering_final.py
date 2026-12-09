"""OpenPick Final feature archive, train-fold preprocessing and sparse fusion."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sqlite3
import tempfile
from uuid import uuid4

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from algorithms import feature_engineering as base
from algorithms.dependency_dataset import DOMAINS


MODES = {
    "text_only": ("text",), "runtime_only": ("runtime",),
    "text_runtime": ("text", "runtime"),
    "text_runtime_metadata": ("text", "runtime", "metadata"),
    "all_available": ("text", "runtime", "metadata"),
}
WEIGHTS = {"text": 0.4, "runtime": 0.5, "metadata": 0.1}
MISSING_POLICIES = ("masked", "complete_case")
ROOT = base.ROOT / "data" / "features" / "final"


@dataclass(frozen=True)
class Screening:
    text_min_df: int = 2
    text_max_df: float = 0.95
    runtime_min_df: int = 2
    drop_duplicates: bool = True

    def __post_init__(self):
        if min(self.text_min_df, self.runtime_min_df) < 1 or not 0 < self.text_max_df <= 1:
            raise ValueError("Invalid feature screening thresholds")


@dataclass
class FeatureData:
    projects: list
    blocks: dict
    columns: dict
    coverage: list


@dataclass
class FusedFeatures:
    matrix: sparse.csr_matrix
    projects: list
    columns: list
    parameters: dict


def _select(matrix, terms, block, config):
    columns = matrix.tocsc()
    kept, removed, seen = [], [], {}
    for index, term in enumerate(terms):
        start, stop = columns.indptr[index:index + 2]
        count = int(stop - start)
        signature = (columns.indices[start:stop].tobytes(), columns.data[start:stop].tobytes())
        minimum = config.text_min_df if block == "text" else config.runtime_min_df
        duplicate = None
        if block == "text" and term in ENGLISH_STOP_WORDS:
            reason = "english_stop_word"
        elif count < minimum:
            reason = "below_min_df"
        elif block == "text" and count > config.text_max_df * matrix.shape[0]:
            reason = "above_max_df"
        elif config.drop_duplicates and signature in seen:
            reason = "identical_training_column"
            duplicate = seen[signature]
        else:
            kept.append(index)
            seen[signature] = term
            continue
        removed.append({"feature": term, "source": SOURCES[block], "reason": reason,
                        "document_frequency": count, "duplicate_of": duplicate,
                        "parameters": vars(config)})
    return kept, removed


SOURCES = {
    "text": "repositories.description",
    "runtime": "repo_dependencies and dependency_scans",
    "metadata": "repositories.stars/forks/collected_at/updated_at",
}


@dataclass
class FeatureInputs:
    projects: list
    documents: list
    observations: list
    values: np.ndarray
    metadata_raw: list
    weak_labels: list


def _inputs(repositories, dependencies, reports, labels):
    projects, documents, observations, metadata = [], [], [], []
    for position, row in enumerate(repositories):
        projects.append({"row_index": position, "repository_id": row["id"],
                         "full_name": row["full_name"], "original_description": row["description"]})
        documents.append(base.clean_description(row["description"], row["name"], row["full_name"]))
        observations.append(base.runtime_observations(dependencies.get(row["id"], ()),
                                                      reports.get(row["id"])))
        metadata.append({key: row[key] for key in ("stars", "forks", "updated_at", "collected_at")})
    weak_labels = [{"repository_id": row["repository_id"], "technology_id": row["technology_id"],
                    "label": row["name"], "source": "repo_technologies → technologies.name",
                    "confidence": "weak_search_domain"} for row in labels if row["name"] in DOMAINS]
    return FeatureInputs(projects, documents, observations,
                         np.array([base.numeric_values(row) for row in repositories]),
                         metadata, weak_labels)


@dataclass
class FittedFeatures:
    vectorizer: object
    runtime_vocabulary: dict
    metadata: tuple
    raw_columns: dict
    kept: dict
    removed: dict
    training_ids: list


def fit_project_features(inputs, training_ids, screening=Screening()):
    """Fit vocabulary, IDF, screening and scaling exclusively on the supplied IDs."""
    training_ids = list(training_ids)
    positions = {row["repository_id"]: i for i, row in enumerate(inputs.projects)}
    if not training_ids or len(set(training_ids)) != len(training_ids):
        raise ValueError("Provide a nonempty set of unique training repository IDs")
    rows = sorted(positions[key] for key in training_ids)
    documents = [inputs.documents[i] for i in rows]
    packages = [inputs.observations[i][0] for i in rows]
    # Keep an unfiltered candidate view, then select from training rows only.
    vectorizer = base.fit_description(documents, min_df=1, max_df=1.0, stop_words=None, norm=None)
    runtime_vocab = base.fit_runtime(packages, min_df=1)
    metadata = base.fit_metadata(inputs.values[rows])
    terms = list(vectorizer.get_feature_names_out()) if vectorizer is not None else []
    runtime_terms = list(runtime_vocab)
    text_kept, text_removed = _select(base.transform_description(vectorizer, documents),
                                      terms, "text", screening)
    runtime_kept, runtime_removed = _select(base.transform_runtime(runtime_vocab, packages),
                                            runtime_terms, "runtime", screening)
    return FittedFeatures(vectorizer, runtime_vocab, metadata,
                          {"text": terms, "runtime": runtime_terms,
                           "metadata": [base.NUMERIC_FIELDS[i] for i in metadata[0]]},
                          {"text": text_kept, "runtime": runtime_kept},
                          {"text": text_removed, "runtime": runtime_removed},
                          [inputs.projects[i]["repository_id"] for i in rows])


def transform_project_features(fitted, inputs, *, screened=True):
    packages = [item[0] for item in inputs.observations]
    blocks = {
        "text": base.transform_description(fitted.vectorizer, inputs.documents),
        "runtime": base.transform_runtime(fitted.runtime_vocabulary, packages),
        "metadata": sparse.csr_matrix(base.transform_metadata(fitted.metadata, inputs.values)),
    }
    columns = dict(fitted.raw_columns)
    if screened:
        for key, indices in fitted.kept.items():
            blocks[key] = blocks[key][:, indices].tocsr()
            columns[key] = [columns[key][i] for i in indices]
    if blocks["text"].shape[1]:
        blocks["text"] = normalize(blocks["text"]).tocsr()
    coverage = []
    for row, ((observed, status), document) in enumerate(zip(inputs.observations, inputs.documents)):
        coverage.append({
            **status, "runtime_missing": not status["runtime_absence_known_within_scan"],
            "runtime_oov": len(observed.keys() - fitted.runtime_vocabulary.keys()),
            "runtime_nnz": int(blocks["runtime"][row].nnz),
            "description_missing": not (inputs.projects[row]["original_description"] or "").strip(),
            "description_cleaned_empty": not document,
            "text_nnz": int(blocks["text"][row].nnz),
            "metadata_missing": [key for key, value in zip(base.NUMERIC_FIELDS, inputs.values[row])
                                 if not np.isfinite(value)],
        })
    return FeatureData(inputs.projects, blocks, columns, coverage)


def build_feature_matrix(features, mode="all_available", *, weights=None, missing="masked"):
    """Return a CSR matrix together with the exact retained project and column order."""
    if mode not in MODES or missing not in MISSING_POLICIES:
        raise ValueError("Unknown feature mode or missing policy")
    effective = WEIGHTS | (weights or {})
    if set(effective) != set(WEIGHTS) or any(
            not np.isfinite(value) or value < 0 for value in effective.values()):
        raise ValueError("Feature weights must be finite and nonnegative")
    active = [key for key in MODES[mode] if effective[key] > 0
              and (features.blocks[key].shape[1] or key == "runtime" and missing == "masked")]
    if not active:
        raise ValueError("No available feature block with positive weight")
    unknown = np.array([row["runtime_missing"] for row in features.coverage], dtype=bool)
    rows = np.flatnonzero(~unknown) if "runtime" in active and missing == "complete_case" else np.arange(len(unknown))
    blocks, columns = [], []
    for key in active:
        block = features.blocks[key][rows].astype(np.float64)
        names = list(features.columns[key])
        if key == "runtime" and missing == "masked":
            mask = sparse.csr_matrix(unknown[rows].reshape(-1, 1))
            block = sparse.hstack((block, mask), format="csr")
            names.append("coverage:missing")
        if block.shape[0]:
            block = normalize(block).tocsr()
        block = block * effective[key]
        if not np.isfinite(block.data).all():
            raise ValueError("Non-finite feature values")
        blocks.append(block)
        columns.extend(f"{key}:{name}" for name in names)
    return FusedFeatures(sparse.hstack(blocks, format="csr"),
                         [features.projects[i] for i in rows], columns,
                         {"mode": mode, "weights": effective, "missing": missing,
                          "active_blocks": active})


def _snapshot(database):
    database = Path(database).resolve()
    wal = database.with_name(database.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Provide a standalone snapshot without an active WAL")
    digest = base._sha256(database)
    inputs = _inputs(*base._read_snapshot(database, include_labels=True))
    if base._sha256(database) != digest or (wal.exists() and wal.stat().st_size):
        raise ValueError("Input snapshot changed while reading")
    return inputs, digest


def read_project_inputs(database):
    """Read project inputs for callers that manage their own train/validation split."""
    return _snapshot(database)[0]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_feature_manifest(directory):
    return _read_json(Path(directory) / "feature_manifest.json")


def load_project_features(directory, *, screened=True, verify=True):
    directory = Path(directory)
    manifest = get_feature_manifest(directory)
    if verify:
        for name, digest in manifest["artifacts_sha256"].items():
            if base._sha256(directory / name) != digest:
                raise ValueError(f"Feature artifact checksum mismatch: {name}")
    view = "screened" if screened else "raw"
    with (directory / "project_index.csv").open(encoding="utf-8", newline="") as stream:
        projects = list(csv.DictReader(stream))
    for project in projects:
        for key in ("row_index", "repository_id"):
            project[key] = int(project[key])
    columns = _read_json(directory / "columns.json")[view]
    blocks = {key: sparse.load_npz(directory / f"{view}_{key}.npz").tocsr() for key in SOURCES}
    coverage = _read_json(directory / ("coverage.json" if screened else "coverage_raw.json"))
    if (len(coverage) != len(projects)
            or [p["repository_id"] for p in projects] != manifest["repository_ids"]
            or [p["row_index"] for p in projects] != list(range(len(projects)))
            or any(block.shape != (len(projects), len(columns[key]))
                   or len(set(columns[key])) != len(columns[key]) or not np.isfinite(block.data).all()
                   for key, block in blocks.items())):
        raise ValueError("Feature archive row or column contract mismatch")
    return FeatureData(projects, blocks, columns, coverage)


def load_project_labels(directory):
    """Return weak labels separately from every feature matrix."""
    return _read_json(Path(directory) / "weak_labels.json")


def get_project_feature_profile(directory, project, *, screened=True):
    directory = Path(directory)
    features = load_project_features(directory, screened=screened)
    for index, entry in enumerate(features.projects):
        if project in (entry["repository_id"], entry["full_name"]):
            values = {key: {features.columns[key][i]: float(value)
                            for i, value in zip(block[index].indices, block[index].data)}
                      for key, block in features.blocks.items()}
            return {**entry, "features": values, "coverage": features.coverage[index],
                    "metadata_raw": _read_json(directory / "metadata_raw.json")[index],
                    "runtime_sources": _read_json(directory / "runtime_provenance.json")[str(entry["repository_id"])],
                    "feature_sources": SOURCES}
    raise KeyError(project)


def _write_run(directory, inputs, digest, version, screening):
    ids = [project["repository_id"] for project in inputs.projects]
    fitted = fit_project_features(inputs, ids, screening)
    raw = transform_project_features(fitted, inputs, screened=False)
    screened = transform_project_features(fitted, inputs)
    dimensions = {}
    for view, data in (("raw", raw), ("screened", screened)):
        dimensions[view] = {key: base._matrix_quality(block) for key, block in data.blocks.items()}
        for key, block in data.blocks.items():
            sparse.save_npz(directory / f"{view}_{key}.npz", block)
    keys = tuple(inputs.projects[0])
    base._csv(directory / "project_index.csv", keys,
              ([row[key] for key in keys] for row in inputs.projects))
    base._json(directory / "columns.json", {"raw": raw.columns, "screened": screened.columns})
    base._json(directory / "coverage.json", screened.coverage)
    base._json(directory / "coverage_raw.json", raw.coverage)
    base._json(directory / "weak_labels.json", inputs.weak_labels)
    base._json(directory / "metadata_raw.json", [
        {**row, "update_age_days": float(age) if np.isfinite(age) else None}
        for row, age in zip(inputs.metadata_raw, inputs.values[:, 2])])
    base._json(directory / "runtime_provenance.json", {
        key: dict(sorted(observation[0].items())) for key, observation in zip(ids, inputs.observations)})
    overlap = sorted(set(raw.columns["text"]) & set(raw.columns["runtime"]))
    base._json(directory / "screening.json", {
        "removed": fitted.removed, "exact_text_package_name_overlap": overlap,
        "overlap_action": "retain independent sources",
    })
    _, medians, scaler = fitted.metadata
    base._json(directory / "preprocessing.json", {
        "idf_in_raw_column_order": fitted.vectorizer.idf_.tolist() if fitted.vectorizer else [],
        "text_parameters": base.TEXT_PARAMETERS | {"min_df": 1, "max_df": 1.0,
                                                   "stop_words": None, "norm": None},
        "screening": vars(screening), "retained_raw_indices": fitted.kept,
        "metadata": {"columns": raw.columns["metadata"], "log1p_medians": medians.tolist(),
                     "mean": scaler.mean_.tolist() if scaler else [],
                     "scale": scaler.scale_.tolist() if scaler else []},
    })
    comparisons = {}
    for policy in MISSING_POLICIES:
        fused = build_feature_matrix(screened, missing=policy)
        comparisons[policy] = base._matrix_quality(fused.matrix)
    base._json(directory / "feature_manifest.json", {
        "feature_version": "final-1", "dataset_version": version, "database_sha256": digest,
        "repository_ids": ids, "row_order": "repositories.id ascending",
        "fit_repository_ids": fitted.training_ids, "block_versions": dict.fromkeys(SOURCES, "1"),
        "dimensions": dimensions, "sources": SOURCES,
        "unavailable": {"github_topics": "mixed with search domains", "readme": "not stored"},
        "labels": {"file": "weak_labels.json", "version": "search-domain-1", "model_input": False},
        "screening": vars(screening), "preprocessing_file": "preprocessing.json",
        "runtime_filter": "PyPI, runtime, high, non-legacy, valid PEP 503 name",
        "fusion": {"modes": MODES, "weights": WEIGHTS, "default_missing": "masked",
                   "missing_policies": MISSING_POLICIES, "all_available_comparison": comparisons},
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": {Path(path).name: base._sha256(Path(path))
                        for path in (__file__, base.__file__)},
        "versions": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                     "numpy": np.__version__, "scipy": base.scipy.__version__,
                     "scikit-learn": base.sklearn.__version__, "packaging": base.packaging.__version__},
        "artifacts_sha256": {path.name: base._sha256(path) for path in sorted(directory.iterdir())},
    })


def build_snapshot(database, output_root=ROOT, *, dataset_version=base.BASELINE_VERSION,
                   expected_rows=149, screening=Screening()):
    inputs, digest = _snapshot(database)
    ids = {row["repository_id"] for row in inputs.projects}
    names = {row["full_name"] for row in inputs.projects}
    if (len(inputs.projects) != expected_rows or not ids or len(ids) != expected_rows
            or len(names) != expected_rows or any(not name or not name.strip() for name in names)):
        raise ValueError("Unexpected repository count or invalid project mapping")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / uuid4().hex
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=output_root))
    try:
        _write_run(staging, inputs, digest, dataset_version, screening)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=base.ROOT / "data" / "openpick.db")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--dataset-version", default=base.BASELINE_VERSION)
    parser.add_argument("--expected-rows", type=int, default=149)
    parser.add_argument("--text-min-df", type=int, default=2)
    parser.add_argument("--text-max-df", type=float, default=0.95)
    parser.add_argument("--runtime-min-df", type=int, default=2)
    parser.add_argument("--keep-duplicates", action="store_true")
    args = parser.parse_args()
    screening = Screening(args.text_min_df, args.text_max_df, args.runtime_min_df,
                          not args.keep_duplicates)
    print(build_snapshot(args.database, args.output_root, dataset_version=args.dataset_version,
                         expected_rows=args.expected_rows, screening=screening))


if __name__ == "__main__":
    main()
