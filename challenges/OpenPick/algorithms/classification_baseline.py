"""Run isolated, fold-local OpenPick classification baselines."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import csv
import json
import re
import uuid

import numpy as np
from scipy import sparse
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from algorithms import feature_engineering as features

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (71, 17, 103)
BLOCKS = {
    "text": ("text",), "runtime": ("runtime",), "text_runtime": ("text", "runtime"),
    "full": ("text", "runtime", "metadata"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def grouping(names, documents):
    """Use archived identity and text to conservatively block related repositories."""
    groups = list(range(len(names)))
    identities = [name.lower().split("/", maxsplit=1) for name in names]
    tokens = [set(re.findall(r"\w+", doc)) for doc in documents]
    for i, j in combinations(range(len(names)), 2):
        a, b = tokens[i], tokens[j]
        same_text = min(len(a), len(b)) >= 5 and len(a & b) / len(a | b) >= 0.8
        same_identity = (identities[i][0] == identities[j][0]
                         or identities[i][1] == identities[j][1])
        if same_text or same_identity:
            old, new = max(groups[i], groups[j]), min(groups[i], groups[j])
            groups = [new if group == old else group for group in groups]
    return np.array(groups)


def valid_folds(y, groups, seed):
    labels = set(y)
    if len(labels) < 2 or any(len(set(groups[y == label])) < 2 for label in labels):
        return None
    folds = list(StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(y, y, groups))
    if any(set(y[train]) != labels or set(y[test]) != labels for train, test in folds):
        return None
    return folds


def fold_blocks(documents, packages, values, train, test, active):
    blocks = {}
    schemas = {}
    if "text" in active:
        fit = features.fit_description(documents[train])
        blocks["text"] = [features.transform_description(fit, documents[idx]) for idx in (train, test)]
        schemas["text"] = list(fit.get_feature_names_out()) if fit is not None else []
    if "runtime" in active:
        vocab = features.fit_runtime(packages[train])
        blocks["runtime"] = [features.transform_runtime(vocab, packages[idx]) for idx in (train, test)]
        schemas["runtime"] = list(vocab)
    if "metadata" in active:
        fit = features.fit_metadata(values[train])
        blocks["metadata"] = [features.transform_metadata(fit, values[idx]) for idx in (train, test)]
        schemas["metadata"] = [features.NUMERIC_FIELDS[i] for i in fit[0]]
    # Sparse hstack preserves the binary Runtime columns and TF-IDF weights.
    return [sparse.hstack([sparse.csr_matrix(blocks[k][j]) for k in active], format="csr")
            for j in (0, 1)], schemas


def model(name, seed):
    constructors = {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "svm": lambda: LinearSVC(C=1, dual="auto", random_state=seed),
        "tree": lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=seed),
        "forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=2,
                                                 min_samples_leaf=2, random_state=seed, n_jobs=1),
    }
    return constructors[name]()


def metrics(y, pred, labels):
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def complexity(fit):
    if hasattr(fit, "coef_"):
        return {"coefficient_shape": list(fit.coef_.shape),
                "nonzero_coefficients": int(np.count_nonzero(fit.coef_))}
    trees = getattr(fit, "estimators_", [fit] if hasattr(fit, "tree_") else [])
    return {"trees": len(trees), "nodes": sum(t.tree_.node_count for t in trees),
            "max_tree_depth": max((t.tree_.max_depth for t in trees), default=0)}


def load_inputs(data, archive):
    quality = read(data / "dataset_quality_report.json")
    plan = read(data / "classification_experiment_plan.json")
    manifest = read(archive / "feature_manifest.json")
    for name, digest in manifest["artifacts_sha256"].items():
        if features._sha256(archive / name) != digest:
            raise ValueError(f"Feature archive checksum mismatch: {name}")
    if (quality["dataset_version"] != manifest["dataset_version"]
            or plan["feature_version"] != manifest["feature_version"]
            or features._sha256(data / "verified_labels.csv") != quality["hashes"]["verified_labels.csv"]
            or features._sha256(data / "label_taxonomy.json") != quality["hashes"]["label_taxonomy.json"]):
        raise ValueError("Inconsistent experiment inputs")
    indexed = csv_rows(archive / "project_index.csv")
    rows = {r["repository_id"]: r for r in csv_rows(data / "verified_labels.csv")}
    if len(rows) != len(indexed) or set(rows) != {r["repository_id"] for r in indexed}:
        raise ValueError("Project IDs do not align with the feature archive")
    if quality["label_dataset_version"] != plan["label_dataset_version"]:
        raise ValueError("Label snapshot does not match experiment plan")
    runtime = read(archive / "runtime_provenance.json")
    coverage = read(archive / "coverage.json")
    metadata = read(archive / "metadata_raw.json")
    taxonomy = read(data / "label_taxonomy.json")
    parent = {leaf: group for group, leaves in taxonomy["purpose_tree"].items() for leaf in leaves}
    ids, names, documents, packages, values, statuses, sources, targets = [], [], [], [], [], [], [], []
    for j, entry in enumerate(indexed):
        key = entry["repository_id"]
        row = rows[key]
        name = entry["full_name"]
        if (int(entry["row_index"]) != j or row["full_name"] != name
                or row["description"] != entry["original_description"].strip()
                or row["label_dataset_version"] != quality["label_dataset_version"]):
            raise ValueError(f"Archived row mismatch: {key}")
        source = row["label_source"]
        if source == "human_reviewed" and row["human_review_status"] in plan["supervised_truth"]["statuses"]:
            leaf = row["human_primary_label"]
        elif source == "ai_only" and row["human_review_status"] == "pending":
            leaf = row["proposed_primary_label"]
        else:
            raise ValueError(f"Unsupported label source: {key}")
        ids.append(int(key))
        names.append(name)
        documents.append(features.clean_description(entry["original_description"], name.split("/")[1], name))
        packages.append(set(runtime.get(key, {})))
        values.append([metadata[j][k] for k in features.NUMERIC_FIELDS])
        statuses.append(coverage[j]["runtime_status"])
        sources.append(source)
        targets.append(parent[leaf])
    if Counter(sources) != plan["partitions"]:
        raise ValueError("Unexpected label source counts")
    if {i for i, source in zip(ids, sources) if source == "human_reviewed"} != set(quality["human_review_ids"]):
        raise ValueError("Reviewed membership differs from the quality report")
    return (np.array(ids), np.array(sources), np.array(targets), grouping(names, documents),
            np.array(documents), np.array(packages, dtype=object), np.array(values, dtype=float),
            np.array(statuses), parent, quality, manifest)


def evaluate(directory, pool, source, ids, sources, targets, groups, documents, packages, values, statuses):
    directory.mkdir()
    support = {label: {"samples": int(sum(targets[pool] == label)),
                       "groups": len(set(groups[pool[targets[pool] == label]]))}
               for label in sorted(set(targets))}
    labels = [label for label, info in support.items() if info["groups"] >= 2]
    eligible = pool[np.isin(targets[pool], labels)]
    configs = [("svm", block) for block in BLOCKS]
    configs += [("majority", "text"), ("tree", "full"), ("forest", "full")]
    if source == "ai_only":
        configs = [("majority", "text"), ("svm", "text")]
    predictions, partitions, summaries = [], [], []
    for seed in SEEDS:
        folds = valid_folds(targets[eligible], groups[eligible], seed)
        if folds is None:
            partitions.append({"seed": seed, "status": "skipped", "reason": "No valid two-fold class coverage"})
            continue
        for fold, (train_local, test_local) in enumerate(folds, start=1):
            train, test = eligible[train_local], eligible[test_local]
            partitions.append({
                "seed": seed, "fold": fold, "train_ids": ids[train].tolist(), "validation_ids": ids[test].tolist(),
                "train_counts": dict(Counter(targets[train])), "validation_counts": dict(Counter(targets[test])),
                "train_runtime_status": dict(Counter(statuses[train])),
                "validation_runtime_status": dict(Counter(statuses[test])),
                "features": {}, "models": {},
            })
            detail = partitions[-1]
            for algorithm, block in configs:
                (xtrain, xtest), schema = fold_blocks(documents, packages, values, train, test, BLOCKS[block])
                detail["features"][block] = schema
                fit = model(algorithm, seed)
                name = f"{algorithm}:{block}"
                if not xtrain.shape[1] and algorithm != "majority":
                    detail["models"][name] = {"status": "skipped", "reason": "No fold-local features"}
                    continue
                if not xtrain.shape[1]:
                    xtrain, xtest = np.zeros((len(train), 1)), np.zeros((len(test), 1))
                fit.fit(xtrain, targets[train])
                predicted = fit.predict(xtest)
                detail["models"][name] = {
                    "parameters": fit.get_params(), "complexity": complexity(fit),
                    "test_metrics": metrics(targets[test], predicted, labels),
                    "train_metrics_diagnostic_only": metrics(targets[train], fit.predict(xtrain), labels),
                }
                for i, pred in zip(test, predicted):
                    predictions.append(dict(seed=seed, fold=fold, model=name, repository_id=int(ids[i]),
                                            label_source=source, actual=targets[i], prediction=pred,
                                            runtime_status=statuses[i]))
        for algorithm, block in configs:
            name = f"{algorithm}:{block}"
            selected = [row for row in predictions if row["seed"] == seed and row["model"] == name]
            produced = {row["repository_id"] for row in selected}
            if produced != set(ids[eligible]):
                summaries.append({"seed": seed, "model": name, "status": "incomplete", "n": len(selected)})
                continue
            summaries.append({"seed": seed, "model": name, "n": len(selected),
                              **metrics([r["actual"] for r in selected], [r["prediction"] for r in selected], labels)})
    variation = {}
    for algorithm, block in configs:
        name = f"{algorithm}:{block}"
        complete = [r for r in summaries if r["model"] == name and "accuracy" in r]
        if complete:
            variation[name] = {k: {"min": min(r[k] for r in complete), "max": max(r[k] for r in complete)}
                               for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")}
    result = dict(label_source=source, support=support, label_order=labels, n_source=len(pool),
                  n_eligible=len(eligible), per_seed=summaries, across_seed_range=variation)
    dump(directory / "metrics.json", result)
    dump(directory / "folds.json", partitions)
    dump(directory / "predictions.json", predictions)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/classification")
    parser.add_argument("--features", type=Path, default=ROOT / "data/features/final/382aee9c07494fd6896782bdd417daa9")
    parser.add_argument("--output", type=Path, default=ROOT / "data/classification/experiments")
    args = parser.parse_args()
    ids, sources, targets, groups, documents, packages, values, statuses, parent, quality, manifest = load_inputs(
        args.data, args.features)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output / f"{stamp}-{uuid.uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    dump(directory / "config.json", {
        "dataset_version": quality["dataset_version"], "label_dataset_version": quality["label_dataset_version"],
        "feature_version": manifest["feature_version"], "seeds": SEEDS, "n_splits": 2,
        "parent_mapping": parent, "blocks": BLOCKS, "text_parameters": features.TEXT_PARAMETERS,
        "runtime_min_df": features.RUNTIME_MIN_DF, "metadata_fields": features.NUMERIC_FIELDS,
        "fusion": "Unweighted column concatenation",
        "grouping": "Connected components: same owner, same repository basename, or cleaned description token Jaccard >= 0.8 with >=5 tokens each. Fork lineage unavailable in the archive.",
        "fit_features": ["cleaned_description", "observed_runtime_packages", *features.NUMERIC_FIELDS],
        "project_groups": dict(zip(map(int, ids), map(int, ids[groups]))),
        "sklearn_version": sklearn.__version__,
    })
    for source in ("human_reviewed", "ai_only"):
        pool = np.flatnonzero(sources == source)
        evaluate(directory / source, pool, source, ids, sources, targets, groups, documents, packages, values, statuses)
    inputs = [args.data / n for n in ("verified_labels.csv", "dataset_quality_report.json",
                                     "classification_experiment_plan.json", "label_taxonomy.json")]
    inputs += [args.features / "feature_manifest.json", Path(__file__).resolve(), Path(features.__file__).resolve()]
    dump(directory / "manifest.json", {
        "input_sha256": {(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).as_posix(): features._sha256(p)
                         for p in map(Path.resolve, inputs)},
        "artifact_sha256": {p.relative_to(directory).as_posix(): features._sha256(p)
                            for p in sorted(directory.rglob("*.json"))},
        "source_counts": dict(Counter(sources)),
        "experiment_status": "exploratory_only",
    })
    print(directory)


if __name__ == "__main__":
    main()
