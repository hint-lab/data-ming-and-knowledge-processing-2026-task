"""Reproduce the baseline and analyze archived out-of-fold predictions."""
import argparse

from itertools import combinations
from pathlib import Path
import csv
import re
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms import classification_baseline as base
from algorithms.feature_engineering import _sha256

ROOT = base.ROOT
DATA = ROOT / "data/classification"
FEATURES = ROOT / "data/features/final/382aee9c07494fd6896782bdd417daa9"
RUN = DATA / "experiments/20261128T114948Z-9874da84"
METRICS = ("accuracy", "macro_f1", "balanced_accuracy")
SVM = "svm:text_runtime"


def verify(directory, checksums):
    for name, digest in checksums.items():
        if _sha256(directory / name) != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(run, inputs):
    """Require identical predictions, splits, schemas, model parameters and metrics."""
    ids, sources, targets, groups = inputs[:4]
    config = base.read(run / "config.json")
    assert config["seeds"] == list(base.SEEDS) and config["n_splits"] == 2
    assert config["parent_mapping"] == inputs[8]
    assert config["project_groups"] == dict(zip(map(str, ids), map(int, ids[groups])))
    assert config["blocks"] == {k: list(v) for k, v in base.BLOCKS.items()}
    index = {int(project): i for i, project in enumerate(ids)}
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        for source in ("human_reviewed", "ai_only"):
            pool = np.flatnonzero(sources == source)
            folder = run / source
            reproduced = Path(tmp) / source
            base.evaluate(reproduced, pool, source, *inputs[:8])
            for filename in ("folds.json", "predictions.json", "metrics.json"):
                assert base.read(folder / filename) == base.read(reproduced / filename), filename
            folds = base.read(folder / "folds.json")
            heldout = {}
            for fold in folds:
                train = [index[x] for x in fold["train_ids"]]
                test = [index[x] for x in fold["validation_ids"]]
                assert set(train).isdisjoint(test)
                assert set(groups[train]).isdisjoint(groups[test])
                assert set(sources[train]) == set(sources[test]) == {source}
                heldout[fold["seed"], fold["fold"]] = set(fold["validation_ids"])
            seen = set()
            for row in base.read(folder / "predictions.json"):
                project = row["repository_id"]
                assert project in heldout[row["seed"], row["fold"]]
                assert row["actual"] == targets[index[project]] and row["label_source"] == source
                key = (row["seed"], row["model"], project)
                assert key not in seen
                seen.add(key)
            checks[source] = {"folds": len(folds), "verified_predictions": len(seen),
                              "reproduced": ["folds", "feature_schema", "parameters", "predictions", "metrics"]}
    return checks


def save_chart(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def charts(error, contribution, labels, support, matrices, model_scores, feature_scores, cases):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, [support[k]["samples"] for k in labels], color="#285582")
    ax.set_ylabel("Reviewed projects")
    ax.tick_params(axis="x", rotation=20)
    save_chart(fig, error, "class_support.png")

    fig, axes = plt.subplots(1, len(base.SEEDS), figsize=(14, 4))
    for ax, seed in zip(axes, base.SEEDS):
        matrix = np.array(matrices[str(seed)][SVM])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=9)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, matrix[i, j], ha="center", va="center")
        ax.set_xticks(range(len(matrix)), labels[:len(matrix)], rotation=55, ha="right", fontsize=8)
        ax.set_yticks(range(len(matrix)), labels[:len(matrix)], fontsize=8)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Reviewed label")
    save_chart(fig, error, "confusion_matrices.png")

    def panel(data, name, directory):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for j, metric in enumerate(METRICS):
            samples = [[r[metric] for r in valuations] for valuations in data.values()]
            x = np.arange(len(samples)) + (j - 1) * .24
            average = np.array([np.mean(v) for v in samples])
            bounds = [average - np.array([min(v) for v in samples]),
                      np.array([max(v) for v in samples]) - average]
            ax.errorbar(x, average, yerr=np.maximum(bounds, 0), fmt="o", capsize=5, label=metric)
        ax.set_xticks(range(len(data)), list(data), rotation=12)
        ax.set_ylim(0, .75)
        ax.set_ylabel("Mean and min–max across seeds")
        ax.legend()
        save_chart(fig, directory, name)

    panel(model_scores, "model_comparison.png", error)
    panel(feature_scores, "feature_comparison.png", contribution)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, metric in zip(axes, METRICS):
        for key, rows in feature_scores.items():
            ax.plot(range(len(base.SEEDS)), [r[metric] for r in rows], marker="o", label=key)
        ax.set_xticks(range(len(base.SEEDS)), base.SEEDS)
        ax.set_xlabel("Seed")
        ax.set_title(metric)
    axes[0].set_ylabel("Out-of-fold score")
    axes[-1].legend(fontsize=8)
    save_chart(fig, contribution, "seed_variation.png")

    fig, ax = plt.subplots(figsize=(10, 1.1 + .63 * len(cases)))
    ax.axis("off")
    table = ax.table(cellText=[[r["full_name"], r["actual"], *r["predictions"]] for r in cases],
                     colLabels=["Project", "Reviewed", *map(str, base.SEEDS)],
                     colWidths=[.32, .17, .17, .17, .17], cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    for i, row in enumerate(cases, 1):
        for j, prediction in enumerate(row["predictions"], 2):
            table[i, j].set_facecolor("#f5cacf" if prediction != row["actual"] else "#cce8da")
    save_chart(fig, error, "case_analysis.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    run = args.run
    manifest = base.read(run / "manifest.json")
    verify(ROOT, manifest["input_sha256"])
    verify(run, manifest["artifact_sha256"])
    inputs = base.load_inputs(args.data, args.features)
    quality = inputs[9]
    verify(args.data, {k: v for k, v in quality["hashes"].items() if "/" not in k and not k.endswith(".md")})
    checks = replay(run, inputs)
    ids, sources, targets, groups, texts, packages, _, runtime = inputs[:8]
    error, contribution, usability = (args.output / name for name in
                                    ("error_analysis", "feature_contribution", "usability_assessment"))
    for directory in (error, contribution, usability):
        directory.mkdir(parents=True, exist_ok=True)

    records = {int(r["repository_id"]): r for r in base.csv_rows(args.data / "verified_labels.csv")}
    index = dict(zip(map(int, ids), range(len(ids))))
    human = run / "human_reviewed"
    metrics = base.read(human / "metrics.json")
    lookup = {(r["seed"], r["model"], r["repository_id"]): r["prediction"]
              for r in base.read(human / "predictions.json")}
    human_ids = sorted({key[2] for key in lookup})
    models = sorted({key[1] for key in lookup})
    labels = metrics["label_order"]
    per_project = []
    for i in human_ids:
        row = records[i]
        y = str(targets[index[i]])
        evaluation = {model: [lookup[seed, model, i] for seed in base.SEEDS] for model in models}
        per_project.append({
            "repository_id": i, "full_name": row["full_name"], "actual": y,
            "human_primary": row["human_primary_label"], "secondary": row["human_secondary_labels"],
            "technical_domains": row["human_technical_domains"],
            "runtime_status": row["runtime_status"], "runtime_packages": row["runtime_packages"],
            "description": row["description"], "svm_distinct_predictions": len(set(evaluation[SVM])),
            "svm_errors": sum(p != y for p in evaluation[SVM]),
            "model_disagreement_max": max(len({evaluation[m][j] for m in models}) for j in range(len(base.SEEDS))),
            **{f"{m}:{s}": evaluation[m][j] for m in models for j, s in enumerate(base.SEEDS)},
        })
    write_csv(error / "project_errors.csv", per_project)
    matrices = {str(s): {r["model"]: r["confusion_matrix"] for r in metrics["per_seed"] if r["seed"] == s}
                for s in base.SEEDS}
    summary_confusion = sum(np.array(matrices[str(seed)][SVM]) for seed in base.SEEDS)
    base.dump(error / "confusion.json", {"label_order": labels, "matrices": matrices,
                                       "svm_fused_repeated_counts": summary_confusion.tolist(),
                                       "independent_project_count": len(human_ids)})

    agreement = {
        model: [{"seeds": [a, b], "count": sum(lookup[a, model, i] == lookup[b, model, i] for i in human_ids)}
                for a, b in combinations(base.SEEDS, 2)] for model in models
    }
    between = [{"seed": s, "models": [a, b],
                "different": sum(lookup[s, a, i] != lookup[s, b, i] for i in human_ids)}
               for s in base.SEEDS for a, b in combinations(models, 2)]
    base.dump(error / "agreement.json", {"denominator": len(human_ids), "across_seeds": agreement,
                                       "across_models": between})
    text_tokens = [set(re.findall(r"\w+", x)) for x in texts]
    pairs = []
    for i, j in combinations(human_ids, 2):
        a, b = index[i], index[j]
        if targets[a] == targets[b]:
            continue
        item = {"ids": [i, j], "projects": [records[i]["full_name"], records[j]["full_name"]],
                "parents": [str(targets[a]), str(targets[b])]}
        for name, x, y in (("description", text_tokens[a], text_tokens[b]), ("runtime", packages[a], packages[b])):
            item[name] = len(x & y) / len(x | y) if x and y else None
            item[name + "_shared"] = sorted(x & y)
        pairs.append(item)
    top_pairs = {key: sorted((p for p in pairs if p[key] is not None),
                             key=lambda p: -p[key])[:10] for key in ("description", "runtime")}
    base.dump(error / "similarity.json", {"method": "Unweighted Jaccard on cleaned word sets or observed package sets; no overlap score when either side empty.",
                                         "cross_parent_pairs": len(pairs), "top": top_pairs})
    chosen = sorted(per_project, key=lambda r: (-r["svm_distinct_predictions"], -r["svm_errors"],
                                                -r["model_disagreement_max"], r["repository_id"]))[:4]
    cases = [{**r, "predictions": [lookup[s, SVM, r["repository_id"]] for s in base.SEEDS]}
             for r in chosen]
    base.dump(error / "cases.json", cases)

    feature_scores = {block: [next(r for r in metrics["per_seed"]
                                  if r["seed"] == seed and r["model"] == f"svm:{block}")
                              for seed in base.SEEDS] for block in base.BLOCKS}
    model_scores = {model: [next(r for r in metrics["per_seed"] if r["seed"] == seed and r["model"] == model)
                            for seed in base.SEEDS]
                    for model in ("majority:text", "tree:full", "forest:full", "svm:full")}
    comparisons = [("text", "runtime"), ("text", "text_runtime"), ("runtime", "text_runtime"), ("text_runtime", "full")]
    deltas = []
    for seed in base.SEEDS:
        for old, new in comparisons:
            before = next(r for r in feature_scores[old] if r["seed"] == seed)
            after = next(r for r in feature_scores[new] if r["seed"] == seed)
            correctness = [(lookup[seed, f"svm:{old}", i] == targets[index[i]],
                            lookup[seed, f"svm:{new}", i] == targets[index[i]]) for i in human_ids]
            deltas.append(dict(seed=seed, before=old, after=new,
                               corrected=sum(not a and b for a, b in correctness),
                               regressed=sum(a and not b for a, b in correctness),
                               **{k: after[k] - before[k] for k in METRICS}))
    write_csv(contribution / "paired_deltas.csv", deltas)
    write_csv(contribution / "feature_scores.csv",
              [{"block": block, "seed": r["seed"], **{k: r[k] for k in METRICS}}
               for block, values in feature_scores.items() for r in values])

    strata, zero_rows = [], []
    for fold in base.read(human / "folds.json"):
        train = np.array([index[i] for i in fold["train_ids"]])
        test = np.array([index[i] for i in fold["validation_ids"]])
        (_, matrix), _ = base.fold_blocks(*inputs[4:7], train, test, ("runtime",))
        for position, i in enumerate(test):
            zero_rows.append(dict(seed=fold["seed"], repository_id=int(ids[i]), status=str(runtime[i]),
                                  visible_packages=matrix[position].getnnz()))
    write_csv(contribution / "runtime_coverage.csv", zero_rows)
    for seed in base.SEEDS:
        for status in sorted({r["status"] for r in zero_rows}):
            selected = [r for r in zero_rows if r["seed"] == seed and r["status"] == status]
            strata.append(dict(seed=seed, status=status, n=len(selected),
                               zero_runtime=sum(not r["visible_packages"] for r in selected),
                               **{block: sum(lookup[seed, f"svm:{block}", r["repository_id"]]
                                             == targets[index[r["repository_id"]]] for r in selected)
                                  for block in base.BLOCKS}))
    write_csv(contribution / "runtime_strata.csv", strata)
    charts(error, contribution, [*labels, "research_work"], metrics["support"], matrices,
           model_scores, feature_scores, cases)
    base.dump(error / "reproduction.json", checks)
    base.dump(usability / "assessment.json", {
        "candidate_screening": "assistive_only_offline_shadow",
        "ranking": "not_recommended", "unseen_autoclassification": "not_recommended",
        "multi_purpose": "assistive_only_existing_label_schema",
        "retain_exploratory_svm": True, "recommended_optional_review_sample": [30, 40],
        "new_reviews_started": 0,
    })
    config = base.read(run / "config.json")
    source_hashes = {str(run / "manifest.json"): _sha256(run / "manifest.json"),
                     str(Path(__file__)): _sha256(Path(__file__))}
    for folder in (error, contribution, usability):
        path = folder / "manifest.json"
        base.dump(path, {
            "baseline_run": run.name,
            "versions": {key: config[key] for key in ("dataset_version", "label_dataset_version", "feature_version")},
            "random_seeds": config["seeds"], "n_splits": config["n_splits"],
            "n_reviewed": len(human_ids), "n_ai_only": int(np.count_nonzero(sources == "ai_only")),
            "parameters_reference": str(run / "config.json"), "input_sha256": source_hashes,
            "output_sha256": {p.name: _sha256(p) for p in sorted(folder.iterdir()) if p.is_file() and p != path},
        })
        verify(folder, base.read(path)["output_sha256"])


if __name__ == "__main__":
    main()
