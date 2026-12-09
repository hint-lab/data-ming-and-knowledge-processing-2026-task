"""Read-only OpenPick retrieval experiment. Run with python -m examples.offline_recommendation."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from math import log2
from pathlib import Path
import json
import platform
import sqlite3
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics.pairwise import cosine_similarity

from algorithms import classification_baseline as cb
from algorithms import feature_engineering as fe
from algorithms.dependency_engine import load_declarations, analyze_version_constraints
from algorithms.project_clustering import load_result

ROOT = Path("data/experiments/offline_recommendation")
QUANTILES = (0, .25, .5, .75, .9)
SEED = 71


def predictions(train, test, y, documents, packages, values):
    outputs = {}
    for block in ("text", "runtime", "text_runtime"):
        (x, z), _ = cb.fold_blocks(documents, packages, values, train, test, cb.BLOCKS[block])
        if not x.shape[1]:
            continue
        fit = cb.model("svm", SEED).fit(x, y[train])
        scores = fit.decision_function(z)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        order = np.argsort(scores, axis=1)
        outputs[block] = [(str(fit.classes_[j]), float(scores[i, j] - scores[i, k]),
                           bool(z[i].nnz)) for i, (k, j) in enumerate(order[:, -2:])]
    return outputs


def classify(combined, text, runtime, *, multi=False, outside=False, threshold=0):
    if outside:
        return "out_of_scope"
    if not text or not text[2]:
        return "insufficient_evidence"
    if multi or (runtime and runtime[2] and text[0] != runtime[0]):
        return "needs_human_review"
    if threshold is None or combined[1] < threshold:
        return "low_confidence"
    return "accepted"


def split(pool, y, groups):
    for a, b in LeaveOneGroupOut().split(pool, y[pool], groups[pool]):
        yield pool[a], pool[b]


def classification(inputs, labels):
    ids, sources, y, groups, docs, packages, values, *_ = inputs
    human = np.flatnonzero(sources == "human_reviewed")
    human_labels = {int(ids[i]): labels[int(ids[i])] for i in human}
    multi = {i: len(set([r["human_primary_label"], *json.loads(r["human_secondary_labels"] or "[]")])) > 1
             for i, r in human_labels.items()}

    def score(train, test):
        result = predictions(train, test, y, docs, packages, values)
        records = []
        for j, i in enumerate(test):
            project = int(ids[i])
            pair = {block: rows[j] for block, rows in result.items()}
            combined = pair["text_runtime"]
            gate = classify(combined, pair.get("text"), pair.get("runtime"),
                            multi=multi.get(project, False), outside=y[i] not in y[train]
                            if project in human_labels else False)
            records.append(dict(repository_id=project, prediction=combined[0], margin=combined[1],
                                modalities=pair, gate=gate,
                                truth=str(y[i]) if project in human_labels else None))
        return records

    @lru_cache(maxsize=None)
    def thresholds(train):
        train = np.asarray(train)
        internal = [row for a, b in split(train, y, groups) for row in score(a, b)
                    if row["gate"] == "accepted"]
        selected, best_count = None, 0
        grid = []
        for q in QUANTILES:
            threshold = float(np.quantile([r["margin"] for r in internal], q)) if internal else None
            accepted = [r for r in internal if threshold is not None and r["margin"] >= threshold]
            errors = sum(r["truth"] != r["prediction"] for r in accepted)
            grid.append(threshold)
            if len(accepted) >= 3 and errors / len(accepted) <= .25 and len(accepted) > best_count:
                selected, best_count = threshold, len(accepted)
        return selected, grid, internal

    def apply(row, threshold):
        if row["gate"] != "accepted":
            return row["gate"]
        return "accepted" if threshold is not None and row["margin"] >= threshold else "low_confidence"

    outer = []
    folds = []
    for a, b in split(human, y, groups):
        selected, grid, internal = thresholds(tuple(a))
        folds.append(dict(train_ids=ids[a].tolist(), test_ids=ids[b].tolist(),
                          threshold=selected, grid=grid, eligible_internal=internal))
        for row in score(a, b):
            outer.append(row | dict(status=apply(row, selected), threshold=selected,
                                   sensitivity=[apply(row, t) for t in grid]))
    lookup = {r["repository_id"]: r for r in outer}
    # Score remaining projects with their related human groups excluded.
    for group in sorted(set(groups[sources == "ai_only"])):
        train = human[groups[human] != group]
        test = np.flatnonzero((groups == group) & (sources == "ai_only"))
        selected, _, _ = thresholds(tuple(train))
        for row in score(train, test):
            lookup[row["repository_id"]] = row | dict(status=apply(row, selected), threshold=selected)

    def summarize(states):
        accepted = [row for row, status in zip(outer, states) if status == "accepted"]
        errors = sum(r["truth"] != r["prediction"] for r in accepted)
        return dict(n=len(outer), accepted=len(accepted), errors=errors,
                    coverage=len(accepted)/len(outer), rejection=1-len(accepted)/len(outer),
                    accepted_error=errors/len(accepted) if accepted else None,
                    status_counts=dict(Counter(states)))

    summary = summarize([r["status"] for r in outer])
    summary["sensitivity"] = [dict(quantile=q, **summarize([r["sensitivity"][j] for r in outer]))
                              for j, q in enumerate(QUANTILES)]
    return lookup, outer, folds, summary


def evaluate(ranking, reference, k):
    hits = [int(r["repository_id"] in reference) for r in ranking]
    count = sum(hits[:k])
    ideal = sum(1/log2(i+2) for i in range(min(k, len(reference))))
    return {
        f"Precision@{k}": count/k,
        f"Recall@{k}": count/len(reference),
        f"Hit@{k}": int(count > 0),
        "MRR": next((1/(i+1) for i, hit in enumerate(hits) if hit), 0),
        f"NDCG@{k}": sum(hit/log2(i+2) for i, hit in enumerate(hits[:k]))/ideal,
    }


def charts(path, per_query, aggregates, rejection):
    fig, ax = plt.subplots(figsize=(12, 4))
    for arm, offset in zip(aggregates, (-.24, -.08, .08, .24)):
        ax.bar(np.arange(len(per_query)) + offset,
               [np.nan if not q[arm] else q[arm]["Recall@5"] for q in per_query], .16, label=arm)
    ax.set(xticks=range(len(per_query)), xticklabels=[q["query_id"] for q in per_query], ylabel="Recall@5")
    ax.legend()
    fig.savefig(path/"query_recall.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    metrics = ("Precision@5", "Recall@5", "Hit@5", "MRR", "NDCG@5")
    for arm, offset in zip(aggregates, (-.24, -.08, .08, .24)):
        ax.bar(np.arange(len(metrics)) + offset, [aggregates[arm][m] for m in metrics], .16, label=arm)
    ax.set(xticks=range(len(metrics)), xticklabels=metrics, ylim=(0, 1.05))
    ax.legend()
    fig.savefig(path/"ranking_metrics.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    rows = rejection["sensitivity"]
    for metric in ("coverage", "rejection", "accepted_error"):
        ax.plot(QUANTILES, [np.nan if r[metric] is None else r[metric] for r in rows], "o-", label=metric)
    ax.set(xlabel="Internal validation margin quantile", ylim=(0, 1.05))
    ax.legend()
    fig.savefig(path/"rejection_curve.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/openpick.db"))
    parser.add_argument("--features", type=Path, default=Path("data/features/final/382aee9c07494fd6896782bdd417daa9"))
    parser.add_argument("--labels", type=Path, default=Path("data/classification"))
    parser.add_argument("--clusters", type=Path, default=Path(
        "data/experiments/kmeans/20261127T170332Z-7af4a431/models/all_euclidean_k-means++_4_text_71.json"))
    parser.add_argument("--rules", type=Path, default=Path("data/apriori_v4/runtime_evidence.jsonl"))
    parser.add_argument("--queries", type=Path, default=ROOT/"queries.psv")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = cb.read(args.features/"feature_manifest.json")
    before = fe._sha256(args.database)
    if before != manifest["database_sha256"]:
        raise ValueError("Database does not match feature archive")
    inputs = cb.load_inputs(args.labels, args.features)
    indexed = {int(r["repository_id"]): r for r in cb.csv_rows(args.features/"project_index.csv")}
    if len(indexed) != 149:
        raise ValueError("Expected 149 projects")
    labels = {int(r["repository_id"]): r for r in cb.csv_rows(args.labels/"verified_labels.csv")}
    assignments = load_result(args.clusters, features_directory=args.features)["assignments"]
    clusters = {r["repository_id"]: r["cluster"] for r in assignments}
    if clusters.keys() != indexed.keys():
        raise ValueError("Cluster assignments do not cover baseline")
    with args.queries.open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.reader(stream, delimiter="|"))[1:]
    queries = []
    for i, (domain, original, goal, terms, optional, purposes, profiles, refs) in enumerate(raw, 1):
        references = []
        for item in filter(None, refs.split(";")):
            key, basis = item.split(":", 1)
            r = indexed[int(key)]
            references.append(dict(repository_id=int(key), full_name=r["full_name"],
                                   description=r["original_description"], basis=basis))
        queries.append(dict(query_id=f"Q{i:02}", domain=domain, original=original, goal=goal,
                            required_search_description=terms, optional=optional,
                            technical_constraints={"candidate_role": "参考实现或组件",
                                                   "audit_environment": "CPython 3.11.0 / Linux x86_64",
                                                   "functional_constraints": original},
                            intended_purposes=purposes.split(","), clusters=list(map(int, profiles.split(","))),
                            references=references, evaluable=bool(references)))
    if len(queries) != 20:
        raise ValueError("Expected 20 queries")

    project_class, outer, folds, rejection = classification(inputs, labels)
    vectorizer = fe.fit_description(inputs[4])
    query_matrix = fe.transform_description(vectorizer, [q["required_search_description"] for q in queries])
    project_matrix = fe.transform_description(vectorizer, inputs[4])
    similarities = cosine_similarity(query_matrix, project_matrix)
    declarations = defaultdict(list)
    with sqlite3.connect(args.database.resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        for row in load_declarations(db):
            declarations[row.repository_id].append(row)
    environment = dict(target_python_version="3.11.0", target_platform="linux",
                       platform_machine="x86_64", implementation_name="cpython")
    dependencies = {i: [asdict(r) for r in analyze_version_constraints(
        declarations[i], "production", **environment)] for i in indexed}
    rules = [json.loads(line) for line in args.rules.read_text(encoding="utf-8-sig").splitlines() if line]
    by_project = defaultdict(list)
    rule_index = {}
    for rule in rules:
        key = rule["rule_key"]
        rule_index[key] = rule | {"identity_status": "unverified", "evidence_type": "observed_association"}
        for r in rule["projects"]:
            by_project[r["repository_id"]].append(key)

    arms = ("A", "B", "C", "D")
    all_rankings, per_query, failures, cases = {}, [], [], []
    for query_position, (query, sims) in enumerate(zip(queries, similarities)):
        qid = query["query_id"]
        refs = {r["repository_id"] for r in query["references"]}
        purposes = set(query["intended_purposes"])
        statuses = set(inputs[2][inputs[1] == "human_reviewed"])
        query_gate = ("out_of_scope" if not purposes & statuses else
                      "needs_human_review" if len(purposes) > 1 else "eligible_for_auxiliary")
        query["purpose_gate"] = query_gate
        scored = []
        for project_position, (pid, similarity) in enumerate(zip(inputs[0], sims)):
            pid, similarity = int(pid), float(similarity)
            if similarity <= 0:
                continue
            p = project_class[pid]
            overlap = vectorizer.inverse_transform(
                query_matrix[query_position].multiply(project_matrix[project_position]))[0].tolist()
            b = similarity * (1.10 if clusters[pid] in query["clusters"] else 1)
            # Classification is auxiliary only. No ranking adjustment or exclusion.
            scored.append(dict(repository_id=pid, full_name=indexed[pid]["full_name"],
                               description=indexed[pid]["original_description"], description_terms=overlap,
                               cluster=clusters[pid], classification_status=p["status"],
                               purpose_suggestion=p["prediction"] if query_gate == "eligible_for_auxiliary"
                               and p["status"] == "accepted" else None,
                               scores=dict(A=similarity, B=b, C=b, D=b)))
        rankings = {arm: sorted(scored, key=lambda r: (-r["scores"][arm], r["repository_id"]))
                    for arm in arms}
        all_rankings[qid] = {arm: [r["repository_id"] for r in ranking]
                             for arm, ranking in rankings.items()}
        per_query.append(dict(query_id=qid, **{arm: evaluate(r, refs, 5) if refs else None
                                              for arm, r in rankings.items()}))
        top = []
        for row in rankings["D"][:5]:
            pid = row["repository_id"]
            top.append(row | dict(reference_match=pid in refs, direct_analysis_key=pid,
                                  apriori_rule_keys=by_project[pid],
                                  dependency_declarations=len(declarations[pid]),
                                  version_conflicts=sum(d["status"] == "conflict" for d in dependencies[pid])))
        cases.append(dict(query_id=qid, candidates=top))
        if not refs or not any(r["reference_match"] for r in top):
            failures.append(dict(query_id=qid, reason="no defensible reference" if not refs else "no reference in D top 5",
                                 candidates=top))

    aggregates = {arm: {metric: float(np.mean([q[arm][metric] for q in per_query if q[arm]]))
                        for metric in next(q[arm] for q in per_query if q[arm])} for arm in arms}
    evidence = [r for case in cases for r in case["candidates"]]
    summary = dict(evaluable_queries=sum(q["evaluable"] for q in queries), ranking=aggregates,
                   supported_top5={arm: sum(q[arm] is not None and q[arm]["Hit@5"] > 0 for q in per_query)
                                   for arm in arms},
                   evidence=dict(candidate_occurrences=len(evidence),
                                 with_direct_analysis=sum(bool(dependencies[r["repository_id"]]) for r in evidence),
                                 with_static_conflict=sum(bool(r["version_conflicts"]) for r in evidence),
                                 with_unverified_association=sum(bool(r["apriori_rule_keys"]) for r in evidence)),
                   rejection=rejection)
    if before != fe._sha256(args.database):
        raise ValueError("Database changed during experiment")
    output = args.output/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
    output.mkdir(parents=True)
    hashes = {str(path): fe._sha256(path) for path in (
        args.database, args.features/"feature_manifest.json", args.clusters, args.rules, args.queries,
        *(args.labels/name for name in ("verified_labels.csv", "label_taxonomy.json", "dataset_quality_report.json",
                                        "classification_experiment_plan.json")), Path(__file__))}
    artifacts = {
        "queries": queries, "rankings": all_rankings, "retrieval_details": cases, "classification": project_class,
        "classification_outer": outer, "classification_folds": folds, "dependency_evidence": dependencies,
        "apriori_evidence": rule_index, "per_query_metrics": per_query, "metrics": summary, "failures": failures,
        "configuration": dict(seed=SEED, k=5, cluster_multiplier=1.10, text_parameters=fe.TEXT_PARAMETERS,
                              rejection_quantiles=QUANTILES, validation_max_error=.25, validation_min_accepted=3,
                              environment=environment, python=platform.python_version(), sklearn=cb.sklearn.__version__,
                              numpy=np.__version__, matplotlib=matplotlib.__version__),
        "versions": dict(dataset=manifest["dataset_version"], features=manifest["feature_version"],
                         labels=inputs[-2]["label_dataset_version"], cluster=str(args.clusters),
                         apriori_versions=sorted({r["dataset_version"] for r in rules}),
                         apriori_transaction_counts=sorted({r["transaction_count"] for r in rules}),
                         project_count=len(indexed), runtime_text_classification_human_count=len(outer),
                         declarations=sum(map(len, declarations.values())), input_sha256=hashes),
    }
    for name, value in artifacts.items():
        cb.dump(output/(name+".json"), value)
    charts(output, per_query, aggregates, rejection)
    files = sorted(output.iterdir())
    checks = {file.name: sha256(file.read_bytes()).hexdigest() for file in files}
    (output/"SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in checks.items()),
                                     encoding="ascii")
    for line in (output/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if fe._sha256(output/name) != digest:
            raise ValueError(f"Output checksum mismatch: {name}")
    print(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

