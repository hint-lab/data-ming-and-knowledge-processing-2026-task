"""Run and archive the OpenPick V4 K-means experiment grid."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import platform
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from algorithms.dependency_dataset import DOMAINS
from algorithms.feature_engineering import _json, _sha256
from algorithms.feature_engineering_final import (get_feature_manifest, load_project_features,
                                                  load_project_labels, _read_json)
from algorithms.project_clustering import Parameters, WEIGHTS, fit, prepare


SEEDS = (11, 23, 37, 53, 71, 97)
KS = (2, 3, 4, 5, 6, 8)
FUSIONS = (("text", "runtime"), ("text", "metadata"), ("text", "runtime", "metadata"))


def grid():
    for k in KS:
        yield Parameters(k, n_init=3)
    for k in (3, 4, 5):
        base = Parameters(k, n_init=3)
        yield replace(base, init="random")
        for init in ("k-means++", "random"):
            yield replace(base, geometry="cosine", init=init)
        for blocks in FUSIONS:
            yield replace(base, blocks=blocks)
        for blocks in (("text",), ("text", "runtime", "metadata")):
            yield replace(base, blocks=blocks, scope="strict")


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows({k: str(v) if isinstance(v, (dict, list, tuple)) else v
                          for k, v in record.items()} for record in records)


def evaluation(features, params):
    _, blocks, observed = prepare(features, params)
    text = blocks["text"].toarray()  # sklearn DB and CH require dense input.
    pairwise = np.zeros((len(text), len(text)))
    for name, block in blocks.items():
        mask = observed[name]
        if mask.any():
            pairwise[np.ix_(mask, mask)] += WEIGHTS[name] * euclidean_distances(block[mask], squared=True)
    np.sqrt(pairwise, out=pairwise)
    np.fill_diagonal(pairwise, 0)
    if params.geometry == "cosine":
        pairwise = sklearn.metrics.pairwise.cosine_distances(blocks["text"])
    native = None
    if params.geometry == "euclidean" and all(mask.all() for mask in observed.values()):
        native = np.hstack([block.toarray() * np.sqrt(WEIGHTS[name]) for name, block in blocks.items()])
    return pairwise, text, native


def profiles(features, result, provenance, weak, group):
    row_by_id = {project["repository_id"]: i for i, project in enumerate(features.projects)}
    for cluster in range(result["parameters"]["k"]):
        members = sorted((a for a in result["assignments"] if a["cluster"] == cluster),
                         key=lambda a: (a["center_cost"], a["repository_id"]))
        rows = [row_by_id[a["repository_id"]] for a in members]
        text = features.blocks["text"][rows]
        frequency = text.getnnz(axis=0)
        mean = np.asarray(text.mean(axis=0)).ravel()
        terms = sorted(np.flatnonzero(frequency), key=lambda i: (-frequency[i], -mean[i],
                                                                features.columns["text"][i]))[:10]
        keywords = [{"keyword": features.columns["text"][i], "projects": int(frequency[i]),
                     "mean_tfidf": float(mean[i])} for i in terms]
        signature = np.zeros(text.shape[1])
        signature[terms[:5]] = 1
        affinity = np.asarray(text @ signature)
        center_rank = np.arange(len(rows))
        term_rank = np.argsort(np.argsort(-affinity, kind="stable"), kind="stable")
        representatives = np.argsort(0.7 * center_rank + 0.3 * term_rank, kind="stable")[:3]
        typical = [{"full_name": members[i]["full_name"],
                    "description": features.projects[rows[i]]["original_description"]}
                   for i in representatives]
        runtime = Counter(package for a in members for package in provenance[str(a["repository_id"])])
        dependency_observed = sum(bool(provenance[str(a["repository_id"])]) for a in members)
        strict = sum(not features.coverage[i]["runtime_missing"] for i in rows)
        costs = np.array([a["center_cost"] for a in members])
        q1, q3 = np.quantile(costs, [0.25, 0.75])
        anomalies = [a["full_name"] for a in reversed(members)
                     if a["center_cost"] > q3 + 1.5 * (q3 - q1)] if len(rows) >= 4 else []
        terms_text = '、'.join(item["keyword"] for item in keywords[:5]) or "无保留词"
        deps_text = '、'.join(name for name, _ in runtime.most_common(4)) or "无可列举的观测包"
        description = (f"该簇包含 {len(rows)} 个项目，描述常见词为 {terms_text}。"
                       f"{dependency_observed} 个项目有已观察到的运行时包，常见包为 {deps_text}。")
        yield dict(group=group, cluster=cluster, projects=len(rows), representatives=typical,
                   runtime_dependencies=dict(runtime.most_common(10)), runtime_observed=dependency_observed,
                   runtime_strict=strict, weak_domains={domain: sum(domain in weak[a["repository_id"]]
                       for a in members) for domain in DOMAINS}, typical_descriptions=typical,
                   description=description, possible_anomalies=anomalies), keywords


def visualizations(directory, features, picks, keyword_rows):
    directory.mkdir()
    text = features.blocks["text"]
    pca = PCA(n_components=2, svd_solver="arpack", random_state=11).fit_transform(text)
    tsne = TSNE(n_components=2, metric="cosine", init="random", random_state=11,
                perplexity=20, max_iter=1000).fit_transform(text)
    for name, points in (("pca", pca), ("tsne", tsne)):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, (k, result) in zip(axes.flat, picks.items()):
            labels = [a["cluster"] for a in result["assignments"]]
            ax.scatter(*points.T, c=labels, cmap="tab10", vmin=0, vmax=9, s=16)
            ax.set_title(f"K={k}")
        fig.suptitle(f"Text only | {name.upper()} | visualization only")
        fig.tight_layout()
        fig.savefig(directory / f"{name}_by_k.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (k, result) in zip(axes.flat, picks.items()):
        ax.bar(range(k), np.bincount([a["cluster"] for a in result["assignments"]], minlength=k))
        ax.set(title=f"K={k}", xlabel="Cluster", ylabel="Projects")
    fig.tight_layout()
    fig.savefig(directory / "cluster_sizes.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    for row, k in enumerate((3, 4, 5)):
        for cluster, ax in enumerate(axes[row]):
            terms = [r for r in keyword_rows if r["group"] == f"all_euclidean_k-means++_{k}_text"
                     and r["cluster"] == cluster][:5]
            if terms:
                ax.barh([r["keyword"] for r in reversed(terms)], [r["projects"] for r in reversed(terms)])
                ax.set_title(f"K={k}, cluster {cluster}")
            else:
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(directory / "cluster_keywords.png", dpi=160)
    plt.close(fig)


def run(source, root, database):
    before = _sha256(database)
    feature_manifest_path = source / "feature_manifest.json"
    feature_hash = _sha256(feature_manifest_path)
    manifest = get_feature_manifest(source)
    features = load_project_features(source)
    provenance = _read_json(source / "runtime_provenance.json")
    weak = defaultdict(set)
    for row in load_project_labels(source):
        weak[row["repository_id"]].add(row["label"])
    directory = root / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}'
    models = directory / "models"
    models.mkdir(parents=True)
    comparisons, assignments, stability, summaries, profile_rows, keywords = [], [], [], [], [], []
    picks = {}
    for params in grid():
        group = f"{params.scope}_{params.geometry}_{params.init}_{params.k}_{'-'.join(params.blocks)}"
        pairwise, text, native = evaluation(features, params)
        runs, scores, labels = [], [], []
        for seed in SEEDS:
            result = fit(features, replace(params, random_state=seed))
            labels.append(np.array([a["cluster"] for a in result["assignments"]]))
            label = labels[-1]
            result.update(feature_manifest_sha256=feature_hash, dataset_version=manifest["dataset_version"],
                          block_weights=WEIGHTS, feature_columns={b: features.columns[b] for b in params.blocks})
            _json(models / f"{group}_{seed}.json", result)
            assignments.extend(dict(group=group, seed=seed, **a) for a in result["assignments"])
            counts = np.bincount(label, minlength=params.k).tolist()
            score = dict(silhouette=float(silhouette_score(pairwise, label, metric="precomputed")),
                         db=float(davies_bouldin_score(native, label)) if native is not None else None,
                         ch=float(calinski_harabasz_score(native, label)) if native is not None else None,
                         text_db=float(davies_bouldin_score(text, label)),
                         text_ch=float(calinski_harabasz_score(text, label)))
            scores.append(score)
            comparisons.append(dict(group=group, seed=seed, k=params.k, scope=params.scope,
                                    geometry=params.geometry, init=params.init, blocks=params.blocks,
                                    n_init=params.n_init, max_iter=params.max_iter, projects=len(label),
                                    size=counts, iterations=result["iterations"], converged=result["converged"],
                                    objective=result["objective"], **score))
            runs.append(result)
        aris = []
        for i, j in combinations(range(len(SEEDS)), 2):
            ari = float(adjusted_rand_score(labels[i], labels[j]))
            aris.append(ari)
            stability.append(dict(group=group, projects=len(labels[i]), seed_a=SEEDS[i], seed_b=SEEDS[j], ari=ari))
        # Use the partition with highest agreement to the other seeds as the descriptive run.
        central = [np.mean([adjusted_rand_score(label, other) for j, other in enumerate(labels) if j != i])
                   for i, label in enumerate(labels)]
        index = int(np.argmax(central))
        summaries.append(dict(group=group, projects=len(labels[index]), profile_seed=SEEDS[index],
                              profile_sizes=comparisons[-len(SEEDS) + index]["size"],
                              ari_mean=float(np.mean(aris)), ari_min=min(aris), ari_max=max(aris),
                              metrics={key: dict(mean=float(np.mean(values)), best=(
                                  min(values) if key.endswith("db") else max(values)))
                                  for key in scores[0]
                                  if (values := [score[key] for score in scores if score[key] is not None])}))
        if params.scope == "all" and params.geometry == "euclidean" and tuple(params.blocks) == ("text",) and params.init == "k-means++":
            picks[params.k] = runs[index]
        for profile, terms in profiles(features, runs[index], provenance, weak, group):
            profile_rows.append(profile)
            keywords.extend(dict(group=group, cluster=profile["cluster"], **term) for term in terms)
    for name, rows in (("cluster_assignments", assignments), ("cluster_profiles", profile_rows),
                       ("cluster_keywords", keywords), ("parameter_comparison", comparisons),
                       ("stability_analysis", stability)):
        write_csv(directory / f"{name}.csv", rows)
    visualizations(directory / "visualization", features, picks, keywords)
    _json(directory / "experiment_summary.json", dict(groups=summaries, group_count=len(summaries),
                                                       runs=len(comparisons), seed_pairs=len(stability)))
    after = _sha256(database)
    _json(directory / "experiment_manifest.json", dict(
        dataset_version=manifest["dataset_version"], feature_source=str(source.resolve()),
        feature_manifest_sha256=feature_hash, database_sha256_before=before, database_sha256_after=after,
        seeds=SEEDS, grid=[vars(p) for p in grid()], weights=WEIGHTS,
        environment=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                         scipy=scipy.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__),
        visualization=dict(pca_solver="arpack", seed=11, tsne_metric="cosine", perplexity=20,
                           tsne_max_iter=1000, tsne_init="random"),
        artifacts_sha256={p.relative_to(directory).as_posix(): _sha256(p)
                          for p in sorted(directory.rglob("*")) if p.is_file()}))
    if before != after:
        raise RuntimeError("Database checksum changed during experiment")
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/experiments/kmeans"))
    parser.add_argument("--database", type=Path, default=Path("data/openpick.db"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(run(args.features, args.output_root, args.database))
