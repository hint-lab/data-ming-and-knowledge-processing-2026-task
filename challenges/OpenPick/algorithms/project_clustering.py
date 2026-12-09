"""Reproducible sparse project clustering over Feature Engineering Final archives."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import normalize

from algorithms.feature_engineering_final import load_project_features


@dataclass(frozen=True)
class Parameters:
    k: int
    random_state: int = 0
    n_init: int = 10
    blocks: tuple = ("text",)
    geometry: str = "euclidean"
    init: str = "k-means++"
    scope: str = "all"
    max_iter: int = 300


WEIGHTS = {"text": 1.0, "runtime": 0.2, "metadata": 0.1}


def prepare(features, params):
    known = ~np.array([item["runtime_missing"] for item in features.coverage])
    rows = np.flatnonzero(known) if params.scope == "strict" else np.arange(len(known))
    blocks = {name: normalize(features.blocks[name][rows].astype(float)).tocsr()
              for name in params.blocks}
    runtime_available = known[rows] | (features.blocks["runtime"][rows].getnnz(axis=1) > 0)
    observed = {name: runtime_available if name == "runtime" else np.ones(len(rows), dtype=bool)
                for name in blocks}
    return rows, blocks, observed


def distances(blocks, observed, centers, geometry):
    if geometry == "cosine":
        return np.clip(1 - blocks["text"] @ centers["text"].T, 0, 2)
    result = np.zeros((next(iter(blocks.values())).shape[0], len(next(iter(centers.values())))))
    for name, block in blocks.items():
        mask = observed[name]
        if mask.any():
            result[mask] += WEIGHTS[name] * euclidean_distances(
                block[mask], centers[name], squared=True)
    return result


def _centers(blocks, observed, labels, k, geometry):
    centers = {}
    for name, block in blocks.items():
        mask = observed[name]
        fallback = np.asarray(block[mask].mean(axis=0)).ravel() if mask.any() else np.zeros(block.shape[1])
        vectors = []
        for cluster in range(k):
            members = mask & (labels == cluster)
            vectors.append(np.asarray(block[members].mean(axis=0)).ravel() if members.any() else fallback)
        centers[name] = np.vstack(vectors)
    if geometry == "cosine":
        centers["text"] = normalize(centers["text"])
    return centers


def fit(features, params):
    """Fit Lloyd updates with observed-only runtime costs or spherical text centroids."""
    if (params.geometry not in ("euclidean", "cosine")
            or params.init not in ("random", "k-means++")
            or params.scope not in ("all", "strict")
            or not params.blocks or len(set(params.blocks)) != len(params.blocks)
            or not set(params.blocks) <= WEIGHTS.keys()
            or "text" not in params.blocks
            or params.geometry == "cosine" and tuple(params.blocks) != ("text",)):
        raise ValueError("Unsupported clustering configuration")
    rows, blocks, observed = prepare(features, params)
    if not 2 <= params.k < len(rows) or min(params.n_init, params.max_iter) < 1:
        raise ValueError("Invalid k, n_init or max_iter")
    rng = np.random.default_rng(params.random_state)
    best = None
    for _ in range(params.n_init):
        seeds = [int(rng.integers(len(rows)))]
        if params.init == "random":
            seeds = rng.choice(len(rows), params.k, replace=False)
        else:
            while len(seeds) < params.k:
                seed_labels = np.full(len(rows), -1)
                seed_labels[seeds] = np.arange(len(seeds))
                centers = _centers(blocks, observed, seed_labels, len(seeds), params.geometry)
                cost = distances(blocks, observed, centers, params.geometry).min(axis=1)
                cost[seeds] = 0
                available = np.setdiff1d(np.arange(len(rows)), seeds)
                seeds.append(int(rng.choice(len(rows), p=cost / cost.sum())
                                 if cost.sum() else rng.choice(available)))
        labels = np.full(len(rows), -1)
        labels[seeds] = np.arange(params.k)
        for iteration in range(1, params.max_iter + 1):
            centers = _centers(blocks, observed, labels, params.k, params.geometry)
            cost = distances(blocks, observed, centers, params.geometry)
            updated = cost.argmin(axis=1)
            counts = np.bincount(updated, minlength=params.k)
            for empty in np.flatnonzero(counts == 0):
                donor = np.argmax(np.where(counts[updated] > 1, cost[np.arange(len(rows)), updated], -1))
                counts[updated[donor]] -= 1
                updated[donor] = empty
                counts[empty] += 1
            converged = np.array_equal(labels, updated)
            if converged:
                break
            labels = updated
        centers = _centers(blocks, observed, labels, params.k, params.geometry)
        cost = distances(blocks, observed, centers, params.geometry)[np.arange(len(rows)), labels]
        objective = float(cost.sum())
        if best is None or objective < best["objective"]:
            best = dict(parameters=asdict(params), objective=objective, iterations=iteration,
                        converged=converged,
                        centers={key: value.tolist() for key, value in centers.items()},
                        assignments=[dict(repository_id=features.projects[row]["repository_id"],
                                          full_name=features.projects[row]["full_name"],
                                          cluster=int(label), center_cost=float(value))
                                     for row, label, value in zip(rows, labels, cost)])
    return best


def load_result(path, *, features_directory=None):
    """Load an archived model and optionally refit its exact configuration."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if features_directory is None:
        return result
    from algorithms.feature_engineering import _sha256

    if _sha256(Path(features_directory) / "feature_manifest.json") != result["feature_manifest_sha256"]:
        raise ValueError("Historical feature manifest mismatch")
    return fit(load_project_features(features_directory), Parameters(**result["parameters"]))


