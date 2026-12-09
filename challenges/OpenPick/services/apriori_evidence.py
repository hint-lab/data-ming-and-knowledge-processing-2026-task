"""Build and independently recompute complete directional Apriori evidence."""

import math
from datetime import datetime, timezone

from packaging.utils import canonicalize_name

from algorithms.dependency_dataset import digest


def build_rule_evidence(snapshot, antecedents, consequents, *, min_support=0.05,
                        min_confidence=0.5, min_lift=1.0, max_len=3, generated_at=None):
    left = sorted(canonicalize_name(name, validate=True) for name in antecedents)
    right = sorted(canonicalize_name(name, validate=True) for name in consequents)
    lhs, rhs = set(left), set(right)
    if not lhs or not rhs or len(lhs | rhs) != len(left) + len(right):
        raise ValueError("rule members must be nonempty, unique and disjoint")
    thresholds = (min_support, min_confidence, min_lift)
    if (any(type(value) not in (float, int) or not math.isfinite(value) for value in thresholds)
            or not 0 < min_support <= 1 or not 0 <= min_confidence <= 1 or min_lift < 0
            or type(max_len) is not int or max_len < len(lhs | rhs)):
        raise ValueError("invalid experiment parameters")
    parameters = {
        "dataset_mode": snapshot["dataset_mode"], "domain": snapshot["domain"],
        "min_support": float(min_support), "min_confidence": float(min_confidence) + 0.0,
        "min_lift": float(min_lift) + 0.0, "max_len": max_len,
    }
    transactions = snapshot["transactions"]
    count = len(transactions)
    left_count, right_count = 0, 0
    support_projects = set()
    for transaction in transactions:
        members = set(transaction["members"])
        has_left, has_right = lhs <= members, rhs <= members
        left_count += has_left
        right_count += has_right
        if has_left and has_right:
            support_projects.add(transaction["repository_id"])
    joint = len(support_projects)
    if not joint:
        raise ValueError("rule has no supporting transactions")
    support, confidence = joint / count, joint / left_count
    lift = confidence / (right_count / count)
    for metric, threshold in zip((support, confidence, lift), thresholds):
        if metric < threshold and not math.isclose(metric, threshold, rel_tol=1e-12):
            raise ValueError("rule does not meet experiment thresholds")
    projects = []
    for project in snapshot["projects"]:
        if project["repository_id"] in support_projects:
            declarations = [d for d in project["declarations"] if d["canonical_name"] in lhs | rhs]
            projects.append({**project, "declarations": declarations,
                             "dependency_ids": [d["dependency_id"] for d in declarations]})
    identity = {
        "antecedents": left, "consequents": right, "dataset_version": snapshot["dataset_version"],
        "algorithm": "Apriori", "parameters": parameters,
    }
    return {
        **identity, "rule_key": "sha256:" + digest({"key_version": 1, **identity}),
        "snapshot_min_count": snapshot["min_count"],
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "support": support, "confidence": confidence, "lift": lift,
        "leverage": support - (left_count / count) * (right_count / count),
        "conviction": "Infinity" if joint == left_count else (1 - right_count / count) / (1 - confidence),
        "support_count": joint, "transaction_count": count, "antecedent_count": left_count,
        "consequent_count": right_count, "projects": projects, "low_sample_risk": joint < 5,
        "exploratory": snapshot["domain"] is not None,
    }
