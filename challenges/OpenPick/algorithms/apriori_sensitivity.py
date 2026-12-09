"""Run the complete Stage C parameter grid, using Stage B evidence contracts."""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import product
from pathlib import Path

from plotly import graph_objects as go

from algorithms.apriori_mining import (
    SUPPORTS, compare_modes, generate_rules, label, mine_itemsets, rule_key, write_charts,
)
from algorithms.dependency_dataset import DB_PATH, DOMAINS, MODES, build_dataset_snapshot
from services.apriori_evidence import build_rule_evidence


CONFIDENCES = (0.5, 0.6, 0.7)
LENGTHS = (2, 3)
DEFAULT = (0.05, 0.5, 3)
MIN_LIFT = 1.0
EXPLORATORY_DOMAINS = {"Database", "Web Framework"}


def export_rules(handle, snapshot, rules, support, confidence, length):
    for rule in rules:
        evidence = build_rule_evidence(
            snapshot, rule["antecedents"], rule["consequents"], min_support=support,
            min_confidence=confidence, min_lift=MIN_LIFT, max_len=length)
        # Declarations are stored once in the corresponding versioned snapshot.
        evidence["supporting_repository_ids"] = [row["repository_id"] for row in evidence.pop("projects")]
        handle.write(json.dumps(evidence, ensure_ascii=False, allow_nan=False) + "\n")


def run_grid(conn, output):
    output.mkdir(parents=True, exist_ok=True)
    grid, domains, charts = [], [], {}
    domain_chart = go.Figure()
    runtime_transactions = None
    for mode, stem in zip(MODES, ("runtime", "runtime_unknown")):
        transactions, matrix, metadata, snapshot = build_dataset_snapshot(conn, mode=mode)
        if mode == "runtime":
            runtime_transactions = transactions
        (output / f"{stem}_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        all_itemsets = mine_itemsets(matrix, min(SUPPORTS), max(LENGTHS))
        sizes = all_itemsets["itemsets"].map(len)
        denominator = metadata["support_denominator"]
        sweep = {}
        with (output / f"{stem}_association_rules.jsonl").open("w", encoding="utf-8") as handle:
            for support, length in product(SUPPORTS, LENGTHS):
                itemsets = all_itemsets[(all_itemsets["support"] >= support) & (sizes <= length)]
                rules = generate_rules(itemsets, denominator, min(CONFIDENCES), MIN_LIFT)
                if length == max(LENGTHS):
                    sweep[f"{support:.2f}"] = len(itemsets)
                for confidence in CONFIDENCES:
                    retained = [rule for rule in rules if rule["confidence"] >= confidence]
                    export_rules(handle, snapshot, retained, support, confidence, length)
                    grid.append({
                        "dataset_mode": mode, "dataset_version": snapshot["dataset_version"],
                        "valid_transactions": denominator, "min_support": support,
                        "min_confidence": confidence, "min_lift": MIN_LIFT, "max_len": length,
                        "minimum_support_projects": math.ceil(support * denominator),
                        "frequent_itemsets": len(itemsets), "rules": len(retained),
                        "low_sample_rules": sum(rule["low_sample_risk"] for rule in retained),
                        "high_lift_rules": sum(rule["lift"] >= 2 for rule in retained),
                    })
                    if (support, confidence, length) == DEFAULT:
                        combinations = [(" + ".join(sorted(items)), int(round(freq * denominator)))
                                        for freq, items in itemsets.itertuples(index=False, name=None)
                                        if len(items) > 1]
                        charts[stem] = {"rules": retained, "top_combinations": combinations[:20]}
        charts[stem]["support_sweep"] = sweep

    with (output / "domain_association_rules.jsonl").open("w", encoding="utf-8") as handle:
        for mode, stem in zip(MODES, ("runtime", "runtime_unknown")):
            for domain in DOMAINS:
                _, matrix, metadata, snapshot = build_dataset_snapshot(conn, mode=mode, domain=domain)
                n = metadata["valid_transactions"]
                enabled = domain in EXPLORATORY_DOMAINS and n >= 20
                support = max(DEFAULT[0], 5 / n) if enabled else None
                rules = []
                if enabled:
                    itemsets = mine_itemsets(matrix, support, DEFAULT[2])
                    rules = generate_rules(itemsets, n, DEFAULT[1], MIN_LIFT)
                    export_rules(handle, snapshot, rules, support, DEFAULT[1], DEFAULT[2])
                    suffix = domain.lower().replace(" ", "_")
                    (output / f"{stem}_{suffix}_snapshot.json").write_text(
                        json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
                    top = sorted(rules, key=lambda r: (-r["project_count"], -r["lift"], rule_key(r)))[:8]
                    domain_chart.add_bar(name=f"{domain} · {mode}", x=[label(rule) for rule in top],
                                         y=[rule["project_count"] for rule in top])
                domains.append({"dataset_mode": mode, "domain": domain, "valid_transactions": n,
                                "dataset_version": snapshot["dataset_version"], "exploratory": True,
                                "enabled": enabled, "min_support": support, "rules": len(rules),
                                "recommendation_scope": "global_runtime"})

    comparison = compare_modes(charts, runtime_transactions)
    default_summary = {}
    for stem, result in charts.items():
        rules = result["rules"]
        candidates = sorted(
            (r for r in rules if len(r["consequents"]) == 1 and r["project_count"] >= 5
             and r["confidence"] >= 0.7 and r["lift"] >= 2),
            key=lambda r: (-r["project_count"], -r["lift"], rule_key(r)))
        default_summary[stem] = {
            "support_count_histogram": dict(sorted(Counter(r["project_count"] for r in rules).items())),
            "confidence_one": sum(r["confidence"] == 1 for r in rules),
            "confidence_one_lift_below_two": sum(r["confidence"] == 1 and r["lift"] < 2 for r in rules),
            "candidate_count": len(candidates), "candidate_examples": candidates[:10],
            "confidence_one_lowest_lift": min(
                (r for r in rules if r["confidence"] == 1), key=lambda r: r["lift"], default=None),
        }
    payload = {"grid": grid, "domains": domains, "default_quality": default_summary,
               "default_mode_comparison": {
                   "shared": len(comparison["shared"]), "runtime_only": len(comparison["runtime_only"]),
                   "runtime_unknown_only": len(comparison["runtime_unknown_only"]),
                   "unknown_only_with_scope_dependent_evidence":
                       comparison["unknown_only_with_scope_dependent_evidence"],
               }}
    (output / "apriori_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str).replace(
            '"conviction": Infinity', '"conviction": "Infinity"'), encoding="utf-8")
    with (output / "parameter_grid.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    write_charts(charts, output)
    domain_chart.update_layout(title="领域探索规则与共同出现项目数", xaxis={"automargin": True})
    domain_chart.write_html(output / "domain_combinations.html", include_plotlyjs="plotly.min.js")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--output", type=Path, default=DB_PATH.parent / "apriori_v4" / "stage_c")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        run_grid(conn, args.output)


if __name__ == "__main__":
    main()
