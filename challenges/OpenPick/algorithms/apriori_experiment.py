"""Run the Stage B evidence experiment against a read-only database snapshot."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from algorithms.apriori_mining import generate_rules, mine_itemsets
from algorithms.dependency_dataset import DB_PATH, DOMAINS, MODES, build_dataset_snapshot
from services.apriori_evidence import build_rule_evidence
from services.technology_identity import resolve_pypi


def run_experiment(conn, output, **parameters):
    summary = []
    review = []
    output.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for domain in (None, *DOMAINS):
            _, matrix, metadata, snapshot = build_dataset_snapshot(conn, mode=mode, domain=domain)
            enabled = domain is None or (
                domain in {"Database", "Web Framework"} and metadata["valid_transactions"] >= 20)
            stem = mode.replace("+", "_") + ("_" + domain.lower().replace(" ", "_") if domain else "")
            effective = dict(parameters)
            if enabled and domain is not None:
                # Singleton observations at 5% create many incidental domain combinations.
                effective["min_support"] = max(parameters["min_support"], 5 / len(matrix))
            matches = resolve_pypi(conn, snapshot)
            mapping_counts = Counter(match["status"] for match in matches.values())
            summary.append({
                "dataset_mode": mode, "domain": domain, "exploratory": domain is not None,
                "recommendation_scope": "global_runtime", "mining_enabled": enabled,
                "valid_transactions": metadata["valid_transactions"], "rule_count": 0,
                "dataset_version": snapshot["dataset_version"], "parameters": effective,
                "identity_counts": {status: mapping_counts[status]
                                    for status in ("matched", "unmatched", "ambiguous")},
            })
            for match in matches.values():
                if match["status"] != "matched":
                    review.append({**match, "dataset_version": snapshot["dataset_version"]})
            (output / f"{stem}_snapshot.json").write_text(
                json.dumps(snapshot, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            with (output / f"{stem}_evidence.jsonl").open("w", encoding="utf-8") as handle:
                if not enabled:
                    continue
                itemsets = mine_itemsets(matrix, effective["min_support"], effective["max_len"])
                rules = generate_rules(itemsets, len(matrix), effective["min_confidence"],
                                       effective["min_lift"])
                for rule in rules:
                    evidence = build_rule_evidence(
                        snapshot, rule["antecedents"], rule["consequents"], **effective)
                    handle.write(json.dumps(evidence, ensure_ascii=False, allow_nan=False) + "\n")
                summary[-1]["rule_count"] = len(rules)

    for name, payload in (
        ("technology_mapping_pending.json", review),
        ("experiment_summary.json", {"parameters": parameters, "datasets": summary}),
    ):
        (output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--output", type=Path, default=DB_PATH.parent / "apriori_v4")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        run_experiment(conn, args.output, min_support=0.05, min_confidence=0.5,
                       min_lift=1.0, max_len=3)


if __name__ == "__main__":
    main()
