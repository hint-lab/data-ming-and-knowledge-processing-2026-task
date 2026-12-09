import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from packaging.utils import canonicalize_name
from scipy.sparse import csr_matrix

from database.migrate_dependencies import DB_PATH


DOMAINS = ("Data Analysis", "Data Visualization", "Database", "Machine Learning", "Web Framework")
MODES = ("runtime", "runtime+unknown")


def digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_dataset(conn, include_unknown=False, min_count=1, *, exclude_empty_transactions=True):
    transactions, matrix, report, _ = _build_dataset(
        conn, MODES[bool(include_unknown)], min_count, exclude_empty_transactions, None)
    return transactions, matrix, report


def build_dataset_snapshot(conn, *, mode="runtime", domain=None, min_count=1):
    """Return transactions, matrix, metadata and a JSON-serializable source snapshot."""
    return _build_dataset(conn, mode, min_count, True, domain)


def _build_dataset(conn, mode, min_count, exclude_empty_transactions, domain):
    if mode not in MODES or (domain is not None and domain not in DOMAINS):
        raise ValueError("invalid dataset mode or domain")
    if min_count < 1:
        raise ValueError("min_count must be positive")
    # One statement supplies both the candidate repositories and eligible declarations.
    has_url = any(row[1] == "html_url" for row in conn.execute("PRAGMA table_info(repositories)"))
    url_column = "r.html_url" if has_url else "NULL"
    projects = {}
    transactions = {}
    scopes = ("runtime", "unknown") if mode == "runtime+unknown" else ("runtime",)
    placeholders = ",".join("?" for _ in scopes)
    domain_filter = "" if domain is None else """
        AND EXISTS (SELECT 1 FROM repo_technologies rt JOIN technologies t ON t.id=rt.technology_id
                    WHERE rt.repository_id=r.id AND t.name=?)
    """
    domain_args = () if domain is None else (domain,)
    for repo_id, name, url, dep_id, dependency, scope, source_file in conn.execute(f"""
        WITH eligible AS (
        SELECT d.id, d.repository_id, d.dependency_name, d.dependency_scope, d.source_file
        FROM repo_dependencies d JOIN repositories r ON r.id=d.repository_id
        LEFT JOIN dependency_scans s ON s.repository_id=r.id
        WHERE r.language='Python' AND d.ecosystem='pypi'
          AND d.dependency_scope IN ({placeholders})
          AND (d.source_type != 'legacy' OR s.report IS NULL OR (
             json_extract(s.report, '$.reason') IN ('FETCH_FAILED','PARSE_FAILED','NESTED_MANIFEST')
             AND NOT EXISTS (SELECT 1 FROM repo_dependencies current
                             WHERE current.repository_id=d.repository_id
                               AND current.source_type != 'legacy')))
        )
        SELECT r.id, r.full_name, {url_column}, e.id, e.dependency_name,
               e.dependency_scope, e.source_file
        FROM repositories r LEFT JOIN eligible e ON e.repository_id=r.id
        WHERE r.language='Python' {domain_filter}
        ORDER BY r.full_name, r.id, e.id
        """, (*scopes, *domain_args)):
        if name not in projects:
            projects[name] = {"repository_id": repo_id, "repository_full_name": name,
                              "github_url": url or f"https://github.com/{name}", "declarations": []}
            transactions[name] = set()
        if dep_id is not None:
            canonical = canonicalize_name(dependency)
            transactions[name].add(canonical)
            projects[name]["declarations"].append({
                "dependency_id": dep_id, "original_name": dependency, "canonical_name": canonical,
                "dependency_scope": scope, "source_file": source_file,
            })
    frequencies = Counter(dep for deps in transactions.values() for dep in deps)
    columns = {dep: i for i, dep in enumerate(sorted(
        dep for dep, count in frequencies.items() if count >= min_count))}
    row_indices, col_indices, sizes = [], [], []
    retained_transactions = {}
    for name, deps in transactions.items():
        retained = deps.intersection(columns)
        sizes.append(len(retained))
        if exclude_empty_transactions and not retained:
            continue
        row = len(retained_transactions)
        retained_transactions[name] = retained
        for dep in sorted(retained):
            row_indices.append(row)
            col_indices.append(columns[dep])
    sparse = csr_matrix((np.ones(len(row_indices), dtype=bool), (row_indices, col_indices)),
                        shape=(len(retained_transactions), len(columns)), dtype=bool)
    matrix = pd.DataFrame.sparse.from_spmatrix(sparse, index=list(retained_transactions), columns=list(columns))
    covered = sum(size > 0 for size in sizes)
    report = {"repositories": len(transactions), "covered": covered,
              "valid_transactions": covered, "empty_transactions": len(transactions) - covered,
              "support_denominator": len(retained_transactions),
              "exclude_empty_transactions": exclude_empty_transactions,
              "mode": mode,
              "project_ids_by_transaction": {name: projects[name]["repository_id"] for name in retained_transactions},
              "coverage": covered / len(transactions) if transactions else 0,
              "features": len(columns), "matrix_shape": list(matrix.shape), "occurrences": sparse.nnz,
              "transaction_size_distribution": dict(sorted(Counter(sizes).items())),
              "frequencies_before_filter": dict(sorted(frequencies.items()))}
    snapshot = {
        "format_version": 1, "dataset_mode": mode, "domain": domain,
        "min_count": min_count, "exclude_empty_transactions": exclude_empty_transactions,
        "columns": list(columns), "projects": list(projects.values()),
        "transactions": [
            {"repository_id": projects[name]["repository_id"], "members": sorted(members)}
            for name, members in retained_transactions.items()
        ],
    }
    report["dataset_version"] = snapshot["dataset_version"] = "sha256:" + digest(snapshot)
    return retained_transactions, matrix, report, snapshot


def main():
    from mlxtend.frequent_patterns import apriori

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--include-unknown", action="store_true")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--include-empty-transactions", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.min_count < 1:
        parser.error("--min-count must be positive")
    with closing(sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        _, matrix, report = build_dataset(conn, args.include_unknown, args.min_count,
                                          exclude_empty_transactions=not args.include_empty_transactions)
    if not matrix.empty:
        report["apriori_itemsets_at_support_0.05_max_len_2"] = len(
            apriori(matrix, min_support=0.05, max_len=2, use_colnames=True))
    else:
        report["apriori_itemsets_at_support_0.05_max_len_2"] = 0
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(output)


if __name__ == "__main__":
    main()
