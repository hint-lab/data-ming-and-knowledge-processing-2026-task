import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone

from database.migrate_dependencies import DB_PATH

SCOPES = ("runtime", "dev", "optional", "unknown")


def quality_report(conn):
    conn.execute("SAVEPOINT quality_snapshot")
    try:
        return _quality_report(conn)
    finally:
        conn.execute("RELEASE quality_snapshot")


def _quality_report(conn):
    generated_at = datetime.now(timezone.utc).isoformat()
    database_projects, database_dependencies = conn.execute("""
        SELECT (SELECT count(*) FROM repositories),
               (SELECT count(*) FROM repo_dependencies)
    """).fetchone()
    projects = []
    totals = Counter({scope: 0 for scope in SCOPES})
    historical_missing = Counter()
    v3_totals = totals.copy()
    scan_outcomes = Counter()
    for repo_id, name, scan in conn.execute("""SELECT r.id, r.full_name, s.report
        FROM repositories r LEFT JOIN dependency_scans s ON s.repository_id=r.id
        WHERE r.language='Python' ORDER BY r.full_name"""):
        rows = conn.execute("""SELECT dependency_name, dependency_scope, source_file, source_type
            FROM repo_dependencies WHERE repository_id=?""", (repo_id,)).fetchall()
        legacy_missing = not any(row[3] == "legacy" for row in rows)
        scan = json.loads(scan) if scan else {"files": [], "issues": [], "reason": "OTHER"}
        outcome = scan["reason"] or ("PARTIAL" if scan["issues"] else "RESOLVED")
        scan_outcomes[outcome] += 1
        if legacy_missing:
            historical_missing[outcome] += 1
        counts = Counter({scope: 0 for scope in SCOPES})
        counts.update(row[1] for row in rows)
        totals.update(counts)
        effective = [row for row in rows if row[3] != "legacy"]
        current_counts = Counter({scope: 0 for scope in SCOPES})
        current_counts.update(row[1] for row in effective)
        v3_totals.update(current_counts)
        basis = "v3"
        if not effective and rows and scan["reason"] in {"OTHER", "FETCH_FAILED", "NESTED_MANIFEST", "PARSE_FAILED"}:
            effective = rows
            basis = "legacy_fallback"
        packages = Counter(row[0] for row in effective)
        count = len(packages)
        projects.append({
            "repository": name, "parsed_file_count": len(scan["files"]),
            "files": scan["files"], "recorded_sources": sorted({row[2] for row in rows if row[2]}),
            "scope_counts": dict(counts), "v3_scope_counts": dict(current_counts),
            "unique_packages": count, "unique_package_count_basis": basis,
            "warning": "REVIEW" if count > 100 else "WARNING" if count > 50 else None,
            "repeated_packages": {name: n for name, n in sorted(packages.items()) if n > 1},
            "failure_count": sum(i["reason"] in {"PARSE_FAILED", "FETCH_FAILED"} for i in scan["issues"]),
            "reason": scan["reason"], "outcome": outcome, "issues": scan["issues"], "skipped": scan.get("skipped", []),
        })
    return {"generated_at": generated_at, "database_project_count": database_projects,
            "database_dependency_count": database_dependencies,
            "reported_project_count": len(projects), "reported_dependency_count": sum(totals.values()),
            "scope_totals": dict(totals), "v3_scope_totals": dict(v3_totals), "historically_missing": dict(historical_missing), "scan_outcomes": dict(scan_outcomes),
            "projects": projects}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-to", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        report = quality_report(conn)
    if args.compare_to:
        previous = json.loads(args.compare_to.read_text(encoding="utf-8"))
        old_projects = {project["repository"]: project["scope_counts"] for project in previous["projects"]}
        report["comparison"] = {
            "baseline_scope_totals": previous["scope_totals"],
            "scope_deltas": {scope: count - previous["scope_totals"].get(scope, 0)
                             for scope, count in report["scope_totals"].items()},
            "changed_projects": [
                {"repository": project["repository"],
                 "before": old_projects.get(project["repository"]), "after": project["scope_counts"]}
                for project in report["projects"]
                if old_projects.get(project["repository"]) != project["scope_counts"]
            ],
        }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(output)


if __name__ == "__main__":
    main()
