"""Rehearse V4 relations against a newly created SQLite backup."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


SQL_DIR = Path(__file__).resolve().parent
UP = (SQL_DIR / "v4_relations_up.sql").read_text(encoding="utf-8")
DOWN = (SQL_DIR / "v4_relations_down.sql").read_text(encoding="utf-8")
BUSINESS_TABLES = ("technology_identifiers", "technology_relations", "technology_relation_evidence")
LEDGER = "openpick_schema_migrations"
VERSION = "v4_relations_1"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def schema(db):
    return {
        (kind, name): (table, ddl)
        for kind, name, table, ddl in db.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
        )
    }


def digest(rows):
    result = hashlib.sha256()
    for row in rows:
        values = [(type(value).__name__, value.hex() if isinstance(value, bytes) else value)
                  for value in row]
        encoded = json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        result.update(len(encoded).to_bytes(8, "big"))
        result.update(encoded)
    return result.hexdigest()


def table_signature(db, table):
    name = quote(table)
    columns = db.execute(f"PRAGMA table_xinfo({name})").fetchall()
    keys = [column[1] for column in sorted(columns, key=lambda column: column[5]) if column[5]]
    order = ", ".join(map(quote, keys)) if keys else "rowid"
    key_select = ", ".join(map(quote, keys)) if keys else "rowid"
    return {
        "rows": db.execute(f"SELECT count(*) FROM {name}").fetchone()[0],
        "primary_key_sha256": digest(db.execute(f"SELECT {key_select} FROM {name} ORDER BY {order}")),
        "full_rows_sha256": digest(db.execute(f"SELECT * FROM {name} ORDER BY {order}")),
    }


def health(db):
    check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Integrity check failed")
    check(db.execute("PRAGMA foreign_key_check").fetchall() == [], "Foreign key violations")


def run_sql(db, sql):
    try:
        db.executescript(sql)
    except sqlite3.Error:
        db.rollback()
        raise
    check(db.execute("PRAGMA foreign_keys").fetchone() == (1,), "Foreign keys disabled")


def reject(db, expected, sql, values=()):
    try:
        db.execute(sql, values)
    except sqlite3.IntegrityError as exc:
        check(exc.sqlite_errorname == expected, f"Expected {expected}, got {exc.sqlite_errorname}")
    else:
        raise RuntimeError(f"Expected {expected}: {sql}")


def exercise(db):
    a, b, c = [row[0] for row in db.execute("SELECT id FROM technologies ORDER BY id LIMIT 3")]
    repo, dep = db.execute("SELECT repository_id, id FROM repo_dependencies ORDER BY id LIMIT 1").fetchone()
    identifier = """INSERT INTO technology_identifiers
        (technology_id, identifier_type, identifier_value, canonical_key, source, verified)
        VALUES (?, ?, ?, ?, ?, ?)"""
    identifiers = [
        (a, "pypi", "V4_Demo", "v4-demo", "fixture:metadata", 1),
        (a, "pypi", "V4_Demo", "v4-demo", "fixture:docs", 1),
        (a, "github_topic", "v4-demo-topic", "v4-demo-topic", "fixture:topic", 0),
        (b, "pypi", "V4_Demo", "v4-demo", "fixture:candidate-b", 0),
        (c, "pypi", "V4_Demo", "v4-demo", "fixture:candidate-c", 0),
    ]
    db.executemany(identifier, identifiers)
    check(db.execute("""SELECT technology_id, identifier_type, identifier_value, canonical_key,
        source, verified FROM technology_identifiers ORDER BY id""").fetchall() == identifiers,
        "Identifier round trip failed")
    reject(db, "SQLITE_CONSTRAINT_TRIGGER", identifier, (b, "pypi", "v4-demo", "v4-demo", "fixture", 1))
    reject(db, "SQLITE_CONSTRAINT_TRIGGER", "UPDATE technology_identifiers SET verified=1 WHERE technology_id=?", (b,))
    reject(db, "SQLITE_CONSTRAINT_UNIQUE", identifier, identifiers[0])
    reject(db, "SQLITE_CONSTRAINT_FOREIGNKEY", identifier, (-1, "pypi", "no-parent", "no-parent", "fixture", 0))

    edge = """INSERT INTO technology_relations
        (source_technology_id, target_technology_id, relation_type, direction)
        VALUES (?, ?, ?, ?)"""
    edges = [
        (a, b, "hard_dependency", "directed"), (b, a, "hard_dependency", "directed"),
        (a, b, "empirical_association", "directed"),
        (a, b, "compatibility", "undirected"), (b, a, "compatibility", "directed"),
        (a, b, "conflict", "undirected"), (b, a, "conflict", "directed"),
    ]
    ids = [db.execute(edge, item).lastrowid for item in edges]
    hard, _, empirical, *_ = ids
    check(db.execute("""SELECT source_technology_id, target_technology_id, relation_type,
        direction, status FROM technology_relations ORDER BY id""").fetchall()
        == [(*item, "unconfirmed") for item in edges], "Relationship round trip failed")
    reject(db, "SQLITE_CONSTRAINT_UNIQUE", edge, edges[0])
    for item in [(b, a, "conflict", "undirected"), (a, b, "hard_dependency", "undirected"),
                 (a, b, "empirical_association", "undirected"), (a, a, "conflict", "directed"),
                 (a, b, "cooccurrence", "directed")]:
        reject(db, "SQLITE_CONSTRAINT_CHECK", edge, item)
    reject(db, "SQLITE_CONSTRAINT_FOREIGNKEY", edge, (a, -1, "hard_dependency", "directed"))

    evidence = """INSERT INTO technology_relation_evidence
        (relation_id, relation_type, evidence_type, evidence_source, source_reference,
         repository_id, dependency_id, raw_declaration, source_version_constraint,
         version_constraint, environment_condition)
        VALUES (?, 'hard_dependency', ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
    metadata = (hard, "package_metadata", "fixture:wheel", "v4-demo@1", None, None,
                "demo-beta>=2", "==1", ">=2", None)
    manifest = (hard, "repository_manifest", "fixture:manifest", "fixture:commit/pyproject.toml",
                repo, dep, 'demo-beta<4; python_version >= "3.11"', "==1", "<4", 'python_version >= "3.11"')
    db.executemany(evidence, [metadata, manifest])
    check(db.execute("""SELECT evidence_type, evidence_source, source_reference, repository_id,
        dependency_id, raw_declaration, source_version_constraint, version_constraint,
        environment_condition, support, confidence, lift FROM technology_relation_evidence
        WHERE relation_id=? ORDER BY id""", (hard,)).fetchall()
        == [(*item[1:], None, None, None) for item in [metadata, manifest]], "Dependency evidence lost")
    for index, kind in [(3, "compatibility"), (5, "conflict")]:
        db.execute("""INSERT INTO technology_relation_evidence
            (relation_id, relation_type, evidence_type, evidence_source, source_reference, version_constraint)
            VALUES (?, ?, 'official_document', 'fixture:matrix', 'fixture:versions', '>=2')""",
            (ids[index], kind))
    reject(db, "SQLITE_CONSTRAINT_FOREIGNKEY", evidence, (empirical, *metadata[1:]))
    reject(db, "SQLITE_CONSTRAINT_FOREIGNKEY", evidence, (-1, *metadata[1:]))
    reject(db, "SQLITE_CONSTRAINT_CHECK", evidence, (*metadata[:6], None, *metadata[7:]))
    reject(db, "SQLITE_CONSTRAINT_CHECK",
           "UPDATE technology_relation_evidence SET lift=3 WHERE relation_id=?", (hard,))
    reject(db, "SQLITE_CONSTRAINT_FOREIGNKEY", "DELETE FROM technology_relations WHERE id=?", (hard,))

    rule = """INSERT INTO technology_relation_evidence
        (relation_id, relation_type, evidence_type, evidence_source, source_reference,
         algorithm, dataset_version, parameters, antecedent, consequent, transaction_count,
         evidence_count, support, confidence, lift)
        VALUES (?, 'empirical_association', 'apriori', 'fixture:runtime', 'fixture:experiment',
                'apriori', 'fixture:sha256', ?, ?, ?, 20, 7, ?, 0.875, 1.75)"""
    parameters = {"domain": "fixture", "mode": "runtime", "min_support": 0.05, "min_confidence": 0.5}
    left, right = ["demo-alpha", "demo-gamma"], ["demo-beta", "demo-delta"]
    multi = (None, json.dumps(parameters), json.dumps(left), json.dumps(right), 0.35)
    db.execute(rule, multi)
    db.execute(rule, (empirical, multi[1], '["v4-demo"]', '["demo-beta"]', 0.35))
    actual = db.execute("""SELECT relation_id, parameters, antecedent, consequent, transaction_count,
        evidence_count, support, confidence, lift, dataset_version, version_constraint
        FROM technology_relation_evidence WHERE evidence_type='apriori' AND relation_id IS NULL""").fetchone()
    check((actual[0], *(json.loads(value) for value in actual[1:4]), *actual[4:])
          == (None, parameters, left, right, 20, 7, 0.35, 0.875, 1.75, "fixture:sha256", None),
          "Apriori rule round trip failed")
    reject(db, "SQLITE_CONSTRAINT_CHECK", rule, (empirical, *multi[1:]))
    reject(db, "SQLITE_CONSTRAINT_CHECK", rule, (*multi[:-1], 0.2))
    reject(db, "SQLITE_CONSTRAINT_CHECK", rule, (*multi[:-1], None))

    db.execute("SAVEPOINT deletion_probe")
    try:
        db.execute("DELETE FROM repo_dependencies WHERE id=?", (dep,))
        check(db.execute("""SELECT dependency_id, raw_declaration, version_constraint
            FROM technology_relation_evidence WHERE evidence_type='repository_manifest'""").fetchone()
            == (None, manifest[6], "<4"), "Dependency deletion discarded evidence")
        new_repo = db.execute("INSERT INTO repositories(name) VALUES ('V4 rehearsal only')").lastrowid
        db.execute("UPDATE technology_relation_evidence SET repository_id=? WHERE evidence_type='repository_manifest'",
                   (new_repo,))
        db.execute("DELETE FROM repositories WHERE id=?", (new_repo,))
        check(db.execute("""SELECT repository_id, raw_declaration FROM technology_relation_evidence
            WHERE evidence_type='repository_manifest'""").fetchone()
            == (None, manifest[6]), "Repository deletion discarded evidence")
    finally:
        db.execute("ROLLBACK TO deletion_probe")
        db.execute("RELEASE deletion_probe")
    return {"identifiers": len(identifiers), "relations": len(edges), "evidence": 6,
            "apriori": {"antecedent": left, "consequent": right, "parameters": parameters,
                        "transactions": 20, "support_projects": 7, "support": 0.35,
                        "confidence": 0.875, "lift": 1.75, "dataset_version": "fixture:sha256"}}


def rehearse(source, destination, expected_source):
    check(source != destination, "Source and destination must differ")
    check(destination.suffix == ".db", "Destination must use a .db extension")
    source_hash_before = file_hash(source)
    check(source_hash_before == expected_source, "Source SHA-256 does not match preflight")
    result = {"sqlite_version": sqlite3.sqlite_version, "source": str(source),
              "copy": str(destination), "source_before_sha256": source_hash_before, "checkpoints": {}}
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original:
        original.execute("PRAGMA query_only=ON")
        original.execute("BEGIN")
        health(original)
        original_schema = schema(original)
        tables = [name for kind, name in original_schema if kind == "table"]
        baseline = {table: table_signature(original, table) for table in tables}
        for table, count in {"repositories": 149, "technologies": 861, "repo_dependencies": 7996,
                             "repo_technologies": 1495}.items():
            check(baseline[table]["rows"] == count, f"Unexpected source count: {table}")
        check(not set((*BUSINESS_TABLES, LEDGER)).intersection(tables), "Source already has V4 schema")
        with destination.open("xb"):
            pass
        with closing(sqlite3.connect(destination.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as db:
            original.backup(db)
            result["copy_initial_sha256"] = file_hash(destination)
            with closing(sqlite3.connect(":memory:")) as reference:
                for table in ("technologies", "repositories", "repo_dependencies"):
                    reference.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY)")
                run_sql(reference, UP)
                new_schema = {key: obj for key, obj in schema(reference).items()
                              if obj[0] in (*BUSINESS_TABLES, LEDGER)}

            def verify(label, migrated=None):
                expected = original_schema.copy()
                if migrated is not None:
                    expected.update({key: obj for key, obj in new_schema.items()
                                     if migrated or obj[0] == LEDGER})
                    ledger = db.execute(f"SELECT version FROM {LEDGER}").fetchall()
                    check(ledger == ([(VERSION,)] if migrated else []), f"{label}: migration ledger")
                check(schema(db) == expected, f"{label}: schema mismatch")
                for table in tables:
                    check(table_signature(db, table) == baseline[table], f"{label}: {table} changed")
                health(db)
                result["checkpoints"][label] = {"schema_matches": True, "original_tables_match": True,
                                                "integrity_check": "ok", "foreign_key_violations": 0}

            verify("backup")
            run_sql(db, UP)
            verify("up", True)
            check(all(table_signature(db, table)["rows"] == 0 for table in BUSINESS_TABLES),
                  "UP unexpectedly populated V4 tables")
            result["fixture"] = exercise(db)
            verify("fixtures", True)
            v4_rows = {table: table_signature(db, table) for table in (*BUSINESS_TABLES, LEDGER)}
            check(v4_rows[BUSINESS_TABLES[2]]["rows"] == result["fixture"]["evidence"],
                  "Unexpected evidence count")
            run_sql(db, UP)
            verify("repeat_up_with_evidence", True)
            check(v4_rows == {table: table_signature(db, table) for table in (*BUSINESS_TABLES, LEDGER)},
                  "Repeat UP changed V4 records")
            run_sql(db, DOWN)
            verify("down", False)
            run_sql(db, DOWN)
            verify("repeat_down", False)
            run_sql(db, UP)
            verify("reapply", True)
            check(all(table_signature(db, table)["rows"] == 0 for table in BUSINESS_TABLES),
                  "Reapply kept fixture data")
            result["original_tables"] = baseline
            result["v4_schema_objects"] = {
                kind: [name for item_kind, name in new_schema if kind == item_kind]
                for kind in ("table", "index", "trigger")
            }
    result["source_after_sha256"] = file_hash(source)
    check(result["source_after_sha256"] == source_hash_before, "Source SHA-256 changed")
    result["copy_final_sha256"] = file_hash(destination)
    return result


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("copy", type=Path, help="A new file. Existing files are refused.")
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(rehearse(args.source.resolve(), args.copy.resolve(), args.source_sha256.lower()),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
