"""Transactional Apriori writes for independent Stage B test databases."""

import json
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from algorithms.dependency_dataset import DB_PATH, build_dataset_snapshot
from services.apriori_evidence import build_rule_evidence
from services.technology_identity import resolve_pypi


@contextmanager
def _write_transaction(conn):
    main = next(path for _, name, path in conn.execute("PRAGMA database_list") if name == "main")
    if main and DB_PATH.exists() and Path(main).samefile(DB_PATH):
        raise ValueError("Stage B writes require an independent database")
    if conn.in_transaction:
        raise ValueError("writer must own the transaction")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _validate(conn, evidence):
    params = evidence["parameters"]
    _, _, _, snapshot = build_dataset_snapshot(
        conn, mode=params["dataset_mode"], domain=params["domain"],
        min_count=evidence["snapshot_min_count"])
    generated = datetime.fromisoformat(evidence["generated_at"])
    if generated.utcoffset() != timedelta(0):
        raise ValueError("generated_at must be UTC")
    expected = build_rule_evidence(
        snapshot, evidence["antecedents"], evidence["consequents"],
        generated_at=evidence["generated_at"], **{
            key: params[key] for key in ("min_support", "min_confidence", "min_lift", "max_len")
        })
    # Canonical JSON comparison also distinguishes booleans from integer counts.
    if _json(expected) != _json(evidence):
        raise ValueError("evidence differs from recomputed dataset, projects or statistics")
    matches = resolve_pypi(conn, snapshot)
    ids = {}
    for name in expected["antecedents"] + expected["consequents"]:
        match = matches[name]
        if match["status"] != "matched":
            raise ValueError(f"technology identity is {match['status']}: {name}")
        ids[name] = match["technology_ids"][0]
    if len(ids) != len(set(ids.values())):
        raise ValueError("multiple rule members resolve to the same entity")
    return ids


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_apriori_evidence(conn, evidence):
    """Validate against the target database and return the new evidence ID."""
    with _write_transaction(conn):
        ids = _validate(conn, evidence)
        if conn.execute("""
            SELECT 1 FROM technology_relation_evidence
            WHERE evidence_type='apriori' AND dataset_version=?
              AND json_extract(details, '$.rule_key')=?
        """, (evidence["dataset_version"], evidence["rule_key"])).fetchone():
            raise ValueError("duplicate Apriori evidence")
        left, right = evidence["antecedents"], evidence["consequents"]
        relation_id = None
        if len(left) == len(right) == 1:
            endpoints = (ids[left[0]], ids[right[0]])
            conn.execute("""
                INSERT INTO technology_relations
                    (source_technology_id,target_technology_id,relation_type,direction)
                VALUES (?,?,'empirical_association','directed')
                ON CONFLICT(source_technology_id,target_technology_id,relation_type,direction) DO NOTHING
            """, endpoints)
            relation_id = conn.execute("""
                SELECT id FROM technology_relations WHERE source_technology_id=?
                  AND target_technology_id=? AND relation_type='empirical_association'
                  AND direction='directed'
            """, endpoints).fetchone()[0]
        details = {**evidence, "technology_ids": ids}
        return conn.execute("""
            INSERT INTO technology_relation_evidence
              (relation_id,relation_type,evidence_type,evidence_source,source_reference,
               algorithm,dataset_version,parameters,antecedent,consequent,transaction_count,
               evidence_count,support,confidence,lift,details)
            VALUES (?,'empirical_association','apriori',?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (relation_id, evidence["parameters"]["dataset_mode"], evidence["dataset_version"],
              evidence["algorithm"], evidence["dataset_version"], _json(evidence["parameters"]),
              _json(left), _json(right), evidence["transaction_count"], evidence["support_count"],
              evidence["support"], evidence["confidence"], evidence["lift"], _json(details))).lastrowid


def confirm_relation(conn, relation_id):
    """Confirm a binary empirical association backed by current global Runtime evidence."""
    with _write_transaction(conn):
        relation = conn.execute("""
            SELECT source_technology_id,target_technology_id FROM technology_relations
            WHERE id=? AND status='unconfirmed' AND relation_type='empirical_association'
              AND direction='directed'
        """, (relation_id,)).fetchone()
        if relation is None:
            raise ValueError("relation is not eligible for Apriori confirmation")
        rows = conn.execute("""
            SELECT details,antecedent,consequent,dataset_version,parameters,evidence_count,
                   transaction_count,support,confidence,lift,algorithm,evidence_source,source_reference
            FROM technology_relation_evidence WHERE relation_id=? AND evidence_type='apriori'
              AND relation_type='empirical_association'
        """, (relation_id,))
        for details, *stored in rows:
            try:
                evidence = json.loads(details)
                saved_ids = evidence.pop("technology_ids")
                params = evidence["parameters"]
                left, right = evidence["antecedents"], evidence["consequents"]
                if (params["dataset_mode"] != "runtime" or params["domain"] is not None
                        or len(left) != 1 or len(right) != 1):
                    continue
                declared = [left, right, evidence["dataset_version"], params,
                            evidence["support_count"], evidence["transaction_count"],
                            evidence["support"], evidence["confidence"], evidence["lift"],
                            evidence["algorithm"], params["dataset_mode"], evidence["dataset_version"]]
                if [json.loads(stored[0]), json.loads(stored[1]), stored[2],
                        json.loads(stored[3]), *stored[4:]] != declared:
                    continue
                ids = _validate(conn, evidence)
                if saved_ids == ids and (ids[left[0]], ids[right[0]]) == relation:
                    conn.execute("""UPDATE technology_relations SET status='confirmed',
                        updated_at=CURRENT_TIMESTAMP WHERE id=?""", (relation_id,))
                    return
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        raise ValueError("confirmed relation requires qualifying global Runtime evidence")
