import json
import sqlite3
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from algorithms.apriori_sensitivity import run_grid
from algorithms.dependency_dataset import DB_PATH, build_dataset, build_dataset_snapshot
from database.migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
from services.apriori_evidence import build_rule_evidence
from services.relation_writer import confirm_relation, write_apriori_evidence
from services.technology_identity import resolve_pypi


class AprioriEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT, language TEXT, html_url TEXT);
            CREATE TABLE technologies(id INTEGER PRIMARY KEY, name TEXT);
            INSERT INTO repositories VALUES
              (1,'org/one','Python','https://github.com/org/one'),(2,'org/two','Python',NULL),
              (3,'org/three','Python',NULL),(4,'org/four','Python',NULL);
            INSERT INTO technologies VALUES (1,'alpha'),(2,'beta'),(3,'gamma'),(4,'delta');
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.execute(SCANS_SQL)
        for repo, members, scope in [(1, ("Alpha", "beta", "gamma", "delta"), "runtime"),
                                     (2, ("alpha", "beta"), "runtime"),
                                     (3, ("gamma", "delta"), "runtime"),
                                     (4, ("gamma", "delta"), "unknown")]:
            self.db.executemany("""
                INSERT INTO repo_dependencies(repository_id,dependency_name,ecosystem,
                    dependency_scope,source_type,source_file)
                VALUES (?,?,'pypi',?,'manifest','pyproject.toml')
            """, [(repo, name, scope) for name in members])
        migration = Path(__file__).resolve().parents[1] / "database" / "v4_relations_up.sql"
        self.db.executescript(migration.read_text(encoding="utf-8"))
        self.snapshot = build_dataset_snapshot(self.db)[3]

    def verify(self, verified=1, identifier_type="pypi"):
        self.db.execute("""
            INSERT INTO technology_identifiers
                (technology_id,identifier_type,identifier_value,canonical_key,source,verified)
            SELECT id,?,name,name,'fixture',? FROM technologies
        """, (identifier_type, verified))

    def multi(self, **params):
        return build_rule_evidence(self.snapshot, ["alpha", "beta"], ["gamma", "delta"],
                                   max_len=4, min_lift=0, **params)

    def test_modes_share_selection(self):
        for mode, unknown, expected in [("runtime", False, 3), ("runtime+unknown", True, 4)]:
            with self.subTest(mode=mode):
                transactions, matrix, metadata, snapshot = build_dataset_snapshot(self.db, mode=mode)
                old_transactions, old_matrix, old_metadata = build_dataset(self.db, unknown)
                self.assertEqual(transactions, old_transactions)
                self.assertTrue(matrix.equals(old_matrix))
                self.assertEqual(metadata, old_metadata)
                self.assertEqual(len(snapshot["transactions"]), expected)
                self.assertEqual(len(matrix), expected)
        self.assertNotEqual(self.snapshot["dataset_version"],
                            build_dataset_snapshot(self.db, mode="runtime+unknown")[3]["dataset_version"])

    def test_metrics_and_project_evidence(self):
        evidence = self.multi()
        self.assertEqual(evidence["support_count"], 1)
        self.assertEqual(evidence["transaction_count"], 3)
        self.assertAlmostEqual(evidence["support"], 1 / 3)
        self.assertEqual(evidence["confidence"], 0.5)
        self.assertAlmostEqual(evidence["lift"], 0.75)
        project, = evidence["projects"]
        self.assertEqual(project["repository_full_name"], "org/one")
        self.assertEqual(project["github_url"], "https://github.com/org/one")
        self.assertEqual(project["dependency_ids"], [1, 2, 3, 4])
        self.assertEqual(project["declarations"][0], {
            "dependency_id": 1, "original_name": "Alpha", "canonical_name": "alpha",
            "source_file": "pyproject.toml", "dependency_scope": "runtime",
        })

    def test_complete_rule_and_duplicate(self):
        self.verify()
        evidence = self.multi()
        evidence_id = write_apriori_evidence(self.db, evidence)
        row = self.db.execute("""
            SELECT relation_id, antecedent, consequent, details FROM technology_relation_evidence
            WHERE id=?
        """, (evidence_id,)).fetchone()
        self.assertIsNone(row[0])
        self.assertEqual(json.loads(row[1]), ["alpha", "beta"])
        self.assertEqual(json.loads(row[2]), ["delta", "gamma"])
        self.assertEqual(json.loads(row[3])["projects"], evidence["projects"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM technology_relations").fetchone()[0], 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write_apriori_evidence(self.db, self.multi())
        self.assertNotEqual(evidence_id, write_apriori_evidence(self.db, self.multi(min_support=0.1)))

    def test_rule_key_order_parameter_and_direction(self):
        key = self.multi()["rule_key"]
        reordered = build_rule_evidence(self.snapshot, ["beta", "Alpha"], ["delta", "gamma"],
                                        max_len=4, min_lift=0)
        reverse = build_rule_evidence(self.snapshot, ["gamma", "delta"], ["alpha", "beta"],
                                      max_len=4, min_lift=0)
        self.assertEqual(key, reordered["rule_key"])
        self.assertNotEqual(key, reverse["rule_key"])
        self.assertNotEqual(key, self.multi(min_support=0.1)["rule_key"])

    def test_verified_pypi_only(self):
        self.verify(0)
        self.verify(1, "github_topic")
        self.assertEqual(resolve_pypi(self.db, self.snapshot)["alpha"]["status"], "unmatched")
        with self.assertRaisesRegex(ValueError, "unmatched"):
            write_apriori_evidence(self.db, self.multi())
        self.db.execute("UPDATE technology_identifiers SET verified=1 WHERE identifier_type='pypi'")
        match = resolve_pypi(self.db, self.snapshot)["alpha"]
        self.assertEqual(match["status"], "matched")
        self.assertEqual(match["original_names"], ["Alpha", "alpha"])
        self.assertEqual(match["technology_ids"], [1])

    def test_reject_bad_statistics_and_members(self):
        self.verify()
        for field, bad in (("support_count", 4), ("support", 1.1), ("confidence", 0.6), ("lift", 3)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                write_apriori_evidence(self.db, {**self.multi(), field: bad})
        for left, right in ((["alpha"], ["Alpha"]), (["alpha", "Alpha"], ["beta"]), ([], ["beta"])):
            with self.subTest(left=left), self.assertRaises(ValueError):
                build_rule_evidence(self.snapshot, left, right)

    def test_dependency_belongs_to_supporting_repository(self):
        self.verify()
        fake = deepcopy(self.multi())
        fake["projects"][0]["declarations"][0]["dependency_id"] = 5
        fake["projects"][0]["dependency_ids"][0] = 5
        with self.assertRaisesRegex(ValueError, "recomputed"):
            write_apriori_evidence(self.db, fake)

    def test_confirmation_and_rollback(self):
        self.verify()
        self.db.execute("""
            INSERT INTO technology_relations
              (source_technology_id,target_technology_id,relation_type,direction)
            VALUES (1,2,'empirical_association','directed')
        """)
        with self.assertRaisesRegex(ValueError, "qualifying"):
            confirm_relation(self.db, 1)
        binary = build_rule_evidence(self.snapshot, ["beta"], ["alpha"])
        self.db.execute("""
            CREATE TRIGGER fail_evidence BEFORE INSERT ON technology_relation_evidence
            BEGIN SELECT RAISE(ABORT,'fixture failure'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            write_apriori_evidence(self.db, binary)
        self.assertEqual(self.db.execute("SELECT count(*) FROM technology_relations").fetchone()[0], 1)
        self.assertFalse(self.db.in_transaction)
        self.db.execute("DROP TRIGGER fail_evidence")
        original = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()
        write_apriori_evidence(self.db, binary)
        self.db.execute("UPDATE technology_relation_evidence SET confidence=0.8")
        with self.assertRaisesRegex(ValueError, "qualifying"):
            confirm_relation(self.db, 2)
        self.db.execute("UPDATE technology_relation_evidence SET confidence=1")
        confirm_relation(self.db, 2)
        self.assertEqual(self.db.execute("SELECT status FROM technology_relations WHERE id=2").fetchone()[0],
                         "confirmed")
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), original)

    def test_parameter_grid_preserves_complete_rules_and_provenance(self):
        self.db.execute("CREATE TABLE repo_technologies(repository_id INTEGER, technology_id INTEGER)")
        with TemporaryDirectory() as directory, patch("algorithms.apriori_sensitivity.write_charts"):
            output = Path(directory)
            run_grid(self.db, output)
            result = json.loads((output / "apriori_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["grid"]), 48)
            self.assertEqual(len(result["domains"]), 10)
            self.assertFalse(any(domain["enabled"] for domain in result["domains"]))
            records = [json.loads(line) for line in
                       (output / "runtime_association_rules.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), sum(row["rules"] for row in result["grid"]
                                               if row["dataset_mode"] == "runtime"))
            self.assertEqual(len(records), len({record["rule_key"] for record in records}))
            rule = next(record for record in records if record["antecedents"] == ["alpha"]
                        and record["consequents"] == ["beta"])
            self.assertEqual(rule["supporting_repository_ids"], [1, 2])
            self.assertEqual(rule["support_count"], 2)
            self.assertEqual(rule["dataset_version"], self.snapshot["dataset_version"])

    def test_formal_database_is_read_only(self):
        with sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True) as db:
            self.addCleanup(db.close)
            with self.assertRaisesRegex(ValueError, "independent"):
                write_apriori_evidence(db, self.multi())
            self.assertEqual([len(build_dataset_snapshot(db, mode=mode)[1])
                              for mode in ("runtime", "runtime+unknown")], [81, 116])
