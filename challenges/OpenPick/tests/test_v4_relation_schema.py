import json
import sqlite3
import unittest
from pathlib import Path

from database.migrate_dependencies import DEPENDENCIES_SQL


SQL_DIR = Path(__file__).resolve().parents[1] / "database"
UP = (SQL_DIR / "v4_relations_up.sql").read_text(encoding="utf-8")
DOWN = (SQL_DIR / "v4_relations_down.sql").read_text(encoding="utf-8")


class RelationSchemaTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE technologies (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
            CREATE TABLE repositories (id INTEGER PRIMARY KEY);
            CREATE TABLE repo_technologies (
                repository_id INTEGER REFERENCES repositories(id),
                technology_id INTEGER REFERENCES technologies(id),
                PRIMARY KEY (repository_id, technology_id)
            );
            INSERT INTO technologies VALUES (1, 'Alpha'), (2, 'Beta'), (3, 'Gamma');
            INSERT INTO repositories VALUES (1);
            INSERT INTO repo_technologies VALUES (1, 1);
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.execute("INSERT INTO repo_dependencies(repository_id, dependency_name) VALUES (1, 'beta')")
        self.original = list(self.db.iterdump())
        self.db.executescript(UP)

    def identifier(self, tech, value, source, verified=0):
        self.db.execute("""
            INSERT INTO technology_identifiers
              (technology_id, identifier_type, identifier_value, canonical_key, source, verified)
            VALUES (?, 'pypi', ?, ?, ?, ?)
        """, (tech, value, value.lower(), source, verified))

    def relation(self, kind="hard_dependency", direction="directed", endpoints=(1, 2)):
        return self.db.execute("""
            INSERT INTO technology_relations
              (source_technology_id, target_technology_id, relation_type, direction)
            VALUES (?, ?, ?, ?)
        """, (*endpoints, kind, direction)).lastrowid

    def rule(self, antecedent, consequent, relation_id=None):
        self.db.execute("""
            INSERT INTO technology_relation_evidence
              (relation_id, relation_type, evidence_type, evidence_source, source_reference,
               algorithm, dataset_version, parameters, antecedent, consequent, transaction_count,
               evidence_count, support, confidence, lift)
            VALUES (?, 'empirical_association', 'apriori', 'runtime', 'experiment:1',
                    'apriori', 'snapshot:abc', '{"min_support":0.1}', ?, ?, 10, 3, 0.3, 0.75, 1.5)
        """, (relation_id, json.dumps(antecedent), json.dumps(consequent)))

    def test_identity_sources_and_verification(self):
        self.identifier(1, "Alpha", "metadata", 1)
        self.identifier(1, "Alpha", "documentation", 1)
        self.identifier(1, "Alpha-Tools", "documentation")
        self.identifier(2, "alpha", "candidate")
        self.assertEqual(self.db.execute("""
            SELECT identifier_value, verified FROM technology_identifiers WHERE technology_id=2
        """).fetchall(), [("alpha", 0)])
        with self.assertRaises(sqlite3.IntegrityError):
            self.identifier(2, "ALPHA", "another source", 1)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE technology_identifiers SET verified=1 WHERE technology_id=2")
        with self.assertRaises(sqlite3.IntegrityError):
            self.identifier(1, "Alpha", "metadata", 1)
        self.assertEqual(self.db.execute("""
            SELECT COUNT(*) FROM technology_identifiers WHERE technology_id=1
        """).fetchone()[0], 3)

    def test_typed_evidence_and_version_snapshot(self):
        hard = self.relation()
        empirical = self.relation("empirical_association")
        self.assertEqual(self.db.execute("SELECT status FROM technology_relations WHERE id=?", (hard,))
                         .fetchone()[0], "unconfirmed")
        for source in ("wheel metadata", "release manifest"):
            self.db.execute("""
                INSERT INTO technology_relation_evidence
                  (relation_id, relation_type, evidence_type, evidence_source, source_reference,
                   dependency_id, raw_declaration, source_version_constraint, version_constraint,
                   environment_condition)
                VALUES (?, 'hard_dependency', 'package_metadata', ?, 'Alpha@1.0', 1,
                        'beta>=2; python_version >= "3.11"', '==1.0', '>=2', 'python_version >= "3.11"')
            """, (hard, source))
        self.rule(["alpha"], ["beta"], empirical)
        with self.assertRaises(sqlite3.IntegrityError):
            self.rule(["alpha"], ["beta"], hard)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE technology_relation_evidence SET lift=2 WHERE relation_id=?", (hard,))
        self.db.execute("DELETE FROM repo_dependencies WHERE id=1")
        self.assertEqual(self.db.execute("""
            SELECT dependency_id, raw_declaration, source_version_constraint, version_constraint,
                   environment_condition, support FROM technology_relation_evidence WHERE relation_id=?
        """, (hard,)).fetchall(), [
            (None, 'beta>=2; python_version >= "3.11"', '==1.0', '>=2', 'python_version >= "3.11"', None)
        ] * 2)

    def test_complete_multi_item_rule(self):
        self.rule(["alpha", "gamma"], ["beta", "delta"])
        row = self.db.execute("""
            SELECT relation_id, antecedent, consequent, evidence_count, transaction_count,
                   dataset_version, parameters FROM technology_relation_evidence
        """).fetchone()
        self.assertEqual(row[:6], (None, '["alpha", "gamma"]', '["beta", "delta"]', 3, 10, "snapshot:abc"))
        self.assertEqual(json.loads(row[6]), {"min_support": 0.1})
        with self.assertRaises(sqlite3.IntegrityError):
            self.rule(["alpha", "gamma"], ["beta"], self.relation("empirical_association"))
        with self.assertRaises(sqlite3.IntegrityError):
            self.rule(["alpha"], ["beta"])

    def test_foreign_keys_and_relation_direction(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.identifier(99, "missing", "fixture")
        with self.assertRaises(sqlite3.IntegrityError):
            self.relation(endpoints=(1, 99))
        self.relation("compatibility", "undirected")
        with self.assertRaises(sqlite3.IntegrityError):
            self.relation("compatibility", "undirected", (2, 1))
        with self.assertRaises(sqlite3.IntegrityError):
            self.relation("compatibility", "undirected")
        with self.assertRaises(sqlite3.IntegrityError):
            self.relation("hard_dependency", "undirected")
        self.relation(endpoints=(2, 1))
        self.relation()

    def test_repeat_and_rollback(self):
        self.identifier(1, "Alpha", "metadata", 1)
        current = list(self.db.iterdump())
        self.db.executescript(UP)
        self.assertEqual(list(self.db.iterdump()), current)
        self.db.executescript(DOWN)
        self.db.executescript(DOWN)
        remaining = [line for line in self.db.iterdump() if "openpick_schema_migrations" not in line]
        self.assertEqual(remaining, self.original)
        self.db.executescript(UP)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_failed_script_can_be_rolled_back(self):
        self.db.executescript(DOWN)
        self.db.execute("CREATE TABLE technology_identifiers(id INTEGER PRIMARY KEY)")
        before = list(self.db.iterdump())
        with self.assertRaises(sqlite3.OperationalError):
            self.db.executescript(UP)
        self.db.rollback()
        self.assertEqual(list(self.db.iterdump()), before)
