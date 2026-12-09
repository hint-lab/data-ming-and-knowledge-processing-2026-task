import json
import sqlite3
import unittest

from algorithms.dependency_graph import build_dependency_graph
from database.migrate_dependencies import DEPENDENCIES_SQL


class DependencyGraphTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT, html_url TEXT);
            INSERT INTO repositories VALUES (1,'org/first','https://github.com/org/first'),
                (2,'org/second',NULL),(3,'org/empty',NULL);
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.executemany("""
            INSERT INTO repo_dependencies(id, repository_id, dependency_name, ecosystem, dependency_scope,
                version_constraint, source_file, source_type, raw_declaration, environment_marker)
            VALUES (?,?,?,'pypi',?,?,?,?,?,?)
        """, [
            (1, 1, "Demo_Pkg", "runtime", ">=2", "requirements-runtime.txt", "requirements", "Demo_Pkg>=2", ""),
            (2, 1, "demo-pkg", "dev", "<1", "requirements-dev.txt", "requirements", "demo-pkg<1", ""),
            (3, 1, "demo-pkg", "optional", ">=2", "pyproject.toml", "pep621.optional.speed", "demo-pkg>=2", ""),
            (4, 1, "legacy", "unknown", None, "", "legacy", "", ""),
            (5, 1, "platform", "runtime", "==1", "pyproject.toml", "pep621.dependencies",
             "platform==1; sys_platform == 'linux'", 'sys_platform == "linux"'),
            (6, 2, "demo-pkg", "runtime", "==3", "pyproject.toml", "pep621.dependencies", "demo-pkg==3", ""),
        ])

    def test_single_project_parallel_edges_and_provenance(self):
        before = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()
        graph = build_dependency_graph(self.db, repository_ids=[1], scenario="development", target_platform="linux")
        data = graph.to_dict()
        self.assertEqual(data["graph_metadata"]["repository_ids"], [1])
        self.assertEqual(data["graph_metadata"]["target_platform"], "linux")
        self.assertEqual({edge["dependency_id"] for edge in data["edges"]}, {1, 2, 3, 4, 5})
        self.assertEqual(len(data["edges"]), 5)
        duplicate_package = graph.direct_dependencies(1, package_name="DEMO_PKG")
        self.assertEqual(len({e["target"] for e in duplicate_package}), 1)
        self.assertEqual([e["version_constraint"] for e in duplicate_package], [">=2", "<1", ">=2"])
        self.assertEqual(graph.declaration(1).raw_declaration, "Demo_Pkg>=2")
        self.assertIsNone(graph.declaration(6))
        conflict, = graph.conflicts(1)
        self.assertEqual(conflict.conflict_declaration_ids, (1, 2))
        self.assertEqual([e["version_analysis_status"] for e in duplicate_package],
                         ["conflict", "conflict", "not_evaluated"])
        self.assertTrue(all(e["in_conflict_core"] for e in duplicate_package[:2]))
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), before)
        self.assertTrue(self.db.in_transaction)

    def test_multiple_projects_have_unique_nodes_and_only_declared_edges(self):
        graph = build_dependency_graph(self.db)
        data = json.loads(json.dumps(graph.to_dict()))
        nodes = {node["id"]: node["type"] for node in data["nodes"]}
        self.assertEqual(len(nodes), len(data["nodes"]))
        self.assertEqual(len(data["edges"]), len(self.db.execute("SELECT id FROM repo_dependencies").fetchall()))
        for edge in data["edges"]:
            self.assertEqual((nodes[edge["source"]], nodes[edge["target"]]), ("repository", "package"))
            self.assertEqual(edge["relation_type"], "project_declared_dependency")
        self.assertEqual([row["full_name"] for row in graph.repositories_using("demo-pkg")],
                         ["org/first", "org/second"])
        self.assertEqual([row["version_constraint"] for row in graph.direct_dependencies(package_name="demo-pkg")],
                         [">=2", "<1", ">=2", "==3"])
        self.assertEqual(graph.dependency_counts(), {
            1: {"declarations": 5, "unique_packages": 3},
            2: {"declarations": 1, "unique_packages": 1},
            3: {"declarations": 0, "unique_packages": 0},
        })

    def test_scope_environment_and_evidence_filters(self):
        def ids(edges):
            return [edge["dependency_id"] for edge in edges]

        linux = build_dependency_graph(self.db, scenario="production", target_platform="linux")
        windows = build_dependency_graph(self.db, scenario="production", target_platform="windows")
        partial = build_dependency_graph(self.db, scenario="production")
        feature = build_dependency_graph(self.db, scenario="optional_feature", selected_optional_group="Speed")
        self.assertEqual(ids(linux.direct_dependencies(1, applicable_only=True)), [1, 5])
        self.assertEqual(ids(windows.direct_dependencies(1, applicable_only=True)), [1])
        self.assertEqual(ids(feature.direct_dependencies(1, scope="optional", applicable_only=True)), [3])
        self.assertEqual(ids(linux.direct_dependencies(scope="dev")), [2])
        self.assertEqual(ids(linux.direct_dependencies(scope="unknown")), [4])
        self.assertEqual(ids(linux.direct_dependencies(scope="unknown", applicable_only=True)), [])
        self.assertEqual(ids(partial.insufficient_evidence(1)), [4, 5])
        self.assertEqual(partial.declaration(5).environment_marker, 'sys_platform == "linux"')
        filtered = windows.to_dict(repository_id=3, applicable_only=True)
        self.assertEqual([node["id"] for node in filtered["nodes"]], ["repository:3"])
        self.assertEqual(filtered["edges"], [])
        self.assertEqual(linux.to_dict()["graph_metadata"]["dataset_version"],
                         feature.to_dict()["graph_metadata"]["dataset_version"])
        with self.assertRaisesRegex(ValueError, "unknown repository"):
            build_dependency_graph(self.db, repository_ids=[99])
