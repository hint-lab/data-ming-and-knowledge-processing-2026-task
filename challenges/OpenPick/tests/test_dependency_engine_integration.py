import json
import sqlite3
import unittest
from dataclasses import replace
from unittest.mock import Mock

from algorithms.dependency_evidence import DependencyType, EvidenceStatus, Package, ResolutionEnvironment
from algorithms.dependency_graph import build_dependency_graph
from database.migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
from services.dependency_parser import extract_dependencies, save_scan
from services.dependency_resolver import (
    BackendResult, DependencyResolver, ParentLink, ResolutionRequest, ResolutionStatus,
)
from services.pypi_metadata import PyPIMetadataClient


def capture(environment, root, topology):
    packages = dict.fromkeys([root, *(node for link in topology for node in link[:2])])
    requirements_by_parent = {}
    links = []
    for index, (parent, child, raw) in enumerate(topology):
        requirements_by_parent.setdefault(parent, []).append(raw)
        links.append(ParentLink(parent, child, raw, f"fixture:trace/{index}"))
    report = {
        "version": "1", "pip_version": "26.0",
        "environment": {"python_full_version": environment.python_version, "sys_platform": environment.sys_platform,
                        "platform_machine": environment.platform_machine,
                        "implementation_name": environment.implementation_name},
        "install": [{"requested": package == root, "metadata": {
            "name": package.name, "version": package.version,
            "requires_dist": requirements_by_parent.get(package, []),
        }} for package in packages],
    }
    return BackendResult(ResolutionStatus.SUCCESS, "26.0", "fixture:pip", json.dumps(report), tuple(links), True)


class DependencyEngineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT);
            INSERT INTO repositories VALUES (1,'fixture/project');
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.execute(SCANS_SQL)
        files = {
            "requirements-runtime.txt": 'Root>=2\nConditional==1; sys_platform == "linux"\nStable>=1,<2\n',
            "requirements-dev.txt": "Root<2\nStable!=1.5\n",
            "requirements.txt": "LegacyScope<1\n",
            "pyproject.toml": '[project]\ndependencies=["Unpinned"]\n'
                              '[project.optional-dependencies]\nfast=["Accelerator>=1"]\n',
        }
        dependencies, report = extract_dependencies(files, files.__getitem__)
        save_scan(self.db, 1, dependencies, report)
        self.before = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()

    def test_a_repository_from_parser_to_graph_and_back_to_sqlite(self):
        graph = build_dependency_graph(self.db, repository_ids=[1], scenario="optional_feature",
                                       selected_optional_group="fast", target_platform="linux")
        self.assertEqual({scope: len(graph.direct_dependencies(1, scope=scope))
                          for scope in ("runtime", "dev", "optional", "unknown")},
                         {"runtime": 4, "dev": 2, "optional": 1, "unknown": 1})
        active = graph.direct_dependencies(1, applicable_only=True)
        self.assertEqual({edge["normalized_package_name"] for edge in active},
                         {"root", "stable", "conditional", "accelerator", "unpinned"})
        for edge in graph.to_dict()["edges"]:
            stored, = [row for row in self.before if row[0] == edge["dependency_id"]]
            declaration = graph.declaration(stored[0])
            self.assertEqual((edge["repository_id"], edge["version_constraint"], edge["source_file"],
                              edge["raw_declaration"]), (stored[1], stored[4], stored[5], stored[9]))
            self.assertEqual(declaration.environment_marker, edge["environment_marker"])
            self.assertEqual(edge["relation_type"], DependencyType.PROJECT)
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), self.before)

    def test_b_stack_uses_only_applicable_constraints_and_links_conflict(self):
        production = build_dependency_graph(self.db, scenario="production", target_platform="windows")
        development = build_dependency_graph(self.db, scenario="development", target_platform="linux")
        self.assertFalse(production.conflicts(1))
        conflict, = development.conflicts(1)
        self.assertEqual(conflict.normalized_package_name, "root")
        self.assertEqual(conflict.reason, "empty_version_intersection")
        self.assertEqual(set(conflict.original_constraints), {">=2", "<2"})
        self.assertEqual(conflict.intersection_result, "<2,>=2")
        edges = development.direct_dependencies(1, package_name="root")
        self.assertEqual({edge["dependency_id"] for edge in edges if edge["in_conflict_core"]},
                         set(conflict.conflict_declaration_ids))
        self.assertTrue(all(edge["version_analysis_status"] == "compatible"
                            for edge in development.direct_dependencies(1, package_name="stable")))
        unpinned, = development.direct_dependencies(1, package_name="unpinned")
        self.assertEqual(unpinned["version_analysis_status"], "unconfirmed")
        conditional, = production.direct_dependencies(1, package_name="conditional")
        self.assertEqual(conditional["version_analysis_status"], "not_evaluated")
        pending, = build_dependency_graph(self.db, scenario="production").direct_dependencies(
            1, package_name="conditional")
        self.assertEqual(pending["applicability_status"], "unconfirmed")
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), self.before)

    def test_c_metadata_and_resolver_keep_versions_paths_and_evidence_separate(self):
        graph = build_dependency_graph(self.db, scenario="production")
        root_edge, = graph.direct_dependencies(1, package_name="root", applicable_only=True)
        dataset = graph.to_dict()["graph_metadata"]["dataset_version"]
        env = ResolutionEnvironment("3.11.8", "linux", "x86_64", "cpython")
        request = ResolutionRequest(1, dataset, env, (root_edge["raw_declaration"],),
                                    dependency_ids=(root_edge["dependency_id"],))
        root, a, b, lib = Package("root", "2"), Package("a", "1"), Package("b", "1"), Package("lib", "1")
        topology = ((root, a, "a"), (root, b, "b"), (a, lib, "lib"), (b, lib, "lib"), (lib, a, "a"))
        backend = Mock(return_value=capture(env, root, topology))
        one = DependencyResolver(backend).resolve(request)
        backend.assert_called_once_with(request)
        lib_two = Package("lib", "2")
        second = DependencyResolver(Mock(return_value=capture(
            env, root, ((root, a, "a"), (a, lib_two, "lib>=2")),
        ))).resolve(replace(request, constraints=("lib>=2",)))
        metadata = PyPIMetadataClient(Mock(return_value=(200, json.dumps({
            "info": {"name": "root", "version": "2", "requires_dist": ["metadata-only"]},
        })))).get("root", "2")
        extended = graph.with_transitive(metadata=[metadata], resolutions=[one, second])
        first_run, second_run = extended.resolution_ids(1)
        paths = extended.dependency_paths(first_run, lib)
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(extended.cycles(first_run)), 1)
        self.assertFalse(extended.cycles(second_run))
        self.assertTrue(all(edge.evidence_locator and edge.evidence_status == EvidenceStatus.VERIFIED
                            for path in paths for edge in path))
        tree = extended.project_tree(first_run)
        self.assertTrue(tree["resolution"].trace_complete)
        self.assertEqual(tree["resolution"].request.dependency_ids, (root_edge["dependency_id"],))
        payload = json.loads(json.dumps(extended.to_dict()))
        self.assertEqual(payload["graph_metadata"]["edge_counts_by_type"],
                         {DependencyType.PROJECT: len(self.before), DependencyType.METADATA: 1,
                          DependencyType.RESOLVED: 7})
        self.assertTrue({"package:pypi:lib@1", "package:pypi:lib@2"} <= {node["id"] for node in payload["nodes"]})
        for edge in payload["edges"]:
            if edge["relation_type"] != DependencyType.PROJECT:
                self.assertIn(edge["evidence_id"], payload["evidence_sources"])
                self.assertIn(edge["context_id"], payload["evidence_contexts"])
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), self.before)

    def test_invalid_external_payload_and_parent_environment(self):
        invalid = PyPIMetadataClient(Mock(return_value=(200, b"{}"))).get("root")
        self.assertEqual((invalid.status, invalid.reason),
                         (EvidenceStatus.FAILED, "invalid_transport_response"))
        env = ResolutionEnvironment("3.11.8", "linux", "x86_64", "cpython")
        request = ResolutionRequest(1, "fixture", env, ("root>=2",))
        root, child = Package("root", "2"), Package("a", "1")
        with_false_marker = capture(env, root, ((root, child, 'a; sys_platform == "win32"'),))
        with_missing_marker = capture(env, root, ((root, child, 'a; extra == "fast"'),))
        backend = Mock(side_effect=[None, with_false_marker, with_missing_marker])
        resolver = DependencyResolver(backend)
        malformed, wrong, partial = [resolver.resolve(request) for _ in range(3)]
        self.assertEqual(malformed.reason, "invalid_backend_result")
        self.assertEqual(wrong.status, ResolutionStatus.FAILED)
        self.assertIn("marker does not apply", wrong.reason)
        self.assertEqual(partial.status, ResolutionStatus.SUCCESS)
        self.assertEqual(partial.evidence_status, EvidenceStatus.UNCONFIRMED)
        self.assertEqual(partial.edges, ())
        self.assertEqual(partial.parent_trace, with_missing_marker.links)

