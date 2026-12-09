import json
import sqlite3
import unittest
from dataclasses import replace
from unittest.mock import Mock

from algorithms.dependency_evidence import DependencyType, EvidenceStatus, Package, ResolutionEnvironment
from algorithms.dependency_graph import build_dependency_graph
from database.migrate_dependencies import DEPENDENCIES_SQL
from services.dependency_resolver import (
    BackendResult, DependencyResolver, ParentLink, ResolutionRequest, ResolutionStatus,
)
from services.pypi_metadata import PyPIMetadataClient


class PyPIMetadataTests(unittest.TestCase):
    def test_release_metadata_and_cache_keep_versions_independent(self):
        requirement = 'NumPy>=1.25; python_version < "3.12"'
        payload = {
            "info": {"name": "Example_Pkg", "version": "1.0", "requires_dist": [requirement],
                     "requires_python": ">=3.10"},
            "releases": {"1.0": [], "2.0": []},
            "urls": [{"filename": "example.whl", "upload_time_iso_8601": "2026-01-01T00:00:00Z",
                      "digests": {"sha256": "fixture"}, "yanked": False}],
        }
        first = json.dumps(payload)
        second = json.dumps({**payload, "info": {**payload["info"], "version": "2.0", "requires_dist": []}})
        transport = Mock(side_effect=[(200, first), (200, second), (200, second)])
        client = PyPIMetadataClient(transport)
        one = client.get("Example_Pkg", "1.0")
        two = client.get("example-pkg", "2.0")
        self.assertIs(one, client.get("example-pkg", "1.0"))
        self.assertEqual(client.get("example-pkg").package, two.package)
        self.assertEqual(transport.call_args_list[0].args, ("https://pypi.org/pypi/example-pkg/1.0/json",))
        self.assertEqual(transport.call_args_list[-1].args, ("https://pypi.org/pypi/example-pkg/json",))
        self.assertEqual(transport.call_count, 3)
        self.assertNotEqual(one.package.node_id, two.package.node_id)
        self.assertEqual(one.requires_dist, (requirement,))
        self.assertEqual(one.requires_python, ">=3.10")
        self.assertEqual(one.releases, ("1.0", "2.0"))
        self.assertEqual(one.release_files[0].sha256, "fixture")
        self.assertEqual(one.snapshot.raw_response, first)
        edge, = one.edges
        self.assertEqual(edge.raw_requirement, requirement)
        self.assertEqual(edge.environment_marker, 'python_version < "3.12"')
        self.assertEqual(edge.target_package, Package("numpy"))
        self.assertEqual(edge.dependency_type, DependencyType.METADATA)
        self.assertEqual(two.edges, ())

    def test_missing_invalid_network_and_not_found_are_explicit(self):
        transport = Mock(side_effect=[
            TimeoutError(), (404, "{}"), (200, "{"),
            (200, '{"info":{"name":"example","version":"1"}}'),
            (200, '{"info":{"name":"invalid-entry","version":"1","requires_dist":["?","valid>=1"]}}'),
            (200, '{"info":{"name":"different","version":"1","requires_dist":[]}}'),
        ])
        client = PyPIMetadataClient(transport)
        for reason in ("network_error", "package_or_release_not_found", "invalid_json"):
            result = client.get("example")
            self.assertEqual((result.status, result.reason), (EvidenceStatus.FAILED, reason))
        missing = client.get("example")
        self.assertEqual((missing.status, missing.requires_dist), (EvidenceStatus.UNCONFIRMED, None))
        partial = client.get("invalid-entry")
        self.assertEqual(partial.requires_dist, ("?", "valid>=1"))
        self.assertEqual(partial.status, EvidenceStatus.UNCONFIRMED)
        self.assertEqual(len(partial.edges), 1)
        self.assertEqual(client.get("wrong").reason, "unexpected_release_identity")


class ResolvedGraphTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT);
            INSERT INTO repositories VALUES (1,'test/sample'), (2,'test/other');
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.execute("""
            INSERT INTO repo_dependencies(repository_id,dependency_name,ecosystem,dependency_scope,
                version_constraint,source_type,source_file,raw_declaration)
            VALUES (1,'root','pypi','runtime','>=1','requirements','requirements-runtime.txt','root>=1')
        """)
        self.graph = build_dependency_graph(self.db)
        version = self.graph.to_dict()["graph_metadata"]["dataset_version"]
        self.request = ResolutionRequest(1, version, ResolutionEnvironment("3.11.8", "linux", "x86_64", "cpython"),
                                         ("root>=1",), dependency_ids=(1,))

    def capture(self, request, numpy_version="1.26.4", with_trace=True):
        root, a, b, numpy, leaf = (Package("root", "1"), Package("a", "1"), Package("b", "1"),
                                  Package("numpy", numpy_version), Package("leaf", "1"))
        topology = [(root, a), (root, b), (a, numpy), (b, numpy), (numpy, leaf), (leaf, a)]
        links = tuple(ParentLink(parent, child, child.name, f"fixture:trace/{index}")
                      for index, (parent, child) in enumerate(topology))
        env = request.environment
        report = {
            "version": "1", "pip_version": "26.0",
            "environment": {"python_full_version": env.python_version, "sys_platform": env.sys_platform,
                            "platform_machine": env.platform_machine, "implementation_name": env.implementation_name},
            "install": [
                {"requested": package == root,
                 "metadata": {"name": package.name, "version": package.version,
                              "requires_dist": [child.name for parent, child in topology if parent == package]}}
                for package in (root, a, b, numpy, leaf)
            ],
        }
        return BackendResult(ResolutionStatus.SUCCESS, "26.0", "fixture:pip",
                             json.dumps(report), links if with_trace else (), with_trace)

    def test_report_without_parent_trace_does_not_invent_dependencies(self):
        backend = Mock(return_value=self.capture(self.request, with_trace=False))
        result = DependencyResolver(backend).resolve(self.request)
        backend.assert_called_once_with(self.request)
        self.assertEqual(result.status, ResolutionStatus.SUCCESS)
        self.assertEqual(result.evidence_status, EvidenceStatus.UNCONFIRMED)
        self.assertEqual(len(result.packages), 5)
        self.assertFalse(result.trace_complete)
        self.assertEqual(result.edges, ())
        self.assertEqual(result.tool_version, "26.0")

    def test_paths_cycles_evidence_and_source_isolation(self):
        recorded = self.capture(self.request)
        resolved = DependencyResolver(Mock(return_value=recorded)).resolve(self.request)
        self.assertEqual(resolved.evidence_status, EvidenceStatus.VERIFIED)
        metadata = PyPIMetadataClient(Mock(return_value=(200, json.dumps({
            "info": {"name": "root", "version": "1", "requires_dist": ["only-in-metadata"]},
        })))).get("root", "1")
        before = self.db.execute("SELECT * FROM repo_dependencies").fetchall()
        graph = self.graph.with_transitive(metadata=[metadata], resolutions=[resolved])
        run, = graph.resolution_ids(1)
        snapshot, = graph.metadata_ids()
        numpy = Package("numpy", "1.26.4")
        paths = graph.dependency_paths(run, numpy)
        self.assertEqual({tuple(edge.target_package.name for edge in path) for path in paths},
                         {("a", "numpy"), ("b", "numpy")})
        self.assertEqual(graph.indirectly_using(numpy), ((1, run, paths),))
        self.assertTrue(all(edge.snapshot.raw_response == recorded.raw_report
                            for path in paths for edge in path))
        self.assertEqual(len(graph.package_dependencies(run, Package("root", "1"))), 2)
        self.assertTrue(any(len(path) == 3 for path in graph.package_dependencies(
            run, Package("root", "1"), transitive=True)))
        self.assertEqual(len(graph.cycles(run)), 1)
        self.assertEqual(graph.cycles(run)[0][0].source_package, graph.cycles(run)[0][-1].target_package)
        self.assertEqual(graph.metadata_dependencies(snapshot)[0].target_package.name, "only-in-metadata")
        self.assertTrue(graph.project_tree(run)["resolution"].trace_complete)
        exported = json.loads(json.dumps(graph.to_dict()))
        self.assertEqual(exported["graph_metadata"]["edge_counts_by_type"],
                         {DependencyType.PROJECT: 1, DependencyType.METADATA: 1, DependencyType.RESOLVED: 6})
        self.assertEqual(exported["edges"][0]["raw_declaration"], "root>=1")
        self.assertEqual(len(self.graph.to_dict()["edges"]), 1)
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies").fetchall(), before)
        wrong = replace(resolved, request=replace(self.request, dataset_version="other"))
        with self.assertRaisesRegex(ValueError, "dataset version"):
            self.graph.with_transitive(resolutions=[wrong])

    def test_versioned_nodes_and_reports_compare_without_merging(self):
        other = replace(self.request, environment=ResolutionEnvironment("3.12.4", "linux", "x86_64", "cpython"),
                        constraints=("numpy==2.0.0",))
        first = DependencyResolver(Mock(return_value=self.capture(self.request))).resolve(self.request)
        second = DependencyResolver(Mock(return_value=self.capture(other, "2.0.0"))).resolve(other)
        graph = self.graph.with_transitive(resolutions=[first, second])
        first_id, second_id = graph.resolution_ids()
        comparison = graph.compare_resolutions(first_id, second_id)
        self.assertTrue(comparison["complete_paths"])
        self.assertEqual(comparison["only_left_packages"], (Package("numpy", "1.26.4"),))
        self.assertEqual(comparison["only_right_packages"], (Package("numpy", "2.0.0"),))
        self.assertEqual(comparison["right"].request.constraints, ("numpy==2.0.0",))
        self.assertFalse(graph.dependency_paths(first_id, Package("numpy", "2.0.0")))
        ids = {node["id"] for node in graph.to_dict()["nodes"]}
        self.assertTrue({"package:pypi:numpy@1.26.4", "package:pypi:numpy@2.0.0"} <= ids)

    def test_conflict_failure_and_invalid_report_remain_separate(self):
        mock = Mock(side_effect=[
            BackendResult(ResolutionStatus.CONFLICT, "26.0", "fixture:conflict", "diagnostic", reason="empty intersection"),
            BackendResult(ResolutionStatus.FAILED, "26.0", "fixture:failed", "diagnostic", reason="backend unavailable"),
            replace(self.capture(self.request), raw_report="{}"),
            self.capture(replace(self.request, environment=ResolutionEnvironment("3.12.4", "linux", "x86_64", "cpython"))),
            OSError(),
        ])
        resolver = DependencyResolver(mock)
        results = [resolver.resolve(self.request) for _ in range(5)]
        self.assertEqual(results[0].status, ResolutionStatus.CONFLICT)
        self.assertEqual(results[0].reason, "empty intersection")
        self.assertTrue(all(result.status == ResolutionStatus.FAILED for result in results[1:]))
        self.assertTrue(all(not result.edges for result in results))
        self.assertIn("report environment differs", results[3].reason)
        self.assertEqual(results[4].reason, "backend_error")
        constrained = replace(self.request, constraints=("numpy>=2",))
        wrong_pin = DependencyResolver(Mock(return_value=self.capture(constrained))).resolve(constrained)
        self.assertEqual(wrong_pin.status, ResolutionStatus.FAILED)
        self.assertIn("input constraint", wrong_pin.reason)
