"""Formal snapshot integration tests and isolated provider unit tests."""
from contextlib import closing
from dataclasses import asdict, replace
import json
import sqlite3
import unittest
from unittest.mock import Mock, patch

from algorithms.dependency_engine import DeclarationStatus, DependencyDeclaration
from services.recommendation import (
    DB_PATH, OFFLINE, EvidenceProviders, RecommendationRequest, RecommendationService, recommend,
)


class RecommendationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = RecommendationRequest("需要一个 Python Web 框架", search_description="python web framework")
        cls.result = recommend(cls.request)

    def test_real_data_and_repository_trace(self):
        self.assertEqual(self.result.status, "ok")
        self.assertEqual(self.result.data_provenance["repository_count"], 149)
        self.assertEqual(len(self.result.candidates), 5)
        with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
            for rank, candidate in enumerate(self.result.candidates, 1):
                row = db.execute("SELECT full_name, html_url, description FROM repositories WHERE id=?",
                                 (candidate.repository_id,)).fetchone()
                self.assertEqual(row, (candidate.full_name, candidate.html_url, candidate.description))
                self.assertEqual(candidate.retrieval_rank, rank)
                self.assertEqual(candidate.data_provenance["table"], "repositories")
                self.assertTrue(candidate.matched_terms)
                self.assertEqual(candidate.cluster_evidence["status"], "available")
                self.assertEqual(candidate.dependency_evidence["pip_installation"], "unverified")
        json.dumps(asdict(self.result), allow_nan=False)

    def test_multiple_sources_and_rejection(self):
        rejected = {c.classification_evidence["status"] for c in self.result.candidates}
        self.assertIn("needs_human_review", rejected)
        self.assertIn("low_confidence", rejected)
        self.assertTrue(any(c.association_evidence["status"] == "no_match" for c in self.result.candidates))
        match = next(c for c in self.result.candidates if c.association_evidence["status"] == "available")
        rule = match.association_evidence["rules"][0]
        self.assertEqual(rule["transaction_count"], 81)
        self.assertEqual(rule["support_count"], len(rule["projects"]))
        self.assertIn(match.repository_id, [p["repository_id"] for p in rule["projects"]])
        self.assertEqual(rule["identity_status"], "unverified")

    def test_repeatability(self):
        self.assertEqual(self.result, recommend(self.request))

    def test_out_of_scope_purpose_preserves_candidates(self):
        result = recommend(replace(self.request, intended_purposes=("unknown_purpose",),
                                   evidence=("classification",)))
        self.assertEqual([c.repository_id for c in result.candidates],
                         [c.repository_id for c in self.result.candidates])
        for candidate in result.candidates:
            self.assertEqual(candidate.classification_evidence["request_gate"], "out_of_scope")
            self.assertIsNone(candidate.classification_evidence["purpose"])

    def test_offline_arm_a_parity(self):
        queries = json.loads((OFFLINE / "queries.json").read_text(encoding="utf-8"))
        rankings = json.loads((OFFLINE / "rankings.json").read_text(encoding="utf-8"))
        for query in queries:
            with self.subTest(query=query["query_id"]):
                request = RecommendationRequest(query["original"], evidence=(),
                                                search_description=query["required_search_description"])
                result = recommend(request)
                self.assertEqual([c.repository_id for c in result.candidates],
                                 rankings[query["query_id"]]["A"][:5])

    def test_no_candidates(self):
        result = recommend(RecommendationRequest("zzqxk99xyz"))
        self.assertEqual((result.status, result.candidates), ("no_candidates", ()))


class RecommendationUnitTests(unittest.TestCase):
    def test_invalid_requests(self):
        self.assertEqual(recommend(RecommendationRequest(" ")).status, "invalid_request")
        request = RecommendationRequest("web framework")
        for invalid in (replace(request, top_k=True), replace(request, scenario="other"),
                        replace(request, environment=None), replace(request, evidence=("other",))):
            self.assertEqual(recommend(invalid).status, "invalid_request")

    def test_missing_and_failing_providers(self):
        providers = Mock()
        providers.cluster.return_value = {}
        providers.classification.side_effect = RuntimeError("fixture failure")
        request = RecommendationRequest("web framework", evidence=("cluster", "classification"), top_k=1)
        with self.assertLogs("services.recommendation", level="ERROR"):
            result = RecommendationService(providers=providers).recommend(request)
        self.assertEqual(result.status, "ok")
        candidate, = result.candidates
        self.assertEqual(candidate.cluster_evidence["status"], "insufficient_evidence")
        self.assertEqual(candidate.classification_evidence["status"], "unavailable")
        self.assertEqual(candidate.association_evidence["status"], "not_requested")
        providers.association.assert_not_called()

    def test_missing_dependency_and_conflict(self):
        rows = [DependencyDeclaration(1, i, "foo", "foo", "foo", "PyPI", spec,
                                      "runtime", "requirements.txt", "requirements",
                                      "foo" + spec, "", "", DeclarationStatus.RESOLVED, None)
                for i, spec in enumerate((">=2", "<1"), 1)]
        with patch("services.recommendation.load_declarations", return_value=rows):
            evidence = EvidenceProviders().dependency(None, {1, 2}, {}, RecommendationRequest("test"))
        self.assertEqual(evidence[2]["status"], "insufficient_evidence")
        group, = evidence[1]["version_intersections"]
        self.assertEqual(group["status"], "conflict")
        self.assertEqual(group["conflict_declaration_ids"], (1, 2))
