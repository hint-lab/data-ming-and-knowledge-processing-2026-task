"""Regression checks for the offline rejection policy and ranking metrics."""
import unittest

from examples.offline_recommendation import classify, evaluate


class OfflineRecommendationTests(unittest.TestCase):
    def test_rejection_gate_precedence_and_margin(self):
        text = ("data_work", .7, True)
        aligned = ("data_work", .2, True)
        conflicting = ("ai_work", .3, True)
        self.assertEqual(classify(text, text, aligned, threshold=.5), "accepted")
        self.assertEqual(classify(aligned, text, aligned, threshold=.5), "low_confidence")
        self.assertEqual(classify(text, text, aligned, outside=True), "out_of_scope")
        self.assertEqual(classify(text, ("data_work", .7, False), aligned), "insufficient_evidence")
        self.assertEqual(classify(text, text, aligned, multi=True), "needs_human_review")
        self.assertEqual(classify(text, text, conflicting), "needs_human_review")
        self.assertEqual(classify(text, text, ("ai_work", .3, False)), "accepted")
        self.assertEqual(classify(text, text, aligned, threshold=None), "low_confidence")

    def test_metrics_use_fixed_k_and_full_ranking_for_mrr(self):
        ranking = [{"repository_id": 1}, {"repository_id": 2}]
        self.assertEqual(evaluate(ranking, {2}, 1), {
            "Precision@1": 0, "Recall@1": 0, "Hit@1": 0, "MRR": .5, "NDCG@1": 0,
        })
        result = evaluate(ranking, {2}, 5)
        self.assertEqual(result["Precision@5"], .2)
        self.assertEqual(result["Recall@5"], 1)
        self.assertEqual(result["Hit@5"], 1)
