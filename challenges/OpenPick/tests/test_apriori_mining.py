import math
import unittest

import pandas as pd
from scipy.sparse import csr_matrix

from algorithms.apriori_mining import compare_modes, generate_rules, mine_itemsets


class AprioriMiningTests(unittest.TestCase):
    def setUp(self):
        self.matrix = pd.DataFrame.sparse.from_spmatrix(
            csr_matrix([[True, True], [True, True], [False, True], [False, False]]),
            columns=["a", "b"],
        )

    def test_metrics_and_direction(self):
        rules = generate_rules(mine_itemsets(self.matrix, 0.5), 4)
        self.assertEqual([(r["antecedents"], r["consequents"]) for r in rules],
                         [(["a"], ["b"]), (["b"], ["a"])])
        first = rules[0]
        self.assertEqual(first["project_count"], 2)
        self.assertEqual(first["support"], 0.5)
        self.assertEqual(first["confidence"], 1)
        self.assertAlmostEqual(first["lift"], 4 / 3)
        self.assertEqual(first["leverage"], 0.125)
        self.assertTrue(math.isinf(first["conviction"]))
        self.assertTrue(first["low_sample_risk"])

    def test_positional_itemsets_sort_filters_and_limit(self):
        itemsets = mine_itemsets(self.matrix, 0.5, use_colnames=False)
        rules = generate_rules(itemsets, 4, min_threshold=0.9, sort_by="support",
                               limit=1, column_names=self.matrix.columns)
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["antecedents"], ["a"])
        self.assertEqual(generate_rules(itemsets, 4, min_lift=2), [])
        self.assertEqual(generate_rules(itemsets, 4, limit=0), [])

    def test_empty_and_singletons(self):
        self.assertTrue(mine_itemsets(pd.DataFrame()).empty)
        self.assertTrue(mine_itemsets(self.matrix, 1).empty)
        self.assertEqual(generate_rules(mine_itemsets(self.matrix, max_len=1), 4), [])

    def test_comparison_preserves_direction_and_checks_scope_evidence(self):
        first, reverse = generate_rules(mine_itemsets(self.matrix, 0.5), 4)
        result = compare_modes(
            {"runtime": {"rules": [first]}, "runtime_unknown": {"rules": [first, reverse]}},
            {"one": {"a", "b"}, "two": {"b"}},
        )
        self.assertEqual(len(result["shared"]), 1)
        self.assertEqual(result["runtime_only"], [])
        self.assertEqual(result["runtime_unknown_only"], [reverse])
        self.assertEqual(result["unknown_only_with_scope_dependent_evidence"], 1)
