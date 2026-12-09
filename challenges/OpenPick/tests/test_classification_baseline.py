import tempfile
import unittest
from pathlib import Path

import numpy as np

from algorithms import classification_baseline as baseline


class ClassificationBaselineTests(unittest.TestCase):
    def test_fold_features_never_fit_validation_vocabulary_or_metadata(self):
        documents = np.array(["alpha beta", "alpha beta", "gamma", "heldouttoken alpha"])
        packages = np.array([{"known"}, {"known"}, set(), {"unseen"}], dtype=object)
        values = np.array([[1, 2, 3], [10, 2, 3], [3, 2, 3], [100, 20, 30]], dtype=float)
        (train, test), schema = baseline.fold_blocks(
            documents, packages, values, np.array([0, 1, 2]), np.array([3]),
            ("text", "runtime", "metadata"))
        self.assertEqual(schema, {"text": ["alpha", "beta"], "runtime": ["known"],
                                  "metadata": ["stars"]})
        self.assertAlmostEqual(float(train[:, -1].mean()), 0)
        self.assertEqual(test[0, 2], 0)
        self.assertGreater(test[0, 3], 1)

    def test_grouping_prevents_shared_owner_and_duplicate_crossing(self):
        names = ["one/first", "one/second", "other/third", "fourth/fourth"]
        docs = ["unique", "one two three four five", "one two three four five", "different"]
        groups = baseline.grouping(names, docs)
        self.assertEqual(groups.tolist(), [0, 0, 0, 3])
        self.assertIsNone(baseline.valid_folds(np.array(["a", "a", "b", "b"]), groups, 71))

    def test_split_refuses_singletons_and_accepts_balanced_disjoint_groups(self):
        self.assertIsNone(baseline.valid_folds(np.array(["a", "b", "b"]), np.arange(3), 71))
        y = np.array(["a", "a", "b", "b"])
        groups = np.arange(4)
        folds = baseline.valid_folds(y, groups, 71)
        self.assertIsNotNone(folds)
        for train, test in folds:
            self.assertEqual(set(y[train]), {"a", "b"})
            self.assertEqual(set(y[test]), {"a", "b"})
            self.assertFalse(set(groups[train]) & set(groups[test]))

    def test_archived_sources_generate_disjoint_fold_predictions(self):
        root = baseline.ROOT
        args = baseline.load_inputs(root / "data/classification",
                                    root / "data/features/final/382aee9c07494fd6896782bdd417daa9")
        ids, sources = args[:2]
        with tempfile.TemporaryDirectory() as path:
            for source, count in [("human_reviewed", 25), ("ai_only", 124)]:
                folder = Path(path) / source
                pool = np.flatnonzero(sources == source)
                report = baseline.evaluate(folder, pool, source, *args[:8])
                self.assertEqual(report["n_eligible"], count)
                expected_ids = set(ids[pool])
                for fold in baseline.read(folder / "folds.json"):
                    train, test = set(fold["train_ids"]), set(fold["validation_ids"])
                    self.assertFalse(train & test)
                    self.assertEqual(train | test, expected_ids)
                preds = baseline.read(folder / "predictions.json")
                for summary in report["per_seed"]:
                    selected = [p for p in preds if p["seed"] == summary["seed"]
                                and p["model"] == summary["model"]]
                    self.assertEqual(len(selected), count)
                    self.assertEqual({p["repository_id"] for p in selected}, expected_ids)
                    self.assertEqual({p["label_source"] for p in selected}, {source})
                    self.assertEqual(sum(map(sum, summary["confusion_matrix"])), count)


if __name__ == "__main__":
    unittest.main()
