import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from algorithms import feature_engineering as features


class FeatureEngineeringTests(unittest.TestCase):
    def test_empty_description_and_training_vocabulary(self):
        self.assertEqual(features.clean_description(None, "repo", "owner/repo"), "")
        self.assertEqual(features.clean_description("OWNER/Repo https://url.test Repo", "repo",
                                                    "owner/repo"), "")
        fitted = features.fit_description(["useful library", "useful tools", "other tools"])
        self.assertIsNotNone(fitted)
        self.assertNotIn("the", fitted.vocabulary_)
        matrix = features.transform_description(fitted, ["", "unseen", "useful"])
        self.assertEqual(np.diff(matrix.indptr).tolist(), [0, 0, 1])
        self.assertIsNone(features.fit_description(["", "the and"]))

    def test_runtime_deduplication_and_scope(self):
        def declaration(row_id, name, scope="runtime"):
            return dict(id=row_id, dependency_name=name, dependency_scope=scope,
                        ecosystem="pypi", confidence="high", source_type="pep621",
                        source_file="pyproject.toml")

        complete = dict(files=["pyproject.toml"], issues=[], reason=None)
        packages, status = features.runtime_observations([
            declaration(1, "my_pkg"), declaration(2, "My.Pkg"),
            declaration(3, "test-package", "dev"), declaration(4, "unknown", "unknown"),
        ], complete)
        self.assertEqual(list(packages), ["my-pkg"])
        self.assertEqual([row["id"] for row in packages["my-pkg"]], [1, 2])
        self.assertEqual(status["runtime_status"], "observed")
        self.assertFalse(status["runtime_absence_known_within_scan"])
        self.assertEqual(features.runtime_observations([], complete)[1]["runtime_status"],
                         "no_runtime_declared")
        for rows, report in (([], None), ([declaration(5, "pkg", "unknown")], complete),
                             ([], dict(complete, issues=[{"reason": "PARSE_FAILED"}]))):
            self.assertEqual(features.runtime_observations(rows, report)[1]["runtime_status"],
                             "unknown")
        fitted = features.fit_runtime([["my-pkg", "my-pkg"], ["my-pkg", "single"]])
        output = features.transform_runtime(fitted, [packages, {"outside"}, set()])
        self.assertEqual(output.toarray().tolist(), [[True], [False], [False]])
        self.assertEqual(output.dtype, np.dtype(bool))

    def test_metadata_training_imputation_and_constant_columns(self):
        train = np.array([[0, 1, np.nan], [3, 1, np.nan], [np.nan, 1, np.nan]])
        fitted = features.fit_metadata(train)
        self.assertEqual(fitted[0].tolist(), [0])
        matrix = features.transform_metadata(fitted, [[np.nan, 10, 3], [100, 10, 3]])
        self.assertAlmostEqual(matrix[0, 0], 0)
        self.assertGreater(matrix[1, 0], 1)
        values = features.numeric_values(dict(stars=-1, forks=None, updated_at="bad",
                                               collected_at="2026-11-28T00:00:00Z"))
        self.assertTrue(np.isnan(values).all())

    def test_baseline_artifacts_align_and_reproduce(self):
        database = features.ROOT / "data" / "openpick.db"
        before = hashlib.sha256(database.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            first = features.build_snapshot(database, root)
            second = features.build_snapshot(database, root)
            self.assertNotEqual(first, second)
            for item in first.iterdir():
                self.assertEqual(item.read_bytes(), (second / item.name).read_bytes(), item.name)

            def read_csv(name):
                with (first / name).open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream))

            index = read_csv("project_index.csv")
            metadata = read_csv("project_metadata.csv")
            report = json.loads((first / "feature_quality_report.json").read_text(encoding="utf-8"))
            source, _, _ = features._read_snapshot(database)
            self.assertEqual(len(index), 149)
            self.assertEqual(len({row["repository_id"] for row in index}), 149)
            for number, (row, numeric, coverage, original) in enumerate(
                    zip(index, metadata, report["coverage"], source, strict=True)):
                self.assertEqual(row["row_index"], str(number))
                self.assertEqual(row["repository_id"], str(original["id"]))
                self.assertEqual(row["full_name"], original["full_name"])
                self.assertEqual(row["original_description"], original["description"])
                for key in ("row_index", "repository_id", "full_name"):
                    self.assertEqual(row[key], numeric[key])
                    self.assertEqual(row[key], str(coverage[key]))
                self.assertTrue(all(np.isfinite(float(value)) for key, value in numeric.items()
                                    if key.endswith("_scaled")))

            for name, block in (("description_tfidf.npz", "description"),
                                ("runtime_dependencies.npz", "runtime")):
                matrix = sparse.load_npz(first / name)
                self.assertEqual(matrix.format, "csr")
                self.assertEqual(matrix.shape[0], 149)
                self.assertGreater(matrix.shape[1], 0)
                self.assertTrue(np.isfinite(matrix.data).all())
                self.assertEqual(np.diff(matrix.indptr).tolist(),
                                 [row[f"{block}_nnz"] for row in report["coverage"]])
            self.assertEqual(report["runtime_status_counts"]["observed"], 81)
            self.assertGreater(report["runtime_status_counts"]["unknown"], 0)
            self.assertGreater(report["runtime_status_counts"]["no_runtime_declared"], 0)
        self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
