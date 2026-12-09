from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from scipy import sparse

from algorithms import feature_engineering_final as final


DATABASE = final.base.ROOT / "data" / "openpick.db"


class FeatureEngineeringFinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.archive = final.build_snapshot(DATABASE, cls.root)
        cls.data = final.load_project_features(cls.archive)

    def test_contract_and_label_separation(self):
        data = self.data
        ids = [row["repository_id"] for row in data.projects]
        self.assertEqual(len(ids), 149)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual([row["row_index"] for row in data.projects], list(range(149)))
        labels = final.load_project_labels(self.archive)
        self.assertEqual(len(labels), 150)
        self.assertEqual(set(Counter(row["label"] for row in labels).values()), {30})
        for mode, blocks in final.MODES.items():
            result = final.build_feature_matrix(data, mode)
            self.assertEqual(result.projects, data.projects)
            self.assertTrue(sparse.isspmatrix_csr(result.matrix))
            self.assertTrue(np.isfinite(result.matrix.data).all())
            self.assertEqual(len(result.columns), len(set(result.columns)))
            self.assertEqual({name.split(":")[0] for name in result.columns}, set(blocks))

    def test_missing_policies_keep_different_information(self):
        masked = final.build_feature_matrix(self.data, "runtime_only")
        complete = final.build_feature_matrix(self.data, "runtime_only", missing="complete_case")
        mask = masked.columns.index("runtime:coverage:missing")
        actual = masked.matrix[:, mask].toarray().ravel() > 0
        self.assertEqual(actual.tolist(), [row["runtime_missing"] for row in self.data.coverage])
        statuses = Counter(row["runtime_status"] for row in self.data.coverage)
        self.assertEqual(statuses, {"observed": 81, "unknown": 65, "no_runtime_declared": 3})
        self.assertEqual([row["repository_id"] for row in complete.projects],
                         [project["repository_id"] for project, row in
                          zip(self.data.projects, self.data.coverage) if not row["runtime_missing"]])
        self.assertEqual(complete.matrix.shape[0], 12)

    def test_weights_and_saved_view(self):
        fixed = final.build_feature_matrix(self.data, "text_runtime")
        changed = final.build_feature_matrix(self.data, "text_runtime", weights={"text": 0.8})
        self.assertEqual(fixed.columns, changed.columns)
        self.assertGreater((fixed.matrix != changed.matrix).nnz, 0)
        raw = final.load_project_features(self.archive, screened=False)
        screening = final._read_json(self.archive / "screening.json")["removed"]
        for key in ("text", "runtime"):
            self.assertEqual(set(raw.columns[key]) - set(self.data.columns[key]),
                             {row["feature"] for row in screening[key]})
            self.assertTrue(all(row["reason"] and row["parameters"] and row["source"]
                                for row in screening[key]))
            self.assertEqual(np.diff(raw.blocks[key].indptr).tolist(),
                             [row[f"{key}_nnz"] for row in raw.coverage])
        profile = final.get_project_feature_profile(self.archive, self.data.projects[0]["full_name"])
        self.assertEqual(profile["repository_id"], self.data.projects[0]["repository_id"])
        self.assertIn("stars", profile["metadata_raw"])

    def test_reproduction_and_snapshot_identity(self):
        other = final.build_snapshot(DATABASE, self.root)
        first = final.get_feature_manifest(self.archive)
        second = final.get_feature_manifest(other)
        self.assertNotEqual(self.archive, other)
        self.assertEqual(first["artifacts_sha256"], second["artifacts_sha256"])
        self.assertEqual(first["database_sha256"], second["database_sha256"])
        copied = self.root / "variant.db"
        copied.write_bytes(DATABASE.read_bytes())
        with closing(sqlite3.connect(copied)) as db:
            with db:
                db.execute("UPDATE repositories SET stars = stars + 1 WHERE id = (SELECT min(id) FROM repositories)")
        changed = final.build_snapshot(copied, self.root, dataset_version="test-variant")
        manifest = final.get_feature_manifest(changed)
        self.assertEqual(manifest["dataset_version"], "test-variant")
        self.assertNotEqual(manifest["database_sha256"], first["database_sha256"])

    def test_train_validation_isolation_and_empty_description(self):
        projects = [{"row_index": i, "repository_id": i + 1, "full_name": f"org/r{i}",
                     "original_description": doc} for i, doc in enumerate(
                         ("alpha useful", "alpha common", "validationonly", None))]
        documents = [row["original_description"] or "" for row in projects]
        packages = [{"train": []}, {"train": []}, {"validation-only": []}, {}]
        observations = [(values, {"runtime_absence_known_within_scan": True}) for values in packages]
        values = np.array([[1, 2, 1], [3, 6, 2], [10_000, 20_000, 90], [0, 0, 0]])
        inputs = final.FeatureInputs(projects, documents, observations, values, [], [])
        fitted = final.fit_project_features(inputs, [1, 2],
                                            final.Screening(text_min_df=1, text_max_df=1.0))
        transformed = final.transform_project_features(fitted, inputs)
        self.assertNotIn("validationonly", fitted.raw_columns["text"])
        self.assertNotIn("validation-only", fitted.raw_columns["runtime"])
        self.assertEqual(transformed.blocks["text"][2:].nnz, 0)
        self.assertEqual(transformed.blocks["runtime"][2:].nnz, 0)
        self.assertTrue(transformed.coverage[3]["description_missing"])
        self.assertGreater(transformed.blocks["metadata"][2, 0], 1)
        np.testing.assert_allclose(fitted.metadata[2].mean_, np.log1p(values[:2]).mean(axis=0))
