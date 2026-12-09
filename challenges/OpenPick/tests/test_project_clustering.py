import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from algorithms.feature_engineering import _sha256
from algorithms.feature_engineering_final import FeatureData, ROOT, load_project_features
from algorithms.project_clustering import Parameters, distances, fit, load_result, prepare


class ProjectClusteringTests(unittest.TestCase):
    def test_runtime_unknown_is_not_observed_zero(self):
        data = FeatureData([], {"text": csr_matrix(np.eye(4)),
                                "runtime": csr_matrix([[0, 0], [0, 0], [1, 0], [0, 1]])},
                           {}, [{"runtime_missing": flag} for flag in (True, False, True, False)])
        params = Parameters(2, blocks=("text", "runtime"))
        rows, blocks, observed = prepare(data, params)
        self.assertEqual(rows.tolist(), [0, 1, 2, 3])
        self.assertEqual(observed["runtime"].tolist(), [False, True, True, True])
        centers = {"text": np.zeros((2, 4)), "runtime": np.array([[1, 0], [0, 1]])}
        costs = distances(blocks, observed, centers, "euclidean")
        np.testing.assert_allclose(costs[:2], [[1, 1], [1.2, 1.2]])
        self.assertEqual(prepare(data, Parameters(2, scope="strict"))[0].tolist(), [1, 3])

    def test_historical_refit_and_project_alignment(self):
        source = ROOT / "382aee9c07494fd6896782bdd417daa9"
        features = load_project_features(source)
        result = fit(features, Parameters(3, random_state=11, n_init=1, geometry="cosine"))
        self.assertEqual([a["repository_id"] for a in result["assignments"]],
                         [p["repository_id"] for p in features.projects])
        self.assertEqual(len({a["cluster"] for a in result["assignments"]}), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            result["feature_manifest_sha256"] = _sha256(source / "feature_manifest.json")
            path.write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(load_result(path)["assignments"], result["assignments"])
            self.assertEqual(load_result(path, features_directory=source)["assignments"],
                             result["assignments"])
