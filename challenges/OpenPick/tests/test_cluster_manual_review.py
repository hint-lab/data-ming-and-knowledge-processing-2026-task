import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from tools.cluster_manual_review import ReviewStore, build_samples


class ManualReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = build_samples()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.report = root / "report.md"
        self.directory = root / "review"
        self.directory.mkdir()
        (self.directory / "review_samples.json").write_text(
            json.dumps(self.batch), encoding="utf-8")
        self.store = ReviewStore(self.directory, self.report)

    def test_sample_count_distribution_and_unique_ids(self):
        samples = self.batch["samples"]
        self.assertEqual(len(samples), 20)
        self.assertEqual(len({s["repository_id"] for s in samples}), 20)
        self.assertEqual(len({s["review_id"] for s in samples}), 20)
        for cluster in range(4):
            members = [s for s in samples if s["cluster_id"] == cluster]
            self.assertEqual(Counter(s["sampling_type"] for s in members),
                             {"代表": 2, "簇内差异": 2, "边界": 1})
            self.assertTrue(all(s["tfidf"] for s in members if s["sampling_type"] == "代表"))

    def test_save_recover_repeat_and_edit(self):
        with self.assertRaises(ValueError):
            self.store.submit("R01", None, "")
        self.store.submit("R01", "A", "initial")
        original = self.store.state()["records"]["R01"]
        self.store.submit("R01", "A", "initial")
        self.assertEqual(self.store.state()["records"], {"R01": original})
        self.store.navigate(5)
        resumed = ReviewStore(self.directory, self.report)
        self.assertEqual(resumed.state()["cursor"], 5)
        self.assertEqual(resumed.state()["records"]["R01"], original)
        resumed.submit("R01", "B", "edited")
        self.assertEqual(len(resumed.state()["records"]), 1)
        self.assertEqual(resumed.state()["records"]["R01"]["supplementary_comment"], "edited")

    def test_save_and_exit_draft_does_not_count_as_review(self):
        draft = {"review_result": None, "supplementary_comment": "draft"}
        self.store.navigate(4, draft=draft)
        resumed = ReviewStore(self.directory, self.report)
        self.assertEqual(resumed.state()["cursor"], 4)
        self.assertEqual(resumed.state()["drafts"]["R05"], draft)
        self.assertFalse(resumed.state()["records"])
        resumed.submit("R05", "D", "submitted")
        self.assertNotIn("R05", resumed.state()["drafts"])

    def test_summary_and_report_at_completion(self):
        for index, sample in enumerate(self.store.samples):
            self.store.submit(sample["review_id"], "ABCD"[index % 4], "review note")
            self.assertEqual(self.report.exists(), index == 19)
        summary = json.loads((self.directory / "manual_review_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["completed"])
        self.assertEqual(summary["reviewed"], 20)
        self.assertEqual(summary["clusters"][0]["counts"], {"A": 2, "B": 1, "C": 1, "D": 1})
        self.assertEqual(summary["clusters"][0]["accepted"], 3)
        self.assertIn("review note", self.report.read_text(encoding="utf-8"))
