import sqlite3
import unittest
from contextlib import closing

from mlxtend.frequent_patterns import apriori

from algorithms.dependency_dataset import build_dataset
from database.check_dependency_quality import quality_report
from database.migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
from services.dependency_parser import extract_dependencies, save_scan


class V31Tests(unittest.TestCase):
    def scan(self, files):
        return extract_dependencies(files, files.__getitem__)

    def test_recursive_scopes_and_duplicate_includes(self):
        rows, report = self.scan({
            "requirements-prod.txt": "-r dev/common.txt\n-r dev/common.txt\n-r deployment.txt",
            "requirements.txt": "-r requirements-dev.txt\nunspecified",
            "requirements-dev.txt": "ruff",
            "dev/common.txt": "pytest>=7 # original\n-r ../shared.txt",
            "shared.txt": "coverage",
            "deployment.txt": "gunicorn",
        })
        self.assertCountEqual([(d.name, d.scope) for d in rows], [
            ("pytest", "dev"), ("coverage", "dev"), ("ruff", "dev"),
            ("gunicorn", "runtime"), ("unspecified", "unknown"),
        ])
        pytest = next(d for d in rows if d.name == "pytest")
        self.assertEqual((pytest.path, pytest.source, pytest.raw),
                         ("dev/common.txt", "requirements", "pytest>=7 # original"))
        self.assertFalse(report["issues"])
        self.assertEqual([edge["scope"] for edge in report["includes"]
                          if edge["target"] == "dev/common.txt"], ["dev", "dev"])

    def test_include_cycle_and_depth_limit(self):
        rows, report = self.scan({
            "requirements.txt": "-r a.txt",
            "a.txt": "-r requirements.txt\n-r b.txt",
            "b.txt": "-r c.txt",
            "c.txt": "allowed\n-r d.txt",
            "d.txt": "too-deep",
        })
        self.assertEqual([d.name for d in rows], ["allowed"])
        self.assertCountEqual([issue["path"] for issue in report["issues"]],
                              ["requirements.txt", "d.txt"])

    def test_bounds_and_poetry(self):
        for version, status in [("<2", None), ("<1", "conflict"), ("!=1", "conflict")]:
            with self.subTest(version=version):
                base = "==1" if version == "!=1" else ">=1" if version == "<2" else ">=2"
                _, report = self.scan({
                    "pyproject.toml": f'[tool.poetry.dependencies]\nfoo = "{base}"',
                    "requirements.txt": f"foo{version}",
                })
                self.assertEqual([d["status"] for d in report["constraint_diagnostics"]],
                                 [status] if status else [])
        _, report = self.scan({
            "pyproject.toml": '[tool.poetry.dependencies]\nfoo = "^2.1"',
            "requirements.txt": "foo<2",
        })
        self.assertEqual(report["constraint_diagnostics"][0]["status"], "conflict")

    def test_constraints_conditions_nested_and_constraints_only_manifest(self):
        rows, report = self.scan({
            "requirements.txt": 'foo>=1; python_version < "3.10"\n'
                                'foo>=3; python_version >= "3.10"\n'
                                'bar>=2\nremote @ git+https://example.org/remote.git\n-r inc.txt',
            "inc.txt": "-c requirements-pins.txt",
            "requirements-pins.txt": 'foo<2; python_version < "3.10"\n'
                                     'bar<1\nunused==1',
        })
        self.assertCountEqual([(d.version, d.marker) for d in rows if d.name == "foo"], [
            ('<2,>=1', 'python_version < "3.10"'),
            ('>=3', 'python_version >= "3.10"'),
        ])
        self.assertNotIn("unused", {d.name for d in rows})
        self.assertIn("unused", {d["name"] for d in report["constraints"]})
        self.assertIn(("bar", "conflict"), {(d["name"], d["status"])
                                            for d in report["constraint_diagnostics"]})
        self.assertEqual(next(d.raw for d in rows if d.name == "remote"),
                         "remote @ git+https://example.org/remote.git")

    def test_dataset_and_quality_match_sql(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.executescript("""
                CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT, language TEXT);
                INSERT INTO repositories VALUES (1, 'a', 'Python'), (2, 'b', 'Python'),
                    (3, 'c', 'Python');
            """)
            conn.execute(DEPENDENCIES_SQL)
            conn.execute(SCANS_SQL)
            save_scan(conn, 1, *self.scan({"requirements-prod.txt": "foo\nbar"}))
            save_scan(conn, 2, *self.scan({"requirements.txt": "baz"}))
            for include_unknown, exclude_empty, denominator, support in [
                (False, False, 3, 1 / 3), (False, True, 1, 1), (True, True, 2, 0.5),
            ]:
                with self.subTest(include_unknown=include_unknown, exclude_empty=exclude_empty):
                    tx, matrix, stats = build_dataset(conn, include_unknown,
                                                      exclude_empty_transactions=exclude_empty)
                    self.assertEqual((len(tx), matrix.shape[0], stats["support_denominator"]),
                                     (denominator,) * 3)
                    self.assertEqual(stats["project_ids_by_transaction"]["a"], 1)
                    self.assertTrue(all(dtype.subtype.kind == "b" for dtype in matrix.dtypes))
                    self.assertEqual(set(apriori(matrix, min_support=0.1).support), {support})
            _, default_matrix, default_stats = build_dataset(conn)
            self.assertEqual(default_matrix.shape, (1, 2))
            self.assertEqual(default_stats["support_denominator"], 1)
            _, matrix, stats = build_dataset(conn, min_count=2)
            self.assertEqual(matrix.shape, (0, 0))
            self.assertEqual(stats["empty_transactions"], 3)

            quality = quality_report(conn)
            self.assertTrue(quality["generated_at"])
            self.assertEqual(quality["database_project_count"], 3)
            self.assertEqual(quality["database_dependency_count"], 3)
            self.assertEqual(quality["reported_dependency_count"], 3)
            sql = dict(conn.execute("SELECT dependency_scope, count(*) FROM repo_dependencies GROUP BY 1"))
            self.assertEqual({s: n for s, n in quality["scope_totals"].items() if n}, sql)
