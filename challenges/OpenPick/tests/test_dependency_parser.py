import sqlite3
import tempfile
import unittest
from pathlib import Path

from database.migrate_dependencies import migrate
from services.dependency_parser import extract_dependencies, save_scan


class DependencyTests(unittest.TestCase):
    def test_repository_formats(self):
        # Reduced local examples of Poetry (Rasa), PEP 621 (Superset),
        # and recursive requirements layouts used by larger Python projects.
        manifests = {
            "backend/pyproject.toml": """
[tool.poetry.dependencies]
python = ">=3.9"
numpy = [{version = "^1.24", python = "<3.11"}, {version = "~1.26", platform = "linux"}]
extra = {version = ">=1", optional = true}
remote = {git = "https://example.org/repo.git", tag = "v1"}
broken = { version = 42 }
[tool.poetry.group.dev.dependencies]
pytest = "^7.0"
""",
            "api/pyproject.toml": """
[project]
dependencies = ["Flask~=3.0", "bad=>", "scikit.learn==1.5", "Scikit_Learn==1.5"]
[project.optional-dependencies]
postgres = ["psycopg>=3"]
""",
            "requirements.txt": "requests>=2 # comment\n",
            "requirements-dev.txt": "-r dev/common.txt\npytest==7\n",
            "dev/common.txt": 'coverage>=7; python_version >= "3.11"\n-r ../requirements-dev.txt\n',
            "requirements-prod.txt": "-c constraints.txt\ngunicorn>=20\ngit+https://example.org/x.git#egg=ext\n",
            "constraints.txt": "gunicorn<23\nnot-installed==1\n",
        }
        rows, report = extract_dependencies(manifests, manifests.__getitem__)
        self.assertEqual({row.scope for row in rows}, {"runtime", "dev", "optional", "unknown"})
        self.assertEqual(sum(row.name == "scikit-learn" for row in rows), 1)
        self.assertEqual(sum(row.name == "numpy" for row in rows), 2)
        self.assertIn("<3.11", {row.python for row in rows})
        self.assertIn('sys_platform == "linux"', {row.marker for row in rows})
        self.assertIn("@ git+https://example.org/repo.git@v1", {row.version for row in rows})
        self.assertNotIn("not-installed", {row.name for row in rows})
        self.assertEqual(next(row.version for row in rows if row.name == "gunicorn"), "<23,>=20")
        self.assertIn("ext", {row.name for row in rows})
        self.assertEqual(next(row.scope for row in rows if row.name == "coverage"), "dev")
        self.assertEqual(next(row.scope for row in rows if row.name == "requests"), "unknown")
        self.assertEqual(len(report["issues"]), 3)

    def test_auxiliary_projects_never_contribute_runtime(self):
        files = {
            "tests/pyproject.toml": '[project]\ndependencies = ["requests"]',
            "tests/requirements-prod.txt": "pytest",
            "docs/setup.cfg": "[options]\ninstall_requires = sphinx",
            "backend/pyproject.toml": '[project]\ndependencies = ["fastapi"]',
        }
        rows, _ = extract_dependencies(files, files.__getitem__)
        self.assertEqual({r.name: r.scope for r in rows},
                         {"requests": "dev", "pytest": "dev", "sphinx": "dev", "fastapi": "runtime"})

    def test_invalid_constraints_and_unsupported_metadata(self):
        files = {
            "pyproject.toml": """
[project]
dynamic = ["dependencies"]
[tool.poetry.dependencies]
a = ">=*"
b = {version = "^2", python = "=>bad"}
c = {version = "^2", python = ">=3.10,<4"}
""",
            "requirements.txt": "-c pins.txt\nd>=3\n",
            "pins.txt": "d<2\n",
        }
        rows, report = extract_dependencies(files, files.__getitem__)
        self.assertEqual([row.name for row in rows], ["c"])
        self.assertCountEqual([issue["reason"] for issue in report["issues"]],
                              ["UNSUPPORTED_FORMAT", "PARSE_FAILED", "PARSE_FAILED", "PARSE_FAILED"])
        content = '[dependency-groups]\ntest = ["pytest"]'
        rows, report = extract_dependencies({"pyproject.toml"}, lambda _: content)
        self.assertEqual([(row.name, row.scope) for row in rows], [("pytest", "dev")])
        self.assertIsNone(report["reason"])

    def test_self_installs_and_shell_diagnostics(self):
        files = {
            "requirements.txt": "./\n-e .[docs]\nrequests\n",
            "examples/requirements.txt": "..\nsudo apt-get install libblas-dev\n",
            "binder/requirements.txt": "git+https://github.com/owner/project.git@main\n",
        }
        rows, report = extract_dependencies(files, files.__getitem__, repository="owner/project")
        self.assertEqual([row.name for row in rows], ["requests"])
        self.assertEqual(len(report["skipped"]), 4)
        self.assertEqual([issue["reason"] for issue in report["issues"]], ["UNSUPPORTED_FORMAT"])

    def test_configurable_manifest_limit(self):
        files = {"a/requirements.txt": "requests", "b/requirements.txt": "flask"}
        rows, report = extract_dependencies(files, files.__getitem__, max_files=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["issues"][0]["reason"], "NESTED_MANIFEST")
        rows, report = extract_dependencies(files, files.__getitem__, max_files=2)
        self.assertEqual(len(rows), 2)
        self.assertFalse(report["issues"])

    def test_static_setup_py_and_excluded_build_manifest(self):
        files = {
            "requirements.txt": ".",
            "setup.py": 'raise RuntimeError("must never run")\n'
                        'setuptools.setup(install_requires=["pandas>=2.0"], extras_require=extras)',
        }
        rows, report = extract_dependencies(files, files.__getitem__)
        self.assertEqual([(r.name, r.scope, r.source) for r in rows],
                         [("pandas", "runtime", "setup.py.install_requires")])
        self.assertEqual(report["issues"][0]["reason"], "UNSUPPORTED_FORMAT")
        self.assertEqual(report["skipped"][0]["reason"], "LOCAL_PROJECT_INSTALL")

        files = {"build/requirements.txt": "codespell"}
        rows, report = extract_dependencies(files, files.__getitem__)
        self.assertEqual(rows, [])
        self.assertEqual(report["reason"], "NO_MANIFEST")
        self.assertEqual(report["skipped"][0]["path"], "build/requirements.txt")

    def test_setup_py_install_requires_static_variable(self):
        dependencies = [
            "pandas>=2.0.2", "umap-learn>=0.5.3", "pydantic>=2.5.3",
            "loguru>=0.7.0", "langchain>=0.0.206", "plotly>=5.15.0",
            "textacy>=0.13.0", "gensim>=4.3.1", "sentence-transformers>=2.7.0",
            "openai>=0.28.0", "python-dotenv>=1.0.0", "matplotlib>=3.7.2",
            "datasets>=2.14.5", "psutil>=5.9.7", "colorlog>=6.8.0",
            "langchain_openai", "ipython", "ipywidgets>=8.1.2", "jsonlines>=4.0.0",
            "pyod>=1.1.3", "FlagEmbedding>=1.2.8", "tiktoken==0.6.0",
            "langdetect>=1.0.9",
        ]
        setup = "setup(install_requires=dependencies)"
        assignment = f"dependencies = {dependencies!r}\n"
        files = {"setup.py": assignment + setup}
        rows, report = extract_dependencies(files, files.__getitem__)
        self.assertEqual({row.raw for row in rows}, set(dependencies))
        self.assertEqual(len(rows), 23)
        self.assertEqual({row.scope for row in rows}, {"runtime"})
        self.assertIn(("tiktoken", "==0.6.0"), {(row.name, row.version) for row in rows})
        self.assertEqual(report["issues"], [])

        for content in ("dependencies = load_requirements()\n" + setup,
                        assignment + "dependencies.append('other')\n" + setup,
                        setup + "\n" + assignment):
            with self.subTest(content=content):
                files = {"setup.py": content}
                rows, report = extract_dependencies(files, files.__getitem__)
                self.assertEqual(rows, [])
                self.assertEqual(report["reason"], "UNSUPPORTED_FORMAT")

    def test_missing_reasons(self):
        for files, reason in [
            ({}, "NO_MANIFEST"),
            ({"a/b/c/d/requirements.txt": "test"}, "NESTED_MANIFEST"),
            ({"requirements.txt": "# empty"}, "EMPTY_DEPENDENCIES"),
            ({"pyproject.toml": "["}, "PARSE_FAILED"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(extract_dependencies(files, files.__getitem__)[1]["reason"], reason)

    def test_migration_preserves_legacy_and_multiple_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.db"
            conn = sqlite3.connect(path)
            conn.executescript("""
                CREATE TABLE repositories(id INTEGER PRIMARY KEY);
                INSERT INTO repositories VALUES (1);
                CREATE TABLE repo_dependencies(id INTEGER PRIMARY KEY, repository_id,
                    dependency_name, ecosystem, version_constraint, source_file);
                INSERT INTO repo_dependencies VALUES (42,1,'foo','pypi','==1','requirements.txt');
            """)
            conn.close()
            self.assertTrue(migrate(path).exists())
            self.assertIsNone(migrate(path))
            files = {"requirements-prod.txt": "foo==1\nfoo==2",
                     "requirements-dev.txt": "foo==1"}
            conn = sqlite3.connect(path)
            rows, report = extract_dependencies(files, files.__getitem__)
            save_scan(conn, 1, rows, report)
            save_scan(conn, 1, rows, report)

            def fail_fetch(path):
                raise ValueError(f"Unavailable: {path}")

            failed_rows, failed_report = extract_dependencies(files, fail_fetch)
            self.assertEqual(failed_report["reason"], "FETCH_FAILED")
            save_scan(conn, 1, failed_rows, failed_report)
            self.assertEqual(conn.execute("SELECT count(*) FROM repo_dependencies").fetchone()[0], 4)
            self.assertEqual(conn.execute("SELECT dependency_scope FROM repo_dependencies WHERE id=42")
                             .fetchone()[0], "unknown")
            conn.close()




    def test_reduced_upstream_examples(self):
        # Representative declarations captured locally from the V3 repository scan.
        examples = [
            ("pyproject.toml", '[project]\ndependencies = ["adal==1.2.7"]', "adal", "runtime"),
            ("demos/blog/requirements.txt", "aiopg", "aiopg", "unknown"),
            ("requirements-top-level.txt", "aliyun-python-sdk-actiontrail==2.0.0",
             "aliyun-python-sdk-actiontrail", "unknown"),
            ("pyproject.toml", '[tool.poetry.group.dev.dependencies]\naioresponses = "^0.7.6"',
             "aioresponses", "dev"),
            ("pyproject.toml", '[project]\ndependencies = ["a2wsgi~=1.10.10"]', "a2wsgi", "runtime"),
            ("superset-extensions-cli/pyproject.toml", '[project]\ndependencies = ["apache-superset-core"]',
             "apache-superset-core", "runtime"),
        ]  # JumpServer, Tornado, StreamAlert, Rasa, Frappe, Superset
        for path, content, name, scope in examples:
            with self.subTest(name=name):
                rows, report = extract_dependencies({path}, lambda _: content)
                self.assertEqual([(row.name, row.scope) for row in rows], [(name, scope)])
                self.assertEqual(report["issues"], [])

    def test_sparse_apriori_dataset(self):
        from algorithms.dependency_dataset import build_dataset
        from database.migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
        from mlxtend.frequent_patterns import apriori

        with sqlite3.connect(":memory:") as conn:
            conn.executescript("""
                CREATE TABLE repositories(id INTEGER PRIMARY KEY, full_name TEXT, language TEXT);
                INSERT INTO repositories VALUES (1,'one','Python'), (2,'two','Python');
            """)
            conn.execute(DEPENDENCIES_SQL)
            conn.execute(SCANS_SQL)
            files = {"requirements-runtime.txt": "Flask>=2",
                     "requirements.txt": "Flask>=2\nrequests", "requirements-test.txt": "pytest"}
            rows, report = extract_dependencies(files, files.__getitem__)
            save_scan(conn, 1, rows, report)
            transactions, matrix, report = build_dataset(conn, exclude_empty_transactions=False)
            self.assertEqual(transactions, {"one": {"flask"}, "two": set()})
            self.assertEqual(matrix.dtypes.iloc[0].subtype.kind, "b")
            self.assertEqual(apriori(matrix, min_support=0.5).support.tolist(), [0.5])
            _, matrix, report = build_dataset(conn, include_unknown=True, min_count=2,
                                              exclude_empty_transactions=False)
            self.assertEqual(matrix.shape, (2, 0))
            self.assertEqual(report["frequencies_before_filter"], {"flask": 1, "requests": 1})


if __name__ == "__main__":
    unittest.main()
