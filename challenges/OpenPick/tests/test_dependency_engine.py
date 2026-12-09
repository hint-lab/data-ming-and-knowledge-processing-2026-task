import sqlite3
import unittest

from algorithms.dependency_engine import (
    Applicability, ConstraintStatus, DeclarationStatus, analyze_scenario,
    analyze_version_constraints, load_declarations,
)
from database.migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
from services.dependency_parser import extract_dependencies, save_scan


class DependencyDeclarationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE repositories(id INTEGER PRIMARY KEY);
            INSERT INTO repositories VALUES (1), (2);
        """)
        self.db.execute(DEPENDENCIES_SQL)
        self.db.execute(SCANS_SQL)

    def test_preserves_v31_declarations_and_each_source_file(self):
        files = {
            "requirements-runtime.txt": 'Example_Pkg>=1; python_version >= "3.11"\n',
            "requirements-dev.txt": "example-pkg<2\n",
            "pyproject.toml": '[tool.poetry.dependencies]\n'
                              'example-pkg = {version="^1.2", python=">=3.10"}\n',
        }
        dependencies, report = extract_dependencies(files, files.__getitem__)
        save_scan(self.db, 1, dependencies, report)
        before = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()
        items = load_declarations(self.db, repository_id=1)
        by_file = {item.source_file: item for item in items}
        self.assertEqual(len(items), 3)
        self.assertEqual(len({item.dependency_id for item in items}), 3)
        self.assertEqual({item.repository_id for item in items}, {1})
        self.assertEqual({item.canonical_package_name for item in items}, {"example-pkg"})
        self.assertEqual({item.relation_type for item in items}, {"project_declared_dependency"})
        self.assertEqual({item.status for item in items}, {DeclarationStatus.RESOLVED})
        runtime = by_file["requirements-runtime.txt"]
        self.assertEqual(runtime.original_package_name, "Example_Pkg")
        self.assertEqual(runtime.stored_package_name, "example-pkg")
        self.assertEqual(runtime.ecosystem, "pypi")
        self.assertEqual(runtime.dependency_scope, "runtime")
        self.assertEqual(runtime.source_type, "requirements")
        self.assertEqual(runtime.version_constraint, ">=1")
        self.assertEqual(runtime.environment_marker, 'python_version >= "3.11"')
        self.assertEqual(runtime.raw_declaration, files["requirements-runtime.txt"].rstrip())
        self.assertEqual(by_file["requirements-dev.txt"].dependency_scope, "dev")
        self.assertEqual(by_file["pyproject.toml"].python_condition, ">=3.10")
        self.assertIsNone(by_file["pyproject.toml"].original_package_name)
        self.assertEqual(load_declarations(self.db, repository_id=2), [])
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), before)

    def test_legacy_evidence_remains_empty(self):
        self.db.execute("""
            INSERT INTO repo_dependencies (repository_id,dependency_name,ecosystem)
            VALUES (2,'Legacy_Name','pypi')
        """)
        item, = load_declarations(self.db)
        self.assertEqual(item.status, DeclarationStatus.UNCONFIRMED)
        self.assertEqual(item.status_reason, "legacy_missing_raw_declaration")
        self.assertEqual(item.dependency_scope, "unknown")
        self.assertEqual(item.stored_package_name, "Legacy_Name")
        self.assertEqual(item.canonical_package_name, "legacy-name")
        self.assertIsNone(item.original_package_name)
        self.assertIsNone(item.version_constraint)
        self.assertEqual(item.raw_declaration, "")

    def test_unsupported_and_unknown_are_distinct(self):
        self.db.executemany("""
            INSERT INTO repo_dependencies (repository_id,dependency_name,ecosystem)
            VALUES (1,?,?)
        """, [("missing", None), ("known", "npm"), ("bad name", "pypi")])
        self.assertEqual([(item.status, item.status_reason) for item in load_declarations(self.db)], [
            (DeclarationStatus.UNKNOWN, "missing_ecosystem"),
            (DeclarationStatus.UNSUPPORTED, "unsupported_ecosystem"),
            (DeclarationStatus.UNSUPPORTED, "invalid_package_name"),
        ])

    def test_scenarios_keep_each_scope_and_filter_named_optional_groups(self):
        files = {
            "requirements-runtime.txt": "shared>=1\n",
            "requirements-dev.txt": "shared<2\n",
            "requirements.txt": "shared\n",
            "pyproject.toml": """
[project.optional-dependencies]
fast_io = ["shared"]
report = ["reporter"]
[tool.poetry.dependencies]
without-group = {version = "1", optional = true}
""",
        }
        deps, report = extract_dependencies(files, files.__getitem__)
        save_scan(self.db, 1, deps, report)
        before = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()
        declarations = load_declarations(self.db)
        cases = {
            "production": {"requirements-runtime.txt"},
            "development": {"requirements-runtime.txt", "requirements-dev.txt"},
            "optional_feature": {"requirements-runtime.txt", "pep621.optional.fast_io"},
            "audit": {"requirements-runtime.txt", "requirements-dev.txt", "requirements.txt",
                      "pep621.optional.fast_io", "pep621.optional.report", "poetry.dependencies"},
        }
        for scenario, expected in cases.items():
            with self.subTest(scenario=scenario):
                options = {"selected_optional_group": "FAST-io"} if scenario == "optional_feature" else {}
                results = analyze_scenario(declarations, scenario, **options)
                self.assertEqual([r.declaration for r in results], declarations)
                self.assertEqual([r.dependency_id for r in results], [d.dependency_id for d in declarations])
                self.assertEqual({r.repository_id for r in results}, {1})
                active = {
                    r.declaration.source_type if r.declaration.dependency_scope == "optional"
                    else r.declaration.source_file
                    for r in results if r.applicability_status == Applicability.APPLICABLE
                }
                self.assertEqual(active, expected)
                if scenario == "optional_feature":
                    self.assertEqual({r.selected_optional_group for r in results}, {"fast-io"})
                    unknown_group = next(r for r in results if r.declaration.source_type == "poetry.dependencies")
                    self.assertEqual(unknown_group.applicability_status, Applicability.UNCONFIRMED)
                    self.assertEqual(unknown_group.evaluation_reason, "optional_group_not_recorded")
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), before)
        with self.assertRaises(ValueError):
            analyze_scenario(declarations, "optional_feature")
        self.assertEqual(sum(d.canonical_package_name == "shared" for d in declarations), 4)

    def test_target_markers_require_explicit_environment(self):
        self.db.executemany("""
            INSERT INTO repo_dependencies (repository_id, dependency_name, ecosystem, dependency_scope,
                raw_declaration, source_type, environment_marker)
            VALUES (1,?,'pypi','runtime',?,'pep621.dependencies',?)
        """, [
            ("python", "python", 'python_version >= "3.11"'),
            ("full", "full", 'python_full_version >= "3.11.4"'),
            ("os", "os", 'sys_platform == "linux" and platform_system == "Linux" and os_name == "posix"'),
            ("combo", "combo", '(python_version < "3.10" or python_version >= "3.11") and '
                               'platform_machine == "x86_64" and implementation_name == "cpython"'),
        ])
        declarations = load_declarations(self.db)
        original_markers = [d.environment_marker for d in declarations]

        def evaluate(**kwargs):
            return {r.declaration.stored_package_name: r for r in
                    analyze_scenario(declarations, "production", **kwargs)}

        confirmed = evaluate(target_python_version="3.11.8", target_platform="linux",
                             platform_machine="x86_64", implementation_name="CPython")
        self.assertTrue(all(r.applicability_status == Applicability.APPLICABLE for r in confirmed.values()))
        self.assertEqual(confirmed["full"].target_python_version, "3.11.8")
        self.assertEqual(confirmed["os"].target_platform, "linux")
        excluded = evaluate(target_python_version="3.10.9", target_platform="win32",
                            platform_machine="x86_64", implementation_name="cpython")
        self.assertTrue(all(r.applicability_status == Applicability.NOT_APPLICABLE for r in excluded.values()))
        partial = evaluate(target_python_version="3.11")
        self.assertEqual(partial["python"].applicability_status, Applicability.APPLICABLE)
        for name, missing in (("os", "sys_platform"), ("combo", "platform_machine"),
                              ("full", "python_full_version")):
            self.assertEqual(partial[name].applicability_status, Applicability.UNCONFIRMED)
            self.assertIn(missing, partial[name].evaluation_reason)
        self.assertEqual([d.environment_marker for d in load_declarations(self.db)], original_markers)

    def test_poetry_python_condition_combines_with_marker(self):
        files = {"pyproject.toml": """
[tool.poetry.dependencies]
sample = {version = "1", python = "^3.10 || ^4.0", markers = "sys_platform == 'darwin'"}
"""}
        deps, report = extract_dependencies(files, files.__getitem__)
        save_scan(self.db, 1, deps, report)
        decl, = load_declarations(self.db)

        def analyze(version, platform):
            result, = analyze_scenario([decl], "production", target_python_version=version,
                                       target_platform=platform)
            return result

        self.assertEqual(decl.python_condition, "^3.10 || ^4.0")
        self.assertEqual(analyze("4.1.0", "macos").applicability_status, Applicability.APPLICABLE)
        self.assertEqual(analyze("3.9.9", "macos").evaluation_reason, "python_condition_false")
        self.assertEqual(analyze("4.1.0", "linux").evaluation_reason, "environment_marker_false")
        self.assertEqual(analyze("4.1", "macos").applicability_status, Applicability.UNCONFIRMED)
        self.assertEqual(analyze(None, "linux").applicability_status, Applicability.NOT_APPLICABLE)

    def test_audit_keeps_legacy_and_unparseable_conditions_unconfirmed(self):
        self.db.execute("""
            INSERT INTO repo_dependencies (repository_id,dependency_name,ecosystem)
            VALUES (1,'legacy','pypi')
        """)
        self.db.execute("""
            INSERT INTO repo_dependencies (repository_id,dependency_name,ecosystem,dependency_scope,
                raw_declaration,environment_marker,python_condition)
            VALUES (1,'invalid','pypi','runtime','invalid','unknown syntax','dynamic')
        """)
        legacy, invalid = analyze_scenario(load_declarations(self.db), "audit")
        self.assertEqual(legacy.declaration.dependency_scope, "unknown")
        self.assertEqual(legacy.evaluation_reason, "legacy_missing_raw_declaration")
        self.assertEqual(legacy.applicability_status, Applicability.UNCONFIRMED)
        self.assertEqual(invalid.applicability_status, Applicability.UNCONFIRMED)
        self.assertIn("unsupported_python_condition", invalid.evaluation_reason)
        self.assertIn("unsupported_environment_marker", invalid.evaluation_reason)

    def add_constraints(self, rows):
        self.db.executemany("""
            INSERT INTO repo_dependencies (repository_id,dependency_name,ecosystem,
                version_constraint,dependency_scope,source_file,source_type,
                raw_declaration,environment_marker)
            VALUES (?,?,'pypi',?,?,?,?,?,?)
        """, [(repo, name, constraint, scope, path, source, name, marker)
              for repo, name, constraint, scope, path, source, marker in rows])

    def test_pep440_version_intersections_and_direct_references(self):
        cases = [
            ([">=1", "<2"], "compatible"),
            ([">=2", "<1"], "conflict"),
            (["==1", "!=1"], "conflict"),
            (["~=1.4.5", ">=1.5"], "conflict"),
            (["~=1.4.5", "==1.4.8"], "compatible"),
            ([">=1", "<=2", "!=1"], "compatible"),
            ([">=1", ">=1"], "compatible"),
            ([">=1", ""], "unconfirmed"),
            ([">=1", "@ git+https://example.invalid/foo.git"], "unconfirmed"),
            ([">=1", "@ https://example.invalid/foo.whl"], "unconfirmed"),
            ([">=1.0rc1", "<=1.0rc2"], "compatible"),
            ([">=1.0rc1", "<1.0"], "conflict"),
            ([">1", "<1.0.1"], "compatible"),
            (["==1.*", "!=1.*"], "conflict"),
            ([">=2,<1"], "unconfirmed"),
            ([""], "unconfirmed"),
        ]
        self.add_constraints([
            (1, f"pkg-{index}", constraint, "runtime", f"manifest-{offset}", "requirements", "")
            for index, (constraints, _) in enumerate(cases)
            for offset, constraint in enumerate(constraints)
        ])
        results = analyze_version_constraints(load_declarations(self.db), "production")
        for result, (constraints, expected) in zip(results, cases, strict=True):
            with self.subTest(constraints=constraints):
                self.assertEqual(result.status, expected)
                self.assertEqual(result.original_constraints, tuple(constraints))
                if expected == "conflict":
                    self.assertEqual(result.conflict_declaration_ids, result.declaration_ids)
                    self.assertEqual(result.reason, "empty_version_intersection")
                    self.assertTrue(result.recommendation)
                elif expected == "unconfirmed":
                    self.assertFalse(result.conflict_declaration_ids)
                    if any(c.startswith("@") for c in constraints):
                        self.assertEqual(result.reason, "direct_reference_version_unknown")
                        self.assertEqual(result.intersection_result, tuple(constraints))

    def test_conditions_and_environment_do_not_mix(self):
        self.add_constraints([
            (1, "foo", ">=2", "runtime", "old.txt", "requirements", 'python_version < "3.11"'),
            (1, "foo", "<1", "runtime", "new.txt", "requirements", 'python_version >= "3.11"'),
            (1, "bar", "<1", "runtime", "linux.txt", "requirements", 'sys_platform == "linux"'),
            (1, "bar", ">=2", "runtime", "win.txt", "requirements", 'sys_platform == "win32"'),
        ])
        decls = load_declarations(self.db)
        for python, platform, expected in [("3.10.9", "win32", [(1,), (4,)]),
                                           ("3.11.8", "linux", [(2,), (3,)])]:
            result = analyze_version_constraints(decls, "production",
                                                 target_python_version=python, target_platform=platform)
            self.assertEqual([r.declaration_ids for r in result], expected)
            self.assertTrue(all(r.status == ConstraintStatus.COMPATIBLE for r in result))
            self.assertEqual(result[0].target_python_full_version, python)
            self.assertEqual(result[0].target_python_version, python.rsplit(".", 1)[0])
        for result in analyze_version_constraints(decls, "production"):
            self.assertEqual(result.status, ConstraintStatus.UNCONFIRMED)
            self.assertIn("missing_environment", result.reason)
            self.assertFalse(result.applicable_declaration_ids)
            self.assertEqual(result.normalized_constraints, (None, None))

    def test_scope_optional_groups_and_repository_isolation(self):
        self.add_constraints([
            (1, "Foo", ">=1", "runtime", "runtime.txt", "requirements", ""),
            (1, "foo", "<1", "dev", "dev.txt", "requirements", ""),
            (1, "foo", "<1", "unknown", "other.txt", "requirements", ""),
            (1, "foo", "<2", "optional", "pyproject.toml", "pep621.optional.first", ""),
            (1, "foo", ">=2", "optional", "pyproject.toml", "pep621.optional.second", ""),
            (2, "foo", "<1", "runtime", "manifest.txt", "requirements", ""),
        ])
        decls = load_declarations(self.db)
        production = analyze_version_constraints(decls, "production")
        self.assertEqual([r.declaration_ids for r in production], [(1,), (6,)])
        self.assertTrue(all(r.status == ConstraintStatus.COMPATIBLE for r in production))
        development = analyze_version_constraints(decls, "development")
        self.assertEqual(development[0].conflict_declaration_ids, (1, 2))
        for group, ids in [("first", (1, 4)), ("second", (1, 5))]:
            result = analyze_version_constraints(decls, "optional_feature", selected_optional_group=group)[0]
            self.assertEqual(result.declaration_ids, ids)
            self.assertEqual(result.optional_group, group)
            self.assertEqual(result.status, ConstraintStatus.COMPATIBLE)
        combined = analyze_version_constraints(
            decls, "optional_feature", selected_optional_groups=["first", "second"])[0]
        self.assertEqual(combined.declaration_ids, (1, 4, 5))
        self.assertEqual(combined.conflict_declaration_ids, (4, 5))
        self.assertEqual(combined.optional_groups, ("first", "second"))
        audit = analyze_version_constraints(decls, "audit")
        self.assertEqual(len(audit), 6)
        self.assertFalse(any(r.status == ConstraintStatus.CONFLICT for r in audit))
        unknown = next(r for r in audit if r.declaration_ids == (3,))
        self.assertEqual(unknown.reason, "unknown_scope_coinstallation")

    def test_conflict_traces_original_files_and_preserves_source_rows(self):
        self.add_constraints([
            (1, "foo", ">=2", "runtime", "requirements-runtime.txt", "requirements", ""),
            (1, "foo", "<1", "runtime", "pyproject.toml", "pep621.dependencies", ""),
            (1, "foo", "!=99", "runtime", "setup.cfg", "setup.cfg.install_requires", ""),
        ])
        before = self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall()
        result, = analyze_version_constraints(load_declarations(self.db), "production")
        self.assertEqual(result.repository_id, 1)
        self.assertEqual(result.normalized_package_name, "foo")
        self.assertEqual(result.declaration_ids, (1, 2, 3))
        self.assertEqual(result.conflict_declaration_ids, (1, 2))
        sources = [(row.dependency_id, row.declaration.source_file, row.declaration.version_constraint)
                   for row in result.declarations if row.dependency_id in result.conflict_declaration_ids]
        self.assertEqual(sources, [(1, "requirements-runtime.txt", ">=2"), (2, "pyproject.toml", "<1")])
        self.assertEqual(self.db.execute("SELECT * FROM repo_dependencies ORDER BY id").fetchall(), before)

    def test_monorepo_components_are_separate_installation_units(self):
        self.add_constraints([
            (1, "foo", ">=2", "runtime", "component-a/pyproject.toml", "pep621.dependencies", ""),
            (1, "foo", "<1", "runtime", "component-b/pyproject.toml", "pep621.dependencies", ""),
        ])
        results = analyze_version_constraints(load_declarations(self.db), "production")
        self.assertEqual([(r.installation_root, r.status) for r in results], [
            ("component-a", ConstraintStatus.COMPATIBLE),
            ("component-b", ConstraintStatus.COMPATIBLE),
        ])
