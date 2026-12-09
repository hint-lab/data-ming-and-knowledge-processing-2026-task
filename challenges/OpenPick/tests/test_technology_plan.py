"""Isolated repository fixtures and real app.py checks for Pick plans."""

from contextlib import closing
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from algorithms.dependency_dataset import build_dataset_snapshot
from services.apriori_evidence import build_rule_evidence
from services import recommendation as rec, technology_plan as plan
from services.requirement_analysis import RequirementAnalysis, TechnicalRole


WEB = TechnicalRole("Web 框架", "Web Framework", "python web framework")
MAP = TechnicalRole("地理数据可视化", "Data Visualization", "geospatial")
PARCEL = (
    TechnicalRole("跨公司驿站网点数据接入", "快递网点数据", "parcel pickup point carrier api"),
    TechnicalRole("地址解析与地理编码", "地址解析", "address geocoding"),
    TechnicalRole("站点位置查询", "地理检索", "geospatial"),
)
REFERENCES = Path(__file__).resolve().parents[1]


def repository_ids(result):
    return [tuple(match.candidate.repository_id if match else None for match in item.assignments)
            for item in result.plans]


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class PlanServiceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.sources = plan.PlanSources(root / "test.db", root, root, root,
                                        root / "rules.jsonl", root / "runtime.json")
        self.request = rec.RecommendationRequest("Confirmed fixture", technology_preferences=("Python",))
        with closing(sqlite3.connect(self.sources.database)) as db:
            db.executescript("""
                CREATE TABLE repositories (id INTEGER PRIMARY KEY, full_name, description, html_url, language);
                CREATE TABLE technologies (id INTEGER PRIMARY KEY, name, category);
                CREATE TABLE repo_technologies (repository_id, technology_id);
                CREATE TABLE technology_identifiers (id, technology_id, identifier_type, canonical_key, source, verified);
                CREATE TABLE dependency_scans (repository_id, report);
                CREATE TABLE repo_dependencies (
                    id INTEGER PRIMARY KEY, repository_id, dependency_name, ecosystem, version_constraint,
                    dependency_scope, source_file, source_type, raw_declaration, python_condition, environment_marker);
                INSERT INTO repositories VALUES
                    (1,'test/both','WSGI web framework and geospatial data visualization','https://github.com/test/both','Python'),
                    (2,'test/web','ASGI web framework','https://github.com/test/web','Python'),
                    (3,'test/maps','Geospatial data visualization library','https://github.com/test/maps','Python'),
                    (4,'test/mention','Geospatial data visualization','https://github.com/test/mention','Python'),
                    (5,'test/support','Source of the sample rule','https://github.com/test/support','Python');
                INSERT INTO technologies VALUES
                    (11,'Web Framework','Web Framework'),(12,'Data Visualization','Data Visualization'),
                    (13,'ASGI','Web Framework'),(14,'Library','Data Visualization');
                INSERT INTO repo_technologies VALUES (1,11),(1,12),(2,11),(2,13),(3,12),(3,14);
                INSERT INTO technology_identifiers VALUES
                    (21,11,'github_name','test/web','verified source A',1),
                    (22,11,'pypi','tool-web','verified source B',1),
                    (23,12,'github_name','test/maps','verified source C',1),
                    (24,12,'pypi','tool-map','verified source D',1);
                INSERT INTO repo_dependencies VALUES
                    (31,2,'shared','pypi','<2','runtime','requirements.txt','requirements.txt','shared<2','',''),
                    (32,3,'shared','pypi','>=2','runtime','deploy/requirements.txt','requirements.txt','shared>=2; sys_platform == "linux"','','sys_platform == "linux"'),
                    (33,5,'tool-web','pypi',null,'runtime','requirements.txt','requirements.txt','tool-web','',''),
                    (34,5,'tool-map','pypi',null,'runtime','requirements.txt','requirements.txt','tool-map','',''),
                    (35,5,'third','pypi',null,'runtime','requirements.txt','requirements.txt','third','',''),
                    (36,2,'tool-map','pypi','>=1','runtime','requirements.txt','requirements.txt','tool-map>=1','',''),
                    (37,2,'internal','pypi','<1','runtime','requirements.txt','requirements.txt','internal<1','',''),
                    (38,2,'internal','pypi','>=1','runtime','setup.py','setup.py','internal>=1','','');
            """)
            db.commit()
            _, _, _, snapshot = build_dataset_snapshot(db)
        rules = (
            build_rule_evidence(snapshot, ("tool-map",), ("tool-web",)),
            build_rule_evidence(snapshot, ("tool-map", "tool-web"), ("third",)),
        )
        self.sources.rules.write_text("".join(json.dumps(row) + "\n" for row in rules), encoding="utf-8")
        write_json(self.sources.runtime_snapshot, snapshot)
        db_hash = sha(self.sources.database)
        manifest = root / "feature_manifest.json"
        write_json(manifest, dict(dataset_version="fixture", feature_version="fixture-1",
                                  database_sha256=db_hash, repository_ids=list(range(1, 6))))
        write_json(root / "versions.json", dict(
            dataset="fixture", apriori_versions=[snapshot["dataset_version"]],
            apriori_transaction_counts=[len(snapshot["transactions"])], input_sha256={
                "data\\openpick.db": db_hash, "data\\apriori_v4\\runtime_evidence.jsonl": sha(self.sources.rules),
            }))
        self.provenance = dict(database=str(self.sources.database.resolve()), database_sha256=db_hash,
                               dataset_version="fixture", feature_version="fixture-1",
                               feature_manifest=str(manifest), feature_manifest_sha256=sha(manifest), repository_count=5)
        self.seen = []
        self.results = {WEB.search_text: (1, 2), MAP.search_text: (1, 3, 4), "specific tools": (2, 3),
                        "only maps": (3,), "only weak map": (4,), "missing": ()}

    def recall(self, request):
        self.seen.append(request)
        ids = self.results[request.search_description]
        candidates = []
        with closing(sqlite3.connect(self.sources.database.as_uri() + "?mode=ro", uri=True)) as db:
            deps = rec.EvidenceProviders().dependency(db, ids, self.provenance, request)
            for rank, pid in enumerate(ids, 1):
                name, description, url = db.execute(
                    "SELECT full_name, description, html_url FROM repositories WHERE id=?", (pid,)).fetchone()
                candidates.append(rec.Candidate(
                    pid, name, url, description, rank, .5, ("example",), {"status": "unavailable"},
                    {"status": "low_confidence", "purpose": None}, {"status": "no_match"}, deps[pid],
                    {"retrieval": "fixture recall"}, (), self.provenance, {}))
        return rec.RecommendationResult(request, "ok" if ids else "no_candidates", tuple(candidates),
                                        data_provenance=self.provenance)

    def generate(self, roles=(WEB, MAP), **params):
        return plan.generate_plans(params.pop("request", self.request), roles, sources=self.sources,
                                   recommend=params.pop("recommend", self.recall), **params)

    def test_bounded_alternatives_with_independent_multi_role_evidence(self):
        result = self.generate()
        combos = repository_ids(result)
        self.assertEqual(combos[0], (1, 1))
        self.assertEqual(len(combos), 3)
        self.assertEqual(len({frozenset(row) for row in combos}), len(combos))
        self.assertEqual(repository_ids(self.generate()), combos)
        first = result.plans[0].assignments
        self.assertEqual([role.function_phrase for role in first], ["web framework", "geospatial data visualization"])
        self.assertEqual([[tag["technology_id"] for tag in row.tags] for row in first], [[11], [12]])
        self.assertEqual([row.candidate.classification_evidence["status"] for row in first], ["low_confidence"] * 2)
        self.assertEqual([row.search_description for row in self.seen[:2]], [WEB.search_text, MAP.search_text])
        self.assertEqual([row.required_features for row in self.seen[:2]], [(WEB.feature,), (MAP.feature,)])
        self.assertTrue(all(row.technology_preferences == ("Python",) for row in self.seen))
        self.assertEqual(self.generate(()).status, "invalid_request")

    def test_weak_description_tag_or_search_only_is_not_coverage(self):
        result = self.generate((replace(MAP, search_text="only weak map"),))
        self.assertEqual(result.roles[0].status, "pending")
        self.assertFalse(result.plans)
        missing = replace(WEB, feature="run checkout", search_text="missing")
        result = self.generate((missing, replace(MAP, search_text="only maps")))
        self.assertEqual(repository_ids(result), [(None, 3)])
        self.assertEqual(result.roles[0].status, "uncovered")
        self.assertEqual(self.generate((replace(MAP, feature="render browser maps", search_text="only maps"),))
                         .roles[0].status, "pending")

    def test_repair_search_recovers_a_role_without_changing_its_feature(self):
        missing = replace(MAP, search_text="missing")
        self.assertEqual(repository_ids(self.generate((WEB, missing))), [(1, None), (2, None)])
        aliases = (missing.feature, missing.category, *plan._aliases(missing.feature))
        self.results.update(dict.fromkeys(aliases, (3, 4)))
        repaired = self.generate((WEB, missing), repair_roles=(1,))
        self.assertEqual(repaired.roles[1].role, missing)
        self.assertEqual(repaired.roles[1].status, "supported")
        self.assertEqual(repository_ids(repaired), [(1, 3), (2, 3)])

    def test_recall_failure_and_version_mismatch_keep_other_role(self):
        def broken(request):
            if request.search_description == WEB.search_text:
                raise OSError("recall down")
            return self.recall(request)

        with self.assertLogs(plan.LOGGER, level="ERROR"):
            result = self.generate(recommend=broken)
        self.assertEqual([role.status for role in result.roles], ["unavailable", "supported"])
        self.assertTrue(all(ids[0] is None for ids in repository_ids(result)))

        def mixed(request):
            row = self.recall(request)
            if request.search_description == WEB.search_text:
                return replace(row, candidates=(replace(
                    row.candidates[0], data_provenance=self.provenance | {"dataset_version": "other"}),))
            return row

        with self.assertLogs(plan.LOGGER, level="WARNING"):
            self.assertEqual(self.generate(recommend=mixed).roles[0].status, "unavailable")
        self.provenance["database_sha256"] = "other"
        with self.assertLogs(plan.LOGGER, level="WARNING"):
            self.assertFalse(self.generate().plans)

    def test_archive_failure_is_independent(self):
        selected = (replace(WEB, search_text="specific tools"), replace(MAP, search_text="only maps"))
        self.sources.rules.write_text("", encoding="utf-8")
        with self.assertLogs(plan.LOGGER, level="ERROR"):
            result = self.generate(selected)
        picked = result.plans[0]
        self.assertEqual(picked.association["status"], "unavailable")
        self.assertEqual(picked.dependency["by_repository"][2]["status"], "available")

    def test_complete_rule_requires_verified_identity_and_multiple_projects(self):
        roles = (replace(WEB, search_text="specific tools"), replace(MAP, search_text="only maps"))
        result = self.generate(roles)
        evidence = result.plans[0].association
        self.assertEqual(evidence["status"], "matched")
        self.assertEqual(len(evidence["rules"]), 1)
        rule = evidence["rules"][0]
        self.assertEqual(rule["antecedents"], ["tool-map"])
        self.assertEqual(rule["consequents"], ["tool-web"])
        self.assertEqual(rule["projects"][0]["repository_id"], 5)
        self.assertEqual(rule["transaction_count"], result.runtime_archive["transaction_count"])
        self.assertEqual({row["repository_id"] for row in rule["mapped_technologies"]}, {2, 3})
        self.assertFalse(evidence["support_only"])
        with patch.object(plan, "read_plan_identities", return_value=[]):
            evidence = self.generate(roles).plans[0].association
        self.assertEqual(evidence["status"], "identity_pending")
        self.assertFalse(evidence["rules"])
        self.assertEqual(evidence["unidentified"], (2, 3))
        with (patch.object(plan, "read_plan_identities", side_effect=sqlite3.OperationalError("fixture error")),
              self.assertLogs(plan.LOGGER, level="ERROR")):
            picked = self.generate(roles).plans[0]
        self.assertEqual(picked.association["status"], "identity_unavailable")
        self.assertEqual(picked.dependency["by_repository"][2]["status"], "available")

    def test_conflicts_and_environment_or_coinstallation_unknown(self):
        roles = (replace(WEB, search_text="specific tools"), replace(MAP, search_text="only maps"))
        result = self.generate(roles).plans[0]
        self.assertEqual(result.dependency["mapped_package_edges"][0]["source_repository"], 2)
        self.assertEqual(result.dependency["mapped_package_edges"][0]["target_repository"], 3)
        overlap = result.dependency["shared_packages"][0]
        self.assertEqual(overlap["status"], "unconfirmed")
        self.assertIn("共同安装上下文未确认", overlap["reason"])
        self.assertIn((3, 32, "deploy"), overlap["references"])
        self.assertTrue(any(group["status"] == "conflict" and set(group["conflict_declaration_ids"]) == {37, 38}
                            for group in result.dependency["by_repository"][2]["version_intersections"]))

        common = (plan.SharedInstallation(((2, "."), (3, "deploy")), "fixture release manifests"),)
        uncertain = self.generate(roles, shared_installations=common).plans[0]
        checked = uncertain.dependency["shared_packages"][0]
        self.assertEqual(checked["status"], "unconfirmed")
        self.assertIn("missing_environment", checked["reason"])
        linux = replace(self.request, environment=rec.TargetEnvironment("3.11.8", "linux", "x86_64", "cpython"))
        checked = self.generate(roles, request=linux, shared_installations=common).plans[0]
        conflict = checked.dependency["shared_packages"][0]
        self.assertEqual(conflict["status"], "conflict")
        self.assertEqual(set(conflict["conflicts"]), {31, 32})
        self.assertEqual(conflict["context"], "fixture release manifests")
        self.assertEqual([row.candidate.repository_id for row in checked.assignments], [2, 3])


class PlanPageTests(unittest.TestCase):
    def setUp(self):
        configured = patch("services.requirement_analysis.analysis_enabled", return_value=True)
        configured.start()
        self.addCleanup(configured.stop)
        self.page = AppTest.from_file(str(REFERENCES / "app.py"), default_timeout=30).run()
        self.page.sidebar.radio[0].set_value("智能选型 Pick").run()
        self.assertFalse(self.page.exception)

    def button(self, label):
        return next(button for button in self.page.button if button.label == label)

    def analyze(self, original, roles):
        analysis = RequirementAnalysis("fixture-response", "已确认目标", roles, ("Python",), ())
        with patch("services.requirement_analysis.analyze_requirement", return_value=analysis) as model:
            self.page.text_area(key="pick_original").set_value(original)
            self.button("分析需求").click().run()
            model.assert_called_once()
        self.assertFalse(self.page.exception)
        self.assertFalse(any(button.label == "生成技术方案" for button in self.page.button))

    def generate(self):
        with patch("services.requirement_analysis.analyze_requirement") as model:
            self.page.button(key="pick_generate_plans").click().run()
            model.assert_not_called()
        self.assertFalse(self.page.exception)
        return self.page.session_state["pick_plan_result"]

    def test_actual_multirole_comparison_selection_and_invalidation(self):
        self.analyze("需要 Python Web 服务以及地理数据可视化，展示已有地理数据。", (WEB, MAP))
        self.button("确认并获取推荐").click().run()
        result = self.generate()
        combos = repository_ids(result)
        self.assertEqual(combos, [(98, 69), (98, 68), (106, 69)])
        self.assertEqual([row.status for row in result.roles], ["supported", "supported"])
        self.assertEqual([item.value for item in self.page.subheader].count("方案比较"), 1)
        self.assertEqual(result.runtime_archive["transaction_count"], 81)
        self.page.selectbox(key="pick_plan_view").select_index(1).run()
        self.page.button(key="pick_select_plan").click().run()
        self.assertFalse(self.page.exception)
        self.assertIn("当前会话已选择方案 2", [e.value for e in self.page.success])
        self.assertIn("方案 2 · 共现证据", [e.label for e in self.page.expander])
        self.assertTrue(any("规则标识" in e.value for e in self.page.text))
        self.assertTrue(any("声明原文" in e.value.columns for e in self.page.dataframe))
        self.assertTrue(any("拒判" in e.value for e in self.page.markdown))
        chosen = result.plans[1]
        self.assertEqual(chosen.association["status"], "identity_pending")
        self.assertFalse(chosen.association["rules"])
        rule = chosen.association["support_only"][0]
        self.assertEqual((rule["antecedents"], rule["consequents"]), (["seaborn"], ["matplotlib", "pandas"]))
        self.assertEqual(rule["selected_support"], (68,))
        with closing(sqlite3.connect(rec.DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
            for match in chosen.assignments:
                pid = match.candidate.repository_id
                self.assertEqual((match.project["full_name"], match.project["description"]), db.execute(
                    "SELECT full_name, description FROM repositories WHERE id=?", (pid,)).fetchone())
                for tag in match.tags:
                    self.assertEqual(db.execute("""SELECT t.name FROM technologies t JOIN repo_technologies rt
                        ON rt.technology_id=t.id WHERE rt.repository_id=? AND t.id=?""",
                        (pid, tag["technology_id"])).fetchone(), (tag["name"],))
            for did, pid in ((5981, 98), (12937, 68), (12938, 68), (12939, 68)):
                direct = chosen.dependency["by_repository"][pid]
                declaration = next(row["declaration"] for row in direct["declarations"] if row["dependency_id"] == did)
                self.assertEqual(db.execute("SELECT raw_declaration, source_file FROM repo_dependencies WHERE id=? "
                                            "AND repository_id=?", (did, pid)).fetchone(),
                                 (declaration["raw_declaration"], declaration["source_file"]))
        self.page.selectbox[0].select_index(1).run()
        self.page.run()
        self.assertEqual(self.page.session_state["pick_plan_selection"], chosen.plan_id)
        env_field = next(field for field in self.page.text_input if field.label == "目标 Python 版本")
        env_field.set_value("3.11.8")
        self.button("确认并获取推荐").click().run()
        self.assertFalse(self.page.exception)
        self.assertNotIn("pick_plan_selection", self.page.session_state)
        self.assertNotIn("pick_plan_result", self.page.session_state)

        with (patch.object(plan, "generate_plans", side_effect=OSError("fixture error")),
              self.assertLogs("ui.pick_page", level="ERROR")):
            self.page.button(key="pick_generate_plans").click().run()
        self.assertIn("可再次点击生成", self.page.error[0].value)
        self.assertNotIn("pick_plan_result", self.page.session_state)
        latest = self.generate()
        self.assertEqual(latest.request.environment.target_python_version, "3.11.8")
        self.page.button(key="pick_select_plan").click().run()
        with patch.object(plan, "snapshot_stamp", return_value=latest.snapshot + (("fixture", "", ""),)):
            self.page.run()
        self.assertFalse(self.page.exception)
        self.assertNotIn("pick_plan_result", self.page.session_state)
        self.assertNotIn("pick_plan_selection", self.page.session_state)
        self.generate()
        self.analyze("需要 Python Web 服务以及地理数据可视化，展示已有地理数据。", (WEB, MAP))
        self.assertNotIn("pick_plan_result", self.page.session_state)

    def test_actual_coverage_shortage_keeps_candidate_entry(self):
        self.analyze("我想开发一个跨公司的快递驿站查询平台", PARCEL)
        self.button("确认并获取推荐").click().run()
        result = self.generate()
        self.assertEqual(result.status, "no_plan")
        self.assertEqual([row.status for row in result.roles], ["pending", "uncovered", "pending"])
        self.assertEqual([[match.candidate.repository_id for match in row.matches] for row in result.roles],
                         [[103, 97, 38], [], [69, 68]])
        self.assertFalse(result.plans)
        copy = "\n".join(e.value for e in self.page.text)
        self.assertIn("地址解析与地理编码 · 无覆盖", copy)
        self.assertIn("站点位置查询 · 功能待确认", copy)
        self.page.selectbox[0].select_index(2).run()
        self.assertFalse(self.page.exception)
        self.assertEqual([candidate.repository_id for candidate in self.page.session_state["pick_result"].candidates],
                         [69, 68])
        self.assertTrue(any(button.label == "查看项目详情" for button in self.page.button))
