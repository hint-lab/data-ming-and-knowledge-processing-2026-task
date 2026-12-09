from dataclasses import replace
import ast
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from services import recommendation, sop_guide, technology_plan
from services.requirement_analysis import RequirementAnalysis
from tests.test_technology_plan import MAP, PARCEL, WEB


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "需要 Python Web 服务以及地理数据可视化，展示已有地理数据。"
QUESTION = "待核对 · 地理数据是否为 WGS 84 点要素？"


class GuideServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = technology_plan.generate_plans(recommendation.RecommendationRequest(ORIGINAL), (WEB, MAP))
        cls.selected = cls.result.plans[1]

    def test_matches_real_assignments_in_either_role_order(self):
        result, selected = self.result, self.selected
        self.assertEqual(tuple(item.candidate.repository_id for item in selected.assignments), (98, 68))
        guide = sop_guide.generate_guide(result, selected.plan_id)
        self.assertEqual(guide.status, "ready")
        self.assertEqual(guide.template["id"], "pyramid-geoplot-point-map")
        self.assertEqual(guide.template["version"], "1.1.0")
        reordered = replace(result, roles=result.roles[::-1],
                            plans=(replace(selected, assignments=selected.assignments[::-1]),))
        self.assertEqual(sop_guide.generate_guide(reordered, selected.plan_id).template, guide.template)

    def test_scope_rejects_incompatible_assignments_and_conditions(self):
        result, selected = self.result, self.selected
        wrong_roles = replace(result, roles=result.roles[::-1])
        for changed, plan in (
            (result, result.plans[0]),
            (wrong_roles, selected),
            (replace(result, provenance=result.provenance | {"dataset_version": "fixture"}), selected),
            (replace(result, request=replace(result.request, scenario=recommendation.Scenario.AUDIT)), selected),
            (replace(result, request=replace(result.request, optional_groups=("extra",))), selected),
            (replace(result, request=replace(result.request, environment=recommendation.TargetEnvironment("3.6"))),
             selected),
            (replace(result, request=replace(result.request, environment=recommendation.TargetEnvironment(
                implementation_name="pypy"))), selected),
        ):
            with self.subTest(plan=plan.plan_id, request=changed.request, roles=changed.roles[0].role):
                self.assertEqual(sop_guide.generate_guide(changed, plan.plan_id).status, "no_template")

    def test_invalid_template_returns_distinct_error_with_plan(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(sop_guide.generate_guide(self.result, self.selected.plan_id,
                                                     template_directory=folder).status, "no_template")
            template_file = folder / "invalid.json"
            for contents in ("{", '{"id":"missing-schema"}'):
                template_file.write_text(contents, encoding="utf-8")
                with self.assertLogs(sop_guide.__name__, level="ERROR"):
                    guide = sop_guide.generate_guide(self.result, self.selected.plan_id, template_directory=folder)
                self.assertEqual(guide.status, "template_error")
                self.assertIs(guide.plan, self.selected)
                self.assertIsNone(guide.template)

    def test_example_data_and_python_syntax(self):
        template = sop_guide.generate_guide(self.result, self.selected.plan_id).template
        steps = template["steps"]
        self.assertEqual([step["id"] for step in steps], ["preflight", "sample", "web", "plot", "handoff", "verify"])
        geojson = json.loads(steps[1]["example"]["code"])
        self.assertEqual(geojson["type"], "FeatureCollection")
        self.assertEqual(len(geojson["features"]), 2)
        for feature, name, coordinates in zip(geojson["features"], ("A", "B"),
                                              ([116.39, 39.91], [116.42, 39.93]), strict=True):
            self.assertEqual(feature["type"], "Feature")
            self.assertEqual(feature["properties"]["name"], name)
            self.assertEqual(feature["geometry"], {"type": "Point", "coordinates": coordinates})
        for step in steps[2:4]:
            example = step["example"]
            ast.parse(example["code"], filename=example["file"])
        self.assertIn("'/map.png'", steps[2]["example"]["code"])
        self.assertEqual(steps[4]["example"]["file"], "publish_map.ps1")
        self.assertEqual(set(template["sample_run"]["examples"]), {"sample", "web", "plot", "handoff"})

    def test_reproduction_bundle_contains_the_displayed_version_and_locked_environments(self):
        template = sop_guide.generate_guide(self.result, self.selected.plan_id).template
        with ZipFile(BytesIO(sop_guide.sample_reproduction_bundle(template))) as bundle:
            self.assertEqual(json.loads(bundle.read("template.json")), template)
            self.assertEqual(set(bundle.namelist()), {"template.json", "README.md", "reproduce.py",
                                                    "requirements-web.txt", "requirements-plot.txt"})
            web = bundle.read("requirements-web.txt").lower()
            plot = bundle.read("requirements-plot.txt").lower()
            self.assertIn(b"pyramid==2.0.2 --hash=sha256:", web)
            self.assertNotIn(b"geoplot==", web)
            self.assertIn(b"geoplot==0.5.1 --hash=sha256:", plot)
            self.assertNotIn(b"pyramid==", plot)


class BuildPageTests(unittest.TestCase):
    def setUp(self):
        configured = patch("services.requirement_analysis.analysis_enabled", return_value=True)
        configured.start()
        self.addCleanup(configured.stop)
        self.page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def navigate(self, page):
        self.page.sidebar.radio(key="openpick_navigation").set_value(page).run()
        self.assertFalse(self.page.exception)

    def button(self, label):
        return next(button for button in self.page.button if button.label == label)

    def analyze(self, original, roles):
        analysis = RequirementAnalysis("fixture-response", "已有地理数据的 Web 展示", roles, ("Python",), (QUESTION,))
        self.page.text_area(key="pick_original").set_value(original)
        with patch("services.requirement_analysis.analyze_requirement", return_value=analysis) as model:
            self.button("分析需求").click().run()
            model.assert_called_once()
        self.assertFalse(self.page.exception)

    def generate(self, original=ORIGINAL, roles=(WEB, MAP)):
        self.navigate("智能选型 Pick")
        self.analyze(original, roles)
        self.button("确认并获取推荐").click().run()
        self.page.button(key="pick_generate_plans").click().run()
        self.assertFalse(self.page.exception)
        return self.page.session_state["pick_plan_result"]

    def select(self, index):
        self.page.selectbox(key="pick_plan_view").select_index(index).run()
        self.page.button(key="pick_select_plan").click().run()
        self.assertFalse(self.page.exception)

    def open_build(self):
        self.page.button(key="pick_open_build").click().run()
        self.assertFalse(self.page.exception)
        self.assertEqual(self.page.sidebar.radio(key="openpick_navigation").value, "实践指南 Build")

    def assert_no_guide(self):
        self.assertFalse(self.page.code)
        self.assertFalse(self.page.get("download_button"))
        self.assertFalse(any("核对环境、发行包与依赖" in item.label for item in self.page.expander))

    def test_direct_entry_without_selection_and_back(self):
        self.navigate("实践指南 Build")
        self.assertIn("当前没有有效的已选方案", self.page.info[0].value)
        self.assert_no_guide()
        self.page.button(key="build_back_to_pick").click().run()
        self.assertEqual(self.page.sidebar.radio(key="openpick_navigation").value, "智能选型 Pick")

    def test_real_pick_to_build_rerun_role_change_and_switch_to_unmatched(self):
        result = self.generate()
        self.assertFalse(any(button.key == "pick_open_build" for button in self.page.button))
        self.select(1)
        with (patch("services.requirement_analysis.analyze_requirement") as model,
              patch("services.technology_plan.generate_plans") as compose,
              patch("services.recommendation.recommend") as recall):
            self.open_build()
            self.page.run()
            model.assert_not_called()
            compose.assert_not_called()
            recall.assert_not_called()
        for value in ("Pylons/pyramid · 仓库 #98", "ResidentMario/geoplot · 仓库 #68",
                      "Web Framework · Web 框架", "Data Visualization · 地理数据可视化",
                      "依赖场景 · production", "目标Python · 未指定", "目标平台 · 未指定",
                      "目标架构 · 未指定", "目标实现 · 未指定", QUESTION):
            self.assertIn(value, "\n".join(item.value for item in self.page.text))
        captions = "\n".join(item.value for item in self.page.caption)
        self.assertIn(result.plans[1].plan_id, captions)
        self.assertIn(result.provenance["dataset_version"], captions)
        for label in ("版本 1.1.0", "当前方案匹配此参考模板", "AMD64", "官方 PyPI", "404、200、200、404"):
            self.assertIn(label, captions)
        self.assertEqual(len(self.page.get("download_button")), 1)
        steps = [panel for panel in self.page.expander if panel.label.partition(". ")[0].isdigit()]
        self.assertEqual(len(steps), 6)
        self.assertTrue(steps[0].proto.expanded)
        self.assertEqual(sum(item.value == "**完成标准**" for item in self.page.markdown), 6)

        self.page.button(key="build_back_to_pick").click().run()
        self.page.selectbox[0].select_index(1).run()
        self.assertEqual(self.page.session_state["pick_plan_selection"], result.plans[1].plan_id)
        self.navigate("实践指南 Build")
        self.assertIn("已选方案 2", [item.value for item in self.page.subheader])

        self.navigate("智能选型 Pick")
        self.select(0)
        self.open_build()
        self.assert_no_guide()
        self.assertIn("暂无适用", self.page.info[0].value)
        self.assertIn("已选方案 1", [item.value for item in self.page.subheader])
        self.assertTrue(any("仓库 #69" in item.value for item in self.page.text))
        self.assertFalse(any("仓库 #68" in item.value for item in self.page.text))

    def test_confirmed_environment_requirement_and_scenario_edits_invalidate(self):
        self.generate()
        for label, value, widget_type in (
            ("目标 Python 版本", "3.11.8", "text_input"),
            ("项目目标", "经编辑的目标", "text_input"),
            ("依赖场景", recommendation.Scenario.DEVELOPMENT, "radio"),
        ):
            self.select(1)
            next(item for item in getattr(self.page, widget_type) if item.label == label).set_value(value)
            self.button("确认并获取推荐").click().run()
            self.navigate("实践指南 Build")
            self.assertIn("当前没有有效的已选方案", self.page.info[0].value)
            self.assert_no_guide()
            self.navigate("智能选型 Pick")
            self.page.button(key="pick_generate_plans").click().run()
            self.assertFalse(self.page.exception)
            if label == "目标 Python 版本":
                self.select(1)
                self.open_build()
                self.assertIn("目标Python · 3.11.8", [item.value for item in self.page.text])
                steps = [panel for panel in self.page.expander if panel.label.partition(". ")[0].isdigit()]
                self.assertEqual(len(steps), 6)
                self.assertIn("实测范围为本模板当前版本", "\n".join(item.value for item in self.page.caption))
                self.navigate("智能选型 Pick")
        self.select(1)
        self.analyze(ORIGINAL, (WEB, MAP))
        self.navigate("实践指南 Build")
        self.assertIn("当前没有有效的已选方案", self.page.info[0].value)
        self.assert_no_guide()

    def test_build_invalidates_changed_snapshot_even_when_pick_is_not_rendered(self):
        result = self.generate()
        self.select(1)
        with patch.object(technology_plan, "snapshot_stamp", return_value=result.snapshot[:-1]):
            self.navigate("实践指南 Build")
        self.assertNotIn("pick_plan_selection", self.page.session_state)
        self.assert_no_guide()

    def test_home_input_invalidates_before_returning_to_pick(self):
        self.generate()
        self.select(1)
        self.navigate("首页 Home")
        self.page.text_area[0].set_value("Home 的新需求")
        self.button("创建项目").click().run()
        self.navigate("实践指南 Build")
        self.assertIn("当前没有有效的已选方案", self.page.info[0].value)
        self.assertNotIn("pick_plan_selection", self.page.session_state)
        self.assert_no_guide()

    def test_real_coverage_gaps_with_and_without_a_partial_selection(self):
        uncovered = (WEB, *PARCEL[:1])
        partial = self.generate(roles=uncovered)
        self.assertTrue(partial.plans and partial.plans[0].assignments[1] is None)
        self.select(0)
        self.open_build()
        self.assertIn("存在覆盖缺口", self.page.warning[-1].value)
        self.assertTrue(any("仓库 #98" in item.value for item in self.page.text))
        self.assertTrue(any(uncovered[1].feature in item.value for item in self.page.text))
        self.assert_no_guide()
        self.assertTrue(any(item.value == "还缺哪些组件" for item in self.page.subheader))
        self.assertTrue(any("当前检索词" in item.value for item in self.page.caption))
        self.button("帮我补齐缺失功能").click().run()
        self.assertTrue(any("从 Build 返回" in item.value for item in self.page.info))
        self.assertFalse(self.page.exception)
        revised = self.page.session_state["pick_plan_result"]
        self.assertIsNot(revised, partial)
        self.assertTrue(any("补查" in warning for warning in revised.roles[1].warnings))
        self.button("生成补齐步骤并继续").click().run()
        self.assertFalse(self.page.exception)
        self.assertTrue(any(item.value == "补齐步骤" for item in self.page.subheader))
        self.assertTrue(any("网点编号" in item.value for item in self.page.markdown))
        self.assertTrue(any("仓库 #98" in item.value for item in self.page.text))

        missing = self.generate("我想开发一个跨公司的快递驿站查询平台", PARCEL)
        self.assertFalse(missing.plans)
        self.navigate("实践指南 Build")
        self.assertIn("存在覆盖缺口", self.page.warning[-1].value)
        self.assertTrue(any("地址解析与地理编码" in item.value for item in self.page.text))
        self.assert_no_guide()
        self.page.button(key="build_back_to_pick").click().run()
        self.button("生成补齐步骤并继续").click().run()
        self.assertFalse(self.page.exception)
        self.assertTrue(any(item.value == "补齐步骤" for item in self.page.subheader))
        self.assertTrue(any("经纬度" in item.value for item in self.page.markdown))

    def test_template_load_failure_keeps_summary_and_recovers(self):
        self.generate()
        self.select(1)
        with TemporaryDirectory() as directory:
            (Path(directory) / "broken.json").write_text("{", encoding="utf-8")
            with (patch.object(sop_guide, "TEMPLATE_DIRECTORY", Path(directory)),
                  self.assertLogs(sop_guide.__name__, level="ERROR")):
                self.open_build()
        self.assertIn("模板加载失败", self.page.error[0].value)
        self.assertTrue(any("仓库 #68" in item.value for item in self.page.text))
        self.assert_no_guide()
        self.page.run()
        self.assertEqual(len(self.page.code), 4)
