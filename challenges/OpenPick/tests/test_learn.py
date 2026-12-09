"""Knowledge integrity and navigation through the official Streamlit entry."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ui.pick_page import BUILD_GUIDE_KEY
from services import learn_catalog, technology_plan
from tests import test_personalized_guide as task5
from tests import test_sop_guide as task4
from tests.test_technology_plan import repository_ids


GEO = "geojson-point-coordinate-order"
HTTP = "http-status-and-png-response"
LEARN = "知识学习 Learn"
BUILD = "实践指南 Build"


class LearnCatalogTests(unittest.TestCase):
    def setUp(self):
        self.lessons, diagnostics = learn_catalog.load_catalog()
        self.assertFalse(diagnostics)

    def test_versioned_content_projects_examples_and_search(self):
        self.assertEqual(set(self.lessons), {GEO, HTTP})
        for lesson_id, target in ((GEO, "sample"), (HTTP, "verify")):
            lesson = self.lessons[lesson_id]
            self.assertFalse(lesson.gaps)
            self.assertEqual({project["repository_id"] for project in lesson.projects}, {98, 68})
            self.assertEqual(lesson.practice.template["version"], "1.1.0")
            self.assertEqual(lesson.practice.step["id"], target)
            exec(lesson.content["example"]["code"], {})
        for query, expected in (("", {GEO, HTTP}), ("GeOpLoT 坐标顺序", {GEO}),
                                ("响应头", {HTTP}), (" HTTP 状态码 ", {HTTP}), ("不存在", set())):
            self.assertEqual({row.id for row in learn_catalog.search(self.lessons, query)}, expected)

    def test_duplicate_and_unreadable_content_leave_valid_lessons(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name, lesson_id in (("one", GEO), ("duplicate", GEO), ("valid", HTTP)):
                (path / f"{name}.json").write_text(json.dumps(self.lessons[lesson_id].content), encoding="utf-8")
            (path / "broken.json").write_bytes(b"\xff")
            lessons, diagnostics = learn_catalog.load_catalog(path)
            self.assertEqual(set(lessons), {HTTP})
            self.assertEqual(sum("重复" in item for item in diagnostics), 2)
            self.assertTrue(any("broken.json" in item for item in diagnostics))
            lessons, diagnostics = learn_catalog.load_catalog(path / "missing")
            self.assertFalse(lessons)
            self.assertTrue(diagnostics)

    def test_untrusted_references_show_specific_gaps(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            lesson = deepcopy(self.lessons[GEO].content)
            fixtures = {"old": ("practice", {**lesson["practice"], "template_version": "1.0.0"}, "版本"),
                        "step": ("practice", {**lesson["practice"], "step_id": "unknown"}, "步骤 unknown"),
                        "repo": ("repository_ids", [987654], "#987654"),
                        "artifact": ("artifacts", [{"title": "缺失", "path": "missing.png"}], "案例来源缺口")}
            for name, (key, value, _) in fixtures.items():
                (path / f"{name}.json").write_text(json.dumps({**lesson, "id": name, key: value}), encoding="utf-8")
            lessons, diagnostics = learn_catalog.load_catalog(path)
            self.assertFalse(diagnostics)
            for name, (_, _, gap) in fixtures.items():
                self.assertIsNone(lessons[name].practice)
                self.assertIn(gap, " ".join(lessons[name].gaps))


class LearnPageTests(unittest.TestCase):
    setUp = task4.BuildPageTests.setUp
    navigate = task4.BuildPageTests.navigate
    button = task4.BuildPageTests.button
    analyze = task4.BuildPageTests.analyze
    generate = task4.BuildPageTests.generate
    select = task4.BuildPageTests.select
    open_build = task4.BuildPageTests.open_build

    def _open_detail(self, lesson_id):
        self.page.button(key=f"learn_detail_{lesson_id}").click().run()
        self.assertFalse(self.page.exception)

    def _open_reference(self, step, lesson_id):
        self.page.button(key=f"build_knowledge_reference_{step}_{lesson_id}").click().run()
        self.assertFalse(self.page.exception)
        self.assertEqual(self.page.sidebar.radio[0].value, LEARN)

    def _assert_focused(self, heading):
        self.assertFalse(self.page.exception)
        self.assertEqual(self.page.sidebar.radio[0].value, BUILD)
        panel = next(panel for panel in self.page.expander if heading in panel.label)
        self.assertTrue(panel.proto.expanded)
        self.assertTrue(any("已定位" in item.value for item in panel.get("caption")))

    def test_independent_learn_without_selection_or_deepseek(self):
        with (patch("services.requirement_analysis.analysis_enabled", return_value=False),
              patch("services.deepseek.complete_json") as model):
            self.navigate(LEARN)
            self.assertEqual(sum(button.label == "查看详情" for button in self.page.button), 2)
            self.page.selectbox(key="learn_topic_0").set_value("地理数据").run()
            self.assertEqual(sum(button.label == "查看详情" for button in self.page.button), 1)
            self.page.selectbox(key="learn_difficulty_0").set_value("基础").run()
            self.assertTrue(any("没有符合" in item.value for item in self.page.info))
            self.button("清除检索条件").click().run()
            self.assertIsNone(self.page.selectbox(key="learn_topic_1").value)
            self.assertIsNone(self.page.selectbox(key="learn_difficulty_1").value)
            self.page.text_input(key="learn_query_1").set_value("Pyramid").run()
            self.assertEqual(sum(button.label == "查看详情" for button in self.page.button), 1)
            for lesson_id, source in ((HTTP, "RFC 9110"), (GEO, "RFC 7946")):
                self._open_detail(lesson_id)
                self.assertTrue(any(source in item.value for item in self.page.markdown))
                self.assertTrue(any("#98" in item.value for item in self.page.markdown))
                self.assertTrue(any("Windows AMD64" in item.value for item in self.page.markdown))
                self.assertEqual(len(self.page.code), 1)
                self.assertFalse(any(button.label == "返回实践步骤" for button in self.page.button))
                self.assertIsNotNone(self.button("前往 Pick"))
                self.button("返回知识列表").click().run()
            model.assert_not_called()

    def test_reference_round_trips_and_independent_practice_entry(self):
        result = self.generate()
        self.select(repository_ids(result).index((98, 68)))
        self.open_build()
        with patch("services.deepseek.complete_json") as model:
            for step, lesson, heading in (("sample", GEO, "准备 GeoJSON 测试数据"),
                                          ("verify", HTTP, "验收数据到浏览器的结果")):
                self._open_reference(step, lesson)
                self.assertTrue(any(f"步骤 {step}" in item.value for item in self.page.caption))
                self.button("返回实践步骤").click().run()
                self._assert_focused(heading)
                self.assertIs(self.page.session_state["pick_plan_result"], result)
                self.assertTrue(self.page.get("download_button"))
            self.navigate(LEARN)
            self._open_detail(HTTP)
            self.button("打开 Build 对应步骤").click().run()
            self._assert_focused("验收数据到浏览器的结果")
            model.assert_not_called()

    def test_invalidated_original_plan_and_unmatched_current_plan(self):
        result = self.generate()
        self.select(repository_ids(result).index((98, 68)))
        self.open_build()
        self._open_reference("verify", HTTP)
        with patch.object(technology_plan, "snapshot_stamp", return_value=("changed",)):
            self.page.run()
            self.assertTrue(any("原实践步骤已不可用" in item.value for item in self.page.warning))
            self.assertFalse(any(button.label == "返回实践步骤" for button in self.page.button))
            self.button("前往当前 Build").click().run()
            self.assertTrue(any("没有有效" in item.value for item in self.page.info))
        self.navigate("智能选型 Pick")
        self.page.button(key="pick_generate_plans").click().run()
        result = self.page.session_state["pick_plan_result"]
        self.select(repository_ids(result).index((98, 69)))
        self.navigate(LEARN)
        self._open_detail(HTTP)
        self.assertIsNotNone(self.button("前往 Pick"))
        self.assertFalse(any(button.label == "打开 Build 对应步骤" for button in self.page.button))

    def test_personalized_step_uses_validated_example_and_current_attempt(self):
        result = self.generate(original=task5.CASE_B)
        self.select(repository_ids(result).index((98, 68)))
        self.open_build()
        with (patch.dict(os.environ, {"DEEPSEEK_API_KEY": "fixture-only", "DEEPSEEK_MODEL": "fixture-model"}),
              patch("services.deepseek.requests.post", side_effect=task5.fixture_completion) as model):
            self.button("生成实践指南").click().run()
            key = f"build_knowledge_personal_input-check_{GEO}"
            self.assertEqual([button.key for button in self.page.button
                              if (button.key or "").startswith("build_knowledge_personal")], [key])
            attempt = self.page.session_state[BUILD_GUIDE_KEY]
            self.page.button(key=key).click().run()
            self.button("返回实践步骤").click().run()
            self._assert_focused("准备样例数据并确认最小验证所需字段")
            self.assertIs(self.page.session_state[BUILD_GUIDE_KEY], attempt)
            self.assertTrue(any("仅此版本的引用样例已实测" in item.value for item in self.page.caption))

            self.page.button(key=key).click().run()
            evidence = deepcopy(attempt.guide.evidence)
            evidence["example:sample"]["version"] = "1.0.0"
            replacement = replace(attempt, guide=replace(attempt.guide, evidence=evidence))
            self.page.session_state[BUILD_GUIDE_KEY] = replacement
            self.page.run()
            self.assertTrue(any("原实践步骤已不可用" in item.value for item in self.page.warning))
            self.button("前往当前 Build").click().run()
            self.assertIs(self.page.session_state[BUILD_GUIDE_KEY], replacement)
            self.assertFalse(any(button.key == key for button in self.page.button))
            model.assert_called_once()
