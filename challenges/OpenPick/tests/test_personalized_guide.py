from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock, patch

import requests

from ui.pick_page import BUILD_GUIDE_KEY
from services import personalized_guide as guide
from services import deepseek, recommendation, sop_guide, technology_plan
from services.requirement_analysis import RequirementAnalysis
from tests import test_sop_guide as task4


CASE_A = "需要 Python Web 服务及地理数据可视化。已有 GeoJSON，先核查数据格式、坐标系和必要字段，再生成静态图并交给网站。"
CASE_B = "需要 Python Web 服务及地理数据可视化。没有真实数据，先用样例数据验证静态图与网站交接，再确认真实数据接入。"
ANALYSIS = RequirementAnalysis("fixture-response", "在 Web 页面展示地理点位图",
                               (task4.WEB, task4.MAP), ("Python",), ())


def fixture_document(inputs):
    roles = inputs["roles"]
    ids = list(dict.fromkeys(role["repository_id"] for role in roles))
    roles_as_evidence = [role["evidence_id"] for role in roles]
    has_template = "example:sample" in inputs["template_examples"]
    sample = "没有真实数据" in inputs["requirements"]["description"]
    check = ("准备样例数据并确认最小验证所需字段" if sample
             else "核查现有 GeoJSON 的格式、坐标系和必要字段")
    preflight = {
        "id": "input-check", "phase": "preflight", "title": check,
        "goal": "确认绘图所需的输入数据", "repository_ids": ids, "evidence_ids": roles_as_evidence.copy(),
        "after": [], "operations": [check, "核对发行物、版本、目标环境和依赖条件"],
        "expected": "得到已检查的数据文件和待核实条件", "acceptance": ["记录数据来源、限制及核查结果"],
        "example_ref": None,
    }
    if has_template and sample:
        preflight["example_ref"] = "example:sample"
    implement = {
        **preflight, "id": "handoff", "phase": "implementation", "title": "验证静态图与网站交接",
        "goal": "按角色分工完成绘图和 Web 展示", "after": ["input-check"],
        "evidence_ids": roles_as_evidence.copy(), "example_ref": None,
        "operations": ["在核实的绘图环境生成静态图", "将生成的 PNG 交给 Web 服务"],
        "expected": "得到待核验的图像及 Web 响应", "acceptance": ["检查生成图像和交接结果"],
    }
    final = {
        **implement, "id": "verify", "phase": "final", "title": "验收数据到网站的流程", "after": ["handoff"],
        "operations": ["检查 HTTP 响应及图像是否匹配输入数据"],
        "acceptance": ["验证基本流程并记录结果",
                       "真实数据接入仍待确认" if sample else "复核图上的位置和已有数据一致"],
    }
    if has_template and sample:
        web = {**implement, "id": "web", "title": "启动本地 Web 服务并检查交付前的响应",
               "operations": ["启动 Web 服务，核查健康请求及缺图响应"], "example_ref": "example:web"}
        plot = {**implement, "id": "plot", "title": "用样例生成 PNG",
                "operations": ["读取两个样例点并生成静态图"], "example_ref": "example:plot"}
        implement.update(after=["web", "plot"], example_ref="example:handoff")
        return {"schema_version": 1, "objective": "完成地理点位图的 Web 展示",
                "steps": [preflight, web, plot, implement, final]}
    return {"schema_version": 1, "objective": "完成地理点位图的 Web 展示",
            "steps": [preflight, implement, final]}


def completion_response(document, finish="stop"):
    response = Mock(status_code=200)
    response.json.return_value = {"model": "fixture-model", "choices": [
        {"finish_reason": finish, "message": {"content": json.dumps(document, ensure_ascii=False)}},
    ]}
    return response


def fixture_completion(*args, **kwargs):
    inputs = json.loads(kwargs["json"]["messages"][1]["content"])
    return completion_response(fixture_document(inputs))


class GuideContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = technology_plan.generate_plans(
            recommendation.RecommendationRequest(CASE_A, goal=ANALYSIS.goal), ANALYSIS.roles)
        cls.plan = cls.result.plans[1]
        cls.template = sop_guide.generate_guide(cls.result, cls.plan.plan_id).template
        cls.inputs = guide.prepare_input(cls.result, cls.plan, ("权限待确认",), cls.template)

    def test_payload_has_confirmed_context_and_selected_evidence(self):
        inputs = self.inputs
        self.assertEqual(inputs["requirements"]["description"], CASE_A)
        self.assertEqual(inputs["requirements"]["open_questions"], ("权限待确认",))
        self.assertEqual([item["repository_id"] for item in inputs["roles"]], [98, 68])
        self.assertEqual(inputs["original_risks"], self.plan.risks)
        self.assertEqual(inputs["dataset_version"], "openpick-149-v4-relations-20261126")
        self.assertEqual(set(inputs["unidentified_repositories"]), {98, 68})
        self.assertIn("declaration:5981", inputs["evidence"])
        self.assertIn("declaration:12937", inputs["evidence"])
        self.assertIn("example:sample", inputs["template_examples"])
        self.assertNotIn("example:preflight", inputs["template_examples"])
        self.assertEqual(inputs["template_examples"]["example:plot"]["validation"],
                         self.template["steps"][3]["example"]["validation"])
        self.assertEqual(inputs["template_examples"]["example:handoff"]["version"], "1.1.0")
        self.assertEqual(inputs["template_examples"]["example:handoff"]["reference_id"], "reference:handoff")
        self.assertTrue(any(row.get("transaction_count") == 81 for row in inputs["evidence"].values()))
        payload = json.dumps(inputs, ensure_ascii=False)
        self.assertNotIn(self.result.request.request_id, payload)
        self.assertNotIn("developmentseed/lonboard", payload)
        self.assertNotIn("import geopandas", payload)

    def test_valid_structure_and_invalid_references_or_order(self):
        data = fixture_document(self.inputs)
        objective, steps = guide.validate_guide(json.dumps(data), self.inputs)
        self.assertEqual(objective, data["objective"])
        self.assertEqual(tuple(step["phase"] for step in steps), ("preflight", "implementation", "final"))
        with_example = deepcopy(data)
        with_example["steps"][0]["example_ref"] = "example:sample"
        _, steps = guide.validate_guide(json.dumps(with_example), self.inputs)
        self.assertIn("example:sample", steps[0]["evidence_ids"])
        for phase, field, invalid in (
            (0, "goal", None), (0, "title", "字" * 101), (0, "repository_ids", [69]),
            (0, "repository_ids", [True]), (0, "evidence_ids", ["fake-source"]),
            (0, "repository_ids", [98]), (0, "example_ref", "role:1"),
            (0, "example_ref", "reference:sample"), (0, "example_ref", "example:preflight"),
            (0, "evidence_ids", ["example:sample"]),
            (0, "after", ["handoff"]), (1, "after", []), (1, "id", "input-check"),
            (2, "after", ["input-check"]), (2, "phase", "implementation"),
            (2, "operations", ["已确认兼容"]), (2, "expected", "https://untrusted.example/"),
            (1, "operations", ["pip install pyramid"]), (1, "operations", ["安装 Pyramid 2.0.2"]),
        ):
            with self.subTest(field=field, invalid=invalid):
                changed = deepcopy(data)
                changed["steps"][phase][field] = invalid
                with self.assertRaises(ValueError):
                    guide.validate_guide(json.dumps(changed, ensure_ascii=False), self.inputs)
        del data["steps"][0]["goal"]
        with self.assertRaises(ValueError):
            guide.validate_guide(json.dumps(data), self.inputs)
        with self.assertRaises(ValueError):
            guide.validate_guide('{"schema_version":1,"schema_version":1}', self.inputs)

    def test_truncated_completion_and_incomplete_plan(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
            "services.deepseek.requests.post", return_value=completion_response(fixture_document(self.inputs), "length")
        ) as post:
            with self.assertRaisesRegex(guide.GuideError, "未通过校验"):
                guide.generate(self.result, self.plan, template=self.template)
            post.assert_called_once()
            partial = replace(self.plan, assignments=(self.plan.assignments[0], None))
            with self.assertRaisesRegex(guide.GuideError, "缺口"):
                guide.generate(replace(self.result, plans=(partial,)), partial)
            post.assert_called_once()


class PersonalizedBuildTests(unittest.TestCase):
    setUp = task4.BuildPageTests.setUp
    navigate = task4.BuildPageTests.navigate
    button = task4.BuildPageTests.button
    select = task4.BuildPageTests.select
    open_build = task4.BuildPageTests.open_build

    def go_to_plan(self, original=CASE_A, *, index=1, analysis=ANALYSIS):
        self.navigate("智能选型 Pick")
        self.page.text_area(key="pick_original").set_value(original)
        with patch("services.requirement_analysis.analyze_requirement", return_value=analysis) as model:
            self.button("分析需求").click().run()
            model.assert_called_once()
        self.button("确认并获取推荐").click().run()
        self.page.button(key="pick_generate_plans").click().run()
        self.select(index)
        return self.page.session_state["pick_plan_result"]

    def build_action(self):
        self.page.button(key="build_generate_guide").click().run()
        self.assertFalse(self.page.exception)

    def assert_guide_absent(self):
        self.assertFalse(any(item.value == "个性化实践指南" for item in self.page.header))

    def displayed_text(self):
        return "\n".join(item.value for item in self.page.text)

    def test_controlled_cases_preserve_selection_and_data_condition(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture", "DEEPSEEK_MODEL": "fixture-requested"}), patch(
            "services.deepseek.requests.post", side_effect=fixture_completion
        ) as post:
            risks = []
            for index, (original, condition) in enumerate(((CASE_A, "核查现有 GeoJSON 的格式、坐标系和必要字段"),
                                                          (CASE_B, "准备样例数据"))):
                with self.subTest(original=original):
                    result = self.go_to_plan(original)
                    risks.append(result.plans[1].risks)
                    if index == 0:
                        self.open_build()
                    else:
                        self.navigate("实践指南 Build")
                    self.assertEqual(post.call_count, index)
                    self.build_action()
                    self.assertEqual(post.call_count, index + 1)
                    attempt = self.page.session_state[BUILD_GUIDE_KEY]
                    self.assertEqual(attempt.guide.model, "fixture-model")
                    self.assertEqual(attempt.guide.requested_model, "fixture-requested")
                    self.assertIn(condition, attempt.guide.steps[0]["title"])
                    self.assertIn(condition, self.displayed_text())
                    for text in ("Pylons/pyramid · 仓库 #98", "ResidentMario/geoplot · 仓库 #68", *risks[-1]):
                        self.assertIn(text, self.displayed_text())
                    if index == 1:
                        self.assertIn("真实数据接入仍待确认", self.displayed_text())
                        self.assertIn("模板验证状态", self.displayed_text())
                        self.assertEqual([step["example_ref"] for step in attempt.guide.steps],
                                         ["example:sample", "example:web", "example:plot", "example:handoff", None])
                        self.assertEqual(len(self.page.code), 8)
                    scoped = [item.value for item in self.page.caption if "仅此版本的引用样例已实测" in item.value]
                    self.assertEqual(len(scoped), 4 if index == 1 else 0)
                    self.assertIn("模型生成的操作、预期结果和完成标准待执行与验证。",
                                  [item.value for item in self.page.caption])
                    self.page.run()
                    self.navigate("智能选型 Pick")
                    self.page.selectbox[0].select_index(1).run()
                    self.navigate("实践指南 Build")
                    self.assertEqual(post.call_count, index + 1)
                    self.assertIs(self.page.session_state[BUILD_GUIDE_KEY], attempt)
            self.assertEqual(risks[0], risks[1])

    def test_generated_examples_are_discarded_when_the_reference_version_changes(self):
        self.go_to_plan(CASE_B)
        self.open_build()
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
            "services.deepseek.requests.post", side_effect=fixture_completion
        ):
            self.build_action()
        self.assertIn(BUILD_GUIDE_KEY, self.page.session_state)
        attempt = self.page.session_state[BUILD_GUIDE_KEY]
        template = deepcopy(attempt.template)
        template["version"] = "1.2.0"
        del template["sample_run"]
        newer = sop_guide.GuideResult("ready", attempt.result.plans[1], template)
        with patch.object(sop_guide, "generate_guide", return_value=newer):
            self.page.run()
        self.assertFalse(self.page.exception)
        self.assert_guide_absent()
        self.assertNotIn(BUILD_GUIDE_KEY, self.page.session_state)
        self.assertFalse(self.page.get("download_button"))

    def test_missing_configuration_timeout_invalid_response_and_recovery(self):
        self.go_to_plan()
        self.open_build()
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}), patch("services.deepseek.requests.post") as post:
            self.build_action()
            post.assert_not_called()
        self.assertIn("尚未配置", self.page.error[0].value)
        self.assertEqual(len(self.page.code), 4)
        for failure, message in ((requests.Timeout(), "超时"), (None, "未通过校验")):
            with self.subTest(message=message), patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
                "services.deepseek.requests.post", side_effect=failure, return_value=completion_response({})
            ) as post:
                self.assertEqual(self.page.button(key="build_generate_guide").label, "重试生成实践指南")
                self.build_action()
                self.page.run()
                post.assert_called_once()
                self.assertIn(message, self.page.error[0].value)
                self.assert_guide_absent()
                self.assertEqual(len(self.page.code), 4)
                self.assertIn("仓库 #68", self.displayed_text())
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
            "services.deepseek.requests.post", side_effect=fixture_completion
        ) as post:
            self.build_action()
            post.assert_called_once()
        self.assertFalse(self.page.error)
        self.assertIn("个性化实践指南", [item.value for item in self.page.header])

    def test_switch_no_template_and_confirm_environment_edit(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
            "services.deepseek.requests.post", side_effect=fixture_completion
        ) as post:
            self.go_to_plan()
            self.open_build()
            self.build_action()
            self.navigate("智能选型 Pick")
            self.select(0)
            self.open_build()
            self.assert_guide_absent()
            self.assertNotIn(BUILD_GUIDE_KEY, self.page.session_state)
            self.assertIn("暂无适用", self.page.info[0].value)
            with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
                self.build_action()
            self.assertIn("尚未配置", self.page.error[0].value)
            self.assertIn("暂无适用", self.page.info[0].value)
            self.assertFalse(self.page.code)
            self.assertEqual(post.call_count, 1)
            self.build_action()
            self.assertIn("仓库 #69", self.displayed_text())
            self.assertNotIn("仓库 #68", self.displayed_text())
            self.assertFalse(self.page.code)
            self.assertEqual(post.call_count, 2)
            self.navigate("智能选型 Pick")
            next(item for item in self.page.text_input if item.label == "目标 Python 版本").set_value("3.11.8")
            self.button("确认并获取推荐").click().run()
            self.navigate("实践指南 Build")
            self.assertNotIn(BUILD_GUIDE_KEY, self.page.session_state)
            self.assert_guide_absent()
            self.assertEqual(post.call_count, 2)

    def test_partial_plan_has_no_generation_action(self):
        analysis = replace(ANALYSIS, roles=(task4.WEB, task4.PARCEL[0]))
        self.go_to_plan(index=0, analysis=analysis)
        self.open_build()
        self.assertTrue(any("覆盖缺口" in item.value for item in self.page.warning))
        self.assertIn(task4.PARCEL[0].feature, self.displayed_text())
        self.assertFalse(any(item.key == "build_generate_guide" for item in self.page.button))

    def test_late_response_cannot_attach_after_selection_or_snapshot_changes(self):
        result = self.go_to_plan()
        self.open_build()
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch.object(
            technology_plan, "snapshot_stamp", side_effect=[result.snapshot, result.snapshot[:-1]]
        ), patch("services.deepseek.requests.post", side_effect=fixture_completion) as post:
            self.build_action()
            post.assert_called_once()
        self.assertNotIn(BUILD_GUIDE_KEY, self.page.session_state)
        self.assert_guide_absent()

        result = self.go_to_plan()
        self.open_build()

        def change_selection(*args, **kwargs):
            from streamlit import session_state

            session_state["pick_plan_selection"] = result.plans[0].plan_id
            return fixture_completion(*args, **kwargs)

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"}), patch(
            "services.deepseek.requests.post", side_effect=change_selection
        ) as post:
            self.build_action()
            post.assert_called_once()
        self.assertNotIn(BUILD_GUIDE_KEY, self.page.session_state)
        self.assertIn("仓库 #69", self.displayed_text())
        self.assert_guide_absent()


def verify_real_deepseek_cases():
    """Opt-in live verification. Only the upstream Pick analysis is fixed."""
    if not deepseek.is_configured():
        raise SystemExit("缺少进程环境变量 DEEPSEEK_API_KEY。未向 DeepSeek 发送请求。")
    browser = PersonalizedBuildTests()
    with patch("services.requirement_analysis.analysis_enabled", return_value=True):
        browser.page = task4.AppTest.from_file(str(task4.ROOT / "app.py"), default_timeout=95).run()
        original_risks = None
        for label, description in (("A", CASE_A), ("B", CASE_B)):
            result = browser.go_to_plan(description)
            browser.open_build()
            browser.build_action()
            attempt = browser.page.session_state[BUILD_GUIDE_KEY]
            browser.assertIsNotNone(attempt.guide, attempt.error)
            plan = result.plans[1]
            browser.assertEqual(tuple(item.candidate.repository_id for item in plan.assignments), (98, 68))
            if original_risks is not None:
                browser.assertEqual(original_risks, plan.risks)
            original_risks = plan.risks
            browser.assertIn("个性化实践指南", [item.value for item in browser.page.header])
            steps = attempt.guide.steps
            preflight = "\n".join(" ".join([step["title"], step["goal"], *step["operations"]])
                                  for step in steps if step["phase"] == "preflight")
            all_steps = "\n".join(" ".join([*step["operations"], *step["acceptance"]]) for step in steps)
            if label == "A":
                for condition in ("GeoJSON", "字段"):
                    browser.assertIn(condition, preflight)
                browser.assertRegex(preflight, "格式|文件编码|几何类型")
                browser.assertRegex(preflight, "坐标|CRS")
            else:
                browser.assertRegex(preflight, "样例|示例|模拟")
                data = "(?:真实|实际|正式)数据"
                pending = "(?:待确认|待核查|待验证|再确认|另行|后续|仍需)"
                browser.assertRegex(all_steps, f"{data}.{{0,30}}{pending}|{pending}.{{0,30}}{data}")
            print(f"案例 {label} · 请求模型 {attempt.guide.requested_model} · "
                  f"服务模型 {attempt.guide.model or '未返回'} · "
                  + " → ".join(step["title"] for step in steps))


if __name__ == "__main__":
    verify_real_deepseek_cases()
