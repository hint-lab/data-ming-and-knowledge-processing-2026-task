"""Exercise the sidebar entry, request handling and real snapshot in Streamlit."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from services import recommendation, requirement_analysis


APP = Path(__file__).resolve().parents[1] / "app.py"
PICK = "智能选型 Pick"
WEB_ORIGINAL = "我想开发一个 Python Web 应用，需要一个轻量网站框架。"
WEB_SEARCH = "python web framework"


class PickPageTests(unittest.TestCase):
    def setUp(self):
        self.page = AppTest.from_file(str(APP), default_timeout=25).run()
        self.assertFalse(self.page.exception)
        self.page.sidebar.radio[0].set_value(PICK).run()
        self.assertFalse(self.page.exception)

    def submit(self, original=None, search=None):
        if original is not None:
            self.page.text_area(key="pick_original").set_value(original)
        if search is not None:
            self.page.text_input(key="pick_search").set_value(search)
        self.page.button(key="pick_submit_request").click().run()
        self.assertFalse(self.page.exception)
        return self.page.session_state["pick_result"]

    def detail(self, candidate, result):
        key = f"pick_{result.request.request_id}_{candidate.repository_id}_detail"
        self.page.button(key=key).click().run()
        self.assertFalse(self.page.exception)

    def visible_copy(self):
        return "\n".join(element.value for elements in (
            self.page.text, self.page.caption, self.page.markdown, self.page.warning, self.page.error,
        ) for element in elements)

    def test_initial_empty_invalid_and_no_candidates(self):
        self.assertEqual(self.page.text_area(key="pick_original").value, "")
        self.assertFalse(self.page.subheader)
        with patch("services.recommendation.recommend") as call:
            self.assertEqual(self.submit("   ").status, "invalid_request")
            self.assertIn("请先描述", self.page.warning[0].value)
            self.assertEqual(self.submit("！？").status, "invalid_request")
            self.assertIn("具体的开发需求", self.page.warning[0].value)
            call.assert_not_called()
        result = self.submit("zzqxk99xyz")
        self.assertEqual(result.status, "no_candidates")
        self.assertFalse(self.page.subheader)
        self.assertIn("缺少可匹配", self.page.info[0].value)

    def test_request_mapping_duplicate_and_replacement(self):
        values = dict(pick_goal="网站", pick_features="表单，搜索, ", pick_language="Python",
                      pick_difficulty="入门", pick_scale="小型", pick_constraints="离线运行")
        for key, value in values.items():
            self.page.text_input(key=key).set_value(value)
        with patch("services.recommendation.recommend", wraps=recommendation.recommend) as call:
            result = self.submit("  " + WEB_ORIGINAL + "  ", WEB_SEARCH)
            call.assert_called_once_with(result.request)
            request = result.request
            self.assertEqual(request.original, "  " + WEB_ORIGINAL + "  ")
            self.assertEqual(request.search_description, WEB_SEARCH)
            self.assertEqual(request.goal, "网站")
            self.assertEqual(request.required_features, ("表单", "搜索"))
            self.assertEqual(request.technology_preferences, ("Python",))
            self.assertEqual(request.technical_constraints, ("技术难度：入门", "项目规模：小型", "其他特殊要求：离线运行"))
            self.assertEqual(self.submit().request.request_id, request.request_id)
            self.detail(result.candidates[0], result)
            self.assertEqual(call.call_count, 1)
            later = self.submit("需要机器学习时间序列建模", "machine learning time series")
            self.assertEqual(call.call_count, 2)
            self.assertNotEqual(later.request.request_id, request.request_id)
            self.assertFalse(any(item.label == "收起项目详情" for item in self.page.button))
            self.assertNotEqual([c.repository_id for c in later.candidates],
                                [c.repository_id for c in result.candidates])

    def test_error_hides_internal_details_and_allows_retry(self):
        result = self.submit(WEB_ORIGINAL, WEB_SEARCH)
        self.detail(result.candidates[0], result)
        with patch("services.recommendation.recommend", side_effect=RuntimeError("private diagnostic")):
            with self.assertLogs("ui.pick_page", level="ERROR"):
                self.assertEqual(self.submit("新的项目", WEB_SEARCH).status, "retrieval_unavailable")
        self.assertFalse(self.page.subheader)
        self.assertIn("再次提交", self.page.error[0].value)
        self.assertNotIn("private diagnostic", self.visible_copy())
        self.assertEqual(self.submit().status, "ok")

    def test_partial_failure_and_insufficient_dependency_keep_candidates(self):
        providers = recommendation.EvidenceProviders()
        with patch.object(providers, "cluster", side_effect=OSError("private archive failure")), \
                patch.object(providers, "dependency", return_value={}), \
                patch("services.recommendation.recommend",
                      side_effect=recommendation.RecommendationService(providers=providers).recommend), \
                self.assertLogs("services.recommendation", level="ERROR"):
            result = self.submit(WEB_ORIGINAL, WEB_SEARCH)
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(self.page.subheader), 5)
        candidate = result.candidates[0]
        self.assertEqual(candidate.cluster_evidence["status"], "unavailable")
        self.assertEqual(candidate.dependency_evidence["status"], "insufficient_evidence")
        self.detail(candidate, result)
        self.assertIn("暂不可用", [element.value for element in self.page.markdown])
        self.assertIn("证据不足", [element.value for element in self.page.markdown])
        self.assertTrue(any("拒判" in element.value for element in self.page.caption))
        self.assertNotIn("private archive failure", self.visible_copy())

    def test_home_handoff_prepares_a_fresh_pick_form(self):
        self.submit(WEB_ORIGINAL, WEB_SEARCH)
        self.page.sidebar.radio[0].set_value("首页 Home").run()
        self.page.text_area(key="home_requirement").set_value("我想开发数据分析网站")
        next(button for button in self.page.button if button.label == "创建项目").click().run()
        self.page.sidebar.radio[0].set_value(PICK).run()
        self.assertFalse(self.page.exception)
        self.assertEqual(self.page.text_area(key="pick_original").value, "我想开发数据分析网站")
        self.assertEqual(self.page.text_input(key="pick_search").value, "")
        self.assertFalse(self.page.subheader)

    def test_chinese_only_pickup_point_request_finds_related_tools(self):
        original = "我想开发一个跨公司的快递驿站查询平台"
        with patch("services.recommendation.recommend", wraps=recommendation.recommend) as call:
            result = self.submit(original)
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.request.original, original)
            self.assertEqual(result.request.search_description, "geospatial")
            self.assertEqual([c.repository_id for c in result.candidates], [69, 68])
            self.assertEqual(call.call_count, 2)
            first, fallback = (entry.args[0] for entry in call.call_args_list)
            self.assertEqual(first.search_description, "")
            self.assertEqual(first.request_id, fallback.request_id)
            self.assertIn("快递驿站 → geospatial", self.visible_copy())
            self.assertIn("相关技术候选", [element.value for element in self.page.header])
            self.assertIn("可作为实现相关功能的参考", self.page.info[0].value)
            self.assertEqual(self.submit().request.request_id, result.request.request_id)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(self.submit(search="zzqxk99xyz").status, "no_candidates")
            self.assertEqual(call.call_count, 3)
            self.assertNotIn("快递驿站 → geospatial", self.visible_copy())

    def test_deepseek_analysis_requires_review_then_recommends_by_role(self):
        original = "我想开发一个跨公司的快递驿站查询平台"
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": json.dumps({
            "goal": "跨公司驿站查询", "constraints": [],
            "questions": ["各快递公司的网点数据从哪里获得？"],
            "roles": [
                {"feature": "提供站点查询接口", "category": "Web 后端", "search_text": "web framework"},
                {"feature": "在地图展示站点", "category": "地图", "search_text": "geospatial"},
            ],
        })}}]}
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}), \
                patch("services.requirement_analysis.requests.post", return_value=response) as post, \
                patch("services.recommendation.recommend", wraps=recommendation.recommend) as recommend:
            self.page.run()
            self.page.text_area(key="pick_original").set_value(original)
            self.page.button(key="pick_submit_request").click().run()
            self.assertFalse(self.page.exception)
            self.assertFalse(self.page.subheader)
            recommend.assert_not_called()
            self.assertIn("各快递公司的网点数据从哪里获得？", self.visible_copy())
            self.assertEqual(post.call_args.args, (requirement_analysis.DEEPSEEK_URL,))
            payload = post.call_args.kwargs["json"]
            self.assertEqual(json.loads(payload["messages"][-1]["content"])["需求原文"], original)
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            next(field for field in self.page.text_input if field.label == "检索词 1").set_value("python web framework")
            next(button for button in self.page.button if button.label == "确认并获取推荐").click().run()
            self.assertFalse(self.page.exception)
            web = self.page.session_state["pick_result"]
            self.assertEqual(web.request.search_description, "python web framework")
            self.assertEqual(web.candidates[0].full_name, "Pylons/pyramid")
            self.page.selectbox[0].select_index(1).run()
            self.assertFalse(self.page.exception)
            location = self.page.session_state["pick_result"]
            self.assertEqual(location.request.request_id, web.request.request_id)
            self.assertEqual([c.repository_id for c in location.candidates], [69, 68])
            self.assertEqual(post.call_count, 1)

    def test_deepseek_failed_analysis_does_not_run_recommendation(self):
        original = "我想开发一个跨公司的快递驿站查询平台"
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}), \
                patch("services.requirement_analysis.requests.post", return_value=Mock(status_code=402)), \
                patch("services.recommendation.recommend") as recommend:
            self.page.run()
            self.page.text_area(key="pick_original").set_value(original)
            self.page.button(key="pick_submit_request").click().run()
            self.assertFalse(self.page.exception)
            self.assertIn("余额不足", self.page.warning[0].value)
            self.assertFalse(self.page.subheader)
            recommend.assert_not_called()

    def test_real_snapshot_end_to_end(self):
        cases = (
            ("我想开发一个数据分析网站，支持上传数据和交互式图表。",
             "interactive data exploration analysis platform web"),
            (WEB_ORIGINAL, WEB_SEARCH),
            ("我想开发机器学习项目，用 Python 做时间序列预测。",
             "unified framework machine learning time series forecasting Python"),
        )
        uri = recommendation.DB_PATH.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM repositories").fetchone()[0], 149)
            for original, search in cases:
                with self.subTest(original=original):
                    result = self.submit(original, search)
                    self.assertEqual(result.status, "ok")
                    self.assertEqual(result, recommendation.recommend(result.request))
                    self.assertEqual(result.data_provenance["repository_count"], 149)
                    self.assertEqual([element.value for element in self.page.subheader], [
                        f"{candidate.retrieval_rank}. {candidate.full_name}" for candidate in result.candidates])
                    self.assertEqual(len(result.candidates), 5)
                    for candidate in result.candidates:
                        self.assertEqual(db.execute(
                            "SELECT full_name, html_url, description FROM repositories WHERE id=?",
                            (candidate.repository_id,),
                        ).fetchone(), (candidate.full_name, candidate.html_url, candidate.description))
                    candidate = next(candidate for candidate in result.candidates
                                     if candidate.association_evidence["status"] == "available")
                    self.detail(candidate, result)
                    rule = candidate.association_evidence["rules"][0]
                    evidence_text = [el.value for el in self.page.text]
                    self.assertIn(f"仓库 ID · {candidate.repository_id}", evidence_text)
                    self.assertIn("匹配词 · " + "、".join(candidate.matched_terms), evidence_text)
                    self.assertIn(" + ".join(rule["antecedents"]) + " → " + " + ".join(rule["consequents"]),
                                  evidence_text)
                    self.assertTrue(any(f"/ {rule['transaction_count']} 个有效事务" in el.value
                                        for el in self.page.caption))
                    self.assertTrue(any("拒判" in el.value for el in self.page.caption))
                    self.assertTrue(any(candidate.cluster_evidence["profile"] in value for value in evidence_text))
                    self.assertTrue(any("声明原文" in frame.value.columns for frame in self.page.dataframe))
