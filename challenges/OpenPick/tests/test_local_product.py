import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit import config
from streamlit.testing.v1 import AppTest

from services import project_activity


class LocalProductTests(unittest.TestCase):
    def test_manual_plan_and_personal_records(self):
        old_address = config.get_option("server.address")
        config.set_option("server.address", "127.0.0.1")
        self.addCleanup(config.set_option, "server.address", old_address)
        with tempfile.TemporaryDirectory(prefix="openpick-task11-") as raw:
            with patch.dict(os.environ, {"OPENPICK_ACCEPTANCE_PROJECTS": raw, "DEEPSEEK_API_KEY": ""}):
                self.exercise_app(Path(raw))

    def exercise_app(self, target):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=45).run()

        def click(label):
            next(button for button in app.button if button.label == label).click().run()
            self.assertFalse(app.exception)

        def navigate(label):
            app.sidebar.radio(key="openpick_navigation").set_value(label).run()
            self.assertFalse(app.exception)

        app.text_area(key="home_requirement").set_value("需要 Python Web 服务以及地理数据可视化，展示已有地理数据")
        click("创建项目")
        self.assertEqual(app.sidebar.radio(key="openpick_navigation").value, "智能选型 Pick")
        draft = app.text_area(key="pick_original").value + "。"
        app.text_area(key="pick_original").set_value(draft).run()
        navigate("知识学习 Learn")
        navigate("智能选型 Pick")
        self.assertEqual(app.text_area(key="pick_original").value, draft)
        click("手动确认技术角色")
        for i, (feature, category, search) in enumerate((
            ("Web 框架", "Web Framework", "python web framework"),
            ("地理数据可视化", "Data Visualization", "geospatial"),
        ), 1):
            for label, value in ((f"功能 {i}", feature), (f"技术类别 {i}", category), (f"检索词 {i}", search)):
                next(field for field in app.text_input if field.label == label).set_value(value)
        # The review and direct-search forms intentionally share a label.
        [_, review] = [b for b in app.button if b.label == "确认并获取推荐"]
        review.click().run()
        next(field for field in app.selectbox if field.label == "按项目任务查看候选").set_value(1).run()
        click("查看项目详情")
        click("在 Explore 查看项目")
        click("返回 智能选型 Pick")
        self.assertEqual(next(field for field in app.selectbox if field.label == "按项目任务查看候选").value, 1)
        self.assertTrue(any(b.label == "收起项目详情" for b in app.button))
        click("生成技术方案")
        result = app.session_state["pick_plan_result"]
        plan = next(plan for plan in result.plans
                    if [match.candidate.repository_id for match in plan.assignments if match] == [98, 68])
        app.selectbox(key="pick_plan_view").set_value(plan.plan_id).run()
        app.button(key="pick_select_plan").click().run()
        self.assertEqual([(task.id, task.role_id) for task in result.request.project_route],
                         [("task-1", "role-1"), ("task-2", "role-2")])
        self.assertTrue(any("适用任务" in item.value for item in app.caption))
        click("保存方案")
        click("查看已保存方案")
        self.assertEqual(app.sidebar.radio(key="openpick_navigation").value, "我的项目 My Projects")
        self.assertTrue(app.session_state["project_record_focus"])
        click("恢复并打开 Build")
        self.assertEqual(app.session_state["current_project"].id, app.session_state["project_record_focus"])
        click("打开当前项目的知识")
        self.assertEqual(sum(b.label.startswith("打开参考步骤") for b in app.button), 2)
        click("打开参考步骤 · 准备 GeoJSON 测试数据")
        self.assertTrue(any("已定位到关联实践步骤" in item.value for item in app.caption))
        next(b for b in app.button if b.label == "标记步骤完成").click().run()
        next(b for b in app.button if b.label == "查看相关知识").click().run()
        click("收藏知识点")
        click("记录已学习")
        click("返回实践步骤")
        from ui.explore_page import open_project
        with patch("ui.explore_page.st.session_state", app.session_state):
            open_project(98)
        app.run()
        click("收藏项目")
        navigate("我的项目 My Projects")
        seen = {project_activity.read(path)["kind"] for path in (target / "activity").glob("*.json")}
        self.assertEqual(seen, {"repository", "knowledge", "learning", "practice"})

        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=45).run()
        navigate("我的项目 My Projects")
        click("恢复方案并继续步骤")
        self.assertTrue(any(b.label == "取消步骤完成" for b in app.button))
        self.assertTrue(app.get("download_button"))
        click("打开下一未完成步骤")
        self.assertNotEqual(app.session_state["project_step_focus"][3], "preflight")
        previous_id = app.session_state["current_project"].id
        navigate("首页 Home")
        app.text_area(key="home_requirement").set_value(app.session_state["requirement"])
        click("创建项目")
        self.assertNotEqual(app.session_state["current_project"].id, previous_id)
        self.assertNotIn("pick_restored_selection", app.session_state)
        self.assertNotIn("project_step_focus", app.session_state)

