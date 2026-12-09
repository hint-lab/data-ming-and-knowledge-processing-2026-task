"""Explore page acceptance against the formal snapshot and isolated fixtures."""

import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ui import explore_page
from database.db_manager import BASE_DIR, DB_PATH
from database.explore_repository import open_snapshot
from tests import test_sop_guide as build
from tests.test_technology_plan import repository_ids


EXPLORE = "技术探索 Explore"
PICK = "智能选型 Pick"
BUILD = "实践指南 Build"
LEARN = "知识学习 Learn"


class ExplorePageTests(unittest.TestCase):
    def setUp(self):
        self.page = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=35).run()

    navigate = build.BuildPageTests.navigate
    button = build.BuildPageTests.button

    def _project_ids(self):
        return [int(button.key.removeprefix("explore_open_")) for button in self.page.button
                if (button.key or "").startswith("explore_open_")]

    def _assert_count(self, count, total=149):
        self.assertIn(f"**{count} 个结果** · 快照共 {total} 个项目",
                      [item.value for item in self.page.markdown])

    def _show_project(self, repository_id):
        self.page.session_state["explore_repository_id"] = repository_id
        self.page.run()
        self.assertFalse(self.page.exception)

    def test_independent_formal_list_filters_and_orders(self):
        render = self.page.sidebar.radio(key="openpick_navigation")
        self.assertEqual(render.options, ["首页 Home", PICK, EXPLORE, BUILD, LEARN, "我的项目 My Projects"])
        with (patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
              patch("services.deepseek.complete_json") as model,
              closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db):
            self.navigate(EXPLORE)
            self._assert_count(149)
            self.assertIn("openpick-149-v4-relations-20261126", self.page.caption[0].value)
            stars_ids = [row[0] for row in db.execute("SELECT id FROM repositories ORDER BY stars DESC, id")]
            self.assertEqual(self._project_ids(), stars_ids[:12])
            self.button("下一页").click().run()
            self.assertEqual(self._project_ids(), stars_ids[12:24])
            self.page.selectbox(key="_explore_language").set_value("Python").run()
            self._assert_count(149)
            self.page.selectbox(key="_explore_domain").set_value("Web Framework").run()
            self._assert_count(30)
            self.page.selectbox(key="_explore_order").set_value("最近更新时间").run()
            filtered_ids = [row[0] for row in db.execute("""
                SELECT r.id FROM repositories r
                WHERE r.language = 'Python' AND r.id IN (
                    SELECT rt.repository_id FROM repo_technologies rt
                    JOIN technologies t ON t.id = rt.technology_id WHERE t.name = 'Web Framework'
                ) ORDER BY r.updated_at DESC, r.id
            """)]
            self.assertEqual(self._project_ids(), filtered_ids[:12])
            self.assertEqual(len(filtered_ids), 30)
            self.page.button(key="explore_open_91").click().run()
            self.button("返回项目列表").click().run()
            self.navigate(PICK)
            self.assertTrue(any("模型 API 未配置" in item.value for item in self.page.caption))
            self.navigate(EXPLORE)
            self.page.run()
            self.assertEqual(self.page.selectbox(key="_explore_domain").value, "Web Framework")
            self.assertEqual(self.page.selectbox(key="_explore_language").value, "Python")
            self.assertEqual(self.page.selectbox(key="_explore_order").value, "最近更新时间")
            self.assertEqual(self._project_ids(), filtered_ids[:12])
            self.button("清除筛选").click().run()
            self._assert_count(149)
            self.assertIsNone(self.page.selectbox(key="_explore_domain").value)
            self.assertIsNone(self.page.selectbox(key="_explore_language").value)
            updates = [row[0] for row in db.execute("SELECT id FROM repositories ORDER BY updated_at DESC, id")]
            self.assertEqual(self._project_ids(), updates[:12])
            model.assert_not_called()

    def test_formal_repository_and_declaration_trace(self):
        self.navigate(EXPLORE)
        self.page.button(key="explore_open_91").click().run()
        self.assertEqual(self.page.header[0].value, "django/django")
        with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
            url, description, language, stars, updated, license_name, collected = db.execute("""
                SELECT html_url, description, language, stars, updated_at, license, collected_at
                FROM repositories WHERE id=91
            """).fetchone()
            tags = [row[0] for row in db.execute("""
                SELECT t.name FROM technologies t JOIN repo_technologies rt ON t.id=rt.technology_id
                WHERE rt.repository_id=91 ORDER BY t.id
            """)]
            self.assertEqual(self.page.get("link_button")[0].proto.url, url)
            self.assertIn(f"仓库 #91 · 语言 {language} · Stars {stars:,} · 仓库更新 {updated}",
                          [item.value for item in self.page.caption])
            self.assertTrue(any(collected in item.value for item in self.page.caption))
            self.assertTrue({description, f"许可证 {license_name}", "、".join(tags)}
                            <= {item.value for item in self.page.text})
            self.page.selectbox(key="explore_package_91").set_value(("tzdata", "pypi")).run()
            raw, scope, path, marker = db.execute("""
                SELECT raw_declaration, dependency_scope, source_file, environment_marker
                FROM repo_dependencies WHERE id=4471 AND repository_id=91
            """).fetchone()
            self.assertIn("**声明 #4471**", [item.value for item in self.page.markdown])
            self.assertIn(raw, [item.value for item in self.page.code])
            self.assertIn(f"依赖范围 {scope} · 来源文件 {path}", [item.value for item in self.page.text])
            self.assertIn(f"环境标记 {marker}", [item.value for item in self.page.text])
            self.assertTrue(any("缺少目标环境" in item.value for item in self.page.caption))
            self.assertTrue(any("Production" in item.value and "未启用可选组" in item.value
                                for item in self.page.caption))
            self.page.selectbox(key="explore_package_91").set_value(("asgiref", "pypi")).run()
            self.assertIn("**声明 #2948**", [item.value for item in self.page.markdown])
            self.assertTrue(any("声明原文缺失" in item.value for item in self.page.caption))
        self.button("返回项目列表").click().run()
        self.page.button(key="explore_open_31").click().run()
        self.assertEqual(self.page.header[0].value, "huggingface/transformers")
        self.assertEqual(self.page.get("link_button")[0].proto.url, "https://github.com/huggingface/transformers")
        self.assertIn("许可证 Apache-2.0", [item.value for item in self.page.text])
        self.assertIn("仓库 #31 · 语言 Python · Stars 169,336 · 仓库更新 2026-11-26T01:43:30Z",
                      [item.value for item in self.page.caption])
        self.assertTrue(any("没有该仓库的直接依赖声明记录" in item.value for item in self.page.info))

    def test_missing_and_invalid_project_and_dependency_read_failure(self):
        self.navigate(EXPLORE)
        for invalid in (999999, "91", 2**63):
            with self.subTest(invalid=invalid):
                self._show_project(invalid)
                self.assertTrue(any("主键无效" in item.value for item in self.page.warning))
                self.button("返回项目列表").click().run()
                self._assert_count(149)
        with patch("ui.explore_page.load_declarations", side_effect=sqlite3.OperationalError):
            self._show_project(91)
            self.assertEqual(self.page.header[0].value, "django/django")
            self.assertTrue(any("直接依赖证据读取失败" in item.value for item in self.page.error))
            self.assertFalse(self.page.info)

    def test_missing_database_and_fixture_browse_edges(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "fixture.db"
            render = explore_page.render_explore
            with patch("ui.explore_page.render_explore", side_effect=lambda: render(database)):
                self.navigate(EXPLORE)
                self.assertTrue(any("无法读取项目列表" in item.value for item in self.page.error))
                self.assertFalse(database.exists())
                self.assertFalse(any("个结果" in item.value for item in self.page.markdown))
                self._show_project(1)
                self.assertTrue(any("无法读取该项目" in item.value for item in self.page.error))
                with closing(sqlite3.connect(database)) as db:
                    db.executescript("""
                        CREATE TABLE repositories(id PRIMARY KEY, name, full_name, description, language,
                                                  stars, updated_at, license, html_url, collected_at);
                        CREATE TABLE technologies(id PRIMARY KEY, name, category);
                        CREATE TABLE repo_technologies(repository_id, technology_id);
                        INSERT INTO repositories VALUES
                            (1,'sparse',NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL),
                            (2,'fixture-a','org/fixture-a','A','Python',0,'invalid',NULL,NULL,NULL),
                            (3,'fixture-b','org/fixture-b','B','Go',7,'2026-11-02T14:00:00+02:00',NULL,NULL,NULL),
                            (4,'fixture-c','org/fixture-c','C','Go',7,'2026-11-02T12:00:00Z',NULL,NULL,NULL);
                        INSERT INTO technologies VALUES (1,'Web Framework','Web Framework');
                        INSERT INTO repo_technologies VALUES (2,1);
                    """)
                with open_snapshot(database) as db:
                    with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                        db.execute("DELETE FROM repositories")
                self.button("返回项目列表").click().run()
                self._assert_count(4, 4)
                self.assertEqual(self._project_ids(), [3, 4, 2, 1])
                self.assertTrue(any("Stars 0" in item.value for item in self.page.caption))
                self.assertTrue(any("语言 未记录 · Stars 未记录 · 仓库更新 未记录" in item.value
                                    for item in self.page.caption))
                self.assertTrue(any("领域 未记录" in item.value for item in self.page.caption))
                self.page.selectbox(key="_explore_order").set_value("最近更新时间").run()
                self.assertEqual(self._project_ids(), [3, 4, 1, 2])
                self.page.selectbox(key="_explore_domain").set_value("Web Framework").run()
                self.page.selectbox(key="_explore_language").set_value("Go").run()
                self._assert_count(0, 4)
                self.assertTrue(any("调整条件或清除筛选" in item.value for item in self.page.info))
                self.button("清除筛选").click().run()
                self._assert_count(4, 4)
                self.page.button(key="explore_open_1").click().run()
                self.assertEqual(self.page.header[0].value, "sparse")
                self.assertIn("许可证 未记录", [item.value for item in self.page.text])
                self.assertTrue(any("GitHub 链接 未记录" in item.value for item in self.page.caption))
                self.assertTrue(any("技术标签和领域未记录" in item.value for item in self.page.caption))
                self.assertTrue(any("直接依赖证据读取失败" in item.value for item in self.page.error))

    analyze = build.BuildPageTests.analyze
    generate = build.BuildPageTests.generate
    select = build.BuildPageTests.select
    open_build = build.BuildPageTests.open_build

    def test_explore_preserves_selected_plan_and_build_learn_round_trip(self):
        configured = patch("services.requirement_analysis.analysis_enabled", return_value=True)
        configured.start()
        self.addCleanup(configured.stop)
        result = self.generate()
        self.select(repository_ids(result).index((98, 68)))
        selection = self.page.session_state["pick_plan_selection"]
        self.open_build()
        self.page.button(key="build_knowledge_reference_verify_http-status-and-png-response").click().run()
        self.assertEqual(self.page.sidebar.radio[0].value, LEARN)
        origin = self.page.session_state["learn_origin"]
        with patch("services.deepseek.complete_json") as model:
            self.navigate(EXPLORE)
            self.page.button(key="explore_open_91").click().run()
            self.assertIs(self.page.session_state["learn_origin"], origin)
            self.assertIs(self.page.session_state["pick_plan_result"], result)
            self.assertEqual(self.page.session_state["pick_plan_selection"], selection)
            self.navigate(LEARN)
            self.button("返回实践步骤").click().run()
            self.assertEqual(self.page.sidebar.radio[0].value, BUILD)
            step = next(item for item in self.page.expander if "验收数据到浏览器的结果" in item.label)
            self.assertTrue(step.proto.expanded)
            model.assert_not_called()
