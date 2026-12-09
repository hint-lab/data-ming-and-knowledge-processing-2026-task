"""Task 10 acceptance from the formal entry and isolated failures."""

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database.db_manager import BASE_DIR, DB_PATH
from database.explore_repository import open_snapshot, read_dashboard
from tests.test_explore import EXPLORE


class ExploreGraphDashboardTests(unittest.TestCase):
    def setUp(self):
        self.page = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=35).run()
        self.page.sidebar.radio(key="openpick_navigation").set_value(EXPLORE).run()

    def button(self, label):
        next(item for item in self.page.button if item.label == label).click().run()
        self.assertFalse(self.page.exception)

    def select(self, label, value):
        next(item for item in self.page.selectbox if item.label == label).set_value(value).run()
        self.assertFalse(self.page.exception)

    def section(self, value):
        self.page.radio(key="_explore_section").set_value(value).run()
        self.assertFalse(self.page.exception)

    def test_graph_trace_and_return(self):
        self.select("技术领域", "Web Framework")
        self.page.button(key="explore_open_91").click().run()
        self.page.selectbox(key="explore_package_91").set_value(("tzdata", "pypi")).run()
        self.button("查看直接依赖图")
        self.assertIn("8 条原声明 · 5 条归并图边 · 5 个包节点", [x.value for x in self.page.caption])
        self.assertEqual(len(self.page.get("plotly_chart")), 1)
        self.select("筛选声明范围", "runtime")
        self.select("查看边的原声明", 'package:["pypi","tzdata"]')
        table = self.page.dataframe[0].value.set_index("声明包")
        self.assertEqual(table.loc["tzdata · pypi", "原声明数"], 2)
        self.assertEqual({x.value for x in self.page.markdown if x.value.startswith("**声明 #")},
                         {"**声明 #4471**", "**声明 #2950**"})
        self.assertIn("tzdata; sys_platform == 'win32'", [x.value for x in self.page.code])
        self.assertIn('环境标记 sys_platform == "win32"', [x.value for x in self.page.text])
        self.assertIn("依赖范围 runtime · 来源文件 pyproject.toml", [x.value for x in self.page.text])
        self.assertTrue(any(x.value.startswith("待确认") for x in self.page.caption))
        self.select("目标平台", "Windows")
        self.assertTrue(any(x.value.startswith("适用 ·") for x in self.page.caption))
        self.select("目标平台", "Linux")
        self.assertTrue(any(x.value.startswith("不适用 ·") for x in self.page.caption))
        self.page.text_input[0].set_value("not-a-real-package").run()
        self.assertTrue(any("没有符合" in x.value for x in self.page.info))
        self.button("返回项目详情")
        self.assertEqual(self.page.selectbox(key="explore_package_91").value, ("tzdata", "pypi"))
        self.button("返回项目列表")
        self.assertEqual(self.page.selectbox(key="_explore_domain").value, "Web Framework")

    def test_zero_and_failed_declarations(self):
        self.page.button(key="explore_open_31").click().run()
        self.button("查看直接依赖图")
        self.assertTrue(any("没有该仓库" in x.value for x in self.page.info))
        self.button("返回项目详情")
        self.button("返回项目列表")
        with patch("ui.explore_page.load_declarations", side_effect=sqlite3.OperationalError):
            self.page.button(key="explore_open_91").click().run()
            self.button("查看直接依赖图")
            self.assertEqual(self.page.header[0].value, "django/django")
            self.assertTrue(any("证据读取失败" in x.value for x in self.page.error))

    def test_truncated_plot_keeps_all_packages_accessible(self):
        self.page.button(key="explore_open_61").click().run()
        self.button("查看直接依赖图")
        table = self.page.dataframe[0].value
        self.assertGreater(len(table), 8)
        self.assertTrue(any(f"前 8 / {len(table)} 条边" in x.value for x in self.page.caption))
        last = self.page.selectbox[-1].options[-1]
        self.assertEqual(last, table.iloc[-1]["声明包"])
        name, ecosystem = last.split(" · ")
        self.select("查看边的原声明", f'package:["{ecosystem}","{name}"]')
        first_id = table.iloc[-1]["声明 ID"].split("、")[0]
        self.assertIn(f"**声明 #{first_id}**", [x.value for x in self.page.markdown])

    def test_dashboard_metrics_distributions_and_archive_failure(self):
        self.select("技术领域", "Database")
        self.section("数据看板")
        self.assertEqual([x.value for x in self.page.metric], ["149", "861", "7,996", "1,495"])
        domains = self.page.dataframe[0].value
        self.assertEqual(domains["计数"].sum(), 150)
        self.assertTrue(all(domains["计数"] == 30))
        scopes = self.page.dataframe[1].value.set_index("声明范围")["计数"]
        self.assertEqual(scopes.to_dict(), {"dev": 1128, "optional": 1358, "runtime": 1880, "unknown": 3630})
        self.assertTrue(any("785 条归档规则 · 81 个有效事务" in x.value for x in self.page.markdown))
        self.assertTrue(any("technology_relations 全表行数 0" in x.value for x in self.page.caption))
        with open_snapshot(DB_PATH) as db:
            self.assertEqual([row[0] for row in db.execute("""
                SELECT t.name FROM repo_technologies rt JOIN technologies t ON t.id=rt.technology_id
                WHERE rt.repository_id=2 AND t.name=t.category ORDER BY t.name
            """)], ["Data Analysis", "Database"])
        with patch("services.explore_evidence.read_runtime", side_effect=ValueError("归档哈希失配")):
            self.page.run()
            self.assertTrue(any("归档哈希失配" in x.value for x in self.page.warning))
            self.assertEqual(self.page.metric[0].value, "149")
            self.section("项目列表")
            self.assertEqual(self.page.selectbox(key="_explore_domain").value, "Database")
            self.section("技术画像")
            self.assertEqual(self.page.header[0].value, "技术画像")

    def test_dashboard_partial_snapshot_distinguishes_zero_missing_and_failure(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dashboard.db"
            with sqlite3.connect(path) as db:
                db.executescript("CREATE TABLE repositories(id); CREATE TABLE repo_dependencies(id);")
            db.close()
            with open_snapshot(path) as db:
                results = read_dashboard(db)
                self.assertEqual(results["repositories"][0][0][0], 0)
                self.assertEqual(results["technologies"], (None, "来源表缺失"))
                self.assertEqual(results["scopes"], (None, "来源读取失败"))
