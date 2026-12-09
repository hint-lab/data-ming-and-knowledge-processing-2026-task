"""Exercise the formal Explore entry and isolated evidence failures."""

import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database.db_manager import BASE_DIR
from services.explore_evidence import read_profiles
from services.technology_plan import PlanSources


class ExploreEvidenceTests(TestCase):
    def setUp(self):
        self.page = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=45).run()
        self.page.sidebar.radio(key="openpick_navigation").set_value("技术探索 Explore").run()

    def section(self, section):
        self.page.radio(key="_explore_section").set_value(section).run()
        self.assertFalse(self.page.exception)

    def click(self, label):
        next(button for button in self.page.button if button.label == label).click().run()
        self.assertFalse(self.page.exception)

    def test_formal_profiles_and_repository_round_trip(self):
        self.page.selectbox(key="_explore_domain").set_value("Web Framework").run()
        self.page.selectbox(key="_explore_order").set_value("最近更新时间").run()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            self.section("技术画像")
            self.assertEqual([option.split(" · ")[-1] for option in
                              self.page.selectbox(key="_explore_cluster").options],
                             ["32 个项目", "31 个项目", "47 个项目", "39 个项目"])
            for cluster, count in enumerate((32, 31, 47, 39)):
                self.page.selectbox(key="_explore_cluster").set_value(cluster).run()
                self.assertEqual(len(self.page.selectbox(key=f"_explore_cluster_{cluster}_member").options), count)
            self.page.selectbox(key="_explore_cluster").set_value(1).run()
            self.page.selectbox(key="_explore_cluster_1_member").set_value(91).run()
            self.click("查看画像成员详情")
            self.assertEqual(self.page.header[0].value, "django/django")
            self.assertIn("tzdata", str(self.page.selectbox(key="explore_package_91").options))
            self.click("返回技术画像")
            self.assertEqual(self.page.selectbox(key="_explore_cluster").value, 1)
            self.assertEqual(self.page.selectbox(key="_explore_cluster_1_member").value, 91)
            self.section("项目列表")
            self.assertEqual(self.page.selectbox(key="_explore_domain").value, "Web Framework")
            self.assertEqual(self.page.selectbox(key="_explore_order").value, "最近更新时间")

    def test_formal_multi_item_rule_and_support_round_trip(self):
        sources = PlanSources()
        rule = json.loads(sources.rules.read_text(encoding="utf-8-sig").splitlines()[0])
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            self.section("样本共现")
            self.page.text_input(key="_explore_rule_query").set_value("PYJWT").run()
            self.page.selectbox(key="_explore_rule").set_value(rule["rule_key"]).run()
            self.assertIn("前件  pyjwt + requests\n后件  beautifulsoup4", [row.value for row in self.page.text])
            self.assertIn(f"规则标识 {rule['rule_key']}", [row.value for row in self.page.text])
            self.assertIn("**785 条归档规则 · 81 个有效事务**", [row.value for row in self.page.markdown])
            for metric in ("support", "confidence", "lift"):
                self.assertTrue(any(f"{metric.title()} {rule[metric]}" in row.value for row in self.page.markdown))
            self.page.selectbox(key="_explore_rule_support").set_value(84).run()
            table = self.page.dataframe[0].value.set_index("声明主键")
            self.assertEqual(table.loc[12351, "原声明"], "PyJWT[crypto]>=2.8.0")
            self.assertEqual(table.loc[12351, "来源文件"], "pyproject.toml")
            self.click("查看支持仓库详情")
            self.assertEqual(self.page.header[0].value, "arpanjot-coding/Datly")
            self.click("返回样本共现")
            self.assertEqual(self.page.text_input(key="_explore_rule_query").value, "PYJWT")
            self.assertEqual(self.page.selectbox(key="_explore_rule").value, rule["rule_key"])
            self.assertTrue(any("5 / 81" in row.value for row in self.page.caption))

    def test_missing_archive_bad_hash_and_independent_entries(self):
        with TemporaryDirectory() as temp:
            bad_rules = Path(temp) / "runtime_evidence.jsonl"
            sources = replace(PlanSources(), rules=bad_rules)
            with patch("ui.explore_evidence_page.PlanSources", return_value=sources):
                self.section("样本共现")
                self.assertIn("缺少文件", self.page.warning[0].value)
                bad_rules.write_text("{}\n", encoding="utf-8")
                self.page.run()
                self.assertIn("校验失败", self.page.warning[0].value)
                self.section("技术画像")
                self.assertEqual(len(self.page.selectbox(key="_explore_cluster").options), 4)
                self.section("项目列表")
                self.assertTrue(self.page.button(key="explore_open_31"))
            bad_features = Path(temp) / "features"
            bad_features.mkdir()
            manifest = json.loads((sources.features / "feature_manifest.json").read_text(encoding="utf-8"))
            manifest["feature_version"] = "wrong"
            (bad_features / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch("ui.explore_evidence_page.PlanSources", return_value=replace(PlanSources(), features=bad_features)):
                self.section("技术画像")
                self.assertIn("版本不匹配", self.page.warning[0].value)
                self.section("样本共现")
                self.page.text_input(key="_explore_rule_query").set_value("openpick-fixture-no-match").run()
                self.assertIn("未找到匹配", self.page.info[0].value)

    def test_unverified_member_and_missing_support(self):
        from database.explore_repository import read_catalog

        def without_member(db, order):
            projects, domains = read_catalog(db, order)
            return [project for project in projects if project["id"] != 91], domains

        with patch("services.explore_evidence.read_catalog", side_effect=without_member):
            profiles = read_profiles(PlanSources())["profiles"]
            self.assertFalse(profiles[1]["members"])
            self.assertIn("主键", profiles[1]["error"])
            self.assertEqual(len(profiles[0]["members"]), 32)
            self.section("技术画像")
            self.page.selectbox(key="_explore_cluster").set_value(1).run()
            self.assertIn("无法在快照中回查", self.page.warning[0].value)
            self.assertFalse(any(button.label == "查看画像成员详情" for button in self.page.button))
        with patch("services.explore_evidence.read_project", return_value=None):
            self.section("样本共现")
            self.assertIn("未通过回查", self.page.warning[0].value)
            self.assertFalse(any(button.label == "查看支持仓库详情" for button in self.page.button))
