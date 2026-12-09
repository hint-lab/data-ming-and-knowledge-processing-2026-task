"""Exercise the real Pick app with storage scoped to an explicit temp directory."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit import config
from streamlit.testing.v1 import AppTest

from services import saved_projects
from tests import test_sop_guide as sop


class SavedProjectsTests(unittest.TestCase):
    def test_build_saves_and_reopens_a_repair_plan(self):
        with tempfile.TemporaryDirectory(prefix="openpick-task11-") as raw:
            old_address = config.get_option("server.address")
            config.set_option("server.address", "127.0.0.1")
            self.addCleanup(config.set_option, "server.address", old_address)
            with patch.dict(os.environ, {"OPENPICK_ACCEPTANCE_PROJECTS": raw}):
                driver = sop.BuildPageTests()
                self.addCleanup(driver.doCleanups)
                driver.setUp()
                driver.generate(roles=(sop.WEB, sop.PARCEL[0]))
                driver.select(0)
                driver.open_build()
                driver.button("帮我补齐缺失功能").click().run()
                driver.button("生成补齐步骤并继续").click().run()
                self.assertFalse(driver.page.exception)
                path, = Path(raw).glob("*.json")
                driver.navigate("我的项目 My Projects")
                driver.page.button(key=f"restore_{path.stem}").click().run()
                self.assertFalse(driver.page.exception)
                self.assertTrue(any(item.value == "补齐步骤" for item in driver.page.subheader))
                self.assertTrue(any("仓库 #98" in item.value for item in driver.page.text))

    def test_real_pick_save_and_new_session_restore(self):
        with tempfile.TemporaryDirectory(prefix="openpick-task11-") as raw:
            target = Path(raw)
            old_address = config.get_option("server.address")
            config.set_option("server.address", "127.0.0.1")
            self.addCleanup(config.set_option, "server.address", old_address)
            with patch.dict(os.environ, {"OPENPICK_ACCEPTANCE_PROJECTS": raw}):
                driver = sop.BuildPageTests()
                self.addCleanup(driver.doCleanups)
                driver.setUp()
                driver.navigate("我的项目 My Projects")
                self.assertIn("暂无已保存方案", driver.page.info[0].value)
                result = driver.generate()
                self.assertFalse(any(button.key == "pick_save_plan" for button in driver.page.button))
                driver.select(1)
                with patch("services.saved_projects.os.link", side_effect=OSError):
                    driver.page.button(key="pick_save_plan").click().run()
                self.assertTrue(driver.page.error)
                self.assertFalse(list(target.iterdir()))
                with patch("services.requirement_analysis.analyze_requirement") as model:
                    for _ in range(2):
                        driver.page.button(key="pick_save_plan").click().run()
                        self.assertTrue(any("方案已保存" in item.value for item in driver.page.success))
                    model.assert_not_called()
                path, = target.glob("*.json")
                print(f"Task11 fixture {path}")
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual([row["repository_id"] for row in saved["plan"]["roles"]], [98, 68])
                self.assertEqual(saved["plan"]["risks"], list(result.plans[1].risks))
                (target / ("0" * 64 + ".json")).write_text("{", encoding="utf-8")
                self.assertIsNone(saved_projects.acceptance_directory("0.0.0.0"))
                command = """from streamlit import config
from streamlit.testing.v1 import AppTest
import sys
config.set_option('server.address', '127.0.0.1')
app = AppTest.from_file('app.py', default_timeout=30).run()
assert 'pick_plan_selection' not in app.session_state
app.sidebar.radio(key='openpick_navigation').set_value('我的项目 My Projects').run()
assert not app.exception and app.warning
assert any(item.value == '可恢复' for item in app.text), [item.value for item in app.text]
app.button(key='restore_' + sys.argv[1]).click().run()
assert not app.exception
assert app.sidebar.radio(key='openpick_navigation').value == '实践指南 Build'
text = '\\n'.join(item.value for item in app.text)
assert '仓库 #98' in text and '仓库 #68' in text and 'production' in text
assert app.get('download_button')
"""
                child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", command, path.stem],
                                       cwd=sop.ROOT, capture_output=True, text=True, encoding="utf-8", timeout=90)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                with self.assertRaisesRegex(ValueError, "版本"):
                    saved_projects.restore(dict(saved, version=2))
                with patch("services.saved_projects.plans.snapshot_stamp", return_value=()):
                    with self.assertRaisesRegex(ValueError, "快照"):
                        saved_projects.restore(saved)
                with patch("services.saved_projects.read_plan_repositories", return_value={}):
                    with self.assertRaisesRegex(ValueError, "主键"):
                        saved_projects.restore(saved)
                driver.navigate("我的项目 My Projects")
                with patch("services.saved_projects.read_plan_repositories", side_effect=OSError):
                    driver.page.button(key=f"restore_{path.stem}").click().run()
                self.assertEqual(driver.page.session_state["pick_plan_selection"], result.plans[1].plan_id)

