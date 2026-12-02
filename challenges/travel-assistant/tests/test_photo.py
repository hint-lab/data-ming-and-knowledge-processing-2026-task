"""出片打卡点：规则生成、攻略提取、网页版桥接解析与接口行为。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine

from server import inspiration_storage, photo_spots, search_budget, storage
from server.main import app


def plan_model(**overrides):
    data = {"name": "杭州周末", "destination": "杭州", "day_windows": [{"day": 1, "start": "09:00", "end": "18:00"}]}
    data.update(overrides)
    return storage.Plan(**data)


def card_model(title, card_type="attraction", **overrides):
    data = {"plan_id": "plan_test", "title": title, "type": card_type}
    data.update(overrides)
    return storage.Card(**data)


class PhotoRuleTests(unittest.TestCase):
    def test_classify_prefers_specific_scene(self):
        self.assertEqual(photo_spots.classify("西湖断桥", "attraction"), "water")
        self.assertEqual(photo_spots.classify("灵隐寺", "attraction"), "landmark")
        self.assertEqual(photo_spots.classify("小河直街"), "street")
        self.assertEqual(photo_spots.classify("九溪烟树公园"), "park")
        self.assertEqual(photo_spots.classify("某某美术馆"), "indoor")
        self.assertEqual(photo_spots.classify("片儿川面馆", "meal"), "food")
        self.assertEqual(photo_spots.classify("附近随便走走"), "generic")
        self.assertEqual(photo_spots.classify("随便吃点", "meal"), "food")
        self.assertEqual(photo_spots.classify("住的地方", "hotel"), "indoor")

    def test_rule_spots_follow_itinerary_and_keep_advice(self):
        plan = plan_model()
        cards = [card_model("外滩", day=1, slot_index=2, lat=31.24, lng=121.49,
                            tips=["周五晚上有灯光秀"], source_urls=["https://www.mafengwo.cn/i/12345678.html"]),
                 card_model("南宋御街", "attraction", day=1, slot_index=1)]
        spots = photo_spots.build_rule_spots(plan, cards, {"card_x": "poi_x"})
        self.assertEqual([spot["title"].split("｜")[0] for spot in spots], ["南宋御街", "外滩"])
        water = spots[1]
        self.assertEqual(water["scene"], "water")
        self.assertIn("周五晚上有灯光秀", water["tips"])
        self.assertIn("第1天", water["tags"])
        self.assertEqual(water["source_urls"], ["https://www.mafengwo.cn/i/12345678.html"])
        self.assertEqual(water["lat"], 31.24)
        self.assertIn("时间窗到 18:00", water["best_time"])
        self.assertIn("傍晚单独再回来拍", water["best_time"])

    def test_rule_spots_without_day_has_no_window_note(self):
        spots = photo_spots.build_rule_spots(plan_model(), [card_model("外滩")])
        self.assertNotIn("时间窗", spots[0]["best_time"])
        self.assertEqual(spots[0]["day"], None)
        self.assertEqual(spots[0]["tags"], ["倒影", "日落", "蓝调", "人像"])

    def test_source_spots_extracts_photo_sentences_only(self):
        sources = [{"source_id": "s1", "title": "杭州两日", "origin_url": "https://www.mafengwo.cn/i/23456789.html"}]
        blocks = [{"block_id": "b1", "source_id": "s1", "order": 0, "normalized_text": (
            "西湖边走一圈很舒服。断桥傍晚逆光拍照很出片，人少的时候可以拍到桥洞剪影。这家面馆味道一般。")}]
        mentions = [{"source_id": "s1", "raw_name": "断桥"}, {"source_id": "s1", "raw_name": "西湖"}]
        spots = photo_spots.source_spots(sources, blocks, mentions)
        self.assertEqual(len(spots), 1)
        spot = spots[0]
        self.assertIn("断桥", spot["title"])
        self.assertIn("逆光拍照很出片", spot["composition"])
        self.assertIn("日落", spot["best_time"])
        self.assertEqual(spot["source_urls"], ["https://www.mafengwo.cn/i/23456789.html"])
        self.assertIn("攻略", spot["tags"])

    def test_source_spots_dedupes_and_falls_back_to_source_title(self):
        sources = [{"source_id": "s2", "title": "小众机位清单", "origin_url": None}]
        blocks = [{"source_id": "s2", "order": 0, "normalized_text": "这个机位早上拍照最好。这个机位早上拍照最好。"}]
        spots = photo_spots.source_spots(sources, blocks, [])
        self.assertEqual(len(spots), 1)
        self.assertIn("小众机位清单", spots[0]["title"])
        self.assertEqual(spots[0]["source_urls"], [])

    def test_bridge_prompt_lists_every_place(self):
        places = [{"title": "外滩｜水边出片位", "scene": "water", "day": 1},
                  {"title": "南宋御街｜街拍机位", "scene": "street"}]
        prompt = photo_spots.bridge_prompt("上海", places)
        self.assertIn("上海", prompt)
        self.assertIn("外滩｜水边出片位", prompt)
        self.assertIn("第1天", prompt)
        self.assertIn("只输出一个 JSON 数组", prompt)
        self.assertIn("不要新增地点", prompt)

    def test_parse_bridge_spots_reads_json_with_chinese_keys(self):
        reply = """好的，给你 2 个机位：
```json
[{"名称": "外滩｜江边栏杆", "时段": "日落前 40 分钟", "机位": "栏杆内侧，胸口高度",
  "构图": "水面占 2/3", "建议": ["开 HDR", "别用数码变焦"], "道具": "浅色外套", "标签": ["日落", "倒影"]},
 {"title": "南宋御街｜骑楼", "best_time": "早上 8 点", "composition": "沿街纵深", "tips": "避开正午"}]
```"""
        spots = photo_spots.parse_bridge_spots(reply)
        self.assertEqual(len(spots), 2)
        self.assertEqual(spots[0]["title"], "外滩｜江边栏杆")
        self.assertEqual(spots[0]["best_time"], "日落前 40 分钟")
        self.assertEqual(spots[0]["tips"], ["开 HDR", "别用数码变焦"])
        self.assertEqual(spots[0]["tags"], ["日落", "倒影"])
        self.assertEqual(spots[0]["scene"], "water")
        self.assertEqual(spots[1]["best_time"], "早上 8 点")

    def test_parse_bridge_spots_prefers_title_over_angle_key(self):
        reply = '[{"标题": "外滩栏杆蓝调机位", "机位": "离水 2 米栏杆边", "构图": "水面占 2/3"}]'
        spots = photo_spots.parse_bridge_spots(reply)
        self.assertEqual(len(spots), 1)
        self.assertEqual(spots[0]["title"], "外滩栏杆蓝调机位")
        self.assertEqual(spots[0]["angle"], "离水 2 米栏杆边")

    def test_parse_bridge_spots_line_fallback_and_garbage(self):
        reply = """要求：只输出 JSON
1. 西湖断桥：清晨薄雾里拍桥洞
2. 河坊街：晚上灯笼当背景
"""
        spots = photo_spots.parse_bridge_spots(reply)
        self.assertEqual([spot["title"] for spot in spots], ["西湖断桥", "河坊街"])
        self.assertIn("清晨薄雾", spots[0]["composition"])

    def test_search_targets_skip_duplicates_and_keep_scene(self):
        cards = [{"card_id": "c1", "title": "西湖断桥", "day": 1, "type": "attraction"},
                 {"card_id": "c1b", "title": "西湖断桥", "day": 2, "type": "attraction"},
                 {"card_id": "c2", "title": " ", "day": 1, "type": "meal"},
                 {"card_id": "c3", "title": "知味观", "day": 2, "type": "meal"}]
        targets = photo_spots.search_targets("杭州", cards)
        self.assertEqual([target["title"] for target in targets], ["西湖断桥", "知味观"])
        self.assertEqual(targets[0]["scene"], "water")
        self.assertEqual(targets[1]["scene"], "food")
        self.assertEqual(photo_spots.search_keyword("", "西湖断桥"), "西湖断桥 拍照 机位")
        self.assertEqual(photo_spots.search_targets("杭州", cards, limit=1)[0]["title"], "西湖断桥")

    def test_spot_from_link_falls_back_to_platform_title(self):
        spot = photo_spots.spot_from_link({
            "platform": "douyin", "platform_name": "抖音", "note_id": "7123456789",
            "url": "https://v.douyin.com/abc/", "title": "",
        }, None, "杭州")
        self.assertEqual(spot["title"], "杭州｜抖音机位")
        self.assertEqual(spot["scene"], "generic")
        self.assertEqual(spot["source_urls"], ["https://v.douyin.com/abc/"])
        self.assertIn("抖音", spot["tips"][0])
        self.assertIn("7123456789", spot["tips"][0])
        with_place = photo_spots.spot_from_link(
            {"platform_name": "小红书", "note_id": "", "url": "https://xhslink.com/x", "title": "断桥日落"},
            {"card_id": "c9", "title": "西湖断桥", "day": 2, "type": "attraction"}, "")
        self.assertEqual(with_place["title"], "西湖断桥｜断桥日落")
        self.assertEqual(with_place["card_id"], "c9")
        self.assertEqual(with_place["day"], 2)
        self.assertEqual(with_place["best_time"], "")
        self.assertEqual(with_place["composition"], "")
        self.assertEqual(photo_spots.parse_bridge_spots(""), [])
        self.assertEqual(photo_spots.parse_bridge_spots("好的，没问题。"), [])


class PhotoApiTests(unittest.TestCase):
    def setUp(self):
        self.original_engine = storage.engine
        self.temp = tempfile.TemporaryDirectory()
        db_path = Path(self.temp.name) / "photo.db"
        storage.engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "出片测试", "destination": "杭州",
                                         "day_windows": [{"day": 1, "start": "09:00", "end": "20:00"}]})
        self.card = storage.create_card({"plan_id": self.plan.plan_id, "title": "西湖断桥",
                                         "type": "attraction", "day": 1, "lat": 30.25, "lng": 120.14})
        self.other = storage.create_plan({"name": "别处的计划"})
        self.original_budget = search_budget.BUDGET_PATH
        search_budget.BUDGET_PATH = Path(self.temp.name) / "search_budget.json"
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        search_budget.BUDGET_PATH = self.original_budget
        storage.engine.dispose()
        storage.engine = self.original_engine
        self.temp.cleanup()

    def url(self, suffix):
        return f"/api/plans/{self.plan.plan_id}/photo{suffix}"

    def test_manual_crud_and_check_state(self):
        created = self.client.post(self.url("/spots"), json={
            "title": "小区天台", "scene": "night", "best_time": "日落后 20 分钟",
            "tips": ["带三脚架"], "tags": ["夜景"]})
        self.assertEqual(created.status_code, 200, created.text)
        spot = created.json()
        self.assertEqual(spot["scene_label"], "夜景")
        self.assertIsNone(spot["checked_at"])
        listed = self.client.get(self.url("/spots")).json()
        self.assertEqual(listed["summary"]["total"], 1)
        self.assertEqual(listed["summary"]["checked"], 0)
        self.assertEqual(listed["summary"]["progress"], 0)
        self.assertIn("bridge_url", listed["capabilities"])
        checked = self.client.post(f"/api/photo/spots/{spot['spot_id']}/check",
                                   json={"checked": True, "note": "云太厚，下次再来"}).json()
        self.assertIsNotNone(checked["checked_at"])
        self.assertEqual(checked["note"], "云太厚，下次再来")
        self.assertEqual(self.client.get(self.url("/spots")).json()["summary"]["checked"], 1)
        unchecked = self.client.post(f"/api/photo/spots/{spot['spot_id']}/check", json={"checked": False}).json()
        self.assertIsNone(unchecked["checked_at"])
        edited = self.client.patch(f"/api/photo/spots/{spot['spot_id']}", json={"title": "天台东角", "scene": "water"}).json()
        self.assertEqual(edited["title"], "天台东角")
        self.assertEqual(edited["scene"], "water")
        bad = self.client.patch(f"/api/photo/spots/{spot['spot_id']}", json={"scene": "no-such-scene"})
        self.assertEqual(bad.status_code, 400)
        removed = self.client.delete(f"/api/photo/spots/{spot['spot_id']}")
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(self.client.get(self.url("/spots")).json()["summary"]["total"], 0)
        self.assertEqual(self.client.delete(f"/api/photo/spots/{spot['spot_id']}").status_code, 404)

    def test_manual_create_classifies_scene_from_title(self):
        created = self.client.post(self.url("/spots"), json={"title": "武康路梧桐机位"})
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(created.json()["scene"], "street")
        chosen = self.client.post(self.url("/spots"), json={"title": "武康路梧桐机位", "scene": "park"})
        self.assertEqual(chosen.json()["scene"], "park")

    def test_generated_spot_carries_source_label(self):
        storage.create_card({"plan_id": self.plan.plan_id, "title": "武康路街角",
                             "type": "attraction", "day": 1, "lat": 30.251, "lng": 120.145,
                             "source_urls": ["https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55"]})
        body = self.client.post(self.url("/spots/generate"), json={"use_ai": False}).json()
        street = next(spot for spot in body["spots"] if spot["title"].startswith("武康路街角"))
        self.assertEqual(street["source_label"], "小红书")
        bridge = next(spot for spot in body["spots"] if spot["title"].startswith("西湖断桥"))
        self.assertEqual(bridge["source_label"], "")

    def test_generate_from_cards_keeps_check_state_on_regenerate(self):
        generated = self.client.post(self.url("/spots/generate"), json={"use_ai": False})
        self.assertEqual(generated.status_code, 200, generated.text)
        body = generated.json()
        self.assertEqual(body["source"], "rule")
        self.assertEqual(len(body["spots"]), 1)
        self.assertEqual(body["spots"][0]["card_id"], self.card.card_id)
        self.assertIn("西湖断桥", body["spots"][0]["title"])
        spot_id = body["spots"][0]["spot_id"]
        self.client.post(f"/api/photo/spots/{spot_id}/check", json={"checked": True})
        again = self.client.post(self.url("/spots/generate"), json={"use_ai": False}).json()
        self.assertEqual(len(again["spots"]), 1)
        self.assertEqual(again["spots"][0]["spot_id"], spot_id, "重新生成应复用同一行")
        self.assertIsNotNone(again["spots"][0]["checked_at"], "打卡状态不能丢")

    def test_generate_without_cards_is_a_clear_conflict(self):
        response = self.client.post(f"/api/plans/{self.other.plan_id}/photo/spots/generate", json={"use_ai": False})
        self.assertEqual(response.status_code, 409)
        self.assertIn("还没有地点", response.json()["detail"])

    def test_generate_with_ai_marks_source_and_attaches_card(self):
        async def fake_ai(destination, places):
            return [{"title": "西湖断桥｜桥洞框景", "best_time": "清晨", "composition": "桥洞框住远处",
                     "tips": ["人少时再拍"], "props": [], "tags": ["框景"], "scene": "water"}]
        with patch.object(photo_spots, "ai_spots", side_effect=fake_ai):
            body = self.client.post(self.url("/spots/generate"), json={"use_ai": True}).json()
        self.assertEqual(body["source"], "ai")
        self.assertEqual(body["spots"][0]["source"], "ai")
        self.assertEqual(body["spots"][0]["card_id"], self.card.card_id)
        self.assertEqual(body["spots"][0]["day"], 1)

    def test_bridge_prompt_and_import(self):
        prompt = self.client.get(self.url("/bridge/prompt")).json()
        self.assertIn("西湖断桥", prompt["prompt"])
        self.assertEqual(prompt["url"], photo_spots.BRIDGE_URL)
        reply = '[{"title":"西湖断桥｜桥面俯拍","best_time":"17:30","composition":"水面占三分之二","tips":["压低机位"]}]'
        imported = self.client.post(self.url("/bridge/import"), json={"reply": reply})
        self.assertEqual(imported.status_code, 200, imported.text)
        body = imported.json()
        self.assertEqual(body["created"], 1)
        self.assertEqual(body["spots"][0]["source"], "ai")
        self.assertEqual(body["spots"][0]["card_id"], self.card.card_id)
        empty = self.client.post(self.url("/bridge/import"), json={"reply": "好的"})
        self.assertEqual(empty.status_code, 400)

    def test_from_sources_uses_imported_guide_text(self):
        with storage._session() as session:
            inspiration_storage.put(session, self.plan.plan_id, "source", {
                "source_id": "source_1", "plan_id": self.plan.plan_id, "title": "断桥攻略",
                "text": "", "origin_url": "https://www.mafengwo.cn/i/34567890.html", "order": 0,
                "status": "ready", "asset_ids": [], "independent_group_id": "source_1",
                "error_code": None, "created_at": "2026-11-28T00:00:00", "updated_at": "2026-11-28T00:00:00",
            }, "source_1")
            inspiration_storage.put(session, self.plan.plan_id, "block", {
                "block_id": "block_1", "source_id": "source_1", "asset_id": None, "tile_id": None,
                "kind": "text", "normalized_text": "断桥清晨有雾时拍照很有氛围，人少。", "order": 0, "offset": 0,
            }, "block_1", "source_1")
            session.commit()
        body = self.client.post(self.url("/spots/from-sources")).json()
        self.assertEqual(body["created"], 1)
        self.assertEqual(body["spots"][0]["source"], "source")
        self.assertEqual(body["spots"][0]["source_urls"], ["https://www.mafengwo.cn/i/34567890.html"])

    def test_from_sources_without_material_explains_why(self):
        response = self.client.post(self.url("/spots/from-sources"))
        self.assertEqual(response.status_code, 409)
        self.assertIn("导入灵感", response.json()["detail"])

    def test_source_href_is_empty_for_demo_placeholder(self):
        with storage._session() as session:
            spot = storage.PhotoSpot(plan_id=self.plan.plan_id, title="演示咖啡机位",
                                     source_urls=["https://example.com/demo-coffee"], source="manual")
            session.add(spot)
            session.commit()
            spot_id = spot.spot_id
        spots = self.client.get(self.url("/spots")).json()["spots"]
        demo = next(item for item in spots if item["spot_id"] == spot_id)
        self.assertEqual(demo["source_label"], "演示来源")
        self.assertEqual(demo["source_href"], "")
        real = self.client.post(self.url("/spots"), json={
            "title": "断桥真实来源", "source_urls": ["https://www.xiaohongshu.com/explore/abc123def"]}).json()
        self.assertEqual(real["source_href"], "https://www.xiaohongshu.com/explore/abc123def")

    def test_rule_spots_do_not_inherit_demo_sources(self):
        demo_card = storage.create_card({"plan_id": self.plan.plan_id, "title": "演示咖啡馆",
                                         "type": "meal", "day": 2, "source_urls": ["https://example.com/demo-coffee"]})
        real_card = storage.create_card({"plan_id": self.plan.plan_id, "title": "真实断桥",
                                         "type": "attraction", "day": 2,
                                         "source_urls": ["https://www.xiaohongshu.com/explore/abc123def"]})
        body = self.client.post(self.url("/spots/generate"), json={"use_ai": False}).json()
        by_card = {spot["card_id"]: spot for spot in body["spots"]}
        self.assertEqual(by_card[demo_card.card_id]["source_urls"], [])
        self.assertEqual(by_card[demo_card.card_id]["source_href"], "")
        self.assertEqual(by_card[real_card.card_id]["source_urls"], ["https://www.xiaohongshu.com/explore/abc123def"])

    def test_list_bookmarklet_collects_visible_cards(self):
        info = self.client.get(self.url("/capture-bookmarklet?mode=list")).json()
        self.assertEqual(info["mode"], "list")
        self.assertTrue(info["href"].startswith("javascript:"))
        self.assertIn("captureList", info["href"])
        self.assertIn("querySelectorAll", info["href"])
        self.assertIn("explore", info["href"])
        note = self.client.get(self.url("/capture-bookmarklet")).json()
        self.assertEqual(note["mode"], "note")
        self.assertIn("capture=", note["href"])

    def test_import_a_page_of_notes_and_skip_bad_items(self):
        items = [
            {"url": "https://www.xiaohongshu.com/explore/aaa111bbb", "title": "西湖断桥日落机位 - 小红书"},
            {"url": "https://www.douyin.com/video/7300000000000000001", "title": "断桥夜景"},
            {"url": "https://example.com/fake", "title": "演示地址"},
            {"url": "https://www.xiaohongshu.com/user/profile/abc", "title": "某人的主页"},
        ]
        body = self.client.post(self.url("/spots/from-capture-list"), json={"items": items}).json()
        self.assertEqual(body["created"], 2)
        self.assertEqual(body["skipped"], 2)
        self.assertEqual({spot["source"] for spot in body["spots"]}, {"link"})
        self.assertEqual({spot["source_label"] for spot in body["spots"]}, {"小红书", "抖音"})
        first = next(spot for spot in body["spots"] if spot["source_label"] == "小红书")
        self.assertEqual(first["title"], "西湖断桥日落机位")
        self.assertEqual(first["source_href"], "https://www.xiaohongshu.com/explore/aaa111bbb")
        again = self.client.post(self.url("/spots/from-capture-list"), json={"items": items}).json()
        self.assertEqual(again["created"], 0)
        self.assertEqual(again["skipped"], 4)
        self.assertEqual(self.client.post(self.url("/spots/from-capture-list"), json={}).status_code, 400)

    def test_clear_demo_sources_strips_placeholder_urls(self):
        spot = self.client.post(self.url("/spots"), json={
            "title": "演示咖啡机位", "source_urls": ["https://example.com/demo-coffee"]}).json()
        self.assertEqual(self.client.get(self.url("/spots")).json()["demo_sources"], 1)
        body = self.client.post(self.url("/spots/clear-demo-sources")).json()
        self.assertEqual(body["cleared"], 1)
        self.assertEqual(self.client.get(self.url("/spots")).json()["demo_sources"], 0)
        spots = self.client.get(self.url("/spots")).json()["spots"]
        self.assertEqual(next(item for item in spots if item["spot_id"] == spot["spot_id"])["source_urls"], [])

    def test_auto_import_needs_a_search_key(self):
        with patch("server.searcher.web_search_enabled", return_value=False):
            resp = self.client.post(self.url("/spots/auto-import"), json={"replace": True})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("BOCHA_API_KEY", resp.json()["detail"])

    def test_auto_import_creates_real_spots_and_replaces_old_cards(self):
        storage.create_photo_spot(self.plan.plan_id, {"title": "旧的演示机位", "source_urls": ["https://example.com/duanqiao"]})
        notes = [{"platform": "douyin", "platform_name": "抖音", "note_id": "7388843920572058889",
                  "url": "https://www.douyin.com/video/7388843920572058889",
                  "title": "机位分享——石祥路", "snippet": "路边随便拍拍"},
                 {"platform": "xiaohongshu", "platform_name": "小红书", "note_id": "abc123def",
                  "url": "https://www.xiaohongshu.com/explore/abc123def",
                  "title": "西湖断桥日落机位 - 小红书", "snippet": "傍晚逆光最好看"},
                 {"platform": "xiaohongshu", "platform_name": "小红书", "note_id": "def456abc",
                  "url": "https://www.xiaohongshu.com/explore/def456abc",
                  "title": "断桥夜景怎么拍", "snippet": "蓝调时刻"}]
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.find_platform_notes", new=AsyncMock(return_value=notes)):
            body = self.client.post(self.url("/spots/auto-import"), json={"replace": True, "per_place": 2}).json()
        self.assertEqual(body["created"], 2)
        self.assertEqual(body["replaced"], 1)
        titles = {spot["title"] for spot in body["spots"]}
        self.assertIn("西湖断桥", " ".join(titles))
        self.assertEqual({spot["source"] for spot in body["spots"]}, {"link"})
        self.assertEqual({spot["source_label"] for spot in body["spots"]}, {"小红书"})
        self.assertEqual(body["covers"], 0)
        self.assertEqual(self.client.get(self.url("/spots")).json()["demo_sources"], 0)

    def test_auto_import_ignores_non_platform_sources(self):
        web = [{"platform": "", "platform_name": "知乎", "note_id": "",
                "url": "https://zhuanlan.zhihu.com/p/999", "title": "西湖断桥拍照机位实测", "snippet": "桥北侧逆光"}]
        storage.create_photo_spot(self.plan.plan_id, {"title": "留下来的机位"})
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.find_platform_notes", new=AsyncMock(return_value=[])):
            body = self.client.post(self.url("/spots/auto-import"), json={"replace": True, "per_place": 1}).json()
        self.assertEqual(body["created"], 0)
        self.assertEqual(body["replaced"], 0)
        self.assertEqual([spot["title"] for spot in body["spots"]], ["留下来的机位"])

    def test_imported_xhs_link_is_canonical_and_opens(self):
        xhs = ("看看这个 https://www.xiaohongshu.com/discovery/item/65f0aa11bb22cc33dd44ee55"
               "?xsec_token=AB12&utm_source=app 真的好看")
        body = self.client.post(self.url("/spots/from-links"), json={"text": xhs}).json()
        self.assertEqual(body["created"], 1)
        spot = body["spots"][0]
        self.assertEqual(spot["source_href"], "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55?xsec_token=AB12")
        self.assertEqual(spot["source_label"], "小红书")

    def test_mentions_place_rejects_unrelated_titles(self):
        from server import photo_api
        item = {"title": "机位分享——石祥路", "snippet": "路边随便拍拍"}
        self.assertFalse(photo_api._mentions_place(item, "西湖断桥", "杭州"))
        self.assertTrue(photo_api._mentions_place({"title": "断桥日落"}, "西湖断桥", "杭州"))
        self.assertFalse(photo_api._mentions_place({"title": "杭州小众机位"}, "西湖断桥", "杭州"))
        self.assertTrue(photo_api._mentions_place({"title": "湖滨慢时光咖啡馆"}, "湖滨慢时光咖啡馆（演示）", "杭州"))

    def test_auto_import_stops_when_daily_quota_is_used_up(self):
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.find_platform_notes", new=AsyncMock(return_value=[])), \
                patch("server.search_budget._limit", return_value=1):
            first = self.client.post(self.url("/spots/auto-import"), json={"replace": True})
            second = self.client.post(self.url("/spots/auto-import"), json={"replace": True})
        self.assertEqual(first.status_code, 200)
        quota = first.json()["quota"]
        self.assertEqual((quota["limit"], quota["used"], quota["remaining"]), (1, 1, 0))
        self.assertEqual(second.status_code, 429)
        self.assertIn("今天的自动搜索次数用完了", second.json()["detail"])

    def test_auto_import_keeps_old_cards_when_nothing_found(self):
        storage.create_photo_spot(self.plan.plan_id, {"title": "留下来的机位"})
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.find_platform_notes", new=AsyncMock(return_value=[])):
            body = self.client.post(self.url("/spots/auto-import"), json={"replace": True}).json()
        self.assertEqual(body["created"], 0)
        self.assertEqual(body["replaced"], 0)
        self.assertEqual([spot["title"] for spot in body["spots"]], ["留下来的机位"])

    def test_unknown_plan_is_404_and_plan_delete_cleans_spots(self):
        self.assertEqual(self.client.get("/api/plans/nope/photo/spots").status_code, 404)
        self.client.post(self.url("/spots"), json={"title": "随便一个机位"})
        self.assertEqual(len(storage.list_photo_spots(self.plan.plan_id)), 1)
        self.assertTrue(storage.delete_plan(self.plan.plan_id))
        self.assertEqual(storage.list_photo_spots(self.plan.plan_id), [])

    def test_search_targets_build_links_for_both_platforms(self):
        from urllib.parse import quote, unquote, urlsplit
        body = self.client.get(self.url("/search-targets")).json()
        self.assertEqual([target["title"] for target in body["targets"]], ["西湖断桥"])
        target = body["targets"][0]
        self.assertEqual(target["card_id"], self.card.card_id)
        self.assertEqual(target["day"], 1)
        self.assertIn("西湖断桥", target["keyword"])
        self.assertIn("拍照", target["keyword"])
        self.assertEqual(target["spot_count"], 0)
        self.assertEqual(body["missing"], 1)
        self.assertEqual(body["platforms"], {"xiaohongshu": "小红书", "douyin": "抖音"})
        xhs = urlsplit(target["links"]["xiaohongshu"])
        self.assertEqual(xhs.netloc, "www.xiaohongshu.com")
        self.assertEqual(unquote(xhs.query).replace("keyword=", ""), target["keyword"])
        douyin = urlsplit(target["links"]["douyin"])
        self.assertEqual(douyin.netloc, "www.douyin.com")
        self.assertEqual(unquote(douyin.path.lstrip("/")), "search/" + target["keyword"])
        self.assertEqual(quote("杭州"), "%E6%9D%AD%E5%B7%9E")
        self.client.post(self.url("/spots"), json={"title": "断桥机位", "card_id": self.card.card_id})
        self.assertEqual(self.client.get(self.url("/search-targets")).json()["targets"][0]["spot_count"], 1)

    def test_import_spots_from_pasted_share_links(self):
        share = ("西湖断桥日落机位 复制打开小红书 "
                 "https://www.xiaohongshu.com/explore/66f1a2b3c4d5?xsec_token=AB1 "
                 "3.28 复制打开抖音，看看 https://v.douyin.com/iRNBho6u/")
        body = self.client.post(self.url("/spots/from-links"), json={"text": share, "card_id": self.card.card_id}).json()
        self.assertEqual(body["created"], 2)
        self.assertEqual(body["platforms"], {"小红书": 1, "抖音": 1})
        self.assertEqual(len(body["recognized"]), 2)
        self.assertEqual({spot["source"] for spot in body["spots"]}, {"link"})
        for spot in body["spots"]:
            self.assertEqual(spot["card_id"], self.card.card_id)
            self.assertEqual(spot["day"], 1)
            self.assertEqual(len(spot["source_urls"]), 1)
            self.assertIn(spot["source_label"], ("小红书", "抖音"))
            self.assertIn("正文没有读取", spot["tips"][0])
            self.assertIn(spot["source_label"], spot["tags"])
        self.assertTrue(all(spot["checked_at"] is None for spot in body["spots"]))
        again = self.client.post(self.url("/spots/from-links"), json={"text": share}).json()
        self.assertEqual(again["created"], 0)
        self.assertEqual(again["skipped"], 2)
        self.assertEqual(len(storage.list_photo_spots(self.plan.plan_id)), 2)

    def test_import_spots_attaches_card_by_title_when_not_given(self):
        share = "https://www.xiaohongshu.com/explore/aaa111bbb 西湖断桥机位实拍"
        body = self.client.post(self.url("/spots/from-links"), json={"text": share}).json()
        self.assertEqual(body["created"], 1)
        self.assertEqual(body["spots"][0]["card_id"], self.card.card_id)

    def test_import_spots_rejects_text_without_share_link(self):
        response = self.client.post(self.url("/spots/from-links"), json={"text": "今天天气不错"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("分享", response.json()["detail"])
        self.assertEqual(self.client.post(self.url("/spots/from-links"), json={}).status_code, 400)
        other = self.client.post(self.url("/spots/from-links"), json={"text": "https://www.bilibili.com/video/BV1xx411c7mD"})
        self.assertEqual(other.status_code, 400)

    def test_capture_bookmarklet_targets_this_plan(self):
        body = self.client.get(self.url("/capture-bookmarklet")).json()
        self.assertTrue(body["href"].startswith("javascript:"))
        self.assertIn("encodeURIComponent(u)", body["href"])
        self.assertIn("location.href", body["href"])
        self.assertIn(self.plan.plan_id, body["href"])
        self.assertIn("capture=", body["href"])
        self.assertEqual(self.client.get("/api/plans/nope/photo/capture-bookmarklet").status_code, 404)

    def test_capture_one_note_from_the_browser(self):
        body = self.client.post(self.url("/spots/from-capture"), json={
            "url": "https://www.xiaohongshu.com/explore/66f1a2b3c4d5?xsec_token=ABC",
            "title": "西湖断桥日落机位 - 小红书",
        }).json()
        self.assertEqual(body["created"], 1)
        self.assertFalse(body["duplicate"])
        spot = body["spot"]
        self.assertEqual(spot["title"], "西湖断桥日落机位")
        self.assertEqual(spot["card_id"], self.card.card_id)
        self.assertEqual(spot["day"], 1)
        self.assertEqual(spot["source"], "link")
        self.assertEqual(spot["source_label"], "小红书")
        again = self.client.post(self.url("/spots/from-capture"), json={
            "url": "https://www.xiaohongshu.com/explore/66f1a2b3c4d5?xsec_token=OTHER",
            "title": "同一条笔记",
        }).json()
        self.assertEqual(again["created"], 0)
        self.assertTrue(again["duplicate"])
        self.assertEqual(len(storage.list_photo_spots(self.plan.plan_id)), 1)

    def test_capture_rejects_search_pages_and_other_sites(self):
        search = self.client.post(self.url("/spots/from-capture"), json={
            "url": "https://www.xiaohongshu.com/search_result?keyword=%E6%9D%AD%E5%B7%9E",
            "title": "杭州拍照 - 小红书",
        })
        self.assertEqual(search.status_code, 400)
        self.assertIn("单条笔记", search.json()["detail"])
        profile = self.client.post(self.url("/spots/from-capture"), json={
            "url": "https://www.xiaohongshu.com/user/profile/5f0aa1", "title": "某人的主页"})
        self.assertEqual(profile.status_code, 400)
        other = self.client.post(self.url("/spots/from-capture"), json={"url": "https://www.bilibili.com/video/BV1xx411c7mD"})
        self.assertEqual(other.status_code, 400)
        self.assertEqual(storage.list_photo_spots(self.plan.plan_id), [])


if __name__ == "__main__":
    unittest.main()
