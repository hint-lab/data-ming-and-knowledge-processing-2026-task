"""Wikimedia Commons 照片来源与卡片署名。"""
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from server import card_images, photo_sources


def page(title, mime="image/jpeg", width=1600, url="https://img.test/a.jpg", author="张三", license_name="CC BY-SA 4.0"):
    return {
        "title": title,
        "imageinfo": [{
            "mime": mime, "width": width, "url": url.replace("thumb/", ""),
            "thumburl": url, "descriptionurl": "https://commons.wikimedia.org/wiki/" + title,
            "extmetadata": {
                "Artist": {"value": f'<a href="https://example.com"> {author} </a>'},
                "LicenseShortName": {"value": license_name},
            },
        }],
    }


class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    async def get(self, url, params=None):
        self.calls.append(dict(params or {}))
        payload = self.payloads.pop(0) if self.payloads else {"query": {"pages": []}}
        return httpx.Response(200, json=payload)

    async def aclose(self):
        return None


class HelperTests(unittest.TestCase):
    def test_fake_titles_are_not_photographed(self):
        self.assertTrue(photo_sources.is_fake_title("成都演示景点·锦里片区"))
        self.assertTrue(photo_sources.is_fake_title("虚构演示餐饮点"))
        self.assertFalse(photo_sources.is_fake_title("西湖断桥"))

    def test_pick_requires_the_name_in_the_file_title(self):
        pages = [page("File:Hangzhou map.jpg"), page("File:Leifeng Pagoda 雷峰塔.jpg")]
        found = photo_sources._pick(pages, "雷峰塔")
        self.assertEqual(found["file"], "File:Leifeng Pagoda 雷峰塔.jpg")
        self.assertIn("张三", found["credit"])
        self.assertIn("CC BY-SA", found["credit"])
        self.assertTrue(found["page"].startswith("https://commons.wikimedia.org/"))

    def test_pick_skips_non_photos_and_unrelated_files(self):
        pages = [page("File:西湖断桥 location map.jpg"), page("File:西湖断桥.svg", mime="image/svg+xml"),
                 page("File:Unrelated thing.jpg"), page("File:Xihu 西湖断桥.jpg")]
        found = photo_sources._pick(pages, "西湖断桥")
        self.assertEqual(found["file"], "File:Xihu 西湖断桥.jpg")
        self.assertIsNone(photo_sources._pick([page("File:Map of West Lake.jpg")], "西湖断桥"))

    def test_plain_strips_metadata_html(self):
        self.assertEqual(photo_sources._plain("<a>x</a> &amp; y").strip(), "x & y")


class CommonsLookupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        photo_sources._CACHE.clear()

    def tearDown(self):
        photo_sources._CACHE.clear()

    async def test_returns_first_matching_photo_and_caches_it(self):
        client = FakeClient([{"query": {"pages": [page("File:西湖断桥 - panoramio.jpg"), page("File:断桥 雪景.jpg")]}}])
        found = await photo_sources.commons_photo("西湖断桥", "杭州", client=client)
        self.assertEqual(found["file"], "File:西湖断桥 - panoramio.jpg")
        self.assertEqual(len(client.calls), 1)
        again = await photo_sources.commons_photo("西湖断桥", "杭州", client=client)
        self.assertEqual(again, found)
        self.assertEqual(len(client.calls), 1)

    async def test_retries_with_city_when_name_alone_has_nothing(self):
        client = FakeClient([{"query": {"pages": []}},
                             {"query": {"pages": [page("File:浙江省杭州市 知味观 - panoramio.jpg")]}}])
        found = await photo_sources.commons_photo("知味观", "杭州", client=client)
        self.assertIn("知味观", found["file"])
        self.assertEqual(client.calls[1]["gsrsearch"], "知味观 杭州")

    async def test_no_match_returns_none_and_remembers_it(self):
        client = FakeClient([])
        self.assertIsNone(await photo_sources.commons_photo("不存在的地方", "杭州", client=client))
        self.assertIsNone(await photo_sources.commons_photo("不存在的地方", "杭州", client=client))
        self.assertEqual(len(client.calls), 2)

    async def test_fake_title_never_hits_the_network(self):
        client = FakeClient([])
        self.assertIsNone(await photo_sources.commons_photo("成都演示景点·锦里片区", client=client))
        self.assertEqual(client.calls, [])


class CardImageFallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        card_images._FAILED_LOOKUPS.clear()

    def tearDown(self):
        card_images._FAILED_LOOKUPS.clear()

    async def test_commons_photo_is_used_with_credit(self):
        found = {"url": "https://img.test/xihu.jpg", "page": "https://commons.wikimedia.org/wiki/x",
                 "file": "File:西湖断桥.jpg", "credit": "张三 · CC BY-SA 4.0", "source": "Wikimedia Commons"}
        cache = AsyncMock(return_value={"card:c1": "/media/cards/xihu.webp"})
        with patch.object(photo_sources, "commons_photo", new=AsyncMock(return_value=found)), \
             patch.object(card_images, "cache_photos", new=cache):
            result = await card_images.photos_for_pois([{"poi_id": "card:c1", "title": "西湖断桥", "type": "attraction"}])
        self.assertEqual(result["card:c1"]["image"], "/media/cards/xihu.webp")
        self.assertIn("Wikimedia Commons", result["card:c1"]["credit"]["text"])
        self.assertIn("张三", result["card:c1"]["credit"]["text"])
        self.assertEqual(result["card:c1"]["credit"]["page"], found["page"])

    async def test_commons_false_skips_the_lookup(self):
        commons = AsyncMock(return_value=None)
        with patch.object(photo_sources, "commons_photo", new=commons):
            result = await card_images.photos_for_pois(
                [{"poi_id": "card:c2", "title": "西湖断桥", "type": "attraction"}], commons=False)
        self.assertEqual(result, {})
        commons.assert_not_awaited()

    async def test_branch_names_only_accept_the_same_branch(self):
        commons = AsyncMock(return_value=None)
        with patch.object(photo_sources, "commons_photo", new=commons):
            await card_images.photos_for_pois([{"poi_id": "card:c4", "title": "亚朵酒店(西湖湖滨店)", "type": "hotel"}])
        self.assertTrue(commons.await_args_list)
        self.assertFalse(photo_sources._name_ok("File:亚朵酒店（三阳广场店）20200911.jpg", "亚朵酒店(西湖湖滨店)"))
        self.assertTrue(photo_sources._name_ok("File:西湖. 断桥（白堤） - panoramio.jpg", "断桥"))

    async def test_fake_titles_are_skipped_before_lookup(self):
        commons = AsyncMock(return_value=None)
        with patch.object(photo_sources, "commons_photo", new=commons):
            await card_images.photos_for_pois([{"poi_id": "card:c3", "title": "虚构演示餐饮点", "type": "attraction"}])
        commons.assert_not_awaited()

    def test_apply_photo_adds_fact_and_link(self):
        card = {"facts": [{"k": "评分", "v": "4.5"}], "links": []}
        card_images.apply_photo(card, {"image": "/media/cards/a.webp",
                                       "credit": {"text": "照片：Wikimedia Commons · 李四 · CC BY 4.0",
                                                  "page": "https://commons.wikimedia.org/wiki/a"}})
        self.assertEqual(card["image_local"], "/media/cards/a.webp")
        self.assertEqual([f["k"] for f in card["facts"]], ["评分", "照片"])
        self.assertEqual(card["links"][0]["label"], "照片来源")

    def test_apply_photo_without_credit_keeps_facts(self):
        card = {"facts": [{"k": "评分", "v": "4.5"}], "links": []}
        card_images.apply_photo(card, "/media/cards/gd.webp")
        self.assertEqual(card["image_local"], "/media/cards/gd.webp")
        self.assertEqual([f["k"] for f in card["facts"]], ["评分"])
        self.assertEqual(card["links"], [])


if __name__ == "__main__":
    unittest.main()
