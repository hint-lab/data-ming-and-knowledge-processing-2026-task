"""抖音/小红书分享链接解析、检索与导入测试。"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import inspiration_import as imp
from server import llm, searcher, share_api, share_links, storage
from server.main import app

XHS = ('48 【上海武康路citywalk - 小红书】 http://xhslink.com/a/abc123 '
       '长按复制此条消息，打开【小红书】查看笔记！')
DY = ('8.53 复制打开抖音，看看【小张】的图文作品#上海旅游 https://v.douyin.com/iRNBho6u/ '
      '复制此链接，打开抖音搜索，直接观看视频！')


class ParseTests(unittest.TestCase):
    def test_parse_xhs_share_text(self):
        items = share_links.parse_share_text(XHS)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item['platform'], 'xiaohongshu')
        self.assertEqual(item['platform_name'], '小红书')
        self.assertEqual(item['title'], '上海武康路citywalk')
        self.assertEqual(item['url'], 'https://xhslink.com/a/abc123')
        self.assertEqual(item['note_id'], 'abc123')

    def test_parse_douyin_share_text_keeps_link_without_inventing_title(self):
        items = share_links.parse_share_text(DY)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item['platform'], 'douyin')
        self.assertEqual(item['platform_name'], '抖音')
        self.assertEqual(item['url'], 'https://v.douyin.com/iRNBho6u/')
        self.assertEqual(item['note_id'], 'iRNBho6u')
        self.assertEqual(item['title'], '')

    def test_parse_full_video_url_keeps_numeric_id(self):
        items = share_links.parse_share_text('https://www.douyin.com/video/7300000000000000001')
        self.assertEqual(items[0]['note_id'], '7300000000000000001')

    def test_parse_multiple_links_in_one_paste(self):
        text = f'{XHS}\n{DY}\nhttps://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55'
        items = share_links.parse_share_text(text)
        self.assertEqual([item['platform'] for item in items], ['xiaohongshu', 'douyin', 'xiaohongshu'])

    def test_same_note_is_deduplicated(self):
        self.assertEqual(len(share_links.parse_share_text(f'{XHS} {XHS}')), 1)

    def test_text_without_supported_link_is_rejected(self):
        self.assertEqual(share_links.parse_share_text('上海三天怎么玩？'), [])
        self.assertEqual(share_links.parse_share_text('https://www.mafengwo.cn/i/123.html'), [])
        self.assertEqual(share_links.parse_share_text(''), [])
        self.assertEqual(share_links.parse_share_text(None), [])

    def test_xhs_links_are_canonicalized(self):
        canonical = share_links.canonical_url(
            'http://www.xiaohongshu.com/discovery/item/65f0aa11bb22cc33dd44ee55'
            '?xsec_token=AB12&xsec_source=pc_search&utm_source=app&share_from=wechat')
        self.assertEqual(canonical,
                         'https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55'
                         '?xsec_token=AB12&xsec_source=pc_search')
        self.assertEqual(share_links.canonical_url('http://xhslink.com/a/zz99'), 'https://xhslink.com/a/zz99')
        self.assertEqual(share_links.canonical_url('javascript:alert(1)'), '')
        self.assertEqual(share_links.canonical_url(''), '')

    def test_demo_urls_never_produce_a_clickable_link(self):
        self.assertEqual(share_links.link_href('https://example.com/duanqiao'), '')
        self.assertEqual(share_links.link_href('https://www.xiaohongshu.com/explore/abc123def'),
                         'https://www.xiaohongshu.com/explore/abc123def')

    def test_full_width_punctuation_is_not_part_of_the_link(self):
        items = share_links.parse_share_text('看这个 https://xhslink.com/a/zz99，很好看。')
        self.assertEqual(items[0]['url'], 'https://xhslink.com/a/zz99')

    def test_page_title_drops_platform_suffix(self):
        self.assertEqual(share_links.page_title("西湖断桥日落机位 - 小红书"), "西湖断桥日落机位")
        self.assertEqual(share_links.page_title("外滩夜景｜出片点 - 抖音"), "外滩夜景｜出片点")
        self.assertEqual(share_links.page_title("上海武康路 citywalk - Xiaohongshu"), "上海武康路 citywalk")
        self.assertEqual(share_links.page_title(""), "")
        self.assertEqual(share_links.page_title("小红书上的杭州机位 - 小红书"), "小红书上的杭州机位")

    def test_demo_links_are_not_clickable(self):
        self.assertTrue(share_links.is_demo_url("https://example.com/duanqiao"))
        self.assertTrue(share_links.is_demo_url("https://www.example.org/x"))
        self.assertTrue(share_links.is_demo_url("http://example.invalid/a"))
        self.assertFalse(share_links.is_demo_url("https://www.xiaohongshu.com/explore/abc123"))
        self.assertFalse(share_links.is_demo_url(""))
        self.assertEqual(share_links.link_href("https://example.com/duanqiao"), "")
        self.assertEqual(share_links.link_href("https://www.example.com/x"), "")
        self.assertEqual(share_links.link_href("/static/placeholder.svg"), "")
        self.assertEqual(share_links.link_href("javascript:alert(1)"), "")
        self.assertEqual(share_links.link_href("https://www.xiaohongshu.com/explore/abc123"),
                         "https://www.xiaohongshu.com/explore/abc123")
        self.assertEqual(share_links.link_href("http://xhslink.com/a/abc123"), "https://xhslink.com/a/abc123")
        self.assertEqual(share_links.source_label("https://example.com/duanqiao"), "演示来源")

    def test_one_line_paste_keeps_the_title_before_the_share_code(self):
        items = share_links.parse_share_text(
            '西湖断桥日落机位 https://www.xiaohongshu.com/explore/abc123def 复制打开小红书，看看这篇笔记')
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['title'], '西湖断桥日落机位')
        self.assertEqual(share_links.parse_share_text(
            '长按复制此条消息，打开【小红书】查看笔记 https://xhslink.com/a/abc123')[0]['title'], '')
        self.assertEqual(share_links.parse_share_text(
            '复制此链接，打开抖音搜索，直接观看视频 https://v.douyin.com/iRNBho6u/')[0]['title'], '')

    def test_source_label_covers_common_platforms(self):
        self.assertEqual(share_links.source_label('https://v.douyin.com/x/'), '抖音')
        self.assertEqual(share_links.source_label('https://www.xiaohongshu.com/explore/1'), '小红书')
        self.assertEqual(share_links.source_label('https://www.amap.com/place/B001'), '高德')
        self.assertEqual(share_links.source_label('https://example.com/demo'), '演示来源')
        self.assertEqual(share_links.source_label('https://blog.example.org/post'), '网页')
        self.assertEqual(share_links.source_label(''), '')


RAW_HITS = [
    {"name": "上海武康路拍照机位", "url": "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55",
     "summary": "武康路梧桐树下怎么拍"},
    {"name": "同一篇被重复索引", "url": "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55"},
    {"name": "抖音武康路citywalk", "url": "https://v.douyin.com/iRNBho6u/", "content": "短视频里的机位"},
    {"name": "高德地图", "url": "https://www.amap.com/place/B001"},
    {"name": "没有链接的条目"},
]


async def fake_bocha(query, count=8, include=None):
    return RAW_HITS


class SearchLinkTests(unittest.TestCase):
    def test_platform_queries_add_platform_names(self):
        self.assertEqual(searcher.platform_queries(" 上海  武康路 "), ["小红书 上海 武康路", "抖音 上海 武康路"])
        self.assertEqual(searcher.platform_queries(""), [])

    def test_web_search_enabled_follows_keys(self):
        with patch.object(searcher, "BOCHA_API_KEY", ""), patch.object(searcher, "TAVILY_API_KEY", ""):
            self.assertFalse(searcher.web_search_enabled())
        with patch.object(searcher, "BOCHA_API_KEY", "k"), patch.object(searcher, "TAVILY_API_KEY", ""):
            self.assertTrue(searcher.web_search_enabled())

    def test_find_platform_links_keeps_only_two_platforms(self):
        with patch.object(searcher, "BOCHA_API_KEY", "k"), \
                patch.object(searcher, "TAVILY_API_KEY", ""), \
                patch.object(searcher, "_bocha_search", fake_bocha):
            items = asyncio.run(searcher.find_platform_links(["小红书 上海 武康路"]))
        self.assertEqual([(item["platform"], item["platform_name"]) for item in items],
                         [("xiaohongshu", "小红书"), ("douyin", "抖音")])
        self.assertEqual(items[0]["title"], "上海武康路拍照机位")
        self.assertEqual(items[0]["note_id"], "65f0aa11bb22cc33dd44ee55")
        self.assertEqual(items[1]["snippet"], "短视频里的机位")
        self.assertEqual(items[0]["query"], "小红书 上海 武康路")

    def test_queries_from_text_prefers_json_and_strips_platform_words(self):
        answer = '```json\n["上海 武康路 拍照", "小红书 外滩 夜景 机位", "上海 武康路 拍照"]\n```'
        self.assertEqual(share_api.queries_from_text(answer), ["上海 武康路 拍照", "外滩 夜景 机位"])
        lines = "1. 上海 武康路 拍照\n2. 抖音 外滩 夜景\n"
        self.assertEqual(share_api.queries_from_text(lines), ["上海 武康路 拍照", "外滩 夜景"])


class ShareApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.original = storage.engine
        storage.engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                                       poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({'name': '分享导入', 'destination': '上海市'})
        self.pid = self.plan.plan_id
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test')
        self.base = f'/api/plans/{self.pid}/inspiration'
        self.temp = tempfile.TemporaryDirectory()
        self.root = patch.object(imp, 'ROOT', Path(self.temp.name))
        self.root.start()
        response = await self.client.get(self.base)
        self.rev = response.json()['revision']

    async def asyncTearDown(self):
        await self.client.aclose()
        storage.engine.dispose()
        storage.engine = self.original
        self.root.stop()
        self.temp.cleanup()

    async def share(self, text):
        response = await self.client.post(f'{self.base}/share-sources', json={'text': text},
                                          headers={'If-Match': str(self.rev), 'Idempotency-Key': str(uuid4())})
        if response.status_code < 300:
            self.rev = response.json()['revision']
        return response

    async def test_parse_endpoint_returns_platforms(self):
        response = await self.client.post('/api/share/parse', json={'text': f'{XHS}\n{DY}'})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['count'], 2)
        self.assertEqual(body['platforms'], {'小红书': 1, '抖音': 1})
        self.assertIn('不会打开', body['notice'])

    async def test_parse_endpoint_rejects_unknown_fields(self):
        response = await self.client.post('/api/share/parse', json={'text': XHS, 'url': 'https://x.test'})
        self.assertEqual(response.status_code, 422)

    async def test_share_sources_creates_pending_materials(self):
        response = await self.share(f'{XHS}\n{DY}')
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()['data']
        self.assertEqual(data['count'], 2)
        self.assertEqual(data['platforms'], {'小红书': 1, '抖音': 1})
        state = (await self.client.get(self.base)).json()['data']
        self.assertEqual(len(state['sources']), 2)
        by_title = {source['title']: source for source in state['sources']}
        self.assertIn('上海武康路citywalk', by_title)
        self.assertIn('抖音笔记', by_title)
        self.assertEqual(by_title['上海武康路citywalk']['origin_url'], 'https://xhslink.com/a/abc123')
        self.assertEqual(by_title['上海武康路citywalk']['status'], 'draft')
        self.assertEqual(by_title['上海武康路citywalk']['text'], '')

    async def test_share_sources_without_link_is_rejected(self):
        response = await self.share('随便几个字')
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['error']['code'], 'NO_SHARE_LINK')
        state = (await self.client.get(self.base)).json()['data']
        self.assertEqual(state['sources'], [])

    async def test_share_sources_stop_at_twenty_materials(self):
        for _ in range(10):
            response = await self.share(f'{XHS}\n{DY}')
            self.assertEqual(response.status_code, 201, response.text)
        response = await self.share(XHS)
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()['error']['code'], 'SOURCE_LIMIT')
        state = (await self.client.get(self.base)).json()['data']
        self.assertEqual(len(state['sources']), 20)

    async def test_share_import_is_idempotent(self):
        key = str(uuid4())
        headers = {'If-Match': str(self.rev), 'Idempotency-Key': key}
        first = await self.client.post(f'{self.base}/share-sources', json={'text': XHS}, headers=headers)
        self.assertEqual(first.status_code, 201)
        self.rev = first.json()['revision']
        again = await self.client.post(f'{self.base}/share-sources', json={'text': XHS}, headers=headers)
        self.assertEqual(again.status_code, 200)
        state = (await self.client.get(self.base)).json()['data']
        self.assertEqual(len(state['sources']), 1)

    async def test_search_without_key_explains_where_to_add_it(self):
        with patch.object(searcher, "BOCHA_API_KEY", ""), patch.object(searcher, "TAVILY_API_KEY", ""):
            response = await self.client.post("/api/share/search", json={"query": "上海 武康路"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("博查", response.json()["detail"])

    async def test_search_returns_platform_links(self):
        with patch.object(searcher, "BOCHA_API_KEY", "k"), \
                patch.object(searcher, "TAVILY_API_KEY", ""), \
                patch.object(searcher, "_bocha_search", fake_bocha):
            response = await self.client.post("/api/share/search", json={"query": "上海 武康路", "plan_id": self.pid})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(body["queries"], ["小红书 上海 武康路", "抖音 上海 武康路"])
        self.assertEqual([item["platform_name"] for item in body["items"]], ["小红书", "抖音"])
        self.assertIn("不会打开", body["notice"])

    async def test_search_falls_back_to_plan_destination(self):
        with patch.object(searcher, "BOCHA_API_KEY", "k"), \
                patch.object(searcher, "TAVILY_API_KEY", ""), \
                patch.object(searcher, "_bocha_search", fake_bocha):
            response = await self.client.post("/api/share/search", json={"plan_id": self.pid})
        body = response.json()
        self.assertEqual(body["query"], "上海市")
        self.assertEqual(body["queries"][0], "小红书 上海市")

    async def test_queries_without_model_explains_where_to_add_it(self):
        with patch.object(llm, "is_mock_llm", lambda: True):
            response = await self.client.post("/api/share/queries", json={"plan_id": self.pid})
        self.assertEqual(response.status_code, 503)
        self.assertIn("DeepSeek", response.json()["detail"])

    async def test_queries_uses_model_keywords(self):
        answer = '["上海 武康路 拍照", "上海 外滩 夜景 机位"]'
        with patch.object(llm, "is_mock_llm", lambda: False), \
                patch.object(llm, "chat", AsyncMock(return_value=answer)):
            response = await self.client.post("/api/share/queries", json={"plan_id": self.pid})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["queries"], ["上海 武康路 拍照", "上海 外滩 夜景 机位"])
        self.assertEqual(body["source"], "ai")
        self.assertIn("搜索引擎", body["notice"])

    async def test_share_sources_accepts_selected_links(self):
        response = await self.client.post(
            f"{self.base}/share-sources",
            json={"links": [
                {"url": "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55",
                 "title": "上海武康路拍照机位"},
                {"url": "https://v.douyin.com/iRNBho6u/", "title": ""},
                {"url": "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55",
                 "title": "重复的不再建"},
            ]},
            headers={"If-Match": str(self.rev), "Idempotency-Key": str(uuid4())},
        )
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()["data"]
        self.assertEqual(data["count"], 2)
        titles = {source["title"]: source for source in data["sources"]}
        self.assertIn("上海武康路拍照机位", titles)
        self.assertIn("抖音笔记", titles)
        self.assertEqual(titles["上海武康路拍照机位"]["origin_url"],
                         "https://www.xiaohongshu.com/explore/65f0aa11bb22cc33dd44ee55")

    async def test_share_sources_rejects_non_platform_link(self):
        response = await self.client.post(
            f"{self.base}/share-sources",
            json={"links": [{"url": "https://www.amap.com/place/B001", "title": "高德"}]},
            headers={"If-Match": str(self.rev), "Idempotency-Key": str(uuid4())},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "INVALID_LINK")


if __name__ == '__main__':
    unittest.main()
