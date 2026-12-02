"""POI photo extraction, caching, and legacy-card backfill."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image
from sqlmodel import SQLModel, create_engine
from sqlalchemy.pool import StaticPool

from server import card_images, storage
from server import inspiration_recommend as rec


class CardImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.media_patch = patch.object(card_images, "MEDIA_DIR", Path(self.temp.name))
        self.media_patch.start()
        card_images._FAILED_LOOKUPS.clear()

    def tearDown(self):
        self.media_patch.stop()
        self.temp.cleanup()
        card_images._FAILED_LOOKUPS.clear()

    def test_photo_url_validation(self):
        raw = {"photos": [
            {"url": "https://img.test/park.jpg"},
            {"url": "https://img.test/park.jpg"},
            {"url": "ftp://img.test/ignored.jpg"},
            {"url": "https://user:pass@img.test/ignored.jpg"},
            {"url": "not-a-url"},
        ]}
        self.assertEqual(card_images.extract_photo_urls(raw), ["https://img.test/park.jpg"])
        self.assertEqual(card_images.extract_photo_urls(None), [])

    async def test_download_fallback_webp_and_cache_reuse(self):
        buffer = io.BytesIO()
        Image.new("RGB", (320, 200), "#7a9a70").save(buffer, format="PNG")
        requests = []

        def respond(request):
            requests.append(str(request.url))
            if request.url.path.endswith("missing.jpg"):
                return httpx.Response(404)
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=buffer.getvalue())

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await card_images.cache_photos(
                {"p1": ["https://img.test/missing.jpg", "https://img.test/park.png"]}, client=client)
            public = result["p1"]
            path = Path(self.temp.name) / "cards" / Path(public).name
            self.assertTrue(path.is_file())
            with Image.open(path) as image:
                self.assertEqual(image.format, "WEBP")
                self.assertEqual(image.size, (320, 200))
            again = await card_images.cache_photos({"p1": ["https://img.test/park.png"]}, client=client)
            self.assertEqual(again["p1"], public)
            self.assertEqual(len(requests), 2)

    async def test_invalid_and_oversized_responses_are_ignored(self):
        def respond(request):
            if request.url.path.endswith("large.jpg"):
                return httpx.Response(200, headers={"Content-Type": "image/jpeg", "Content-Length": str(card_images.MAX_PHOTO_BYTES + 1)}, content=b"ignored")
            return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<html>not an image</html>")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await card_images.cache_photos({"p1": ["https://img.test/page.html", "https://img.test/large.jpg"]}, client=client)
        self.assertEqual(result, {})
        self.assertFalse(list(Path(self.temp.name).rglob("*.webp")))

    async def test_amap_search_and_detail_request_photos(self):
        get = AsyncMock(return_value={"pois": []})
        with patch.object(rec.amap, "get", new=get):
            await rec.amap.search("公园", "310000")
            await rec.amap.detail("p1")
        self.assertEqual([call.args[1]["show_fields"] for call in get.await_args_list], ["business,photos", "business,photos"])

    async def test_legacy_poi_refreshes_photos_by_id(self):
        detail = AsyncMock(return_value={"id": "legacy", "photos": [{"url": "https://img.test/legacy.jpg"}]})
        cache = AsyncMock(return_value={"legacy": "/media/cards/legacy.webp"})
        with patch.dict("os.environ", {"AMAP_KEY": "test-only"}), \
             patch.object(card_images, "MOCK_MODE", False), \
             patch.object(rec.amap, "detail", new=detail), \
             patch.object(card_images, "cache_photos", new=cache):
            result = await card_images.images_for_pois([{"poi_id": "legacy"}])
        self.assertEqual(result, {"legacy": "/media/cards/legacy.webp"})
        detail.assert_awaited_once_with("legacy")
        cache.assert_awaited_once_with({"legacy": ["https://img.test/legacy.jpg"]})

    async def test_existing_card_backfill_and_failure_deduplication(self):
        original = storage.engine
        storage.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        try:
            plan = storage.create_plan({"name": "图片补全测试"})
            card = storage.create_card({
                "plan_id": plan.plan_id, "title": "旧景点", "type": "attraction",
                "image_local": "/static/placeholder.svg",
                "interest_data": {"poi_id": "legacy-poi"},
            })
            images = AsyncMock(return_value={"legacy-poi": "/media/cards/legacy.webp"})
            with patch.dict("os.environ", {"AMAP_KEY": "test-only"}), \
                 patch.object(card_images, "MOCK_MODE", False), \
                 patch.object(card_images, "photos_for_pois", new=images):
                result = await card_images.backfill_existing_cards(plan.plan_id)
            self.assertEqual(result, {card.card_id: "/media/cards/legacy.webp"})
            self.assertEqual(storage.get_card(card.card_id).image_local, "/media/cards/legacy.webp")

            storage.update_card(card.card_id, {"image_local": "/static/placeholder.svg"})
            missing = AsyncMock(return_value={})
            with patch.dict("os.environ", {"AMAP_KEY": "test-only"}), \
                 patch.object(card_images, "MOCK_MODE", False), \
                 patch.object(card_images, "photos_for_pois", new=missing):
                await card_images.backfill_existing_cards(plan.plan_id)
                await card_images.backfill_existing_cards(plan.plan_id)
            self.assertEqual(missing.await_count, 1)
        finally:
            storage.engine.dispose()
            storage.engine = original


if __name__ == "__main__":
    unittest.main()
