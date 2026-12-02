"""Place search and verified card creation for the new-card dialog."""
import unittest
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine
from sqlalchemy.pool import StaticPool

from server import main, searcher, storage
from server.main import app


class PlaceCardApiTests(unittest.TestCase):
    def setUp(self):
        self.original_engine = storage.engine
        storage.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({"name": "杭州周末游", "destination": "杭州"})
        self.mock_patch = patch.object(searcher, "MOCK_MODE", True)
        self.index_patch = patch.object(main.retriever, "index", lambda *args, **kwargs: None)
        self.mock_patch.start()
        self.index_patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.index_patch.stop()
        self.mock_patch.stop()
        storage.engine.dispose()
        storage.engine = self.original_engine

    def search(self, query="太子湾", kind="attraction"):
        return self.client.get(
            f"/api/plans/{self.plan.plan_id}/place-search",
            params={"query": query, "kind": kind},
        )

    def test_search_matches_current_city_and_place_name(self):
        response = self.search()
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["destination"], "杭州")
        self.assertEqual(len(body["pois"]), 1)
        poi = body["pois"][0]
        self.assertEqual(poi["title"], "太子湾公园")
        self.assertEqual(poi["data_source"], "demo")
        self.assertTrue(poi["source_urls"][0])

        self.assertEqual(self.search("完全不存在的景点").json()["pois"], [])
        self.assertEqual(self.search(kind="unknown").status_code, 422)
        self.assertEqual(self.client.get(
            "/api/plans/missing/place-search", params={"query": "太子湾"},
        ).status_code, 404)

    def test_selected_place_creates_sourced_card_with_interest_and_photo(self):
        poi = self.search().json()["pois"][0]
        images = AsyncMock(return_value={poi["poi_id"]: "/media/cards/taiziwan.webp"})
        with patch.object(main.card_images, "images_for_pois", new=images):
            response = self.client.post(
                f"/api/plans/{self.plan.plan_id}/cards/from-place",
                json={
                    "query": "太子湾", "poi_id": poi["poi_id"], "type": "attraction",
                    "stay_minutes": 95, "subtitle": "", "tip": "花期早点到",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        card = response.json()
        self.assertEqual(card["title"], "太子湾公园")
        self.assertEqual(card["subtitle"], "春季郁金香与樱花胜地")
        self.assertEqual(card["stay_minutes"], 95)
        self.assertEqual(card["tips"], ["花期早点到"])
        self.assertEqual(card["source_urls"], poi["source_urls"])
        self.assertEqual(card["lat"], poi["lat"])
        self.assertEqual(card["lng"], poi["lng"])
        self.assertEqual(card["opening_hours"], poi["opening_hours"])
        self.assertEqual(card["image_local"], "/media/cards/taiziwan.webp")
        images.assert_awaited_once()
        with storage._session() as session:
            interest = session.get(storage.CardInterest, card["card_id"])
        self.assertEqual(interest.poi_id, poi["poi_id"])
        self.assertEqual(interest.source, "demo")

    def test_photo_failure_does_not_block_verified_card_creation(self):
        poi = self.search().json()["pois"][0]
        with patch.object(main.card_images, "images_for_pois", new=AsyncMock(side_effect=RuntimeError("offline"))):
            response = self.client.post(
                f"/api/plans/{self.plan.plan_id}/cards/from-place",
                json={"query": "太子湾", "poi_id": poi["poi_id"], "type": "attraction"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["image_local"])
        self.assertEqual(response.json()["stay_minutes"], 80)

    def test_changed_or_forged_candidate_is_rejected(self):
        response = self.client.post(
            f"/api/plans/{self.plan.plan_id}/cards/from-place",
            json={"query": "太子湾", "poi_id": "forged-poi", "type": "attraction"},
        )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])

    def test_live_configuration_failure_does_not_mix_in_demo_places(self):
        with patch.object(searcher, "MOCK_MODE", False), patch.object(searcher, "AMAP_KEY", ""):
            response = self.search()
        self.assertEqual(response.status_code, 503, response.text)
        self.assertIn("手动录入", response.json()["detail"])
        self.assertEqual(storage.list_cards(self.plan.plan_id), [])

    def test_manual_source_card_creation_remains_available(self):
        response = self.client.post(
            f"/api/plans/{self.plan.plan_id}/cards",
            json={
                "type": "attraction", "title": "手动记录地点", "source_urls": ["https://example.test/guide"],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["title"], "手动记录地点")
        self.assertEqual(response.json()["source_urls"], ["https://example.test/guide"])


@pytest.mark.asyncio
async def test_live_name_search_uses_one_keyword_query_and_ranks_exact_match():
    def raw(poi_id, name):
        return {
            "id": poi_id, "name": name, "location": "120.135,30.228",
            "type": "风景名胜;公园;城市公园", "typecode": "110101",
            "cityname": "杭州市", "adname": "西湖区", "address": "南山路",
            "business": {}, "photos": [],
        }

    query = AsyncMock(return_value={"pois": [
        raw("sub", "太子湾公园-小教堂"),
        raw("other", "西湖"),
        raw("official", "杭州西湖风景名胜区-太子湾公园"),
    ]})
    with patch.object(searcher, "MOCK_MODE", False), \
         patch.object(searcher, "AMAP_KEY", "test-only"), \
         patch.object(searcher, "_amap_query", new=query):
        result = await searcher.search_place_candidates("杭州", "attraction", "太子湾")
    assert [poi["poi_id"] for poi in result["pois"]] == ["official", "sub"]
    assert result["failures"] == []
    assert query.await_count == 1
    params = query.await_args.args[1]
    assert params["keywords"] == "太子湾"
    assert params["city"] == "杭州"
    assert params["types"] == searcher.AMAP_POI_TYPES["attraction"]


@pytest.mark.asyncio
async def test_station_search_accepts_railway_poi_type():
    query = AsyncMock(return_value={"pois": [{
        "id": "railway", "name": "杭州站", "location": "120.169,30.246",
        "type": "交通设施;火车站", "typecode": "150200", "cityname": "杭州市",
        "address": "江城路", "business": {}, "photos": [],
    }]})
    with patch.object(searcher, "MOCK_MODE", False), \
         patch.object(searcher, "AMAP_KEY", "test-only"), \
         patch.object(searcher, "_amap_query", new=query):
        result = await searcher.search_place_candidates("杭州", "station", "杭州站")
    assert [poi["poi_id"] for poi in result["pois"]] == ["railway"]
    assert result["pois"][0]["typecode"] == "150200"
    assert "150200" in query.await_args.args[1]["types"]


if __name__ == "__main__":
    unittest.main()
