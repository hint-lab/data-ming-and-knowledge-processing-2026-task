import unittest
from unittest.mock import patch

import httpx

from server import assembler, budgeting, searcher
from server.schemas import Skeleton, Slot


class AMapConstraintTests(unittest.IsolatedAsyncioTestCase):
    async def test_hint_pagination_exclusions_and_business_type_filters(self):
        original = httpx.AsyncClient
        requests = []

        def handler(request):
            requests.append(request.url.params)
            page = request.url.params["page"]
            rows = [
                {"id": f"seafood-{page}", "name": "海鲜酒楼", "type": "餐饮服务;中餐厅",
                 "typecode": "050100", "location": "109.5,18.2", "address": "测试路",
                 "business": {"cost": "120"}},
                {"id": f"lobby-{page}", "name": "某酒店大堂吧", "typecode": "050500", "location": "109.5,18.2"},
                {"id": f"hotel-{page}", "name": "普通酒店", "typecode": "050100", "location": "109.5,18.2"},
            ]
            if request.url.params.get("keywords"):
                rows.append({"id": "excluded", "name": "旧餐厅", "typecode": "050100", "location": "109.5,18.2"})
            return httpx.Response(200, json={"status": "1", "pois": rows})

        with patch.object(searcher, "MOCK_MODE", False), patch.object(searcher, "AMAP_KEY", "fixture"), \
             patch.object(searcher.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)):
            result = await searcher.search_pois("三亚", "meal", k=26, hint="海鲜", exclude_poi_ids={"excluded"})
        self.assertEqual(len(requests), 3)
        self.assertEqual({request["page"] for request in requests[:2]}, {"1", "2"})
        self.assertEqual(requests[2]["keywords"], "海鲜")
        self.assertTrue(any(poi["title"] == "海鲜酒楼" for poi in result))
        self.assertFalse(any("大堂吧" in poi["title"] or poi["title"] == "普通酒店" for poi in result))
        self.assertFalse(any(poi["poi_id"] == "excluded" for poi in result))
        seafood = next(poi for poi in result if poi["title"] == "海鲜酒楼")
        self.assertTrue(any(fact["k"] == "高德参考价" for fact in seafood["facts"]))

    def test_hotel_requires_lodging_type_and_brand_is_only_a_clue(self):
        lobby = {"poi_id": "lobby", "title": "某酒店大堂吧", "typecode": "100100"}
        generic = {"poi_id": "other", "title": "住宿相关服务", "typecode": "100500"}
        hotel = searcher._amap_to_poi({"id": "hotel", "name": "亚朵酒店", "type": "宾馆饭店",
                                      "typecode": "100100", "location": "120.1,30.2"}, "hotel")
        self.assertFalse(searcher.suitable_poi(lobby, "hotel"))
        self.assertFalse(searcher.suitable_poi(generic, "hotel"))
        self.assertTrue(searcher.suitable_poi(hotel, "hotel"))
        self.assertEqual(hotel["brand"], "亚朵")
        self.assertIn("待核实", hotel["facts"][-1]["v"])


class GeographicAssemblyTests(unittest.TestCase):
    def test_meals_and_hotel_follow_daily_activity_cluster(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
            Slot(day=1, slot_index=1, slot_type="attraction", start="13:00", end="15:00"),
            Slot(day=1, slot_index=2, slot_type="meal", start="17:00", end="18:00"),
            Slot(day=1, slot_index=3, slot_type="hotel", start="19:00", end="19:30"),
        ])
        pool = {
            "attraction": [
                {"poi_id": "near-a", "title": "近景A", "lat": 30.0, "lng": 120.0},
                {"poi_id": "far", "title": "远景", "lat": 18.2, "lng": 109.5},
                {"poi_id": "near-b", "title": "近景B", "lat": 30.01, "lng": 120.01},
            ],
            "meal": [
                {"poi_id": "far-meal", "title": "远餐", "lat": 18.2, "lng": 109.5},
                {"poi_id": "near-meal", "title": "近餐", "lat": 30.005, "lng": 120.005},
            ],
            "hotel": [{"poi_id": "near-hotel", "title": "近酒店", "lat": 30.006, "lng": 120.006}],
        }
        selected, missing = assembler._select_slots(skeleton, pool, {})
        self.assertEqual(missing, [])
        self.assertEqual([poi["poi_id"] for _, poi in selected],
                         ["near-a", "near-b", "near-meal", "near-hotel"])

    def test_route_optimization_uses_bounded_permutation(self):
        skeleton = Skeleton(slots=[
            Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="10:00"),
            Slot(day=1, slot_index=1, slot_type="meal", start="11:00", end="12:00"),
            Slot(day=1, slot_index=2, slot_type="attraction", start="13:00", end="14:00"),
            Slot(day=1, slot_index=3, slot_type="hotel", start="19:00", end="19:30"),
        ])
        pool = {
            "attraction": [{"poi_id": "near", "title": "近点", "lat": 30, "lng": 120.10},
                           {"poi_id": "far", "title": "远点", "lat": 30, "lng": 120.0}],
            "meal": [{"poi_id": "meal", "title": "餐", "lat": 30, "lng": 120.09}],
            "hotel": [{"poi_id": "hotel", "title": "住", "lat": 30, "lng": 120.10}],
        }
        original, _ = assembler._select_slots(skeleton, pool, {})
        optimized, _ = assembler._select_slots(skeleton, pool, {}, optimize=True)
        self.assertEqual([poi["poi_id"] for _, poi in optimized[:3]], ["far", "meal", "near"])
        def cost(selected):
            pois = [poi for _, poi in selected]
            return sum(assembler._distance(a, b) for a, b in zip(pois, pois[1:]))
        self.assertLess(cost(optimized), cost(original))

    def test_cross_city_fallback_is_blocked_except_on_transfer_day(self):
        skeleton = Skeleton(slots=[
            Slot(day=day, slot_index=index, slot_type=kind, start=start, end=start)
            for day in (1, 2)
            for index, (kind, start) in enumerate((("attraction", "09:00"), ("meal", "12:00"), ("hotel", "19:00")))
        ])
        pool = {
            kind: [
                {"poi_id": f"hz-{kind}", "title": f"杭州{kind}", "city": "杭州市", "lat": 30, "lng": 120},
                {"poi_id": f"sh-{kind}", "title": f"上海{kind}", "city": "上海市", "lat": 31.2, "lng": 121.4},
            ] for kind in ("attraction", "meal", "hotel")
        }
        selected, missing = assembler._select_slots(skeleton, pool, {})
        self.assertEqual(len({poi["poi_id"] for _, poi in selected if poi}), 3)
        self.assertEqual(selected[2][1]["poi_id"], selected[5][1]["poi_id"])
        self.assertEqual({item["day"] for item in missing}, {2})
        self.assertTrue(all("未以跨城地点补足" in item["reason"] for item in missing))
        requirements = budgeting.quality_from_text("第2天换城去上海")
        self.assertEqual(requirements["transfer_days"], [2])
        transferred, missing = assembler._select_slots(skeleton, pool, requirements)
        self.assertEqual(missing, [])
        self.assertEqual([poi["city"] for _, poi in transferred[3:]], ["上海市"] * 3)

    def test_candidate_shortage_is_reported_per_slot(self):
        skeleton = Skeleton(slots=[
            Slot(day=day, slot_index=0, slot_type="attraction", start="09:00", end="11:00")
            for day in (1, 2)
        ])
        selected, missing = assembler._select_slots(skeleton, {
            "attraction": [{"poi_id": "only", "title": "唯一景点", "lat": 30.0, "lng": 120.0}],
            "meal": [], "hotel": [],
        }, {})
        self.assertEqual(len([poi for _, poi in selected if poi]), 1)
        self.assertEqual(missing, [{"day": 2, "type": "attraction", "slot_index": 0, "start": "09:00"}])


if __name__ == "__main__":
    unittest.main()
