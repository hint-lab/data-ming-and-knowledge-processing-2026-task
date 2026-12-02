"""候选池、模型编号建议与当前硬约束适配测试。"""
import unittest
from unittest.mock import AsyncMock, patch

from server import assembler, candidates, planner, planning_rules, scheduler
from server.schemas import Skeleton, Slot


WINDOWS = [{"day": day, "start": "09:00", "end": "20:30"} for day in (1, 2, 3)]


def _poi(cid, title, kind, lat, lng, rating=4.5, district="西湖区", cost=None, hours="09:00-17:00"):
    return {"cid": cid, "title": title, "type": kind, "poi_type": "风景名胜;公园", "typecode": "110101",
            "data_source": "amap", "city": "杭州", "lat": lat, "lng": lng, "rating": rating, "cost": cost,
            "district": district, "stay_minutes": 120, "opening_hours": hours,
            "facts": [{"k": "高德评分", "v": f"{rating}/5"}], "tips": [],
            "source_urls": [f"https://www.amap.com/place/{cid}"], "photo_urls": []}


class TargetCountTests(unittest.TestCase):
    def test_counts_scale_with_days_and_leave_buffer(self):
        small = candidates.target_counts(planner.build_skeleton(1, WINDOWS, "couple"))
        big = candidates.target_counts(planner.build_skeleton(3, WINDOWS, "couple"))
        self.assertGreaterEqual(small["attraction"], candidates.MIN_FETCH["attraction"])
        self.assertGreater(big["attraction"], small["attraction"])
        skeleton = planner.build_skeleton(5, [{"day": d, "start": "09:00", "end": "21:00"} for d in range(1, 6)], "couple")
        targets = candidates.target_counts(skeleton)
        need = candidates.slot_counts(skeleton)
        for kind, count in targets.items():
            self.assertLessEqual(count, candidates.MAX_FETCH[kind])
            self.assertGreaterEqual(count, need[kind])

    def test_last_day_has_no_hotel_slot(self):
        slots = planner.build_skeleton(3, WINDOWS, "couple").slots
        self.assertEqual([s.slot_type for s in slots if s.day == 3].count("hotel"), 0)
        self.assertEqual([s.slot_type for s in slots if s.day == 1].count("hotel"), 1)

    def test_no_hotel_for_single_day_trip(self):
        slots = planner.build_skeleton(1, WINDOWS, "couple").slots
        self.assertEqual([s.slot_type for s in slots].count("hotel"), 0)


class NormalizeTests(unittest.TestCase):
    def test_normalize_reads_amap_fields(self):
        raw = {"id": "B001", "name": "西湖断桥", "type": "风景名胜;国家级景点", "typecode": "110202",
               "location": "120.151,30.258", "address": "北山街", "adname": "西湖区",
               "biz_ext": {"rating": "4.9", "cost": "0", "open_time": "全天"}, "tel": "0571-1"}
        poi = candidates.normalize(raw, "attraction", "A01")
        self.assertEqual(poi["cid"], "A01")
        self.assertAlmostEqual(poi["lat"], 30.258)
        self.assertAlmostEqual(poi["lng"], 120.151)
        self.assertEqual(poi["district"], "西湖区")
        self.assertEqual(poi["rating"], 4.9)
        self.assertTrue(any(f["k"] == "高德评分" for f in poi["facts"]))
        self.assertIn("https://www.amap.com/place/B001", poi["source_urls"])

    def test_normalize_rejects_bad_coordinates_and_hotel_facilities(self):
        self.assertIsNone(candidates.normalize({"name": "无坐标", "location": ""}, "meal", "M01"))
        self.assertIsNone(candidates.normalize({"name": "坏坐标", "location": "abc,def"}, "meal", "M02"))
        raw = {"id": "lobby", "name": "某酒店大堂", "typecode": "100100", "location": "120.1,30.2"}
        self.assertIsNone(candidates.normalize(raw, "hotel", "H01"))

    def test_trim_far_drops_outlying_pois_without_fallback(self):
        center = (30.25, 120.16)
        near = _poi("A01", "近处", "attraction", 30.26, 120.17)
        far = _poi("A02", "千岛湖", "attraction", 29.60, 119.03)
        self.assertEqual([p["cid"] for p in candidates._trim_far([near, far], center, 30)], ["A01"])
        self.assertEqual(candidates._trim_far([far], center, 30), [])

    def test_rank_spreads_across_districts(self):
        items = [
            _poi("A01", "西湖一", "attraction", 30.25, 120.16, rating=4.9, district="西湖区"),
            _poi("A02", "西湖二", "attraction", 30.26, 120.17, rating=4.8, district="西湖区"),
            _poi("A03", "上城一", "attraction", 30.24, 120.17, rating=4.7, district="上城区"),
        ]
        order = [item["cid"] for item in candidates.rank(items, "moderate")]
        self.assertEqual(order[:2], ["A01", "A03"])


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.skeleton = planner.build_skeleton(2, WINDOWS, "couple")
        self.pool = {
            "attraction": [
                _poi("A01", "西湖断桥", "attraction", 30.258, 120.151, 4.9),
                _poi("A02", "雷峰塔", "attraction", 30.231, 120.149, 4.7),
                _poi("A03", "河坊街", "attraction", 30.240, 120.170, 4.6, district="上城区"),
            ],
            "meal": [
                _poi("M01", "知味观", "meal", 30.252, 120.164, 4.6, cost=68),
                _poi("M02", "外婆家", "meal", 30.246, 120.166, 4.5, cost=75),
                _poi("M03", "滨江面馆", "meal", 30.183, 120.175, 4.4, cost=35, district="滨江区"),
            ],
            "hotel": [
                _poi("H01", "湖边酒店", "hotel", 30.255, 120.166, 4.7),
                _poi("H02", "滨江旅馆", "hotel", 30.180, 120.230, 4.2, district="滨江区"),
            ],
        }

    def test_prompt_lists_every_slot_and_candidate_id(self):
        prompt = scheduler._prompt(self.skeleton, self.pool, {
            "destination": "杭州", "days": 2, "mates_label": "两人", "budget_label": "中等",
            "transit_label": "公共交通", "interests": ["自然风景"], "food_preferences": []})
        for item in self.pool["attraction"] + self.pool["meal"] + self.pool["hotel"]:
            self.assertIn(f"[{item['cid']}]", prompt)
        self.assertEqual(prompt.count("第2天"), 1)
        self.assertIn("只能使用候选清单里的编号", prompt)

    def test_apply_drops_unknown_wrong_type_and_duplicate(self):
        rows = [
            {"day": 1, "slot_index": 0, "cid": "A01"},
            {"day": 1, "slot_index": 1, "cid": "A02"},
            {"day": 1, "slot_index": 2, "cid": "A99"},
            {"day": 1, "slot_index": 0, "cid": "A03"},
            {"day": 2, "slot_index": 0, "cid": "A01"},
        ]
        selection, dropped = scheduler._apply(self.skeleton, self.pool, rows)
        self.assertEqual(len(selection), 1)
        self.assertEqual(dropped, 4)

    async def test_schedule_without_model_returns_empty_suggestions(self):
        with patch.object(scheduler.llm, "llm_ready", return_value=False):
            result = await scheduler.schedule(self.skeleton, self.pool, destination="杭州", days=2)
        self.assertEqual(result["selection"], {})
        self.assertEqual(result["meta"]["source"], "fallback")

    async def test_schedule_with_model_returns_only_validated_suggestions(self):
        answer = '{"plan":[{"day":1,"slots":[{"slot_index":0,"cid":"A01"},{"slot_index":1,"cid":"A02"},{"slot_index":0,"cid":"A03"}]}]}'
        with patch.object(scheduler.llm, "llm_ready", return_value=True), \
             patch.object(scheduler.llm, "chat", new=AsyncMock(return_value=answer)):
            result = await scheduler.schedule(self.skeleton, self.pool, destination="杭州", days=2)
        self.assertEqual(result["meta"]["source"], "llm")
        self.assertEqual(result["meta"]["from_model"], 1)
        self.assertEqual(result["meta"]["dropped"], 2)

    def test_far_meal_suggestion_falls_back_to_near_candidate(self):
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
                                   Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45")])
        pool = {"attraction": [self.pool["attraction"][0]], "meal": [self.pool["meal"][0], self.pool["meal"][2]], "hotel": []}
        preferred = {(1, 1): self.pool["meal"][2]}
        selected, missing = assembler._select_slots(skeleton, pool, {}, preferred_by_slot=preferred)
        by_key = {(slot.day, slot.slot_index): poi for slot, poi in selected}
        self.assertEqual(by_key[(1, 1)]["cid"], "M01")
        self.assertEqual(missing, [])

    def test_only_far_meal_is_missing_not_inserted(self):
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="attraction", start="09:00", end="11:00"),
                                   Slot(day=1, slot_index=1, slot_type="meal", start="11:30", end="12:45")])
        pool = {"attraction": [self.pool["attraction"][0]], "meal": [self.pool["meal"][2]], "hotel": []}
        preferred = {(1, 1): self.pool["meal"][2]}
        selected, missing = assembler._select_slots(skeleton, pool, {}, preferred_by_slot=preferred)
        self.assertIsNone(selected[1][1])
        self.assertEqual(missing[0]["type"], "meal")
        self.assertIn("未用远端餐饮补位", missing[0]["reason"])

    def test_hotel_facility_suggestion_is_rejected(self):
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="hotel", start="19:30", end="20:00")])
        lobby = _poi("H00", "某酒店大堂", "hotel", 30.25, 120.16)
        preferred = {(1, 0): lobby}
        pool = {"attraction": [], "meal": [], "hotel": [lobby, self.pool["hotel"][0]]}
        selected, _ = assembler._select_slots(skeleton, pool, {}, preferred_by_slot=preferred)
        self.assertEqual(selected[0][1]["cid"], "H01")

    def test_preferred_type_never_overrides_slot_type(self):
        skeleton = Skeleton(slots=[Slot(day=1, slot_index=0, slot_type="meal", start="11:30", end="12:45")])
        preferred = {(1, 0): self.pool["attraction"][0]}
        selected, _ = assembler._select_slots(skeleton, self.pool, {}, preferred_by_slot=preferred)
        self.assertEqual(selected[0][1]["type"], "meal")

    def test_end_after_lunch_has_no_late_slot_to_suggest(self):
        windows = planning_rules.apply_day_constraints(
            [{"day": 1, "start": "09:00", "end": "20:00"}, {"day": 2, "start": "09:00", "end": "20:00"}],
            "第一天只住宿，第二天午饭后返程")
        skeleton = planner.build_skeleton(2, windows)
        self.assertEqual([(slot.day, slot.slot_type) for slot in skeleton.slots],
                         [(1, "hotel"), (2, "attraction"), (2, "meal")])


if __name__ == "__main__":
    unittest.main()
