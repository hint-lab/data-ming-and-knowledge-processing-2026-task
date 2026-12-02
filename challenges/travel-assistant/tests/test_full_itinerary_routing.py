import unittest
from server.orchestrator import _is_full_itinerary_request


class FullItineraryRoutingTests(unittest.TestCase):
    def test_explicit_full_trip_overrides_edit_words(self):
        text = "从零开始创建一份全新的成都四日游完整攻略；若发现景点不符合要求，请替换后再输出。"
        self.assertTrue(_is_full_itinerary_request(text))

    def test_regular_addition_is_not_full_trip(self):
        self.assertFalse(_is_full_itinerary_request("请添加一个咖啡馆到第二天。"))

    def test_regenerate_full_plan(self):
        self.assertTrue(_is_full_itinerary_request("重新生成整份行程"))


if __name__ == "__main__":
    unittest.main()
