"""地点口碑挖掘的测试：情感、方面分类、抽词、聚类、评分，以及接口的缓存与额度。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine

from server import reputation, reputation_api, search_budget, storage
from server.main import app

DOCS = [
    {"title": "西湖断桥值得去吗", "url": "https://www.zhihu.com/question/1001",
     "site": "知乎", "snippet": "断桥景色确实很美，值得一去；不过节假日排队很久，人太多。",
     "date": "", "query": "q1"},
    {"title": "断桥避雷帖", "url": "https://www.mafengwo.cn/i/2001.html",
     "site": "马蜂窝", "snippet": "断桥人山人海，体验一般；门票免费但周边停车贵，厕所很脏。",
     "date": "2026-05-01", "query": "q2"},
    {"title": "杭州游记", "url": "https://you.ctrip.com/note/3001.html",
     "site": "携程", "snippet": "断桥的夜景很出片，适合拍日落；带上长焦镜头更稳。",
     "date": "", "query": "q3"},
]


class SentimentTests(unittest.TestCase):
    def test_positive_and_negative_words(self):
        self.assertGreater(reputation.sentiment_of("断桥景色很美，值得一去")[0], 0)
        self.assertLess(reputation.sentiment_of("断桥人山人海，排队两小时，避雷")[0], 0)

    def test_negation_flips_polarity(self):
        score, pos, neg = reputation.sentiment_of("断桥不好看")
        self.assertLess(score, 0)
        self.assertIn("好看", neg)

    def test_intensifier_increases_strength(self):
        mild = reputation.sentiment_of("断桥很出片")[0]
        strong = reputation.sentiment_of("断桥非常出片")[0]
        self.assertGreater(strong, mild)

    def test_longest_word_wins(self):
        self.assertLess(reputation.sentiment_of("断桥不推荐去")[0], 0)


class AspectTests(unittest.TestCase):
    def test_aspects_classify_typical_sentences(self):
        self.assertIn("crowd", reputation.aspects_of("节假日排队很久"))
        self.assertIn("price", reputation.aspects_of("门票80元有点贵"))
        self.assertIn("scenery", reputation.aspects_of("日落的时候最出片"))

    def test_sentence_split_drops_navigation_noise(self):
        parts = reputation.split_sentences("点击查看更多内容。断桥很美。扫码下载APP。")
        self.assertEqual(parts, ["断桥很美"])


class KeywordTests(unittest.TestCase):
    def test_keywords_are_nouns_with_weights(self):
        sentences = ["断桥排队两小时人太多", "断桥节假日排队三小时", "断桥门票免费"]
        keywords = reputation.tfidf_keywords(sentences)
        words = [item["word"] for item in keywords]
        self.assertIn("排队", words)
        self.assertNotIn("原本", words)
        self.assertEqual(keywords[0]["weight"], 1.0)
        self.assertTrue(all(item["weight"] <= 1.0 for item in keywords))

    def test_place_name_is_not_a_keyword(self):
        sentences = ["断桥排队很久", "断桥排队很久", "断桥门票免费"]
        words = [item["word"] for item in reputation.tfidf_keywords(sentences, blocked=reputation._blocked_terms("西湖断桥"))]
        self.assertNotIn("断桥", words)


class ClusterTests(unittest.TestCase):
    def test_similar_sentences_merge_into_one_cluster(self):
        opinions = [
            {"sentence": "排队两小时", "keywords": ["排队", "小时"], "aspect": "crowd",
             "polarity": -1, "strength": 1.0, "title": "a", "url": "https://a.example.cn/1", "site": ""},
            {"sentence": "排队排很久", "keywords": ["排队", "很久"], "aspect": "crowd",
             "polarity": -1, "strength": 1.0, "title": "b", "url": "https://b.example.cn/2", "site": ""},
            {"sentence": "景色很美", "keywords": ["景色", "美"], "aspect": "scenery",
             "polarity": 1, "strength": 1.0, "title": "c", "url": "https://c.example.cn/3", "site": ""},
        ]
        clusters = reputation.cluster_opinions(opinions)
        sizes = sorted(cluster["size"] for cluster in clusters)
        self.assertEqual(sizes, [1, 2])
        merged = next(cluster for cluster in clusters if cluster["size"] == 2)
        self.assertEqual(merged["polarity"], "negative")


class AnalyzeTests(unittest.TestCase):
    def test_score_is_bounded_and_labelled(self):
        payload = reputation.analyze(DOCS, place="西湖断桥", city="杭州")
        self.assertGreaterEqual(payload["score"], 0)
        self.assertLessEqual(payload["score"], 100)
        self.assertIn(payload["label"], {"强烈推荐", "推荐", "还不错", "有争议", "谨慎前往", "避雷", "样本偏少"})
        self.assertGreater(payload["opinions"], 0)
        self.assertLessEqual(len(payload["samples"]), reputation.MAX_SAMPLES)

    def test_negative_evidence_lowers_score(self):
        good = [dict(DOCS[2])]
        bad = [{"title": "断桥避雷", "url": "https://www.zhihu.com/question/9", "site": "知乎",
                "snippet": "断桥人太多，排队两小时，厕所很脏，体验糟糕；停车贵，不推荐。"}]
        good_score = reputation.analyze(good, place="西湖断桥")["score"]
        bad_score = reputation.analyze(bad, place="西湖断桥")["score"]
        self.assertGreater(good_score, bad_score)

    def test_confidence_grows_with_evidence(self):
        one = reputation.analyze(DOCS[:1], place="西湖断桥")["confidence"]
        many = reputation.analyze(DOCS * 6, place="西湖断桥")["confidence"]
        self.assertLess(one, many)

    def test_unrelated_narration_is_ignored(self):
        docs = [{"title": "小编日记", "url": "https://www.zhihu.com/question/10", "site": "知乎",
                 "snippet": "小编自认为是个闲不住的人，一到休息就不喜欢闲赋在家，总想着出去玩一玩。"}]
        payload = reputation.analyze(docs, place="西湖断桥", city="杭州")
        self.assertEqual(payload["opinions"], 0)

    def test_samples_carry_urls_for_provenance(self):
        payload = reputation.analyze(DOCS, place="西湖断桥")
        self.assertTrue(payload["samples"])
        for sample in payload["samples"]:
            self.assertTrue(sample["url"].startswith("https://"))


class CredibilityTests(unittest.TestCase):
    WORDS = ("景色很美", "门票免费", "樱花很漂亮", "排队很久", "人太多", "适合拍照", "夜景不错",
             "厕所很脏", "停车方便", "小吃好吃", "工作人员热情", "有点贵", "值得一去", "环境干净")

    def docs(self, count, span_days=40, incentive="", ai=False, sites=4):
        from datetime import date, timedelta
        result = []
        for index in range(count):
            if ai:
                snippet = (f"总的来说，断桥第{index}个角度非常出片，首先位置好，其次门票免费，"
                           "值得一提的是工作人员很热情，强烈推荐大家来打卡体验。")
            else:
                snippet = (f"断桥{self.WORDS[index % len(self.WORDS)]}，而且"
                           f"{self.WORDS[(index * 3 + 1) % len(self.WORDS)]}。{incentive}")
            when = (date.today() - timedelta(days=index * span_days)).isoformat()
            result.append({"title": f"断桥游记{index}", "url": f"https://www.site{index % sites}.com/p/{index}",
                           "site": "示例", "snippet": snippet, "date": when})
        return result

    def test_credibility_shape_and_weights(self):
        payload = reputation.analyze(self.docs(12), place="西湖断桥")
        cred = payload["credibility"]
        self.assertEqual(len(cred["factors"]), 6)
        self.assertAlmostEqual(sum(cred["weights"].values()), 1.0, places=6)
        self.assertIn(cred["label"], {"可信度高", "可信度中等", "可信度偏低", "可信度低"})
        self.assertTrue(0 <= cred["score"] <= 100)
        self.assertIn("stars", payload)

    def test_more_and_longer_evidence_raises_credibility(self):
        small = reputation.analyze(self.docs(3), place="西湖断桥")["credibility"]["score"]
        large = reputation.analyze(self.docs(18), place="西湖断桥")["credibility"]["score"]
        self.assertGreater(large, small)
        short = reputation.analyze(self.docs(14, span_days=1), place="西湖断桥")["credibility"]["score"]
        long = reputation.analyze(self.docs(14, span_days=90), place="西湖断桥")["credibility"]["score"]
        self.assertGreater(long, short)

    def test_incentive_reviews_lower_credibility(self):
        clean = reputation.analyze(self.docs(10), place="西湖断桥")["credibility"]
        rewarded = reputation.analyze(self.docs(10, incentive="好评返现，晒图送礼品"), place="西湖断桥")["credibility"]
        self.assertGreater(clean["score"], rewarded["score"])
        self.assertTrue(rewarded["incentive_hits"])
        incentive_factor = next(f for f in rewarded["factors"] if f["key"] == "incentive")
        self.assertLess(incentive_factor["score"], 60)

    def test_ai_boilerplate_lowers_credibility(self):
        human = reputation.analyze(self.docs(10), place="西湖断桥")["credibility"]
        machine = reputation.analyze(self.docs(10, ai=True), place="西湖断桥")["credibility"]
        self.assertLess(machine["score"], human["score"])
        ai_factor = next(f for f in machine["factors"] if f["key"] == "ai")
        self.assertLess(ai_factor["score"], human["score"])

    def test_stars_use_quarter_steps(self):
        for score in (0, 13, 47, 68.9, 78.6, 100):
            stars = reputation._stars(score)
            self.assertEqual(stars * 4, round(stars * 4))
            self.assertGreaterEqual(stars, 0)
            self.assertLessEqual(stars, 5)
        self.assertEqual(reputation._stars(60), 3.0)
        self.assertEqual(reputation._stars(68.9), 3.5)

    def test_undated_documents_are_not_penalised_hard(self):
        docs = self.docs(12)
        for doc in docs:
            doc["date"] = ""
        payload = reputation.analyze(docs, place="西湖断桥")
        self.assertEqual(payload["credibility"]["dated_ratio"], 0.0)
        self.assertGreater(payload["credibility"]["score"], 40)


class ReputationApiTests(unittest.TestCase):
    def setUp(self):
        self.original_engine = storage.engine
        self.original_budget = search_budget.BUDGET_PATH
        self.temp = tempfile.TemporaryDirectory()
        storage.engine = create_engine(f"sqlite:///{Path(self.temp.name, 'rep.db').as_posix()}",
                                       connect_args={"check_same_thread": False})
        SQLModel.metadata.create_all(storage.engine)
        search_budget.BUDGET_PATH = Path(self.temp.name) / "budget.json"
        self.plan = storage.create_plan({"name": "口碑测试", "destination": "杭州"})
        self.card = storage.create_card({"plan_id": self.plan.plan_id, "title": "西湖断桥", "type": "attraction", "day": 1})
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        search_budget.BUDGET_PATH = self.original_budget
        storage.engine.dispose()
        storage.engine = self.original_engine
        self.temp.cleanup()

    def url(self, suffix=""):
        return f"/api/plans/{self.plan.plan_id}/cards/{self.card.card_id}/reputation{suffix}"

    def test_get_before_analysis_is_not_ready(self):
        body = self.client.get(self.url()).json()
        self.assertFalse(body["ready"])
        self.assertIsNone(body["reputation"])
        self.assertTrue(body["method"])

    def test_post_caches_result_and_second_get_reads_cache(self):
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.place_opinions", new=AsyncMock(return_value=DOCS)):
            first = self.client.post(self.url(), json={"refresh": True}).json()
            cached = self.client.get(self.url()).json()
        self.assertTrue(first["ready"])
        self.assertEqual(first["reputation"]["place"], "西湖断桥")
        self.assertTrue(cached["ready"])
        self.assertEqual(cached["reputation"]["score"], first["reputation"]["score"])
        sources = storage.get_card(self.card.card_id).source_urls
        self.assertTrue(any("zhihu.com" in url for url in sources))

    def test_second_post_without_refresh_does_not_search_again(self):
        fake = AsyncMock(return_value=DOCS)
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.place_opinions", new=fake):
            self.client.post(self.url(), json={"refresh": True})
            self.client.post(self.url(), json={})
        self.assertEqual(fake.await_count, 1)

    def test_post_needs_a_search_key(self):
        with patch("server.searcher.web_search_enabled", return_value=False):
            resp = self.client.post(self.url(), json={"refresh": True})
        self.assertEqual(resp.status_code, 503)

    def test_daily_quota_blocks_further_analysis(self):
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.place_opinions", new=AsyncMock(return_value=DOCS)), \
                patch("server.search_budget._limit", return_value=1):
            storage.delete_reputation(self.card.card_id)
            first = self.client.post(self.url(), json={"refresh": True})
            storage.delete_reputation(self.card.card_id)
            second = self.client.post(self.url(), json={"refresh": True})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)
        self.assertIn("口碑分析次数用完了", second.json()["detail"])

    def test_empty_search_keeps_card_without_reputation(self):
        with patch("server.searcher.web_search_enabled", return_value=True), \
                patch("server.searcher.place_opinions", new=AsyncMock(return_value=[])):
            body = self.client.post(self.url(), json={"refresh": True}).json()
        self.assertFalse(body["ready"])
        self.assertIn("reason", body)
        self.assertIsNone(storage.get_reputation(self.card.card_id))

    def test_unknown_card_is_404(self):
        self.assertEqual(self.client.get(
            f"/api/plans/{self.plan.plan_id}/cards/card_missing/reputation").status_code, 404)


if __name__ == "__main__":
    unittest.main()
