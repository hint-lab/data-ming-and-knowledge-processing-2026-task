"""地点口碑挖掘：公开搜索摘要 → 观点、关键词、聚类、评分与可信度。"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, timedelta
from urllib.parse import urlparse
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import jieba
    import jieba.posseg as posseg

    jieba.setLogLevel(40)
    _HAS_JIEBA = True
except Exception:
    jieba = None
    posseg = None
    _HAS_JIEBA = False

NOUN_FLAGS = ("n", "vn", "an", "s")
ENGINE = "reputation-v2"
POSITIVE: Dict[str, float] = {
    "值得": 1.0, "值得一去": 1.3, "值得来": 1.2, "推荐": 1.0, "必去": 1.2, "必打卡": 1.2,
    "惊艳": 1.5, "出片": 1.2, "好拍": 1.2, "好看": 1.0, "漂亮": 1.0, "美": 0.7, "绝美": 1.5,
    "干净": 0.8, "安静": 0.8, "清静": 0.9, "人少": 0.9, "舒服": 0.8, "治愈": 1.0, "浪漫": 0.8,
    "划算": 1.0, "便宜": 0.7, "性价比高": 1.2, "免费": 0.6, "好吃": 1.2, "美味": 1.2,
    "方便": 0.7, "不虚此行": 1.3, "壮观": 1.2, "喜欢": 0.8, "开心": 0.8, "满意": 0.9,
    "服务好": 1.0, "热情": 0.8, "有序": 0.7, "空气好": 0.9, "绿化好": 0.9, "风景优美": 1.2,
    "环境好": 1.0, "出片率高": 1.2, "值得一来": 1.2, "流连忘返": 1.4, "名不虚传": 1.4,
    "惬意": 0.9, "悠闲": 0.9, "烟火气": 0.8, "不错": 0.9, "好玩": 1.0, "挺好": 1.0,
    "值得一看": 1.2, "好地方": 1.0, "清凉": 0.7, "花香": 0.7, "绿意": 0.7, "开阔": 0.8,
}
NEGATIVE: Dict[str, float] = {
    "避雷": 2.0, "别去": 2.0, "不推荐": 1.8, "踩雷": 1.8, "宰客": 2.0, "坑": 1.4,
    "失望": 1.5, "后悔": 1.5, "难看": 1.0, "脏": 1.2, "臭": 1.0, "吵": 0.8,
    "人挤人": 1.5, "人山人海": 1.2, "排队": 1.0, "排很久": 1.2, "限流": 0.6,
    "贵": 0.8, "门票贵": 1.2, "性价比低": 1.4, "难吃": 1.5, "态度差": 1.3, "服务差": 1.3,
    "收费": 0.6, "蚊虫": 0.8, "暴晒": 0.7, "没意思": 1.2, "无聊": 1.0, "普通": 0.5,
    "浪费时间": 1.4, "照骗": 1.6, "虚假": 1.2, "破": 0.6, "旧": 0.5, "堵": 0.8,
    "无奈": 1.0, "商业化": 1.0, "人太多": 1.3, "挤": 0.9, "停车难": 1.1, "厕所差": 1.1,
    "名不副实": 1.5, "坑钱": 1.6, "不值得": 1.8, "千万别去": 2.0, "劝退": 1.8,
    "一般": 0.7, "凑合": 0.8, "太挤": 1.2, "不值得去": 1.8,
}
NEGATORS = ("不", "没", "无", "别", "勿", "没有")
INTENSIFIERS = {"超": 1.3, "非常": 1.4, "真的": 1.2, "太": 1.25, "极其": 1.5, "特别": 1.3,
                "巨": 1.35, "很": 1.15, "最": 1.3}
ASPECTS: Dict[str, Dict[str, Any]] = {
    "scenery": {"label": "景色 / 出片", "weight": 1.4, "words": (
        "风景", "景色", "出片", "拍照", "机位", "日落", "日出", "夜景", "樱花", "荷花", "绿化",
        "湖", "山", "建筑", "古建", "氛围", "光影", "美", "好看", "漂亮", "惊艳", "视野", "倒影")},
    "crowd": {"label": "人流 / 排队", "weight": 1.2, "words": (
        "人多", "排队", "人挤", "拥挤", "淡季", "旺季", "工作日", "周末", "错峰", "人少", "清静",
        "限流", "预约", "爆满", "摩肩接踵")},
    "price": {"label": "价格 / 性价比", "weight": 1.1, "words": (
        "门票", "价格", "贵", "便宜", "划算", "性价比", "收费", "免费", "学生票", "联票", "消费",
        "人均", "花销")},
    "transport": {"label": "交通 / 位置", "weight": 0.8, "words": (
        "地铁", "公交", "停车", "打车", "交通", "位置", "步行", "离", "附近", "自驾", "导航",
        "好找", "偏")},
    "food": {"label": "餐饮 / 购物", "weight": 0.7, "words": (
        "好吃", "小吃", "餐厅", "咖啡", "美食", "特产", "买", "喝", "甜品", "面馆", "饭店")},
    "service": {"label": "服务 / 设施", "weight": 0.7, "words": (
        "服务", "态度", "厕所", "设施", "讲解", "标识", "管理", "工作人员", "休息", "座椅", "停车位")},
    "environment": {"label": "环境 / 卫生", "weight": 0.9, "words": (
        "干净", "卫生", "垃圾", "脏", "蚊虫", "异味", "空气", "安静", "吵", "绿化", "遮阴")},
    "safety": {"label": "安全 / 舒适", "weight": 0.8, "words": (
        "安全", "危险", "路滑", "晒", "雨", "冷", "热", "累", "体力", "台阶", "爬")},
}
ASPECT_ORDER = ("scenery", "crowd", "price", "transport", "service", "environment", "food", "safety")
NOISE_PATTERNS = re.compile(
    r"点击查看|查看更多|扫码|下载|登录|注册|广告|推荐阅读|相关推荐|上一篇|下一篇|版权|举报|"
    r"关注我们|公众号|小程序|APP|app内|打开APP|展开全文|阅读全文|首页|导航|搜索|"
    r"什么值得买|携程|大众点评|马蜂窝|收藏|文中提及|点评|攻略|游记|指南|排行榜|榜单|"
    r"地址[:：]|电话[:：]|营业时间|开放时间|门票价格[:：]|交通[:：]", re.I)
STOPWORDS = {
    "这个", "那个", "这里", "那里", "一个", "什么", "怎么", "可以", "我们", "你们", "他们", "自己",
    "就是", "因为", "所以", "但是", "然后", "如果", "还是", "已经", "非常", "真的", "比较", "有点",
    "觉得", "感觉", "适合", "时候", "地方", "景区", "公园", "杭州", "旅游", "攻略", "打卡", "拍照",
    "笔记", "视频", "分享", "推荐", "周末", "假期", "朋友", "今天", "昨天", "明年", "去年", "现在",
    "游客", "景点", "小编", "认为", "回家", "小时", "分钟", "旅行", "游记", "攻略", "收藏", "点评",
    "大家", "部分", "可能", "需要", "进行", "通过", "以及", "之后", "之前", "同时", "而且", "不过",
    "看到", "知道", "发现", "开始", "变成", "加入", "表示", "介绍", "提醒", "建议", "选择",
    "评论", "答案", "提问", "采纳", "发表于", "全部", "回答", "网友", "用户", "标题", "标签",
    "介绍", "位于", "所在", "内容", "信息", "如下", "详情",
}
KW_MIN, KW_MAX = 2, 4
KEYWORD_OK_SENTIMENT = {"免费", "排队", "门票贵", "商业化", "照骗", "人少", "人太多"}
KEYWORD_BLOCKLIST = {"原本", "在我看来", "仿佛", "只是", "不见", "当年", "太有", "多出", "几丝",
                     "模样", "时候", "感觉", "似乎", "好像", "一路", "其实", "确实", "果然",
                     "毕竟", "而且", "之后", "之前", "这里", "那里", "一样", "一股", "一些"}
MAX_SAMPLES = 12
MAX_KEYWORDS = 10
CLUSTER_THRESHOLD = 0.18
_SENTENCE_SPLIT = re.compile(r"[。！？!?；;\n\r]+")
_CLAUSE_SPLIT = re.compile(r"[，,、·]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text or ""))
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> List[str]:
    cleaned = _clean(text)
    parts = []
    for raw in _SENTENCE_SPLIT.split(cleaned):
        piece = raw.strip(" ，,：:—-\t")
        if len(piece) < 4 or NOISE_PATTERNS.search(piece):
            continue
        if not _CJK.search(piece):
            continue
        parts.append(piece)
    return parts


def _match_words(text: str, lexicon: Dict[str, float]) -> List[Tuple[int, int, str, float]]:
    taken: List[Tuple[int, int]] = []
    hits: List[Tuple[int, int, str, float]] = []
    for word in sorted(lexicon, key=len, reverse=True):
        start = text.find(word)
        while start != -1:
            end = start + len(word)
            if not any(start < taken_end and taken_start < end for taken_start, taken_end in taken):
                taken.append((start, end))
                hits.append((start, end, word, lexicon[word]))
            start = text.find(word, end)
    return sorted(hits)


def sentiment_of(sentence: str) -> Tuple[float, List[str], List[str]]:
    score = 0.0
    pos_hits: List[str] = []
    neg_hits: List[str] = []
    for start, _end, word, weight in _match_words(sentence, POSITIVE):
        prefix = sentence[max(0, start - 2):start]
        boost = next((value for key, value in INTENSIFIERS.items() if key in prefix), 1.0)
        value = weight * boost
        if any(neg in prefix for neg in NEGATORS):
            score -= value
            neg_hits.append(word)
        else:
            score += value
            pos_hits.append(word)
    for _start, _end, word, weight in _match_words(sentence, NEGATIVE):
        score -= weight
        neg_hits.append(word)
    return score, pos_hits, neg_hits


def aspects_of(sentence: str) -> List[str]:
    return [key for key in ASPECT_ORDER if any(word in sentence for word in ASPECTS[key]["words"])]


def _blocked_terms(*names: str) -> Set[str]:
    blocked: Set[str] = set()
    for name in names:
        for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", str(name or "")):
            for size in range(KW_MIN, len(chunk) + 1):
                for index in range(len(chunk) - size + 1):
                    blocked.add(chunk[index:index + size])
    return blocked


def _keywords_of_text(text: str, blocked: Optional[Set[str]] = None) -> List[str]:
    blocked = blocked or set()
    if _HAS_JIEBA:
        tokens: List[str] = []
        pairs = posseg.cut(str(text or "")) if posseg else ()
        for word, flag in pairs:
            word = word.strip()
            if len(word) < 2 or not re.fullmatch(r"[\u4e00-\u9fff]+", word):
                continue
            if word in STOPWORDS or word in blocked or word in KEYWORD_BLOCKLIST:
                continue
            if not str(flag).startswith(NOUN_FLAGS):
                continue
            tokens.append(word)
        return tokens
    grams: List[str] = []
    runs = re.findall(r"[\u4e00-\u9fff]+", text)
    for run in runs:
        for size in range(KW_MIN, KW_MAX + 1):
            for index in range(len(run) - size + 1):
                piece = run[index:index + size]
                if piece in STOPWORDS or piece in blocked:
                    continue
                if all(char in STOPWORDS for char in piece):
                    continue
                grams.append(piece)
    return grams


def tfidf_keywords(sentences: Sequence[str], top: int = MAX_KEYWORDS,
                  blocked: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    if not sentences:
        return []
    docs = [_keywords_of_text(sentence, blocked) for sentence in sentences]
    df: Counter = Counter()
    for grams in docs:
        df.update(set(grams))
    total = len(docs)
    tf: Counter = Counter()
    for grams in docs:
        tf.update(grams)
    sentiment_words = (set(POSITIVE) | set(NEGATIVE)) - KEYWORD_OK_SENTIMENT
    weighted: Dict[str, float] = {}
    for word, count in tf.items():
        if count < 2 or df[word] < 2:
            continue
        if word in sentiment_words:
            continue
        idf = math.log((1 + total) / (1 + df[word])) + 1.0
        weighted[word] = count * idf
    if len(weighted) < 3:
        for word, count in tf.items():
            if word in weighted or word in sentiment_words or count < 2:
                continue
            idf = math.log((1 + total) / (1 + df[word])) + 1.0
            weighted[word] = count * idf * 0.8
    if not weighted:
        for word, count in tf.most_common(5):
            if word in sentiment_words:
                continue
            weighted[word] = 0.6 + 0.1 * count
    kept: List[Tuple[str, float]] = []
    for word, value in sorted(weighted.items(), key=lambda pair: -pair[1]):
        if any(word != other and word in other and value <= other_value * 1.4
               for other, other_value in kept):
            continue
        kept.append((word, value))
        if len(kept) >= top:
            break
    if not kept:
        return []
    best = kept[0][1]
    return [{"word": word, "weight": round(value / best, 3)} for word, value in kept]


def _jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def cluster_opinions(opinions: Sequence[Dict[str, Any]],
                     blocked: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []
    for opinion in opinions:
        words = set(opinion["keywords"])
        best, best_score = None, 0.0
        for cluster in clusters:
            similarity = _jaccard(words, cluster["words"])
            if opinion["aspect"] == cluster["aspect"]:
                similarity += 0.08
            if similarity > best_score:
                best, best_score = cluster, similarity
        if best is not None and best_score >= CLUSTER_THRESHOLD:
            best["items"].append(opinion)
            best["words"] |= words
        else:
            clusters.append({"words": set(words), "aspect": opinion["aspect"], "items": [opinion]})
    result = []
    for cluster in clusters:
        items = cluster["items"]
        pos = sum(1 for item in items if item["polarity"] > 0)
        neg = sum(1 for item in items if item["polarity"] < 0)
        polarity = "positive" if pos > neg else ("negative" if neg > pos else "neutral")
        keywords = tfidf_keywords([item["sentence"] for item in items], top=4, blocked=blocked)
        result.append({
            "label": keywords[0]["word"] if keywords else ASPECTS[cluster["aspect"]]["label"],
            "aspect": cluster["aspect"],
            "aspect_label": ASPECTS[cluster["aspect"]]["label"],
            "polarity": polarity,
            "size": len(items),
            "keywords": [item["word"] for item in keywords],
            "examples": [{"title": item["title"], "url": item["url"],
                          "snippet": item["sentence"][:90]} for item in items[:2]],
        })
    result.sort(key=lambda cluster: (-cluster["size"], cluster["aspect"]))
    return result


def _aspect_scores(opinions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, float]] = {
        key: {"positive": 0.0, "negative": 0.0, "pos_n": 0, "neg_n": 0} for key in ASPECTS}
    for opinion in opinions:
        bucket = buckets[opinion["aspect"]]
        if opinion["polarity"] > 0:
            bucket["positive"] += opinion["strength"]
            bucket["pos_n"] += 1
        elif opinion["polarity"] < 0:
            bucket["negative"] += opinion["strength"]
            bucket["neg_n"] += 1
    scores = []
    for key in ASPECT_ORDER:
        bucket = buckets[key]
        total_n = bucket["pos_n"] + bucket["neg_n"]
        if not total_n:
            continue
        polarity = (bucket["positive"] + 1.0) / (bucket["positive"] + bucket["negative"] + 2.0)
        scores.append({
            "key": key,
            "label": ASPECTS[key]["label"],
            "score": round(polarity * 100, 1),
            "positive": bucket["pos_n"],
            "negative": bucket["neg_n"],
            "weight": ASPECTS[key]["weight"],
        })
    return scores


def _label(score: float, confidence: float) -> str:
    if confidence < 0.35:
        return "样本偏少"
    if score >= 82:
        return "强烈推荐"
    if score >= 70:
        return "推荐"
    if score >= 58:
        return "还不错"
    if score >= 45:
        return "有争议"
    if score >= 35:
        return "谨慎前往"
    return "避雷"


CRED_WEIGHTS = {"volume": 0.30, "time": 0.15, "ai": 0.25, "incentive": 0.15, "diversity": 0.10, "balance": 0.05}
CRED_LABELS = ((80, "可信度高"), (60, "可信度中等"), (40, "可信度偏低"), (0, "可信度低"))
AI_MARKERS = (
    "总的来说", "总体而言", "综上所述", "首先", "其次", "值得一提的是", "不得不说",
    "让人流连忘返", "强烈推荐大家", "性价比超高", "氛围感拉满", "出片率极高",
    "体验感拉满", "非常满意的一次", "墙裂推荐", "宝藏", "绝绝子", "yyds",
    "在这里你不仅可以", "无论是还是", "整体来说", "给人一种", "令人心旷神怡",
)
INCENTIVE_PATTERNS = (
    ("好评有礼", 3), ("好评返现", 3), ("好评送", 3), ("要求好评", 3), ("晒图返现", 3),
    ("返现", 3), ("五星好评", 2), ("打卡送", 2), ("集赞", 2), ("返券", 2),
    ("送菜品", 3), ("送饮料", 2), ("送礼品", 3), ("免费试吃", 2), ("红包", 2),
    ("抽奖", 1), ("评了才", 2), ("晒单", 1), ("好评截图", 2),
)
_DATE_ABS = re.compile(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})")
_DATE_REL = re.compile(r"(\d+)\s*(分钟|小时|天|周|个?月|年)\s*前")
_DATE_WORDS = (("今天", 0), ("昨天", 1), ("前天", 2), ("上周", 7), ("上个月", 30), ("去年", 365))


def _doc_date(value: Any, today: Optional[date] = None) -> Optional[date]:
    if not value:
        return None
    today = today or date.today()
    text = str(value).strip()
    found = _DATE_ABS.search(text)
    if found:
        try:
            return date(int(found.group(1)), int(found.group(2)), int(found.group(3)))
        except ValueError:
            return None
    found = _DATE_REL.search(text)
    if found:
        amount = int(found.group(1))
        unit = found.group(2)
        days = {"分钟": 0, "小时": 0, "天": 1, "周": 7, "月": 30, "个月": 30, "年": 365}.get(unit, 0)
        return today - timedelta(days=amount * days)
    for word, days in _DATE_WORDS:
        if word in text:
            return today - timedelta(days=days)
    return None


def _time_span(documents: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    today = date.today()
    dates = [found for found in
             (_doc_date(doc.get("date") or doc.get("datePublished"), today) for doc in documents) if found]
    if not dates:
        return {"days": 0, "coverage": 0.0, "newest": None, "oldest": None}
    return {
        "days": (max(dates) - min(dates)).days,
        "coverage": round(len(dates) / max(1, len(documents)), 2),
        "newest": max(dates).isoformat(),
        "oldest": min(dates).isoformat(),
    }


def _ai_pressure(documents: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    texts = [f"{doc.get('title') or ''} {doc.get('snippet') or ''}" for doc in documents]
    ai_hits = sum(1 for text in texts if sum(marker in text for marker in AI_MARKERS) >= 3)
    ai_ratio = ai_hits / max(1, len(texts))
    clause_sets = [set(piece.strip() for piece in _CLAUSE_SPLIT.split(text) if len(piece.strip()) >= 6)
                   for text in texts]
    dup_pairs = 0
    total_pairs = 0
    for left in range(len(clause_sets)):
        for right in range(left + 1, len(clause_sets)):
            if not clause_sets[left] or not clause_sets[right]:
                continue
            total_pairs += 1
            shared = len(clause_sets[left] & clause_sets[right])
            if shared / max(1, len(clause_sets[left] | clause_sets[right])) >= 0.6:
                dup_pairs += 1
    duplicate = dup_pairs / total_pairs if total_pairs else 0.0
    pressure = min(1.0, ai_ratio * 0.65 + duplicate * 0.35)
    return {"pressure": round(pressure, 2), "ai_ratio": round(ai_ratio, 2),
            "duplicate_ratio": round(duplicate, 2), "ai_docs": ai_hits}


def _incentive_pressure(documents: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    texts = [f"{doc.get('title') or ''} {doc.get('snippet') or ''}" for doc in documents]
    hits: List[str] = []
    score = 0
    for text in texts:
        for word, weight in INCENTIVE_PATTERNS:
            if word in text:
                hits.append(word)
                score += weight
    return {"hits": sorted(set(hits)), "hits_count": len(hits),
            "pressure": round(min(1.0, score / 8.0), 2)}


def _host(url: str) -> str:
    try:
        host = urlparse(str(url or "")).netloc.lower()
    except ValueError:
        return ""
    host = host.split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _stars(score: float) -> float:
    return round(max(0.0, min(5.0, score / 20.0)) * 4) / 4.0


def _credibility(documents, opinions, sources, sites, neg_ratio, span, ai, incentive) -> Dict[str, Any]:
    total = len(opinions)
    dated = span["coverage"]
    volume = (min(1.0, total / 24.0) * 0.6 + min(1.0, len(sources) / 12.0) * 0.4) * 100
    if dated <= 0:
        time_score = 45.0
        time_note = "搜索结果没带发布日期，无法判断时间跨度"
    else:
        days = span["days"]
        base = 96.0 if days >= 365 else 88.0 if days >= 180 else 80.0 if days >= 90 else \
            70.0 if days >= 30 else 55.0 if days >= 7 else 40.0
        time_score = base * (0.6 + 0.4 * dated)
        freshness = ""
        if span.get("newest"):
            gap = (date.today() - date.fromisoformat(span["newest"])).days
            if gap > 730:
                time_score *= 0.65
                freshness = f"；最新一条约 {gap / 365:.1f} 年前，偏旧"
            elif gap > 365:
                time_score *= 0.8
                freshness = "；最新一条已是一年前，略旧"
        if days >= 365:
            span_text = f"评价横跨约 {days / 365:.1f} 年"
        elif days >= 60:
            span_text = f"评价横跨约 {days / 30:.0f} 个月"
        else:
            span_text = f"评价横跨约 {days} 天" if days else "评价集中在同一天"
        time_note = span_text + f"，{int(dated * 100)}% 的来源带日期" + freshness
    gate = min(1.0, total / 10.0)
    ai_score = max(0.0, 100.0 - ai["pressure"] * 90.0)
    ai_note = (f"{ai['ai_docs']} 篇有明显 AI 腔" if ai["ai_docs"] else "没有发现明显的 AI 腔") + \
              (f"，{int(ai['duplicate_ratio'] * 100)}% 的摘要互相重复" if ai["duplicate_ratio"] else "")
    incentive_score = max(0.0, 100.0 - incentive["pressure"] * 95.0)
    ai_score = 50.0 + (ai_score - 50.0) * gate
    incentive_score = 50.0 + (incentive_score - 50.0) * gate
    incentive_note = ("命中：" + "、".join(incentive["hits"])) if incentive["hits"] else "没有发现好评返现/送礼品这类诱导"
    diversity = min(1.0, len(sites) / 5.0) * 100
    diversity_note = f"来自 {len(sites)} 个不同站点"
    if total < 4:
        balance = 50.0
        balance_note = "证据太少，无法判断正负分布"
    else:
        balance = 55.0 + 45.0 * min(1.0, neg_ratio / 0.25)
        balance_note = f"负面占比 {int(neg_ratio * 100)}%" + ("，全好评反而要留个心眼" if neg_ratio == 0 else "")
    factors = [
        {"key": "volume", "label": "证据量", "score": round(volume, 1), "note": f"{total} 条评价 / {len(sources)} 个来源"},
        {"key": "time", "label": "时间跨度", "score": round(time_score, 1), "note": time_note},
        {"key": "ai", "label": "AI 腔 / 模板化", "score": round(ai_score, 1), "note": ai_note},
        {"key": "incentive", "label": "诱导好评", "score": round(incentive_score, 1), "note": incentive_note},
        {"key": "diversity", "label": "来源多样性", "score": round(diversity, 1), "note": diversity_note},
        {"key": "balance", "label": "正负均衡", "score": round(balance, 1), "note": balance_note},
    ]
    score = sum(factor["score"] * CRED_WEIGHTS[factor["key"]] for factor in factors)
    score = min(score, 30.0 + 70.0 * min(1.0, total / 14.0)
                )
    label = next(text for threshold, text in CRED_LABELS if score >= threshold)
    return {
        "score": round(score, 1), "stars": _stars(score), "label": label,
        "factors": factors, "weights": dict(CRED_WEIGHTS), "span_days": span["days"],
        "dated_ratio": dated, "ai_pressure": ai["pressure"],
        "incentive_pressure": incentive["pressure"], "incentive_hits": incentive["hits"],
        "duplicate_ratio": ai["duplicate_ratio"], "sites": len(sites),
    }


def analyze(documents: Sequence[Dict[str, Any]], place: str = "",
            city: str = "", queries: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    opinions: List[Dict[str, Any]] = []
    sources = set()
    seen_sentences: Set[str] = set()
    place_terms = set()
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", str(place or "")):
        for size in range(2, len(chunk) + 1):
            for index in range(len(chunk) - size + 1):
                place_terms.add(chunk[index:index + size])
    place_cues = ("这里", "这儿", "这块", "景区", "园内", "桥上", "山脚", "门口", "里面", "附近",
                  "这边", "这地方", "这条街", "公园", "湖边", "园里", "花海", "景色", "风景",
                  "整座", "整片", "山上")
    strong_negative = ("避雷", "踩雷", "别去", "不推荐", "劝退", "坑", "照骗", "后悔", "失望")
    for doc in documents:
        title = _clean(doc.get("title") or "")
        url = str(doc.get("url") or "")
        site = str(doc.get("site") or "")
        if not url:
            continue
        sources.add(url)
        snippet = doc.get("snippet") or ""
        strong = any(cue in f"{title}{snippet}" for cue in ("避雷", "踩雷", "别去", "不推荐", "劝退", "坑"))
        body = "。".join(part for part in (snippet, title if strong else "") if part)
        for clause in (piece.strip() for piece in _CLAUSE_SPLIT.split(body)):
            if len(clause) < 5:
                continue
            fingerprint = re.sub(r"[\s，,。.、；;：:！!？?“”\"'（）()\[\]]+", "", clause)
            if fingerprint in seen_sentences:
                continue
            score, pos, neg = sentiment_of(clause)
            if not pos and not neg:
                continue
            aspect_hits = aspects_of(clause)
            strong = any(cue in clause for cue in strong_negative)
            about_place = any(term in clause for term in place_terms) or any(cue in clause for cue in place_cues)
            if not about_place or (not aspect_hits and not strong):
                continue
            seen_sentences.add(fingerprint)
            if not aspect_hits:
                aspect_hits = ["scenery"] if score > 0 else ["service"]
            for aspect in aspect_hits:
                opinions.append({
                    "sentence": clause, "title": title, "site": site, "url": url, "aspect": aspect,
                    "polarity": 1 if score > 0 else -1,
                    "strength": min(abs(score), 3.0),
                    "keywords": _keywords_of_text(clause, _blocked_terms(place, city))[:24],
                })
    blocked = _blocked_terms(place, city)
    positive = [item for item in opinions if item["polarity"] > 0]
    negative = [item for item in opinions if item["polarity"] < 0]
    aspects = _aspect_scores(opinions)
    weights = [item["weight"] * math.sqrt(item["positive"] + item["negative"]) for item in aspects]
    overall = (sum(item["score"] * weight for item, weight in zip(aspects, weights))
               / sum(weights)) if weights else 50.0
    considered = len(opinions)
    confidence = round(min(1.0, considered / 16.0)
                       * (0.55 + 0.45 * min(1.0, len(sources) / 8.0)), 2)
    neg_ratio = round(len(negative) / considered, 2) if considered else 0.0
    disagreement = 0.0
    if aspects:
        disagreement = sum(abs(item["score"] / 100 - 0.5) * 2 for item in aspects) / len(aspects)
    clusters = cluster_opinions(opinions, blocked)
    samples = []
    seen = set()
    for opinion in opinions:
        if opinion["url"] in seen:
            continue
        seen.add(opinion["url"])
        samples.append({"title": opinion["title"], "site": opinion["site"], "url": opinion["url"],
                        "aspect": opinion["aspect"], "aspect_label": ASPECTS[opinion["aspect"]]["label"],
                        "polarity": "positive" if opinion["polarity"] > 0 else "negative",
                        "snippet": opinion["sentence"][:110]})
        if len(samples) >= MAX_SAMPLES:
            break
    sites = {_host(doc.get("url") or "") for doc in documents if doc.get("url")}
    sites.discard("")
    span = _time_span(documents)
    ai = _ai_pressure(documents)
    incentive = _incentive_pressure(documents)
    credibility = _credibility(documents, opinions, sources, sites, neg_ratio, span, ai, incentive)
    return {
        "engine": ENGINE, "place": place, "city": city,
        "score": round(overall, 1), "stars": _stars(overall),
        "label": _label(overall, confidence), "confidence": confidence,
        "credibility": credibility, "agreement": round(1 - disagreement, 2),
        "neg_ratio": neg_ratio, "opinions": considered, "documents": len(documents),
        "sources": len(sources), "aspects": aspects,
        "keywords": {
            "positive": tfidf_keywords([item["sentence"] for item in positive], blocked=blocked),
            "negative": tfidf_keywords([item["sentence"] for item in negative], blocked=blocked),
        },
        "clusters": clusters[:6], "samples": samples, "queries": list(queries or []),
    }


def method_text() -> str:
    return ("采集：博查搜索结果（标题+摘要+来源）；清洗：按句切分去广告；分类：8 个方面词典；"
            "情感：正负词表+否定/程度加权；抽词：句子级 TF-IDF；聚类：关键词 Jaccard 增量聚类；"
            "评分：方面正面比例贝叶斯平滑 → 按 √证据量×方面权重加权 → 0—100；"
            "可信度=证据量/时间跨度/AI 腔模板化/诱导好评/来源多样性/正负均衡六因子加权；"
            "全部结论可点回原链接。")
