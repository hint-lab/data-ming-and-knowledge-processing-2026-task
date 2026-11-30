#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验一：比较 window=2 和 window=5 的 Word2Vec 结果。

运行：python main.py --data data/raw/train.jsonl
需要安装 gensim 和 scikit-learn。
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from gensim.models import Word2Vec
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WINDOWS = (2, 5)
MIN_COUNT = 5
NEGATION_WORDS = {
    "not", "no", "nor", "none", "never", "cannot", "n't", "without",
    "nothing", "neither", "nobody", "nowhere", "but", "however", "though",
    "although", "yet", "against",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc]")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

PAIRS = [
    ("good", "great"), ("good", "bad"), ("phone", "battery"),
    ("hot", "cold"), ("cheap", "expensive"),
]
QUERY_WORDS = [
    "good", "bad", "phone", "battery", "price",
    "screen", "refund", "shipping", "comfortable", "broken",
]


def tokenize(text: str) -> list[str]:
    """清理一条评论并分词。"""
    text = APOSTROPHE_RE.sub("'", str(text).lower())
    text = URL_RE.sub(" ", text)
    return [
        word for word in TOKEN_RE.findall(text)
        if len(word) > 1 and word not in STOP_WORDS
    ]


def read_corpus(path: Path) -> list[list[str]]:
    """读取 JSONL 中的 text 字段，并删除低频词。"""
    documents = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                documents.append(tokenize(json.loads(line).get("text", "")))

    counts = Counter(word for doc in documents for word in doc)
    common_words = {word for word, count in counts.items() if count >= MIN_COUNT}
    return [[word for word in doc if word in common_words] for doc in documents]


def main() -> None:
    parser = argparse.ArgumentParser(description="比较 Word2Vec 的两个窗口大小")
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/train.jsonl"),
        help="训练集 JSONL 文件路径",
    )
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"找不到训练集：{args.data}，请用 --data 指定路径")

    documents = read_corpus(args.data)
    print(f"训练评论数：{len(documents)}")
    print(f"训练 token 数：{sum(len(doc) for doc in documents)}")

    models = {}
    for window in WINDOWS:
        models[window] = Word2Vec(
            sentences=documents,
            vector_size=128,
            window=window,
            min_count=MIN_COUNT,
            sg=1,
            negative=5,
            sample=1e-3,
            seed=42,
            workers=1,
            epochs=10,
        )

    print("\n词对相似度")
    for first, second in PAIRS:
        scores = []
        for window, model in models.items():
            if first in model.wv and second in model.wv:
                score = model.wv.similarity(first, second)
                scores.append(f"window={window}: {score:.4f}")
            else:
                scores.append(f"window={window}: 词不在词表")
        print(f"{first} - {second}: " + ", ".join(scores))

    print("\n每个查询词的 Top-5 近邻")
    for word in QUERY_WORDS:
        print(word)
        for window, model in models.items():
            if word in model.wv:
                neighbors = model.wv.most_similar(word, topn=5)
                result = ", ".join(f"{name} ({score:.3f})" for name, score in neighbors)
                print(f"  window={window}: {result}")
            else:
                print(f"  window={window}: 词不在词表")


if __name__ == "__main__":
    main()
