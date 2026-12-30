"""实验一：用 5000 条 Amazon 评论训练 Word2Vec，对照窗口 2 与 5，画出两张词向量的二维位置图。"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

# 与课程的 tokenize 规则一致：转小写、去 HTML 标签，保留 not 和 don't 这类词
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
TAG_RE = re.compile(r"<[^>]*>")

# 只比较两个窗口，其他训练参数完全相同
WINDOWS = (2, 5)
QUERY_WORDS = ["good", "bad", "great", "phone", "battery", "screen", "price", "quality"]
WORD_PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"),
              ("expensive", "cheap"), ("screen", "battery")]


def tokenize(text: str) -> list[str]:
    """把评论切成小写词列表。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u2019", "'")
    return TOKEN_RE.findall(TAG_RE.sub(" ", text).lower())


def read_reviews(path: Path) -> list[str]:
    """读 Amazon 评论 CSV（label,title,text），带不带表头都行，返回"标题 + 正文"。"""
    texts = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) == 3 and row[0].strip() in {"1", "2"}:
                texts.append(row[1].strip() + " " + row[2].strip())
    return texts


def train(corpus, window, vector_size, epochs, min_count=2, seed=42):
    """训练 CBOW 词向量。两个窗口只有 window 不同。"""
    started = time.perf_counter()
    model = Word2Vec(corpus, vector_size=vector_size, window=window, min_count=min_count,
                     sg=0, workers=1, seed=seed, epochs=epochs,
                     shrink_windows=False)  # 关闭窗口随机缩小，便于比较两个窗口
    print(f"window={window}: 词表 {len(model.wv)} 词, 训练耗时 {time.perf_counter() - started:.2f}s")
    return model


def show_similarities(model):
    """打印词对余弦相似度和查询词的最近邻。"""
    print("  词对相似度:")
    for a, b in WORD_PAIRS:
        if a in model.wv and b in model.wv:
            print(f"    {a:>9} - {b:<9} {model.wv.similarity(a, b):.4f}")
    print("  最近邻:")
    for word in QUERY_WORDS:
        if word not in model.wv:
            print(f"    {word}: 不在词表")
            continue
        nearest = ", ".join(f"{w}({s:.3f})" for w, s in model.wv.most_similar(word, topn=5))
        print(f"    {word}: {nearest}")


def plot_vectors(model, path: Path, top_words: int = 150, labelled: int = 30):
    """把词频最高的词用 PCA 降到二维画成散点图，并标出前 30 个词。"""
    words = model.wv.index_to_key[:top_words]
    coords = PCA(n_components=2).fit_transform(model.wv[words])

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(coords[:, 0], coords[:, 1], s=18, alpha=0.65, color="#285887")
    for word, (x, y) in zip(words[:labelled], coords[:labelled]):
        ax.annotate(word, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_title(f"Word vectors (PCA) | window={model.window}")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  图已保存: {path}")


def export_handoff(model, folder: Path, seed: int = 42):
    """导出实验二用的词向量矩阵和词表：行号就是词 ID，0 是 PAD（全零），1 是 UNK。"""
    words = ["<PAD>", "<UNK>"] + model.wv.index_to_key
    matrix = np.zeros((len(words), model.vector_size), dtype=np.float32)
    matrix[1] = np.random.default_rng(seed).normal(0, 0.05, model.vector_size)
    matrix[2:] = model.wv.vectors

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "embedding.npy", matrix)
    (folder / "vocab.json").write_text(json.dumps({
        "pad_id": 0, "unk_id": 1,
        "id_to_token": words,
        "token_to_id": {w: i for i, w in enumerate(words)},
        "vector_size": model.vector_size,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="实验一：词向量表示与相似度分析")
    parser.add_argument("--train-csv", type=Path, required=True, help="训练集 CSV：label,title,text")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--vector-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus = [tokenize(text) for text in read_reviews(args.train_csv)]
    print(f"语料: {len(corpus)} 条评论, {sum(len(t) for t in corpus)} 个 token")

    for window in WINDOWS:
        model = train(corpus, window, args.vector_size, args.epochs)
        show_similarities(model)
        plot_vectors(model, args.out_dir / f"word_vectors_window{window}.png")
        if window == 5:
            export_handoff(model, args.out_dir / "window_5")
    print(f"完成，结果在 {args.out_dir}")


if __name__ == "__main__":
    main()
