"""实验一：比较上下文窗口对 CBOW 词向量的影响。

依赖：gensim 4.4、numpy、matplotlib、scikit-learn
python main.py --train-csv train_sample.csv --exclude-csv dev.csv test.csv --output-dir run1
python main.py --query run1/window_5/vectors.kv good bad battery
"""
import argparse
import csv
import hashlib
import html
import json
import logging
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import gensim
import matplotlib
import numpy as np
import sklearn
from gensim.models import KeyedVectors, Word2Vec
from sklearn.decomposition import PCA

matplotlib.use("Agg")
from matplotlib import pyplot as plt

# 与课程 lab_common 的输入约定一致。保留否定和缩写，避免损失情感线索。
RULES = dict(version=1, language="English", unicode="NFKC", lowercase=True,
             html_unescape=True, remove_html_tags=True, remove_stopwords=False,
             combine="title + space + text", token_pattern=r"[a-z]+(?:'[a-z]+)?|[0-9]+")
TARGETS = "good bad great phone battery screen price quality easy poor".split()
PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"),
         ("expensive", "cheap"), ("screen", "battery")]


def tokenize(text):
    cleaned = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    cleaned = re.sub("<[^>]*>", " ", cleaned).lower()
    return re.findall(RULES["token_pattern"], cleaned)


def reviews(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            header = tuple(s.strip().lower() for s in row)
            if first and header in {("label", "title", "text"), ("label", "title", "content"),
                                    ("polarity", "title", "text")}:
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path} 第 {reader.line_num} 行应为 1/2、标题、正文")
            words = tokenize(" ".join(row[1:]))
            if not words:
                raise ValueError(f"{path} 第 {reader.line_num} 行分词结果为空")
            yield row[0].strip(), words


def corpus(train, exclusions):
    if train.stem.lower() in {"test", "dev", "validation", "valid"}:
        raise ValueError("禁止用评测集训练")
    excluded = {" ".join(ws) for path in exclusions for _, ws in reviews(path)}
    seen, sentences, labels = set(), [], Counter()
    for y, ws in reviews(train):
        key = " ".join(ws)
        if key in seen or key in excluded:
            cause = "训练重复" if key in seen else "与评测集重叠"
            raise ValueError(f"第 {len(sentences)+1} 条评论{cause}，请检查抽样")
        seen.add(key)
        sentences.append(ws)
        labels[y] += 1
    if not sentences:
        raise ValueError("训练集为空")
    return sentences, labels


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def table(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def nearest(vectors, word):
    if word not in vectors:
        yield word, "", "", "", "oov"
        return
    for rank, (other, similarity) in enumerate(vectors.most_similar(word, topn=5), 1):
        yield word, rank, other, round(similarity, 6), "ok"


def export(folder, model, seed):
    """两个特殊词占前两行，从第 2 行起原样保留 Gensim 的顺序。"""
    kv = model.wv
    names = ["<PAD>", "<UNK>", *kv.index_to_key]
    matrix = np.zeros((len(names), kv.vector_size), dtype=np.float32)
    matrix[1] = np.random.default_rng(seed).normal(0, 0.05, kv.vector_size)
    matrix[2:] = kv.vectors
    np.save(folder / "embedding.npy", matrix, allow_pickle=False)
    save_json(folder / "vocab.json", dict(pad_id=0, unk_id=1, id_to_token=names,
                                         token_to_id={w: i for i, w in enumerate(names)},
                                         vector_size=kv.vector_size))
    save_json(folder / "preprocessing.json", RULES)
    kv.save(str(folder / "vectors.kv"))
    model.save(str(folder / "word2vec.model"))


def project(folder, kv, words, window):
    pca = PCA(2, svd_solver="full")
    coords = pca.fit_transform(kv[words])
    table(folder / "projection.csv", "word count PC1 PC2",
          ((w, kv.get_vecattr(w, "count"), x, y) for w, (x, y) in zip(words, coords)))
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    ax.scatter(*coords.T, color="#96b8cc", s=24, alpha=.7, linewidths=0)
    ax.scatter(*coords[:30].T, color="#07566c", s=30, linewidths=0)
    ax.set_title(f"CBOW   /   Window {window}    ·    {len(words)} frequent words",
                 loc="left", fontsize=16, pad=16)
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5ecf0", lw=.7)
    ax.set_axisbelow(True)
    ax.margins(.12)
    fig.canvas.draw()
    # 从高频词开始给标签找空位，密集区域以引线连接。
    used = [matplotlib.transforms.Bbox.from_bounds(x-5, y-5, 10, 10)
            for x, y in ax.transData.transform(coords[:30])]
    for w, point in zip(words[:30], coords):
        label = ax.annotate(w, point, xytext=(0, 10), textcoords="offset points", fontsize=9,
                            color="#133749", ha="center", va="center",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.3),
                            arrowprops=dict(arrowstyle="-", color="#779ba7", lw=.55))
        for r in (12, 20, 30, 44, 60, 78, 96, 120):
            for angle in np.arange(0, 2*np.pi, np.pi/6):
                label.set_position((r*np.sin(angle), r*np.cos(angle)))
                label.update_positions(fig.canvas.get_renderer())
                box = matplotlib.text.Text.get_window_extent(label).expanded(1.17, 1.22)
                if ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max) and not box.count_overlaps(used):
                    break
            else:
                continue
            break
        used.append(box)
    fig.savefig(folder / "projection.png", dpi=160)
    plt.close(fig)


def compare(a):
    sentences, labels = corpus(a.train_csv, a.exclude_csv)
    freq = Counter(w for sentence in sentences for w in sentence)
    top = [word for word, n in freq.most_common(200) if n >= 2]
    if len(top) < 2:
        raise ValueError("min_count=2 后有效词太少")
    root = a.output_dir
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("请指定新的输出目录")
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=root / "training.log", level=logging.INFO, encoding="utf-8")
    params = dict(vector_size=128, sg=0, epochs=10, workers=1, min_count=2, seed=a.seed,
                  shrink_windows=False, compute_loss=True, negative=5)
    summary, pairs, neighbors = [], [], []
    for window in (2, 5):
        folder = root / f"window_{window}"
        folder.mkdir()
        start = time.perf_counter()
        model = Word2Vec(sentences=sentences, window=window, **params)
        seconds = time.perf_counter() - start
        kv = model.wv
        summary.append((window, len(kv), round(seconds, 3), model.get_latest_training_loss()))
        for u, v in PAIRS:
            ok = u in kv and v in kv
            score = round(float(kv.similarity(u, v)), 6) if ok else ""
            pairs.append((window, u, v, freq[u], freq[v], score, "ok" if ok else "oov"))
        for word in TARGETS:
            neighbors.extend((window, *row) for row in nearest(kv, word))
        export(folder, model, a.seed)
        project(folder, kv, top, window)
        print(f"window={window} vocab={len(kv)} time={seconds:.2f}s")
    table(root / "comparison.csv", "window vocab_size seconds loss", summary)
    table(root / "word_pairs.csv", "window word1 word2 count1 count2 similarity status", pairs)
    table(root / "neighbors.csv", "window query rank neighbor similarity status", neighbors)
    artifacts = {p.relative_to(root).as_posix(): digest(p)
                 for p in sorted(root.glob("window_*/*")) if p.is_file()}
    save_json(root / "run_manifest.json", dict(
        train_sha256=digest(a.train_csv), rows=len(sentences), tokens=sum(freq.values()),
        labels=labels, params=params, windows=[2, 5], artifacts=artifacts,
        exclusions=[dict(name=p.name, sha256=digest(p)) for p in a.exclude_csv],
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, gensim=gensim.__version__,
                      sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query", nargs="+", help="本地可信 vectors.kv 文件及查询词")
    mode.add_argument("--train-csv", type=Path)
    parser.add_argument("--exclude-csv", type=Path, nargs="+", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("run1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.query:
        if len(args.query) < 2:
            parser.error("请提供模型文件和至少一个词")
        kv = KeyedVectors.load(args.query[0])
        for word in args.query[1:]:
            for row in nearest(kv, word.lower()):
                print(*row)
    elif not 0 <= args.seed < 2**32:
        parser.error("种子应为 32 位非负整数")
    elif os.environ.get("PYTHONHASHSEED") != str(args.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.seed))
        sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))
    else:
        if not args.exclude_csv:
            print("未提供评测集，无法核验跨集合重叠。", file=sys.stderr)
        compare(args)


if __name__ == "__main__":
    main()
