"""实验1：词向量表示与相似度分析（Word2Vec window=2 与 window=5 对照）。

用法示例：
    python main.py --train-csv data/train_sample.csv \
        --exclude-csv data/dev.csv data/test.csv \
        --output-dir outputs/exp01
"""
import argparse
import csv
import hashlib
import html
import importlib.metadata
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig-course"))

PREPROCESSING = {
    "version": 1,
    "language": "English",
    "unicode": "NFKC",
    "lowercase": True,
    "html_unescape": True,
    "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+",
    "remove_stopwords": False,
    "combine": "title + space + text",
}
PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"),
         ("expensive", "cheap"), ("screen", "battery")]
QUERIES = ["good", "bad", "great", "phone", "battery",
           "screen", "price", "quality", "easy", "poor"]
FIXED = {"workers": 1, "shrink_windows": False, "alpha": 0.025,
         "min_alpha": 0.0001, "negative": 5, "hs": 0, "sample": 1e-3}


def tokenize(text):
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    text = re.sub(r"<[^>]*>", " ", text).lower()
    return re.findall(PREPROCESSING["token_pattern"], text)


def read_reviews(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(part.strip() for part in row):
                continue
            fields = [part.strip().lower() for part in row]
            if first and fields in (["label", "title", "text"],
                                    ["polarity", "title", "text"],
                                    ["label", "title", "content"]):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: 第 {reader.line_num} 行应为 label(1/2),title,text")
            title, text = row[1].strip(), row[2].strip()
            if not tokenize(title + " " + text):
                raise ValueError(f"{path}: 第 {reader.line_num} 行没有英文词")
            yield {"label": int(row[0]), "title": title, "text": text,
                   "tokens": tokenize(title + " " + text)}


def review_key(row):
    return hashlib.sha256(" ".join(row["tokens"]).encode()).digest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_handoff(model, folder, seed):
    import numpy as np
    words = ["<PAD>", "<UNK>"] + list(model.wv.index_to_key)
    matrix = np.zeros((len(words), model.vector_size), dtype=np.float32)
    matrix[1] = np.random.default_rng(seed).normal(0, 0.05, model.vector_size)
    matrix[2:] = model.wv.vectors
    np.save(Path(folder) / "embedding.npy", matrix, allow_pickle=False)
    write_json(Path(folder) / "vocab.json", {
        "pad_id": 0, "unk_id": 1, "id_to_token": words,
        "token_to_id": {word: i for i, word in enumerate(words)},
        "vector_size": model.vector_size,
    })
    write_json(Path(folder) / "preprocessing.json", PREPROCESSING)


def project(model, words, method, seed, folder):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vectors = model.wv[words]
    if method == "pca":
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, svd_solver="full").fit_transform(vectors)
    else:
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, perplexity=min(30, max(1, (len(words) - 1) / 3)),
                  random_state=seed, init="pca", learning_rate="auto").fit_transform(vectors)
    write_table(Path(folder) / "projection.csv", ["word", "x", "y"],
                [{"word": word, "x": float(x), "y": float(y)}
                 for word, (x, y) in zip(words, xy)])
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(xy[:, 0], xy[:, 1], s=20, alpha=0.65, color="#285887")
    for word, (x, y) in zip(words[:30], xy[:30]):
        ax.annotate(word, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_title(f"{method.upper()} | window={model.window} | {len(words)} words")
    ax.set_xlabel("Projection axis 1")
    ax.set_ylabel("Projection axis 2")
    fig.savefig(Path(folder) / f"{method}.png", dpi=160)
    plt.close(fig)


def run(args):
    import gensim
    import numpy as np
    from gensim.models import Word2Vec

    if Path(args.train_csv).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("训练文件不能是 dev/test")
    rows = list(read_reviews(args.train_csv))
    keys = [review_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("训练文本有重复，请先去重")
    excluded = set()
    for path in args.exclude_csv:
        excluded.update(review_key(row) for row in read_reviews(path))
    if set(keys) & excluded:
        raise ValueError("训练集与开发/测试集有重复文本")
    corpus = [row["tokens"] for row in rows]
    counts = Counter(word for sentence in corpus for word in sentence)
    words = sorted((word for word in counts if counts[word] >= args.min_count),
                   key=lambda word: (-counts[word], word))[:args.plot_words]
    if len(words) < 3:
        raise ValueError("保留词太少，无法画投影图")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("输出目录非空，请换新目录")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "run_manifest.json", {
        "status": "running", "training_name": Path(args.train_csv).name,
        "training_sha256": sha256(args.train_csv), "rows": len(rows),
        "labels": dict(Counter(row["label"] for row in rows)),
        "token_count": sum(map(len, corpus)), "preprocessing": PREPROCESSING,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items() if key != "exclude_csv"},
        "exclusion_files": [{"name": Path(p).name, "sha256": sha256(p)}
                            for p in args.exclude_csv],
        "overlap_count": 0, "python": platform.python_version(),
        "gensim": gensim.__version__, "numpy": np.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "fixed_parameters": FIXED,
        "label_encoding": {"1": "negative", "2": "positive"},
        "handoff": "window_5/embedding.npy + vocab.json + preprocessing.json",
    })
    results, pairs, neighbors = [], [], []
    for window in (2, 5):
        folder = args.output_dir / f"window_{window}"
        folder.mkdir()
        start = time.perf_counter()
        model = Word2Vec(vector_size=args.vector_size, window=window,
                         min_count=args.min_count, sg=int(args.algorithm == "skipgram"),
                         seed=args.seed, **FIXED)
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count,
                    epochs=args.epochs, compute_loss=True)
        elapsed = time.perf_counter() - start
        model.save(str(folder / "word2vec.model"))
        model.wv.save(str(folder / "vectors.kv"))
        export_handoff(model, folder, args.seed)
        project(model, words, args.projection, args.seed, folder)
        results.append({"window": window, "algorithm": args.algorithm,
                        "vector_size": args.vector_size, "epochs": args.epochs,
                        "vocab_size": len(model.wv), "rows": len(rows),
                        "train_seconds": round(elapsed, 4),
                        "training_loss": model.get_latest_training_loss()})
        for left, right in PAIRS:
            if left in model.wv and right in model.wv:
                similarity = float(model.wv.similarity(left, right))
                pairs.append({"window": window, "word1": left, "word2": right,
                              "similarity": similarity, "status": "ok"})
            else:
                pairs.append({"window": window, "word1": left, "word2": right,
                              "similarity": "", "status": "oov"})
        for word in QUERIES:
            if word not in model.wv:
                neighbors.append({"window": window, "query": word, "rank": "",
                                  "neighbor": "", "similarity": "", "status": "oov"})
                continue
            for rank, (near, score) in enumerate(model.wv.most_similar(word, topn=5), 1):
                neighbors.append({"window": window, "query": word, "rank": rank,
                                  "neighbor": near, "similarity": float(score),
                                  "status": "ok"})
        print(f"window={window}: {len(model.wv)} words, {elapsed:.2f}s", flush=True)
    write_table(args.output_dir / "comparison.csv", list(results[0]), results)
    write_table(args.output_dir / "word_pairs.csv", list(pairs[0]), pairs)
    write_table(args.output_dir / "neighbors.csv",
                ["window", "query", "rank", "neighbor", "similarity", "status"], neighbors)
    manifest_path = args.output_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    print("完成：", args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--exclude-csv", type=Path, nargs="*", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/exp01"))
    parser.add_argument("--algorithm", choices=["cbow", "skipgram"], default="cbow")
    parser.add_argument("--vector-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-words", type=int, default=200)
    parser.add_argument("--projection", choices=["pca", "tsne"], default="pca")
    args = parser.parse_args()
    if args.vector_size < 2 or args.epochs < 1 or args.min_count < 1:
        parser.error("参数无效")
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.seed))
        raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve()),
                                          *sys.argv[1:]], env=env))
    run(args)


if __name__ == "__main__":
    main()
