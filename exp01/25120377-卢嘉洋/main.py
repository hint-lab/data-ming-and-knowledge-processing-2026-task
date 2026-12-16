"""实验1：词向量表示与相似度分析（独立单文件实现）。

对照内容
--------
固定 CBOW、向量维度 128、10 轮、min_count=2、seed=42、workers=1、
shrink_windows=False，只改变唯一的受控变量 window（2 或 5）。
训练前必须检查训练文件不是 dev/test，训练文本无重复，且与显式给出的
dev/test 文件文本零重叠；dev/test 从不参与词向量训练，也不需要标签。

正式运行示例（在实验目录内使用已安装 gensim、numpy、scikit-learn、matplotlib 的 Python）：
  python main.py --train-csv ../data/train_sample.csv \
    --exclude-csv ../data/dev.csv ../data/test.csv --output-dir outputs/formal

输出（outputs/formal）
-----------------------
run_manifest.json, comparison.csv, word_pairs.csv, neighbors.csv, training.log
window_2/ 与 window_5/ 下各有：
  word2vec.model, vectors.kv, embedding.npy, vocab.json, preprocessing.json,
  projection.csv, pca.png
其中 window_5 的 embedding.npy + vocab.json + preprocessing.json 是实验2的交接物。
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import unicodedata


# ---------------------------------------------------------------------------
# 一、预处理与 CSV 契约（与官方 lab_common 保持同一版本；本文件不 import 参考仓库）
# ---------------------------------------------------------------------------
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

# 受控对照的固定项：唯一变化的是 window=2 与 window=5。
QUERIES = ["good", "bad", "great", "phone", "battery", "screen", "price", "quality", "easy", "poor"]
PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"), ("expensive", "cheap"), ("screen", "battery")]
WINDOWS = (2, 5)
FIXED_PARAMETERS = {
    "workers": 1,
    "shrink_windows": False,
    "alpha": 0.025,
    "min_alpha": 0.0001,
    "negative": 5,
    "hs": 0,
    "sample": 1e-3,
}
RESERVED_EVAL_STEMS = {"dev", "test", "valid", "validation"}
HEADER_CANDIDATES = (
    ["label", "title", "text"],
    ["polarity", "title", "text"],
    ["label", "title", "content"],
)


def tokenize(text: str) -> list[str]:
    """官方规则的清洗与分词。

    顺序很重要：先 Unicode NFKC 规范化与 HTML 实体反转义，把弯撇号换成直撇号，
    去掉 HTML 标签（替换为空格），再整体小写，最后用官方 token pattern 提取。
    不删除停用词，因此 not / no / never 等否定词和 don't / it's 缩写都会保留。
    """
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    """一条 Amazon 评论。原标签：1=negative，2=positive。"""

    label: int
    title: str
    text: str

    def tokens(self) -> list[str]:
        # 标题与正文拼接后再分词，和实验2使用完全相同的模型可见文本。
        return tokenize(self.title + " " + self.text)

    def key(self) -> bytes:
        """模型可见文本的指纹（与标签无关），用于去重与划分重叠审计。"""
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path: Path):
    """读取带表头或无表头的三列 Amazon CSV，逐条产出 Review。

    支持表头：label/polarity + title + text/content。无表头时首行也按数据解析，
    不会把第一条评论误当列名。标签只允许 1 或 2；分词后为空的行报错。
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            fields = [s.strip().lower() for s in row]
            if first and fields in HEADER_CANDIDATES:
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
            yield review


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require_training_file(path: Path) -> None:
    """拒绝把 dev/test/valid/validation 命名的文件当训练语料。"""
    if Path(path).stem.lower() in RESERVED_EVAL_STEMS:
        raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


def _json_safe(value):
    """把 argparse 值中的 Path 等转成 JSON 可写形式。"""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# 二、模型交接导出与 PCA 投影
# ---------------------------------------------------------------------------
def export_handoff(model, folder: Path, seed: int) -> float:
    """按官方约定导出实验2可直接加载的 float32 嵌入矩阵与词表。

    行号即词 ID：0=<PAD>（全零）、1=<UNK>（由 seed 决定的固定随机向量）、
    2.. 逐行对应 model.wv.index_to_key 的训练词向量。
    """
    import numpy as np

    words = ["<PAD>", "<UNK>"] + list(model.wv.index_to_key)
    matrix = np.zeros((len(words), model.vector_size), dtype=np.float32)
    unk = np.random.default_rng(seed).normal(0, 0.05, model.vector_size).astype(np.float32)
    matrix[1] = unk
    matrix[2:] = model.wv.vectors
    # 导出后立即自检：任何形状、对应关系或 PAD 行问题都在此暴露。
    assert matrix.shape == (len(words), model.vector_size)
    assert np.isfinite(matrix).all()
    assert not matrix[0].any()
    assert np.array_equal(matrix[1], unk)
    assert np.array_equal(matrix[2:], model.wv.vectors)
    np.save(folder / "embedding.npy", matrix, allow_pickle=False)
    vocab = {
        "pad_id": 0,
        "unk_id": 1,
        "id_to_token": words,
        "token_to_id": {word: i for i, word in enumerate(words)},
        "vector_size": model.vector_size,
    }
    write_json(folder / "vocab.json", vocab)
    write_json(folder / "preprocessing.json", PREPROCESSING)
    return float(np.linalg.norm(unk))


def project_vectors(model, words: list[str], method: str, seed: int, folder: Path) -> None:
    """把指定的最多 200 个高频词投影到二维并画图（仅作探索性观察）。"""
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = model.wv[words]
    if method == "pca":
        from sklearn.decomposition import PCA

        xy = PCA(n_components=2, svd_solver="full").fit_transform(x)
    else:
        from sklearn.manifold import TSNE

        xy = TSNE(
            n_components=2,
            perplexity=min(30, max(1, (len(words) - 1) / 3)),
            random_state=seed,
            init="pca",
            learning_rate="auto",
        ).fit_transform(x)
    write_table(
        folder / "projection.csv",
        ["word", "x", "y"],
        [{"word": w, "x": float(v[0]), "y": float(v[1])} for w, v in zip(words, xy)],
    )
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(xy[:, 0], xy[:, 1], s=20, alpha=0.65, color="#285887")
    for word, (xx, yy) in zip(words[:30], xy[:30]):
        ax.annotate(word, (xx, yy), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_title(f"{method.upper()} | window={model.window} | {len(words)} words (30 labelled)")
    ax.set_xlabel("Projection axis 1")
    ax.set_ylabel("Projection axis 2")
    ax.text(
        0,
        -0.1,
        "Exploratory projection; axes of separately fitted models are not aligned.",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.savefig(folder / f"{method}.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 三、实验主体
# ---------------------------------------------------------------------------
def experiment(a: argparse.Namespace) -> None:
    t_exp_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    import gensim
    import numpy as np
    from gensim.models import Word2Vec

    # 1) 训练文件命名与内容校验（在创建任何输出之前完成）。
    require_training_file(a.train_csv)
    rows = list(read_reviews(a.train_csv))
    if not rows:
        raise ValueError("Training CSV is empty")
    keys = [r.key() for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate training texts found; run prepare_data.py first")

    # 2) 显式读取排除文件并逐条比对文本指纹；dev/test 绝不进入训练语料。
    excluded_keys: set[bytes] = set()
    exclusion_audit = []
    for p in a.exclude_csv:
        ex_rows = list(read_reviews(p))
        ex_keys = {r.key() for r in ex_rows}
        excluded_keys |= ex_keys
        exclusion_audit.append(
            {"name": p.name, "path": str(p), "sha256": sha256(p), "rows": len(ex_rows), "unique_texts": len(ex_keys)}
        )
    overlap = len(set(keys) & excluded_keys)
    if overlap:
        raise ValueError(f"{overlap} training texts also occur in development/test files")

    # 3) 语料分词、词频统计与长尾截断观察。
    corpus = [r.tokens() for r in rows]
    counts = Counter(w for sentence in corpus for w in sentence)
    words = sorted((w for w in counts if counts[w] >= a.min_count), key=lambda w: (-counts[w], w))[: a.plot_words]
    if len(words) < 3:
        raise ValueError("Need at least 3 retained words. Increase training data or reduce --min-count")
    retained_token_count = sum(c for c in counts.values() if c >= a.min_count)
    retained_vocab_size = sum(1 for c in counts.values() if c >= a.min_count)
    preprocess_seconds = time.perf_counter() - t_exp_start

    # 4) 输出目录：必须不存在或为空；非空则拒绝，避免覆盖已有实验记录。
    out: Path = a.output_dir
    if out.exists() and not out.is_dir():
        raise ValueError("Output path exists and is not a directory; choose a new run directory")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory")
    out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=out / "training.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        encoding="utf-8",
        force=True,
    )
    logger = logging.getLogger("exp01")
    logger.info(
        "Start: train=%s rows=%d raw_vocab=%d retained_vocab=%d retained_tokens=%d exclusions=%d overlap=%d",
        a.train_csv.name, len(rows), len(counts), retained_vocab_size, retained_token_count, len(a.exclude_csv), overlap,
    )

    # 5) 先写 running 清单，训练完成后改为 complete；中途失败会留下 running 以便识别。
    manifest_path = out / "run_manifest.json"
    config = {k: _json_safe(v) for k, v in vars(a).items() if k != "exclude_csv"}
    parameters = {
        "algorithm": a.algorithm,
        "sg": int(a.algorithm == "skipgram"),
        "vector_size": a.vector_size,
        "epochs": a.epochs,
        "min_count": a.min_count,
        "seed": a.seed,
        "workers": FIXED_PARAMETERS["workers"],
        "shrink_windows": FIXED_PARAMETERS["shrink_windows"],
        "alpha": FIXED_PARAMETERS["alpha"],
        "min_alpha": FIXED_PARAMETERS["min_alpha"],
        "negative": FIXED_PARAMETERS["negative"],
        "hs": FIXED_PARAMETERS["hs"],
        "sample": FIXED_PARAMETERS["sample"],
        "window_values": list(WINDOWS),
        "controlled_single_variable": "window",
    }
    manifest = {
        "status": "running",
        "training_name": a.train_csv.name,
        "training_csv": str(a.train_csv),
        "training_sha256": sha256(a.train_csv),
        "rows": len(rows),
        "labels": {str(k): v for k, v in sorted(Counter(r.label for r in rows).items())},
        "token_count": sum(map(len, corpus)),
        "raw_vocab_size": len(counts),
        "retained_vocab_size_min_count": retained_vocab_size,
        "retained_token_count_min_count": retained_token_count,
        "singleton_token_types": sum(1 for c in counts.values() if c == 1),
        "preprocessing": PREPROCESSING,
        "config": config,
        "parameters": parameters,
        "exclusion_files": exclusion_audit,
        "overlap_count": overlap,
        "isolation": {
            "training_file_stem": a.train_csv.stem,
            "reserved_eval_names_rejected": True,
            "duplicate_training_texts": 0,
            "exclusion_files_checked": [p.name for p in a.exclude_csv],
            "overlap_count": overlap,
            "dev_test_used_for_training": False,
            "eval_keys_excluded": len(excluded_keys),
        },
        "started_utc": started_utc,
        "python": platform.python_version(),
        "gensim": gensim.__version__,
        "numpy": np.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": {p: importlib.metadata.version(p) for p in ["gensim", "numpy", "scipy", "matplotlib", "scikit-learn"]},
        "fixed_parameters": FIXED_PARAMETERS,
        "label_encoding": {"1": "negative", "2": "positive"},
        "handoff": "window_5/embedding.npy + vocab.json + preprocessing.json",
        "projection": {"method": a.projection, "word_count": len(words), "labelled_count": min(30, len(words))},
        "window_details": {},
    }
    write_json(manifest_path, manifest)

    # 6) 两个窗口依次训练；除 window 外的 Word2Vec 构造参数与训练语料完全一致。
    results, pairs, neighbors = [], [], []
    queries = (
        QUERIES if a.query_file is None
        else [w.strip().lower() for w in a.query_file.read_text(encoding="utf-8-sig").splitlines() if w.strip()]
    )
    if not queries:
        raise ValueError("Query file contains no query words")
    window_details: dict[str, dict] = {}
    for window in WINDOWS:
        folder = out / f"window_{window}"
        folder.mkdir()
        train_start = time.perf_counter()
        model = Word2Vec(
            vector_size=a.vector_size,
            window=window,
            min_count=a.min_count,
            sg=int(a.algorithm == "skipgram"),
            seed=a.seed,
            **FIXED_PARAMETERS,
        )
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=a.epochs, compute_loss=True)
        train_seconds = time.perf_counter() - train_start
        training_loss = float(model.get_latest_training_loss())
        logger.info(
            "window=%d trained: vocab_size=%d rows=%d train_seconds=%.4f training_loss=%.6f",
            window, len(model.wv), len(rows), train_seconds, training_loss,
        )

        export_start = time.perf_counter()
        model.save(str(folder / "word2vec.model"))
        model.wv.save(str(folder / "vectors.kv"))
        unk_norm = export_handoff(model, folder, a.seed)
        export_seconds = time.perf_counter() - export_start

        projection_start = time.perf_counter()
        project_vectors(model, words, a.projection, a.seed, folder)
        projection_seconds = time.perf_counter() - projection_start

        results.append(
            {
                "window": window,
                "algorithm": a.algorithm,
                "vector_size": a.vector_size,
                "epochs": a.epochs,
                "vocab_size": len(model.wv),
                "rows": len(rows),
                "train_seconds": round(train_seconds, 4),
                "training_loss": training_loss,
            }
        )
        window_details[str(window)] = {
            "vocab_size": len(model.wv),
            "vocab_size_with_special_tokens": len(model.wv) + 2,
            "embedding_shape": [len(model.wv) + 2, model.vector_size],
            "train_seconds": round(train_seconds, 4),
            "train_seconds_full": train_seconds,
            "training_loss": training_loss,
            "export_seconds": round(export_seconds, 4),
            "projection_seconds": round(projection_seconds, 4),
            "effective_window_description": f"max distance {window} on each side, shrink_windows=False",
            "unk_row_l2_norm": unk_norm,
            "outputs": [
                "word2vec.model", "vectors.kv", "embedding.npy", "vocab.json",
                "preprocessing.json", "projection.csv", f"{a.projection}.png",
            ],
        }

        # 5 组固定词对的余弦相似度；任一侧不在词表就如实标 oov，不伪造数值。
        for left, right in PAIRS:
            ok = left in model.wv and right in model.wv
            pairs.append(
                {
                    "window": window,
                    "word1": left,
                    "word2": right,
                    "similarity": float(model.wv.similarity(left, right)) if ok else "",
                    "status": "ok" if ok else "oov",
                }
            )
        # 10 个查询词各自的 Top-5 近邻。
        for word in queries:
            if word not in model.wv:
                neighbors.append(
                    {"window": window, "query": word, "rank": "", "neighbor": "", "similarity": "", "status": "oov"}
                )
                continue
            for rank, (near, score) in enumerate(model.wv.most_similar(word, topn=5), 1):
                neighbors.append(
                    {"window": window, "query": word, "rank": rank, "neighbor": near,
                     "similarity": float(score), "status": "ok"}
                )
        print(
            f"window={window}: {len(model.wv)} words, training {train_seconds:.2f}s, loss {training_loss:.2f}",
            flush=True,
        )

    # 7) 汇总表与完整清单。
    write_table(
        out / "comparison.csv",
        ["window", "algorithm", "vector_size", "epochs", "vocab_size", "rows", "train_seconds", "training_loss"],
        results,
    )
    write_table(out / "word_pairs.csv", ["window", "word1", "word2", "similarity", "status"], pairs)
    write_table(
        out / "neighbors.csv",
        ["window", "query", "rank", "neighbor", "similarity", "status"],
        neighbors,
    )
    total_seconds = time.perf_counter() - t_exp_start
    manifest["window_details"] = window_details
    manifest["timings"] = {
        "total_seconds": round(total_seconds, 4),
        "total_seconds_full": total_seconds,
        "preprocessing_and_validation_seconds": round(preprocess_seconds, 4),
        "per_window": {
            w: {k: window_details[w][k] for k in ("train_seconds", "train_seconds_full", "export_seconds", "projection_seconds", "training_loss", "vocab_size")}
            for w in window_details
        },
        "training_seconds_sum": round(sum(d["train_seconds_full"] for d in window_details.values()), 4),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    logger.info("Complete: total_seconds=%.4f status=complete", total_seconds)
    logging.shutdown()
    print(f"Complete. Results and the lab-2 handoff are in {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--train-csv", type=Path, required=True, help="训练 CSV（可带表头）；文件名不得为 dev/test")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/run1"), help="新的或空输出目录；非空会报错")
    p.add_argument("--algorithm", choices=["cbow", "skipgram"], default="cbow", help="正式实验固定 cbow")
    p.add_argument("--vector-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot-words", type=int, default=200, help="PCA 使用的高频词数量")
    p.add_argument("--projection", choices=["pca", "tsne"], default="pca")
    p.add_argument("--query-file", type=Path, help="可选：每行一个自定义查询词，替代默认 10 个查询词")
    p.add_argument(
        "--exclude-csv",
        type=Path,
        nargs="+",
        required=True,
        help="必填：要审计零重叠的 dev/test CSV（可给多个），只读取其文本指纹用于隔离校验",
    )
    return p


def main(argv=None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    if a.vector_size < 2 or a.epochs < 1 or a.min_count < 1 or a.plot_words < 3 or not 0 <= a.seed <= 2**32 - 1:
        p.error("Invalid dimension, epochs, min-count, plot-words, or seed")
    # Gensim 的初始化还依赖进程级字符串哈希；固定 PYTHONHASHSEED 后用同一解释器重启自身，
    # 这样相同环境、输入与参数下重复运行能得到逐位相同的词向量。
    if os.environ.get("PYTHONHASHSEED") != str(a.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(a.seed))
        return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    try:
        experiment(a)
    except (ValueError, OSError) as error:
        p.exit(1, f"Experiment failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
