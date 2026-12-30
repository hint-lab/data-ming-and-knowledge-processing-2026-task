"""实验 1：词向量表示与相似度分析（Word2Vec）。

本脚本为 2026 秋季《数据挖掘与知识处理》实验 1 的独立实现，包含：
- 与实验 2 对齐的英文评论预处理与 CSV 读写契约（保留否定词 not/no/never 与缩写）
- 训练数据准备（`prepare`）：仅从公开 Amazon Polarity 的 train 划分抽样或从本地 CSV 蓄水池抽样，
  严格去重并排除 dev/test 重叠文本
- 受控双窗口对照训练（`train`）：固定语料、参数与随机种子，仅比较 window=2 与 window=5，
  输出对照表、词对相似度、Top-5 近邻、PCA/t-SNE 二维投影、语料共现诊断及实验 2 交接文件
- 词向量查询（`query`）：显式区分词表内词与 OOV 词，不为未登录词伪造向量
- 交接契约校验（`verify`）：检查 `window_5/` 下的 `embedding.npy`、`vocab.json`、
  `preprocessing.json` 与 `run_manifest.json` 是否满足实验 2 加载要求

常用命令：
    python main.py prepare --download --size 5000 --seed 42 \
        --output work/exp01/data/train_sample.csv \
        --exclude-csv path/to/dev.csv path/to/test.csv

    python main.py train --train-csv work/exp01/data/train_sample.csv \
        --output-dir work/exp01/outputs/formal \
        --exclude-csv path/to/dev.csv path/to/test.csv

    python main.py query --vectors work/exp01/outputs/formal/window_5/vectors.kv \
        good bad battery new_unknown_word

    python main.py verify --handoff work/exp01/outputs/formal/window_5 \
        --train-csv work/exp01/data/train_sample.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import html
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

# ---------------------------------------------------------------------------
# 实验 1 与实验 2 共享的预处理与实验常量契约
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

DATASET_NAME = "fancyzhx/amazon_polarity"
DATASET_API_URL = "https://datasets-server.huggingface.co/rows"

DEFAULT_QUERIES = [
    "good",
    "bad",
    "great",
    "phone",
    "battery",
    "screen",
    "price",
    "quality",
    "easy",
    "poor",
]

CORE_PAIRS = [
    ("good", "great"),
    ("good", "bad"),
    ("phone", "battery"),
    ("expensive", "cheap"),
    ("screen", "battery"),
]

EXTRA_PAIRS = [
    ("easy", "difficult"),
    ("love", "hate"),
    ("fast", "slow"),
    ("quality", "price"),
]

FIXED_W2V_PARAMS = {
    "workers": 1,
    "shrink_windows": False,
    "alpha": 0.025,
    "min_alpha": 0.0001,
    "negative": 5,
    "hs": 0,
    "sample": 1e-3,
}

HTML_TAG_RE = re.compile(r"<[^>]*>")
TOKEN_RE = re.compile(PREPROCESSING["token_pattern"])
FORBIDDEN_TRAIN_STEMS = {"dev", "test", "valid", "validation"}
KNOWN_HEADERS = (
    ["label", "title", "text"],
    ["polarity", "title", "text"],
    ["label", "title", "content"],
)


# ---------------------------------------------------------------------------
# 数据结构与通用 IO
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """标准化英文文本并分词，保留否定词与英文缩写。"""
    normalized = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u2019", "'")
    cleaned = HTML_TAG_RE.sub(" ", normalized).lower()
    return TOKEN_RE.findall(cleaned)


@dataclass(frozen=True)
class Review:
    """单条 Amazon 评论（label: 1=负面, 2=正面）。"""

    label: int
    title: str
    text: str

    def tokens(self) -> list[str]:
        return tokenize(f"{self.title} {self.text}")

    def fingerprint(self) -> bytes:
        """基于分词后模型可见文本的 SHA-256 指纹，用于去重与防泄漏核验。"""
        return hashlib.sha256(" ".join(self.tokens()).encode("utf-8")).digest()


def read_reviews(path: Path) -> list[Review]:
    """读取无表头三列 CSV 或包含 label/polarity,title,text/content 表头的 CSV。"""
    rows: list[Review] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        is_first = True
        for raw in reader:
            if not raw or not any(cell.strip() for cell in raw):
                continue
            normalized = [cell.strip().lower() for cell in raw]
            if is_first and normalized in KNOWN_HEADERS:
                is_first = False
                continue
            is_first = False
            if len(raw) != 3 or raw[0].strip() not in {"1", "2"}:
                raise ValueError(
                    f"{path}: line {reader.line_num}: expected 3 columns with label 1 or 2."
                )
            review = Review(int(raw[0].strip()), raw[1].strip(), raw[2].strip())
            if not review.tokens():
                raise ValueError(
                    f"{path}: line {reader.line_num}: review contains no valid English tokens."
                )
            rows.append(review)
    return rows


def write_reviews(path: Path, reviews: list[Review]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "title", "text"])
        writer.writerows((r.label, r.title, r.text) for r in reviews)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv_table(path: Path, fieldnames: list[str], records: list[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def ensure_not_eval_split(path: Path) -> None:
    if Path(path).stem.lower() in FORBIDDEN_TRAIN_STEMS:
        raise ValueError(
            f"Refusing to use evaluation split '{path}' as training data."
        )


def collect_exclusion_keys(paths: list[Path]) -> set[bytes]:
    keys: set[bytes] = set()
    for path in paths:
        for review in read_reviews(path):
            keys.add(review.fingerprint())
    return keys


# ---------------------------------------------------------------------------
# 子命令 1：数据准备（prepare）
# ---------------------------------------------------------------------------
def fetch_hf_batch(offset: int, length: int = 100, max_attempts: int = 6) -> dict:
    params = urllib.parse.urlencode(
        {
            "dataset": DATASET_NAME,
            "config": "amazon_polarity",
            "split": "train",
            "offset": offset,
            "length": length,
        }
    )
    url = f"{DATASET_API_URL}?{params}"
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "data-mining-2026-exp01/1.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            if "num_rows_total" not in data or "rows" not in data:
                raise ValueError("Dataset server response missing expected fields.")
            time.sleep(0.8)  # polite pacing to avoid dataset-server 429 throttling
            return data
        except urllib.error.HTTPError as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(
                    f"Failed to fetch offset={offset} length={length} after {max_attempts} attempts: {exc}"
                ) from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after and retry_after.isdigit():
                wait_s = min(60, max(2, int(retry_after)))
            else:
                wait_s = min(45, 5 * (2**attempt)) if exc.code == 429 else min(16, 2**attempt)
            print(f"Retry {attempt + 1}/{max_attempts} for offset={offset} in {wait_s}s ({exc})", flush=True)
            time.sleep(wait_s)
        except (OSError, ValueError) as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(
                    f"Failed to fetch offset={offset} length={length} after {max_attempts} attempts: {exc}"
                ) from exc
            wait_s = min(16, 2**attempt)
            print(f"Retry {attempt + 1}/{max_attempts} for offset={offset} in {wait_s}s ({exc})", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit.")


def load_cached_batch(offset: int, length: int, cache_dir: Path | None) -> dict:
    if cache_dir is None:
        return fetch_hf_batch(offset, length)
    cache_path = cache_dir / f"train-{offset}-{length}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    payload = fetch_hf_batch(offset, length)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    write_json(tmp_path, payload)
    tmp_path.replace(cache_path)
    return payload


def prepare_from_huggingface(
    size: int, seed: int, excluded: set[bytes], cache_dir: Path | None
) -> tuple[list[Review], dict]:
    first = load_cached_batch(0, 1, cache_dir)
    total_rows = int(first["num_rows_total"])
    if total_rows < size:
        raise ValueError("Requested sample size exceeds total training split size.")

    rng = random.Random(seed)
    selected: list[Review] = []
    seen_keys: set[bytes] = set()
    used_offsets: list[int] = []
    max_batches = max(25, (size // 100) * 5 + 15)

    for _ in range(max_batches):
        offset = rng.randrange(max(1, total_rows - 99))
        batch = load_cached_batch(offset, 100, cache_dir)
        if int(batch.get("num_rows_total", -1)) != total_rows:
            raise ValueError("Remote training split size changed during download.")
        used_offsets.append(offset)
        for item in batch["rows"]:
            if item.get("truncated_cells"):
                raise ValueError("Remote dataset viewer returned truncated text; use a local CSV instead.")
            row = item["row"]
            hf_label = row["label"]
            if hf_label not in (0, 1):
                raise ValueError(f"Unexpected Hugging Face label value: {hf_label}")
            review = Review(
                label=hf_label + 1,
                title=row.get("title") or "",
                text=row.get("content") or "",
            )
            if not review.tokens():
                continue
            fp = review.fingerprint()
            if fp in excluded or fp in seen_keys:
                continue
            seen_keys.add(fp)
            selected.append(review)
            if len(selected) == size:
                return selected, {
                    "dataset": DATASET_NAME,
                    "split": "train",
                    "offsets": used_offsets,
                    "source_rows": total_rows,
                    "sampling": "random contiguous train batches; deduplicated and eval-excluded",
                }
        print(f"Prepared {len(selected)}/{size} unique training reviews", flush=True)

    raise ValueError(f"Only collected {len(selected)} eligible rows; requested {size}.")


def prepare_from_local_csv(
    csv_path: Path, size: int, seed: int, excluded: set[bytes]
) -> tuple[list[Review], dict]:
    ensure_not_eval_split(csv_path)
    rng = random.Random(seed)
    reservoir: list[Review] = []
    seen_keys: set[bytes] = set()
    eligible = 0

    for review in read_reviews(csv_path):
        fp = review.fingerprint()
        if fp in excluded or fp in seen_keys:
            continue
        seen_keys.add(fp)
        eligible += 1
        if len(reservoir) < size:
            reservoir.append(review)
        else:
            idx = rng.randrange(eligible)
            if idx < size:
                reservoir[idx] = review

    if len(reservoir) < size:
        raise ValueError(
            f"Only {len(reservoir)} eligible unique training reviews found; requested {size}."
        )
    return reservoir, {
        "source_name": csv_path.name,
        "source_sha256": file_sha256(csv_path),
        "eligible_rows": eligible,
        "sampling": "reservoir sampling after deduplication and eval exclusion",
    }


def cmd_prepare(args: argparse.Namespace) -> int:
    if args.size < 1:
        raise ValueError("--size must be a positive integer.")
    manifest_path = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest_path.exists():
        raise ValueError(
            f"Refusing to overwrite existing output or manifest: {args.output}"
        )

    excluded = collect_exclusion_keys(args.exclude_csv)
    if args.download:
        reviews, meta = prepare_from_huggingface(
            args.size, args.seed, excluded, args.cache_dir
        )
    else:
        reviews, meta = prepare_from_local_csv(
            args.train_csv, args.size, args.seed, excluded
        )

    write_reviews(args.output, reviews)
    label_counts = dict(sorted(Counter(str(r.label) for r in reviews).items()))
    meta.update(
        {
            "seed": args.seed,
            "rows": len(reviews),
            "labels": {int(k): v for k, v in label_counts.items()},
            "csv_sha256": file_sha256(args.output),
            "label_encoding": {"1": "negative", "2": "positive"},
            "excluded": [
                {"name": p.name, "sha256": file_sha256(p)} for p in args.exclude_csv
            ],
        }
    )
    write_json(manifest_path, meta)
    print(f"Saved {len(reviews)} reviews to {args.output}; labels={meta['labels']}")
    return 0


# ---------------------------------------------------------------------------
# 语料诊断、投影与实验 2 交接导出
# ---------------------------------------------------------------------------
def compute_corpus_diagnostics(
    corpus: list[list[str]],
    min_count: int,
    target_words: list[str],
    diagnostic_pairs: list[tuple[str, str]],
) -> dict:
    """计算语料基础统计以及目标词对的句内共现与上下文槽位重叠情况。"""
    token_counts = Counter(tok for doc in corpus for tok in doc)
    kept_tokens = sum(cnt for cnt in token_counts.values() if cnt >= min_count)
    lengths = sorted(len(doc) for doc in corpus)
    n_docs = len(lengths)

    def percentile(pct: float) -> float:
        idx = min(n_docs - 1, max(0, int(round((n_docs - 1) * pct))))
        return float(lengths[idx])

    pair_details: list[dict[str, object]] = []
    for w1, w2 in diagnostic_pairs:
        entry: dict[str, object] = {
            "word1": w1,
            "word2": w2,
            "freq_word1": int(token_counts.get(w1, 0)),
            "freq_word2": int(token_counts.get(w2, 0)),
            "same_review_cooccurrence": sum(1 for doc in corpus if w1 in doc and w2 in doc),
            "windows": {},
        }
        for window in (2, 5):
            ctx1: Counter[str] = Counter()
            ctx2: Counter[str] = Counter()
            left1: Counter[str] = Counter()
            left2: Counter[str] = Counter()
            right1: Counter[str] = Counter()
            right2: Counter[str] = Counter()
            for doc in corpus:
                doc_len = len(doc)
                for i, tok in enumerate(doc):
                    if tok == w1 or tok == w2:
                        lo = max(0, i - window)
                        hi = min(doc_len, i + window + 1)
                        c_target = ctx1 if tok == w1 else ctx2
                        for j in range(lo, hi):
                            if j != i:
                                c_target[doc[j]] += 1
                        if i > 0:
                            (left1 if tok == w1 else left2)[doc[i - 1]] += 1
                        if i + 1 < doc_len:
                            (right1 if tok == w1 else right2)[doc[i + 1]] += 1
            s1, s2 = set(ctx1.keys()), set(ctx2.keys())
            shared = s1 & s2
            union = s1 | s2
            jaccard = (len(shared) / len(union)) if union else 0.0
            shared_left = sorted(
                (left1.keys() & left2.keys()),
                key=lambda t: -(min(left1[t], left2[t])),
            )[:8]
            shared_right = sorted(
                (right1.keys() & right2.keys()),
                key=lambda t: -(min(right1[t], right2[t])),
            )[:8]
            shared_top = sorted(
                shared, key=lambda t: -(min(ctx1[t], ctx2[t]))
            )[:10]
            entry["windows"][str(window)] = {
                "context_vocab_word1": len(s1),
                "context_vocab_word2": len(s2),
                "shared_context_types": len(shared),
                "context_jaccard": round(jaccard, 4),
                "top_shared_context": shared_top,
                "top_shared_left1": shared_left,
                "top_shared_right1": shared_right,
            }
        pair_details.append(entry)

    return {
        "total_reviews": n_docs,
        "total_tokens": sum(lengths),
        "unique_tokens_raw": len(token_counts),
        "min_count": min_count,
        "vocab_size_retained": sum(1 for c in token_counts.values() if c >= min_count),
        "retained_tokens": kept_tokens,
        "review_length": {
            "min": lengths[0] if lengths else 0,
            "median": percentile(0.5),
            "mean": round(sum(lengths) / n_docs, 2) if n_docs else 0.0,
            "p95": percentile(0.95),
            "max": lengths[-1] if lengths else 0,
        },
        "word_frequencies": {w: int(token_counts.get(w, 0)) for w in sorted(set(target_words))},
        "pair_context_diagnostics": pair_details,
    }


def export_handoff_bundle(model, folder: Path, seed: int) -> None:
    """导出实验 2 TextCNN 所需交接文件（PAD=0 全零, UNK=1 固定种子随机向量）。"""
    import numpy as np

    id_to_token = ["<PAD>", "<UNK>"] + list(model.wv.index_to_key)
    matrix = np.zeros((len(id_to_token), model.vector_size), dtype=np.float32)
    rng = np.random.default_rng(seed)
    matrix[1] = rng.normal(0.0, 0.05, size=model.vector_size).astype(np.float32)
    matrix[2:] = model.wv.vectors.astype(np.float32, copy=False)

    np.save(folder / "embedding.npy", matrix, allow_pickle=False)
    write_json(
        folder / "vocab.json",
        {
            "pad_id": 0,
            "unk_id": 1,
            "id_to_token": id_to_token,
            "token_to_id": {tok: idx for idx, tok in enumerate(id_to_token)},
            "vector_size": int(model.vector_size),
        },
    )
    write_json(folder / "preprocessing.json", PREPROCESSING)


def save_2d_projection(
    model, words: list[str], method: str, seed: int, folder: Path
) -> None:
    """对同一批高频词分别拟合 PCA 或 t-SNE 二维投影并保存坐标与图片。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectors = model.wv[words]
    if method == "pca":
        from sklearn.decomposition import PCA

        coords = PCA(n_components=2, svd_solver="full").fit_transform(vectors)
    else:
        from sklearn.manifold import TSNE

        perplexity = min(30.0, max(1.0, (len(words) - 1) / 3.0))
        coords = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=seed,
            init="pca",
            learning_rate="auto",
        ).fit_transform(vectors)

    write_csv_table(
        folder / "projection.csv",
        ["word", "x", "y"],
        [{"word": w, "x": float(xy[0]), "y": float(xy[1])} for w, xy in zip(words, coords)],
    )

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(coords[:, 0], coords[:, 1], s=20, alpha=0.65, color="#24578a")
    for word, (xx, yy) in zip(words[:30], coords[:30]):
        ax.annotate(word, (xx, yy), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_title(f"{method.upper()} | window={model.window} | {len(words)} words (top 30 labelled)")
    ax.set_xlabel("Projection axis 1")
    ax.set_ylabel("Projection axis 2")
    ax.text(
        0.0,
        -0.1,
        "Exploratory projection; axes of separately fitted models are not aligned.",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.savefig(folder / f"{method}.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 子命令 2：受控双窗口训练（train）
# ---------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    if (
        args.vector_size < 2
        or args.epochs < 1
        or args.min_count < 1
        or args.plot_words < 3
        or not (0 <= args.seed <= 2**32 - 1)
    ):
        raise ValueError("Invalid training hyperparameters.")

    # 确保 Python 哈希随机种子固定，使 gensim 词表构建与初始化可复现
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.seed))
        return subprocess.call(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )

    import gensim
    from gensim.models import Word2Vec
    import numpy as np

    ensure_not_eval_split(args.train_csv)
    reviews = read_reviews(args.train_csv)
    if not reviews:
        raise ValueError("Training CSV is empty.")

    train_keys = [r.fingerprint() for r in reviews]
    if len(set(train_keys)) != len(train_keys):
        raise ValueError("Duplicate reviews found in training CSV; run prepare first.")

    excluded = collect_exclusion_keys(args.exclude_csv)
    overlap_count = len(set(train_keys) & excluded)
    if overlap_count > 0:
        raise ValueError(
            f"Data leakage detected: {overlap_count} training reviews appear in evaluation files."
        )

    corpus = [r.tokens() for r in reviews]
    token_counts = Counter(tok for doc in corpus for tok in doc)
    plot_words = sorted(
        (w for w, c in token_counts.items() if c >= args.min_count),
        key=lambda w: (-token_counts[w], w),
    )[: args.plot_words]
    if len(plot_words) < 3:
        raise ValueError("Fewer than 3 words meet min_count; provide more data or lower --min-count.")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=args.output_dir / "training.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
    )

    if args.query_file is not None:
        queries = [
            line.strip().lower()
            for line in args.query_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        queries = list(DEFAULT_QUERIES)

    all_pairs = [(w1, w2, "core") for w1, w2 in CORE_PAIRS] + [
        (w1, w2, "extra") for w1, w2 in EXTRA_PAIRS
    ]
    diag_target_words = list(queries) + [w for w1, w2, _ in all_pairs for w in (w1, w2)]
    diagnostics = compute_corpus_diagnostics(
        corpus,
        args.min_count,
        diag_target_words,
        [(w1, w2) for w1, w2, _ in all_pairs],
    )
    write_json(args.output_dir / "corpus_diagnostics.json", diagnostics)

    label_counts = dict(sorted(Counter(r.label for r in reviews).items()))
    manifest = {
        "status": "running",
        "training_name": args.train_csv.name,
        "training_sha256": file_sha256(args.train_csv),
        "rows": len(reviews),
        "labels": label_counts,
        "token_count": sum(len(doc) for doc in corpus),
        "preprocessing": PREPROCESSING,
        "config": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in {"exclude_csv", "func"}
        },
        "exclusion_files": [
            {"name": p.name, "sha256": file_sha256(p)} for p in args.exclude_csv
        ],
        "overlap_count": overlap_count,
        "python": platform.python_version(),
        "gensim": gensim.__version__,
        "numpy": np.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("gensim", "numpy", "scipy", "matplotlib", "scikit-learn")
        },
        "fixed_parameters": FIXED_W2V_PARAMS,
        "label_encoding": {"1": "negative", "2": "positive"},
        "handoff": "window_5/embedding.npy + vocab.json + preprocessing.json",
    }
    manifest_path = args.output_dir / "run_manifest.json"
    write_json(manifest_path, manifest)

    comparison_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    neighbor_rows: list[dict[str, object]] = []

    for window in (2, 5):
        win_dir = args.output_dir / f"window_{window}"
        win_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        model = Word2Vec(
            vector_size=args.vector_size,
            window=window,
            min_count=args.min_count,
            sg=1 if args.algorithm == "skipgram" else 0,
            seed=args.seed,
            **FIXED_W2V_PARAMS,
        )
        model.build_vocab(corpus)
        model.train(
            corpus,
            total_examples=model.corpus_count,
            epochs=args.epochs,
            compute_loss=True,
        )
        elapsed = time.perf_counter() - t0

        model.save(str(win_dir / "word2vec.model"))
        model.wv.save(str(win_dir / "vectors.kv"))
        export_handoff_bundle(model, win_dir, args.seed)
        save_2d_projection(model, plot_words, args.projection, args.seed, win_dir)

        comparison_rows.append(
            {
                "window": window,
                "algorithm": args.algorithm,
                "vector_size": args.vector_size,
                "epochs": args.epochs,
                "vocab_size": len(model.wv),
                "rows": len(reviews),
                "train_seconds": round(elapsed, 4),
                "training_loss": float(model.get_latest_training_loss()),
            }
        )

        for w1, w2, group in all_pairs:
            in_vocab = (w1 in model.wv) and (w2 in model.wv)
            pair_rows.append(
                {
                    "window": window,
                    "group": group,
                    "word1": w1,
                    "word2": w2,
                    "similarity": float(model.wv.similarity(w1, w2)) if in_vocab else "",
                    "status": "ok" if in_vocab else "oov",
                }
            )

        for q in queries:
            if q not in model.wv:
                neighbor_rows.append(
                    {
                        "window": window,
                        "query": q,
                        "rank": "",
                        "neighbor": "",
                        "similarity": "",
                        "status": "oov",
                    }
                )
                continue
            for rank, (near_word, score) in enumerate(model.wv.most_similar(q, topn=5), start=1):
                neighbor_rows.append(
                    {
                        "window": window,
                        "query": q,
                        "rank": rank,
                        "neighbor": near_word,
                        "similarity": float(score),
                        "status": "ok",
                    }
                )

        print(
            f"window={window}: vocab={len(model.wv)}, elapsed={elapsed:.2f}s, loss={model.get_latest_training_loss():.1f}",
            flush=True,
        )

    write_csv_table(
        args.output_dir / "comparison.csv",
        list(comparison_rows[0].keys()),
        comparison_rows,
    )
    write_csv_table(
        args.output_dir / "word_pairs.csv",
        ["window", "group", "word1", "word2", "similarity", "status"],
        pair_rows,
    )
    write_csv_table(
        args.output_dir / "neighbors.csv",
        ["window", "query", "rank", "neighbor", "similarity", "status"],
        neighbor_rows,
    )

    manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    print(f"Complete. Outputs and Lab 2 handoff written to: {args.output_dir}")
    return 0


# ---------------------------------------------------------------------------
# 子命令 3：词向量查询（query）
# ---------------------------------------------------------------------------
def cmd_query(args: argparse.Namespace) -> int:
    from gensim.models import KeyedVectors

    vectors = KeyedVectors.load(str(args.vectors))
    for raw_word in args.words:
        toks = tokenize(raw_word)
        if len(toks) != 1 or toks[0] not in vectors:
            print(f"{raw_word}: OOV (or multi-token); no vector available in this Word2Vec model.")
            continue
        top_matches = vectors.most_similar(toks[0], topn=args.topn)
        formatted = ", ".join(f"{w} ({score:.4f})" for w, score in top_matches)
        print(f"{raw_word} -> {formatted}")
    return 0


# ---------------------------------------------------------------------------
# 子命令 4：实验 2 交接契约校验（verify）
# ---------------------------------------------------------------------------
def cmd_verify(args: argparse.Namespace) -> int:
    import numpy as np

    handoff = Path(args.handoff)
    vocab = json.loads((handoff / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((handoff / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((handoff.parent / "run_manifest.json").read_text(encoding="utf-8"))
    matrix = np.load(handoff / "embedding.npy", allow_pickle=False)

    if preprocessing != PREPROCESSING:
        raise ValueError("preprocessing.json does not match the Lab 1/2 contract.")
    if manifest.get("status") != "complete":
        raise ValueError(f"run_manifest.json status is not complete: {manifest.get('status')}")
    train_hash = file_sha256(args.train_csv)
    if manifest.get("training_sha256") != train_hash:
        raise ValueError("run_manifest.json training_sha256 does not match --train-csv.")

    id_to_token = vocab["id_to_token"]
    token_to_id = vocab["token_to_id"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1):
        raise ValueError("Expected pad_id=0 and unk_id=1.")
    if id_to_token[0] != "<PAD>" or id_to_token[1] != "<UNK>":
        raise ValueError("Expected token 0='<PAD>' and token 1='<UNK>'.")
    if token_to_id != {tok: idx for idx, tok in enumerate(id_to_token)}:
        raise ValueError("vocab.json bidirectional mapping is inconsistent.")

    expected_shape = (len(id_to_token), int(vocab["vector_size"]))
    if matrix.shape != expected_shape:
        raise ValueError(f"embedding.npy shape {matrix.shape} != expected {expected_shape}.")
    if matrix.dtype != np.float32:
        raise ValueError(f"embedding.npy dtype {matrix.dtype} != float32.")
    if not np.isfinite(matrix).all():
        raise ValueError("embedding.npy contains NaN or Inf values.")
    if matrix[0].any():
        raise ValueError("PAD row (index 0) must be all zeros.")

    print(
        f"[OK] Handoff verified: shape={matrix.shape}, dtype={matrix.dtype}, "
        f"pad_norm={float(np.linalg.norm(matrix[0])):.6f}, "
        f"unk_norm={float(np.linalg.norm(matrix[1])):.6f}, "
        f"train_sha256={train_hash[:12]}..."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp01: Word2Vec window=2 vs window=5 analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare deduplicated training-only Amazon sample")
    src = p_prep.add_mutually_exclusive_group(required=True)
    src.add_argument("--train-csv", type=Path, help="Local Amazon training CSV")
    src.add_argument("--download", action="store_true", help="Download train split batches from Hugging Face")
    p_prep.add_argument("--output", type=Path, default=Path("work/exp01/data/train_sample.csv"))
    p_prep.add_argument("--size", type=int, default=5000)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--cache-dir", type=Path, default=Path("work/exp01/data/download_cache"))
    p_prep.add_argument("--exclude-csv", type=Path, nargs="*", default=[])
    p_prep.set_defaults(func=cmd_prepare)

    p_train = sub.add_parser("train", help="Train controlled window=2 and window=5 Word2Vec models")
    p_train.add_argument("--train-csv", type=Path, required=True)
    p_train.add_argument("--output-dir", type=Path, default=Path("work/exp01/outputs/formal"))
    p_train.add_argument("--algorithm", choices=["cbow", "skipgram"], default="cbow")
    p_train.add_argument("--vector-size", type=int, default=128)
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--min-count", type=int, default=2)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--plot-words", type=int, default=200)
    p_train.add_argument("--projection", choices=["pca", "tsne"], default="pca")
    p_train.add_argument("--query-file", type=Path, default=None)
    p_train.add_argument("--exclude-csv", type=Path, nargs="*", default=[])
    p_train.set_defaults(func=cmd_train)

    p_query = sub.add_parser("query", help="Query Top-N nearest neighbors or report OOV")
    p_query.add_argument("--vectors", type=Path, required=True)
    p_query.add_argument("--topn", type=int, default=5)
    p_query.add_argument("words", nargs="+")
    p_query.set_defaults(func=cmd_query)

    p_verify = sub.add_parser("verify", help="Verify Lab 2 handoff contract")
    p_verify.add_argument("--handoff", type=Path, required=True)
    p_verify.add_argument("--train-csv", type=Path, required=True)
    p_verify.set_defaults(func=cmd_verify)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return int(args.func(args))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
