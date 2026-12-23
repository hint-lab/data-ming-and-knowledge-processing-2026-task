"""实验 1 · 词向量表示与相似度分析

对应 PPT《01-词向量表示与相似度分析》的四步：
    步骤 1 语料准备 → 步骤 2 受控训练 → 步骤 3 相似度实测 → 步骤 4 降维观察与成果交接
唯一受控变量是滑动窗口 window ∈ {2, 5}，其余超参数全部锁死。

用法一（已有训练 CSV，推荐；教师发的固定子集或自己抽的样本都行）：
    python main.py --train-csv data/train_sample.csv --output-dir outputs/formal \
        --exclude-csv path/to/dev.csv path/to/test.csv

用法二（没有 CSV，自己从 HuggingFace 的 Amazon Polarity 训练分片构建固定子集）：
    python main.py --download --size 20000 --seed 2026 --train-csv data/train_sample.csv \
        --output-dir outputs/formal --exclude-csv path/to/dev.csv path/to/test.csv

产物（outputs/<run>/）：
    comparison.csv          两组窗口的词表规模 / 耗时 / 训练损失
    word_pairs.csv          5 组词对的实测余弦相似度（缺词记 oov，不伪造数值）
    neighbors.csv           10 个查询词在两组模型中的 Top-5 近邻
    training.log            gensim 训练日志
    run_manifest.json       输入 SHA256、全部参数、版本、划分核对、完成状态
    window_2/ window_5/     模型、向量、词表、PCA / t-SNE 投影与图片
    summary.md              结果速览（表格由本次真实运行生成，不写死数值）
    window_5/embedding.npy + vocab.json + preprocessing.json   交给实验 2 的交接文件
"""
import argparse
import csv
import hashlib
import html
import io
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# ============================================================================
# 0. 预处理约定（实验 1 与实验 2 共用，导出到 preprocessing.json）
#    幻灯片要求：统一小写、去标点、去基础停用词；
#    同时显式保留否定词，否则下游情感分类会丢掉 “not good / never worked” 这类关键信号。
# ============================================================================
NEGATIONS = {"not", "no", "nor", "never", "none", "nothing", "cannot", "neither"}

BASIC_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "so", "than", "then", "too",
    "of", "to", "in", "on", "at", "by", "for", "with", "about", "into", "over",
    "from", "up", "down", "out", "as", "is", "are", "was", "were", "be", "been",
    "am", "do", "does", "did", "has", "have", "had", "will", "would", "can",
    "could", "should", "may", "might", "must", "i", "me", "my", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "this", "that", "these", "those", "there", "here", "what", "which",
    "who", "when", "where", "how", "all", "any", "some", "just", "very",
} - NEGATIONS

PREPROCESSING = {
    "version": 1,
    "language": "English",
    "unicode": "NFKC",
    "lowercase": True,
    "html_unescape": True,
    "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+",
    "remove_stopwords": True,
    "stopwords_kept": sorted(NEGATIONS),
    "stopword_list_size": len(BASIC_STOPWORDS),
    "combine": "title + space + text",
}

# 受控对照：只有 window 变，其余全部锁死（与课程参考实现保持一致的默认值）
FIXED_PARAMETERS = {
    "workers": 1, "shrink_windows": False, "alpha": 0.025, "min_alpha": 0.0001,
    "negative": 5, "hs": 0, "sample": 1e-3, "sg": 0,
}

# PPT 指定的 3 组词对 + 2 组自选词对（反义/近义，便于做异常分析）
WORD_PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"),
              ("cheap", "expensive"), ("love", "hate")]

# 默认查询词：前 5 个来自 PPT 指定方向，后 5 个为自选（含功能词与领域词，便于观察窗口效应）
DEFAULT_QUERIES = ["good", "bad", "phone", "battery", "price",
                   "great", "cheap", "sound", "read", "not"]

# ============================================================================
# 可选数据构建：直接从 Amazon Polarity 的 parquet 训练分片按行组 Range 读取
# 只取 train 划分，绝不下载 test；读到的每个行组会写盘缓存，断网可续传。
# ============================================================================
SAMPLE_REPO = "fancyzhx/amazon_polarity"
SAMPLE_ENDPOINT = "https://huggingface.co"
SAMPLE_SHARDS = [f"amazon_polarity/train-0000{i}-of-00004.parquet" for i in range(4)]
GROUPS_PER_SHARD = 900          # 每个分片 900 个行组，每行组 1000 行
ROWS_PER_GROUP = 1000

READAHEAD = 256 * 1024          # 顺序读时多取一点，减少请求次数
MAX_READ = 8 << 20              # 单次 read() 上限：超过说明调用方想整文件读，直接报错而不是卡死


class HTTPRangeFile(io.RawIOBase):
    """极简 HTTP Range 随机读文件对象，给 pyarrow 读 parquet 用。

    直接下载一个分片要 260MB，而实验只需要几千条评论；这里按 pyarrow 请求的字节区间
    拉取 footer 与目标行组，几十 MB 就能拿到足够样本。
    """

    def __init__(self, url, user_agent="course-lab1/1.0", timeout=90):
        super().__init__()
        self.url = url
        self.user_agent = user_agent
        self.timeout = timeout
        self.pos = 0
        self._start = 0
        self._buf = b""
        self._size = None

    @property
    def size(self):
        if self._size is None:
            self._size = self._fetch_size()
        return self._size

    def _request(self, start, end):
        """带重试的 Range 请求：HuggingFace 偶发 502/超时，退避后重试。"""
        req = urllib.request.Request(self.url, headers={
            "User-Agent": self.user_agent, "Range": f"bytes={start}-{end}"})
        last_error = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    return response.read()
            except (urllib.error.URLError, OSError) as error:
                last_error = error
                time.sleep(2 ** attempt)
        raise OSError(f"Range request {start}-{end} failed: {last_error}")

    def _fetch_size(self):
        req = urllib.request.Request(self.url, headers={"User-Agent": self.user_agent,
                                                        "Range": "bytes=0-0"})
        content_range = ""
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    content_range = response.headers.get("Content-Range", "")
                break
            except (urllib.error.URLError, OSError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if "/" not in content_range:
            raise OSError(f"Cannot determine size from Content-Range: {content_range!r}")
        return int(content_range.rsplit("/", 1)[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        remaining = self.size - self.pos
        if n is None or n < 0:
            n = remaining
        if n > MAX_READ:
            raise OSError(f"Refusing to read {n} bytes at once (limit {MAX_READ})")
        if n == 0 or remaining <= 0:
            return b""
        n = min(n, remaining)
        start, end = self.pos, self.pos + n
        if self._start <= start and end <= self._start + len(self._buf):
            offset = start - self._start
            data = self._buf[offset:offset + n]
        else:
            length = min(max(n, READAHEAD), self.size - start)
            data = self._fetch(start, length)
            self._buf, self._start = data, start
            data = data[:n]
        self.pos += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def _fetch(self, start, length):
        return self._request(start, min(start + length, self.size) - 1)


class ShardReader:
    """一个 parquet 分片只打开一次（footer 只读一次），行组结果按需落盘缓存。"""

    def __init__(self, shard, cache_dir):
        self.shard = shard
        self.cache_dir = Path(cache_dir)
        self._file = None
        self._parquet = None

    def _open(self):
        if self._parquet is None:
            import pyarrow.parquet as pq
            self._file = HTTPRangeFile(
                f"{SAMPLE_ENDPOINT}/datasets/{SAMPLE_REPO}/resolve/main/{self.shard}")
            self._parquet = pq.ParquetFile(self._file)
        return self._parquet

    def row_group(self, group):
        path = self.cache_dir / f"{Path(self.shard).stem}-rg{group:04d}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        started = time.time()
        table = self._open().read_row_group(group, columns=["label", "title", "content"])
        payload = table.to_pylist()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        write_json(temporary, payload)
        temporary.replace(path)
        print(f"  {Path(self.shard).stem}/rg{group:04d}: {len(payload)} rows "
              f"({time.time() - started:.1f}s)", flush=True)
        return payload

    def close(self):
        if self._file is not None:
            self._file.close()


def build_training_sample(args):
    """从 train 划分随机取行组，去重并排除 dev/test 文本，写出固定训练子集。"""
    excluded = exclusion_keys(args.exclude_csv)
    readers = {shard: ShardReader(shard, args.cache_dir) for shard in SAMPLE_SHARDS}
    rng = random.Random(args.seed)
    selected, keys, used, failed = [], set(), set(), []
    budget = max(20, args.size // ROWS_PER_GROUP * 8 + 8)
    attempts, started_at = 0, time.time()
    print(f"dev/test texts to exclude: {len(excluded)}", flush=True)
    try:
        while len(selected) < args.size and attempts < budget:
            if time.time() - started_at > args.max_download_seconds:
                raise ValueError("Download budget exhausted; rerun to reuse the row-group cache")
            attempts += 1
            shard = SAMPLE_SHARDS[rng.randrange(len(SAMPLE_SHARDS))]
            group = rng.randrange(GROUPS_PER_SHARD)
            if (shard, group) in used:
                continue
            used.add((shard, group))
            try:
                payload = readers[shard].row_group(group)
            except OSError as error:  # 网络抖动：跳过该行组，不毁掉整轮取数
                failed.append({"shard": Path(shard).name, "group": group, "error": str(error)})
                print(f"  skip {Path(shard).stem}/rg{group:04d}: {error}", flush=True)
                continue
            for item in payload:
                if item["label"] not in (0, 1):
                    raise ValueError("Unexpected label encoding (expect 0/1)")
                review = Review(item["label"] + 1, item["title"] or "", item["content"] or "")
                key = review.key()
                if not review.tokens() or key in excluded or key in keys:
                    continue
                keys.add(key)
                selected.append(review)
                if len(selected) == args.size:
                    break
            print(f"  collected {len(selected)}/{args.size}", flush=True)
    finally:
        for reader in readers.values():
            reader.close()
    if len(selected) < args.size:
        raise ValueError(f"Only {len(selected)} eligible unique rows from {len(used)} row groups "
                         f"({len(failed)} failed); rerun to reuse the cache")
    rng.shuffle(selected)  # 打乱后写入，行序不携带抽样批次信息
    args.train_csv.parent.mkdir(parents=True, exist_ok=True)
    write_reviews(args.train_csv, selected)
    write_json(args.train_csv.with_suffix(".manifest.json"), {
        "dataset": SAMPLE_REPO, "split": "train", "endpoint": SAMPLE_ENDPOINT,
        "sampling": "random parquet row groups (1000 rows each), deduplicated, dev/test excluded",
        "seed": args.seed, "rows": len(selected), "row_groups_read": len(used),
        "failed_groups": failed, "labels": dict(Counter(r.label for r in selected)),
        "csv_sha256": sha256(args.train_csv), "label_encoding": {"1": "negative", "2": "positive"},
        "excluded": [{"name": p.name, "sha256": sha256(p)} for p in args.exclude_csv],
    })
    print(f"Saved {len(selected)} rows to {args.train_csv}", flush=True)


# ============================================================================
# 1. 数据 IO 与预处理
# ============================================================================
def tokenize(text):
    """NFKC → 反转义 → 去 HTML 标签 → 小写 → 正则切词 → 去停用词（保留否定词）。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    tokens = re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())
    return [t for t in tokens if t not in BASIC_STOPWORDS]


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV：1=负面, 2=正面（实验 2 会映射成 0/1）
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        # 只按“模型可见文本”去重，与标签无关，避免同一条评论因标签不同重复入样
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
    """读取无表头 Amazon CSV 或带 label/polarity,title,text/content 表头三列 CSV。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            fields = [s.strip().lower() for s in row]
            if first and fields in (["label", "title", "text"], ["polarity", "title", "text"],
                                    ["label", "title", "content"]):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
            yield review


def write_reviews(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "title", "text"])
        writer.writerows((r.label, r.title, r.text) for r in rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exclusion_keys(paths):
    return {row.key() for path in paths for row in read_reviews(path)}


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


# ============================================================================
# 2. 步骤 1 · 语料准备（清洗、分词、词表构建、数据隔离）
# ============================================================================
def load_corpus(path, exclude_csv, min_count):
    require_training_file(path)
    rows = list(read_reviews(path))
    if not rows:
        raise ValueError("Training CSV is empty")
    keys = [row.key() for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate training texts found; rebuild the sample or deduplicate first")
    excluded = exclusion_keys(exclude_csv)
    overlap = len(set(keys) & excluded)
    if overlap:
        raise ValueError(f"{overlap} training texts also occur in development/test files")
    corpus = [row.tokens() for row in rows]
    counts = Counter(word for sentence in corpus for word in sentence)
    retained = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    return rows, corpus, counts, retained, overlap


# ============================================================================
# 3. 步骤 2 · 受控训练（唯一变量 window）
# ============================================================================
def train_window(corpus, window, args, output_dir):
    from gensim.models import Word2Vec

    folder = output_dir / f"window_{window}"
    folder.mkdir()
    started = time.perf_counter()
    model = Word2Vec(vector_size=args.vector_size, window=window, min_count=args.min_count,
                     seed=args.seed, **FIXED_PARAMETERS)
    model.build_vocab(corpus)
    model.train(corpus, total_examples=model.corpus_count, epochs=args.epochs, compute_loss=True)
    seconds = time.perf_counter() - started
    loss = model.get_latest_training_loss()
    model.save(str(folder / "word2vec.model"))
    model.wv.save(str(folder / "vectors.kv"))
    logging.info("window=%d vocab=%d seconds=%.3f loss=%.1f", window, len(model.wv), seconds, loss)
    print(f"window={window}: {len(model.wv)} words, {seconds:.2f}s, loss={loss:.1f}", flush=True)
    return model, {"window": window, "algorithm": args.algorithm, "vector_size": args.vector_size,
                   "epochs": args.epochs, "min_count": args.min_count, "seed": args.seed,
                   "vocab_size": len(model.wv), "corpus_sentences": len(corpus),
                   "train_seconds": round(seconds, 4), "training_loss": loss}


# ============================================================================
# 4. 步骤 3 · 相似度实测与 Top-5 近邻（缺词如实记 oov）
# ============================================================================
def measure_pairs(models):
    rows = []
    for window, model in models.items():
        for left, right in WORD_PAIRS:
            ok = left in model.wv and right in model.wv
            rows.append({"window": window, "word1": left, "word2": right,
                         "similarity": round(float(model.wv.similarity(left, right)), 4) if ok else "",
                         "status": "ok" if ok else "oov"})
    return rows


def measure_neighbors(models, queries):
    rows = []
    for window, model in models.items():
        for word in queries:
            if word not in model.wv:
                rows.append({"window": window, "query": word, "rank": "", "neighbor": "",
                             "similarity": "", "status": "oov"})
                continue
            for rank, (near, score) in enumerate(model.wv.most_similar(word, topn=5), 1):
                rows.append({"window": window, "query": word, "rank": rank, "neighbor": near,
                             "similarity": round(float(score), 4), "status": "ok"})
    return rows


# ============================================================================
# 5. 步骤 4 · 降维观察与成果交接
# ============================================================================
def project_vectors(model, words, method, seed, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = model.wv[words]
    if method == "pca":
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, svd_solver="full").fit_transform(x)
    else:
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, perplexity=min(30, max(1, (len(words) - 1) / 3)),
                  random_state=seed, init="pca", learning_rate="auto").fit_transform(x)
    write_table(folder / "projection.csv", ["word", "x", "y"],
                [{"word": w, "x": float(v[0]), "y": float(v[1])} for w, v in zip(words, xy)])
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(xy[:, 0], xy[:, 1], s=20, alpha=0.65, color="#285887")
    for word, (xx, yy) in zip(words[:30], xy[:30]):
        ax.annotate(word, (xx, yy), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_title(f"{method.upper()} | window={model.window} | {len(words)} words (first 30 labelled)")
    ax.set_xlabel("Projection axis 1")
    ax.set_ylabel("Projection axis 2")
    ax.text(0, -0.12, "Exploratory projection only; separately fitted maps are not aligned.",
            transform=ax.transAxes, fontsize=9)
    fig.savefig(folder / f"{method}.png", dpi=160)
    plt.close(fig)


def export_handoff(model, folder, seed):
    """导出实验 2 直接可加载的 embedding.npy + vocab.json + preprocessing.json。"""
    import numpy as np

    words = ["<PAD>", "<UNK>"] + model.wv.index_to_key
    matrix = np.zeros((len(words), model.vector_size), dtype=np.float32)
    matrix[1] = np.random.default_rng(seed).normal(0, 0.05, model.vector_size)  # UNK 固定随机向量
    matrix[2:] = model.wv.vectors
    np.save(folder / "embedding.npy", matrix, allow_pickle=False)
    write_json(folder / "vocab.json", {
        "pad_id": 0, "unk_id": 1, "id_to_token": words,
        "token_to_id": {word: i for i, word in enumerate(words)},
        "vector_size": model.vector_size})
    write_json(folder / "preprocessing.json", PREPROCESSING)


# ============================================================================
# 6. 主流程
# ============================================================================
def experiment(args):
    import gensim
    import numpy as np

    rows, corpus, counts, retained, overlap = load_corpus(args.train_csv, args.exclude_csv, args.min_count)
    if len(retained) < 3:
        raise ValueError("Need at least 3 retained words; increase data or reduce --min-count")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.output_dir / "training.log", level=logging.INFO,
                        format="%(asctime)s %(message)s", force=True)

    token_total = sum(len(sentence) for sentence in corpus)
    print(f"rows={len(rows)} tokens={token_total} vocab(min_count={args.min_count})={len(retained)}", flush=True)

    queries = DEFAULT_QUERIES
    if args.query_file:
        queries = [w.strip().lower() for w in args.query_file.read_text(encoding="utf-8").splitlines()
                   if w.strip()]
    plot_words = retained[:args.plot_words]

    manifest_path = args.output_dir / "run_manifest.json"
    write_json(manifest_path, {
        "status": "running",
        "lab": "exp01-word2vec",
        "training_name": args.train_csv.name,
        "training_sha256": sha256(args.train_csv),
        "rows": len(rows),
        "labels": dict(Counter(row.label for row in rows)),
        "token_count": token_total,
        "raw_vocab_size": len(counts),
        "vocab_after_min_count": len(retained),
        "min_count": args.min_count,
        "preprocessing": PREPROCESSING,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                   if k != "exclude_csv"},
        "exclusion_files": [{"name": p.name, "sha256": sha256(p)} for p in args.exclude_csv],
        "overlap_count": overlap,
        "python": platform.python_version(), "gensim": gensim.__version__, "numpy": np.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": {name: _version(name) for name in
                     ["gensim", "numpy", "scipy", "matplotlib", "scikit-learn", "pyarrow"]},
        "fixed_parameters": FIXED_PARAMETERS,
        "controlled_variable": "window in {2, 5}",
        "label_encoding": {"1": "negative", "2": "positive"},
        "handoff": "window_5/embedding.npy + vocab.json + preprocessing.json",
    })

    models, results = {}, []
    for window in (2, 5):
        model, summary = train_window(corpus, window, args, args.output_dir)
        models[window] = model
        results.append(summary)
        export_handoff(model, args.output_dir / f"window_{window}", args.seed)
        for method in (["pca", "tsne"] if args.projection == "both" else [args.projection]):
            project_vectors(model, plot_words, method, args.seed, args.output_dir / f"window_{window}")

    pairs = measure_pairs(models)
    neighbors = measure_neighbors(models, queries)
    write_table(args.output_dir / "comparison.csv", list(results[0]), results)
    write_table(args.output_dir / "word_pairs.csv", list(pairs[0]), pairs)
    write_table(args.output_dir / "neighbors.csv", list(neighbors[0]), neighbors)
    write_json(args.output_dir / "query_words.json", queries)
    write_json(args.output_dir / "word_pairs.json", [list(p) for p in WORD_PAIRS])
    _write_summary(args.output_dir, results, pairs, neighbors, token_total, rows, retained)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    print(f"Complete. Results and the lab-2 handoff are in {args.output_dir}")


def _version(package):
    import importlib.metadata
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _write_summary(folder, results, pairs, neighbors, token_total, rows, retained):
    lines = ["# 实验 1 结果速览（自动生成，数值来自本次运行）", "",
             f"- 训练评论数：{len(rows)}",
             f"- 有效 Token 总数：{token_total:,}",
             f"- min_count 后词表规模：{len(retained):,}", "",
             "## 受控对照", "",
             "| window | 词表 | 维度 | 轮数 | 训练耗时(s) | 训练损失 |",
             "|---|---|---|---|---|---|"]
    for row in results:
        lines.append(f"| {row['window']} | {row['vocab_size']} | {row['vector_size']} | "
                     f"{row['epochs']} | {row['train_seconds']} | {row['training_loss']:.1f} |")
    lines += ["", "## 5 组词对余弦相似度", "", "| 词对 | window=2 | window=5 |", "|---|---|---|"]
    by_pair = {}
    for row in pairs:
        by_pair.setdefault((row["word1"], row["word2"]), {})[row["window"]] = row["similarity"] or "oov"
    for (left, right), values in by_pair.items():
        lines.append(f"| {left}–{right} | {values.get(2)} | {values.get(5)} |")
    lines += ["", "## Top-5 近邻", ""]
    by_query = {}
    for row in neighbors:
        by_query.setdefault(row["query"], {}).setdefault(row["window"], []).append(
            row["neighbor"] or "oov")
    for query, windows in by_query.items():
        lines.append(f"- **{query}**")
        for window in (2, 5):
            lines.append(f"  - window={window}: {', '.join(windows.get(window, []))}")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-csv", type=Path,
                        help="训练用三列 CSV；--download 时作为输出路径（默认 data/train_sample.csv）")
    parser.add_argument("--download", action="store_true",
                        help="从 HuggingFace 的 Amazon Polarity train 分片构建固定训练子集（需要 pyarrow）")
    parser.add_argument("--size", type=int, default=20000, help="--download 时抽取的评论条数")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/row_group_cache"),
                        help="--download 的行组缓存目录（可续传）")
    parser.add_argument("--max-download-seconds", type=float, default=3600,
                        help="--download 的墙钟上限，超时后保留缓存等下次重跑")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run1"))
    parser.add_argument("--algorithm", choices=["cbow", "skipgram"], default="cbow")
    parser.add_argument("--vector-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子；同时用于 --download 抽样与模型初始化（可复现）")
    parser.add_argument("--plot-words", type=int, default=200)
    parser.add_argument("--projection", choices=["pca", "tsne", "both"], default="pca")
    parser.add_argument("--query-file", type=Path, help="每行一个英文查询词，覆盖默认 10 词")
    parser.add_argument("--exclude-csv", type=Path, nargs="*", default=[],
                        help="开发集/测试集 CSV，只用于排除重叠文本，绝不参与训练")
    args = parser.parse_args()

    if args.vector_size < 2 or args.epochs < 1 or args.min_count < 1 or args.plot_words < 3:
        parser.error("Invalid dimension, epochs, min-count, or plot-words")
    if not 0 <= args.seed <= 2 ** 32 - 1:
        parser.error("seed must be in [0, 2**32-1]")
    if not args.download and not args.train_csv:
        parser.error("Provide --train-csv, or use --download to build the training sample")
    if args.download and args.size < 1:
        parser.error("--size must be positive")

    # gensim 的初始化还依赖进程级字符串哈希，必须固定 PYTHONHASHSEED 才能复现
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.seed), PYTHONIOENCODING="utf-8")
        return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env)

    try:
        if args.download:
            args.train_csv = args.train_csv or Path("data/train_sample.csv")
            if args.train_csv.exists():
                print(f"{args.train_csv} already exists; reuse it instead of downloading again", flush=True)
            else:
                build_training_sample(args)
        experiment(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
