"""实验一　python main.py 训练，python main.py good bad 查词。
依赖：pip install gensim==4.4.0 numpy pandas scikit-learn matplotlib
数据来自 hint-lab 的秋季课程说明。优先指定 TRAIN_CSV 为全班统一的三列 CSV；
否则按课程的 Amazon Polarity train 批次方案取 5000 条，种子 42。
DM_WORK 可指定本机工作目录。两次实验请保持一致。
"""

import csv, json, hashlib, random, re, html, unicodedata, sys, time, os
from urllib.request import urlopen
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec, KeyedVectors
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.decomposition import PCA

SEED = 42
# 在个人目录交接，不把运行结果写进公开仓库。
ROOT = Path(os.getenv("DM_WORK", Path.home() / ".shu_dm_2026")).resolve()
TRAIN = (
    Path(os.environ["TRAIN_CSV"]).resolve()
    if os.getenv("TRAIN_CSV")
    else ROOT / "data/train_sample.csv"
)
for sub in ("data", "cache", "lab1", "lab2"):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
COURSE = "https://raw.githubusercontent.com/hint-lab/data-mining-and-knowledge-processing/d671f4e87322008b02f3e8d98c4c783f010b0c01/"
DIGESTS = {
    "dev": "713ea0e1fda16c98d2b858c7c6c1ff4a8bac7b3f6dab5ce51e444ecdbd91ceb4",
    "test": "415668c885236c3c445fd9d80e9a7685a8fff9a6129f76e2bab5a011175338b9",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def fetch(url):
    for i in range(5):
        try:
            with urlopen(url, timeout=55) as r:
                return r.read()
        except OSError as e:
            if i == 4:
                raise
            time.sleep(25 if getattr(e, "code", 0) == 429 else 2**i)


def tokens(text):
    # 遵照秋季仓库的分词规则，保留否定、缩写和数字。
    s = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", re.sub("<[^>]*>", " ", s).lower())


def parse(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if n == 1 and row[0].strip().lower() in ("label", "polarity"):
                continue
            label, title, body = (s.strip() for s in row)
            text = title + " " + body
            key = " ".join(tokens(text))
            if label not in ("1", "2") or not key:
                raise ValueError((path, n))
            rows.append((n, text, int(label) - 1, key))
    return pd.DataFrame(rows, columns=["id", "text", "label", "key"]).set_index("id")


def sample(excluded):
    # 复现课堂的随机连续批次，按 offset 顺序写入，绝不从测试集补样。
    rng = random.Random(SEED)
    selected = []
    seen = set(excluded)
    for _ in range(260):
        off = rng.randrange(3600000 - 99)
        cache = Path(f"cache/{off}.json")
        if not cache.exists():
            url = f"https://datasets-server.huggingface.co/rows?dataset=fancyzhx%2Famazon_polarity&config=amazon_polarity&split=train&offset={off}&length=100"
            data = json.loads(fetch(url))
            save(cache, data)
        data = read(cache)
        if data["num_rows_total"] != 3600000 or len(data["rows"]) != 100:
            raise ValueError("数据源版本变化，请指定 TRAIN_CSV")
        for item in data["rows"]:
            r = item["row"]
            if item.get("truncated_cells") or r["label"] not in (0, 1):
                raise ValueError("批次截断或标签异常")
            a, b = r["title"] or "", r["content"] or ""
            key = " ".join(tokens(a + " " + b))
            if not key or key in seen:
                continue
            selected.append([r["label"] + 1, a, b])
            seen.add(key)
            if len(selected) == 5000:
                with TRAIN.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["label", "title", "text"])
                    writer.writerows(selected)
                return
    raise ValueError("未取得足够训练样本")


def datasets():
    parts = {}
    for name, sha in DIGESTS.items():
        path = Path("data") / (name + ".csv")
        if not path.exists():
            path.write_bytes(
                fetch(
                    COURSE
                    + "2025-spring/exp02-sentiment-classificationn/dataset/"
                    + path.name
                )
            )
        if digest(path) != sha:
            raise ValueError(f"{name} 文件校验失败")
        parts[name] = parse(path)
    exclude = set(parts["dev"].key) | set(parts["test"].key)
    if not TRAIN.exists():
        if os.getenv("TRAIN_CSV"):
            raise FileNotFoundError(TRAIN)
        sample(exclude)
    tr = parse(TRAIN)
    if tr.key.duplicated().any() or exclude.intersection(tr.key):
        raise ValueError("训练文本重复或与留出集重叠")
    if (
        not os.getenv("TRAIN_CSV")
        and digest(TRAIN)
        != "3cdccbbb10da586d993203812e9bf3eaba283ead195ed09630f506edf6ca1424"
    ):
        raise ValueError("训练集与实测样本版本不一致，确认后可用 TRAIN_CSV 显式传入")
    parts["train"] = tr
    parts["dev"] = parts["dev"][~parts["dev"].key.isin(parts["test"].key)]
    print(ROOT, "训练、开发、测试", len(tr), len(parts["dev"]), len(parts["test"]))
    return parts


class Track(CallbackAny2Vec):
    def __init__(self):
        self.last = 0
        self.loss = []

    def on_epoch_end(self, model):
        current = model.get_latest_training_loss()
        self.loss.append(current - self.last)
        self.last = current


def fit(corpus, w):
    track = Track()
    start = time.perf_counter()
    model = Word2Vec(
        sentences=corpus,
        sg=0,
        vector_size=128,
        epochs=10,
        window=w,
        min_count=2,
        seed=SEED,
        workers=1,
        shrink_windows=False,
        sample=1e-3,
        negative=5,
        compute_loss=True,
        callbacks=[track],
    )
    elapsed = time.perf_counter() - start
    folder = Path(f"lab1/window_{w}")
    folder.mkdir(exist_ok=True)
    kv = model.wv
    model.save(str(folder / "word2vec.model"))
    kv.save(str(folder / "vectors.kv"))
    words = ["<PAD>", "<UNK>"] + kv.index_to_key
    matrix = np.zeros((len(words), 128), dtype="float32")
    matrix[1] = np.random.default_rng(SEED).normal(0, 0.02, 128)
    matrix[2:] = kv.vectors
    np.save(folder / "embedding.npy", matrix)
    save(
        folder / "vocab.json",
        dict(
            token_to_id={word: i for i, word in enumerate(words)},
            id_to_token=words,
            pad_id=0,
            unk_id=1,
            vector_size=128,
        ),
    )
    save(
        folder / "preprocessing.json",
        dict(
            lowercase=True,
            unicode="NFKC",
            keep_stopwords=True,
            fields=["title", "text"],
        ),
    )
    save(
        folder / "source.json",
        dict(
            train=digest(TRAIN),
            matrix=digest(folder / "embedding.npy"),
            vocab=digest(folder / "vocab.json"),
            seed=SEED,
        ),
    )
    return kv, elapsed, track.loss


PAIRS = ["good-great", "good-bad", "phone-battery", "expensive-cheap", "screen-battery"]
QUERIES = "good bad great phone battery screen price quality easy poor".split()


def main():
    tr = datasets()["train"]
    corpus = [k.split() for k in tr.key]
    counts = Counter(w for row in corpus for w in row)
    stats = []
    pairs = []
    near = []
    epochs = []
    for w in (2, 5):
        kv, sec, loss = fit(corpus, w)
        stats.append(
            dict(
                window=w,
                seconds=sec,
                vocab=len(kv),
                tokens=counts.total(),
                effective=sum(counts[x] for x in kv.index_to_key),
            )
        )
        epochs.extend(dict(window=w, epoch=i + 1, loss=v) for i, v in enumerate(loss))
        for pair in PAIRS:
            x, y = pair.split("-")
            pairs.append(
                dict(
                    window=w,
                    pair=pair,
                    cos=float(kv.similarity(x, y)) if x in kv and y in kv else "OOV",
                )
            )
        for x in QUERIES:
            values = kv.most_similar(x, topn=5) if x in kv else [("OOV", None)]
            near.extend(
                dict(window=w, query=x, rank=i, word=y, cos=c)
                for i, (y, c) in enumerate(values, 1)
            )
        # 按相同顺序选取高频词，每组单独拟合，坐标不作跨图比较。
        words = [x for x, n in counts.most_common() if x in kv][:200]
        xy = PCA(n_components=2, svd_solver="full").fit_transform(kv[words])
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(*xy.T, alpha=0.6)
        for x, p in zip(words[:30], xy[:30]):
            ax.annotate(x, p, fontsize=8)
        ax.set(title=f"Word2Vec / window {w}", xlabel="PC1", ylabel="PC2")
        folder = Path(f"lab1/window_{w}")
        fig.savefig(folder / "pca.png", dpi=160)
        plt.close(fig)
        table(
            folder / "projection.csv",
            [dict(word=x, x=a, y=b) for x, (a, b) in zip(words, xy)],
        )
    for name, records in [
        ("training", epochs),
        ("comparison", stats),
        ("pairs", pairs),
        ("neighbors", near),
    ]:
        table("lab1/" + name + ".csv", records)
        print(pd.DataFrame(records).to_string(index=False))
    save(
        "lab1/run_manifest.json",
        dict(
            train_sha256=digest(TRAIN),
            rows=len(tr),
            labels=tr.label.value_counts().to_dict(),
            holdout=DIGESTS,
            method="CBOW",
            seed=SEED,
            epochs=10,
            min_count=2,
            vector_size=128,
        ),
    )
    # 保存查询词左右两个词的实际语境，便于解释反义词或主题词为何接近。
    save(
        "lab1/contexts.json",
        {
            x: Counter(
                " ".join(row[max(0, i - 2) : i] + ["_"] + row[i + 1 : i + 3])
                for row in corpus
                for i, t in enumerate(row)
                if t == x
            ).most_common(15)
            for x in QUERIES
        },
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        for w in (2, 5):
            kv = KeyedVectors.load(f"lab1/window_{w}/vectors.kv")
            for x in sys.argv[1:]:
                print(
                    w,
                    x,
                    kv.most_similar(x.lower(), topn=5) if x.lower() in kv else "OOV",
                )
