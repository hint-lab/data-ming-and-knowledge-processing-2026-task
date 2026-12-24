"""实验二　python main.py 训练五轮；python main.py "Good sound but bad battery." 做双模型推理。
依赖：pip install gensim==4.4.0 numpy pandas scikit-learn matplotlib torch==2.8.0
数据来自 hint-lab 的秋季课程说明。优先指定 TRAIN_CSV 为全班统一的三列 CSV；
否则按课程的 Amazon Polarity train 批次方案取 5000 条，种子 42。
DM_WORK 可指定本机工作目录。两次实验请保持一致。
"""

import csv, json, hashlib, random, re, html, unicodedata, sys, time, os
from urllib.request import urlopen
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec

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


import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

torch.set_num_threads(3)


def initialize():
    global V, weights
    parts = datasets()
    folder = Path("lab1/window_5")
    if not (folder / "source.json").exists():
        fit([k.split() for k in parts["train"].key], 5)
    info = read(folder / "source.json")
    for key, path in [
        ("train", TRAIN),
        ("matrix", folder / "embedding.npy"),
        ("vocab", folder / "vocab.json"),
    ]:
        if digest(path) != info[key]:
            raise ValueError("交接文件不匹配，请先重跑实验一")
    V = read(folder / "vocab.json")["token_to_id"]
    weights = np.load(folder / "embedding.npy", allow_pickle=False)
    assert weights.shape == (len(V), 128) and not weights[0].any()
    return parts


def encode(s):
    return ([V.get(w, 1) for w in tokens(s)] + [0] * 100)[:100]


class TextCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(V), 128, padding_idx=0)
        self.conv = nn.ModuleList(nn.Conv2d(1, 100, (k, 128)) for k in (3, 4, 5))
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(300, 2)

    def forward(self, x, trace=False):
        z = self.emb(x).unsqueeze(1)
        # 短评论至少保留一个补齐的窗口，排除其余越界响应。
        lengths = (x != 0).sum(1)
        pools = []
        for k, layer in zip((3, 4, 5), self.conv):
            a = layer(z).relu().squeeze(-1)
            invalid = (
                torch.arange(a.size(2))[None, :]
                >= (lengths - k + 1).clamp_min(1)[:, None]
            )
            pools.append(a.masked_fill(invalid[:, None, :], -torch.inf).max(2))
        h = torch.cat([p.values for p in pools], 1)
        logits = self.fc(self.drop(h))
        if trace:
            # 解释每个通道对正负 logit 差的贡献，偏置另计。
            return (
                logits,
                h * (self.fc.weight[1] - self.fc.weight[0]),
                torch.cat([p.indices for p in pools], 1),
            )
        return logits


def load(m):
    net = TextCNN()
    net.load_state_dict(
        torch.load("lab2/" + m + ".pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


@torch.no_grad()
def predict(net, s):
    l, c, idx = net(torch.tensor([encode(s)]), True)
    ws = [w if w in V else "<UNK>" for w in tokens(s)] + ["PAD"] * 100

    def explain(j):
        start = int(idx[0, j])
        return " ".join(ws[start : start + 3 + j // 100]) + f" ({float(c[0,j]):+.3f})"

    return dict(
        p1=float(l.softmax(1)[0, 1]),
        positive=explain(int(c.argmax())),
        negative=explain(int(c.argmin())),
    )


def main():

    def data(key):
        part = parts[key]
        return torch.tensor(part.text.map(encode).tolist()), torch.tensor(
            part.label.tolist()
        )

    x, y = data("train")
    v, t = data("dev")
    history = []
    scores = []
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for m in "AB":
        torch.manual_seed(SEED)
        net = TextCNN()
        net.emb.weight.data[1] = torch.from_numpy(weights[1])
        if m == "B":
            net.emb.weight.data[2:] = torch.from_numpy(weights[2:])
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        ce = nn.CrossEntropyLoss()
        best = -1
        for epoch in range(1, 6):
            loss = 0
            net.train()
            for ix in torch.randperm(len(y)).split(64):
                opt.zero_grad()
                l = ce(net(x[ix]), y[ix])
                l.backward()
                opt.step()
                loss += l.item() * len(ix)
            net.eval()
            with torch.no_grad():
                a = net(v)
                f = f1_score(t, a.argmax(1), average="macro")
                history.append(
                    dict(
                        model=m,
                        epoch=epoch,
                        train_loss=loss / len(y),
                        dev_loss=ce(a, t).item(),
                        dev_f1=f,
                    )
                )
                print(history[-1], flush=True)
                if f > best:
                    best = f
                    torch.save(net.state_dict(), "lab2/" + m + ".pt")
        for axis, key in zip(ax, ["train_loss", "dev_loss", "dev_f1"]):
            axis.plot(
                range(1, 6),
                [r[key] for r in history if r["model"] == m],
                ".-",
                label=m,
            )
            axis.set(title=key, xlabel="Epoch")
            axis.legend()
    fig.tight_layout()
    fig.savefig("lab2/curves.png", dpi=150)
    table("lab2/history.csv", history)
    # 两组均固定最佳验证轮次后才打开测试集。
    test = parts["test"].copy()
    test["oov"] = test.text.map(lambda s: " ".join(w for w in tokens(s) if w not in V))
    test["oov_count"] = test.oov.map(lambda s: len(s.split()))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for m, axis in zip("AB", axes):
        net = load(m)
        details = pd.DataFrame([predict(net, s) for s in test.text], index=test.index)
        test = test.join(details.add_prefix(m + "_"))
        pred = (details.p1 > 0.5).astype(int)
        test[m] = pred
        mat = confusion_matrix(test.label, pred, labels=[0, 1])
        axis.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())
        axis.set(
            title=m, xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True"
        )
        for (i, j), n in np.ndenumerate(mat):
            axis.text(
                j,
                i,
                str(n),
                ha="center",
                color="white" if n > mat.max() / 2 else "black",
                fontsize=16,
            )
        scores.append(
            dict(
                model=m,
                epoch=max(
                    (r for r in history if r["model"] == m), key=lambda r: r["dev_f1"]
                )["epoch"],
                accuracy=accuracy_score(test.label, pred),
                macro_f1=f1_score(test.label, pred, average="macro"),
                matrix=mat.tolist(),
            )
        )
    fig.tight_layout()
    fig.savefig("lab2/matrix.png", dpi=150)
    table("lab2/test.csv", test.reset_index(names="id"))
    table("lab2/metrics.csv", scores)
    save(
        "lab2/metrics.json",
        dict(
            results=scores,
            train=digest(TRAIN),
            dev=digest("data/dev.csv"),
            test=digest("data/test.csv"),
            split_sizes={k: len(v) for k, v in parts.items()},
            handoff=read("lab1/window_5/source.json"),
            seed=SEED,
        ),
    )
    table(
        "lab2/errors.csv",
        test[(test.A != test.label) | (test.B != test.label)].reset_index(names="id"),
    )
    print(scores)


if __name__ == "__main__":
    parts = initialize()
    if len(sys.argv) == 1:
        main()
    else:
        if not Path("lab2/metrics.json").exists():
            sys.exit("请先执行 python main.py 完成两组训练。")
        if read("lab2/metrics.json")["handoff"] != read("lab1/window_5/source.json"):
            sys.exit("词表或向量已变化，请先重新训练实验二。")
        for m in "AB":
            print(m, predict(load(m), " ".join(sys.argv[1:])))
