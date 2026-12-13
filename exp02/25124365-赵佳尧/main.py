# -*- coding: utf-8 -*-
"""实验2 核心代码：TextCNN 情感分类，对比随机初始化与 Word2Vec 初始化。

用法：
    python main.py train --train-csv data/train_sample.csv \
        --dev-csv dev.csv --test-csv test.csv --handoff <实验1 的 window_5 目录> \
        --output-dir outputs/run --epochs 10
    python main.py predict --output-dir outputs/run "Not bad at all."

两组唯一差别是词嵌入初始值（A 随机 / B 用实验1 的 Word2Vec），
其余权重初始化、训练顺序、种子、轮数预算完全相同；两组都继续训练词嵌入。
本文件自包含，只依赖 torch / numpy。
"""
import argparse
import csv
import hashlib
import html
import json
import platform
import random
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- 预处理契约
# 必须与实验1 完全一致，否则词表 id 会错位
PREPROCESSING = {
    "version": 1, "language": "English", "unicode": "NFKC",
    "lowercase": True, "html_unescape": True, "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
    "combine": "title + space + text",
}

MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
NUM_FILTERS = 100
LABELS = ("negative", "positive")


def tokenize(text):
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u2019", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    label: int          # 1 = 负面, 2 = 正面
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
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
                raise ValueError(f"{path}: 第 {reader.line_num} 行格式错误，应为 label(1/2),title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: 第 {reader.line_num} 行没有有效英文文本")
            yield review


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- 数据与词表
def load_splits(train_file, dev_file, test_file):
    train = list(read_reviews(train_file))
    dev = list(read_reviews(dev_file))
    test = list(read_reviews(test_file))
    train_keys = {r.key() for r in train}
    test_keys = {r.key() for r in test}
    if train_keys & ({r.key() for r in dev} | test_keys):
        raise ValueError("训练集与评估集重叠，请先用 --exclude-csv 在实验1 中排除 dev/test")
    # dev 与 test 可能各有重复样本，保留 test，从 dev 中剔除
    clean_dev = [r for r in dev if r.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {r.label for r in rows} != {1, 2}:
            raise ValueError(f"{name} 必须同时包含标签 1 和 2")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def load_handoff(folder, train_file):
    """读取实验1 的交接物，并校验它确实由同一份训练集训练而来。"""
    import numpy as np
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))
    if preprocessing != PREPROCESSING:
        raise ValueError("preprocessing.json 与本次预处理契约不一致")
    if manifest.get("training_sha256") != sha256_file(train_file):
        raise ValueError("词向量不是用这份训练集训练的（sha256 不匹配）")
    ids, tokens = vocab["token_to_id"], vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("词表映射不符合预期（pad=0, unk=1）")
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (matrix.shape != (len(tokens), vocab["vector_size"])
            or not np.isfinite(matrix).all() or matrix[0].any()):
        raise ValueError("embedding.npy 形状或内容非法")
    return vocab, matrix


def encode(tokens, vocab):
    ids = [vocab["token_to_id"].get(t, 1) for t in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def make_dataset(rows, vocab):
    import torch
    from torch.utils.data import TensorDataset
    ids = torch.tensor([encode(r.tokens(), vocab) for r in rows], dtype=torch.long)
    labels = torch.tensor([r.label - 1 for r in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


# ---------------------------------------------------------------- 模型
def build_model(vocab_size, embedding_size):
    import torch
    from torch import nn

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
            self.convolutions = nn.ModuleList(
                nn.Conv2d(1, NUM_FILTERS, (w, embedding_size)) for w in KERNELS
            )
            self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(NUM_FILTERS * len(KERNELS), 2))

        def forward(self, token_ids):
            embedded = self.embedding(token_ids).unsqueeze(1)
            lengths = token_ids.ne(0).sum(dim=1)
            features = []
            for width, conv in zip(KERNELS, self.convolutions):
                activated = conv(embedded).squeeze(-1).relu()
                # 池化前屏蔽越界（落在 padding 上）的窗口
                valid_starts = (lengths - width + 1).clamp_min(1)
                keep = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
                features.append(activated.masked_fill(~keep[:, None, :], 0).amax(dim=-1))
            return self.classifier(torch.cat(features, dim=1))

    return TextCNN()


def metrics(target, prediction):
    import torch
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    tp = matrix.diag()
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {"accuracy": float(tp.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


def evaluate(model, loader, loss_fn):
    import torch
    model.eval()
    total, preds, golds = 0.0, [], []
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            total += loss_fn(logits, y).item() * y.size(0)
            preds.append(logits.argmax(dim=1))
            golds.append(y)
    target, prediction = torch.cat(golds), torch.cat(preds)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


def train_arm(name, data, initial, vocab, epochs, seed):
    """训练一组；按 dev Macro-F1 选最佳轮次，再在 test 上评估。"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    train, dev, test = data
    torch.manual_seed(seed)          # 每组的权重初始化/dropout/批次顺序都从同一状态出发
    model = build_model(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            model.embedding.weight[2:].copy_(initial[2:])   # PAD 全零、UNK 共用初值
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_score, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
        score, _ = evaluate(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train),
                        "dev_loss": score["loss"], "dev_macro_f1": score["macro_f1"]})
        print(f"{name} epoch {epoch}: dev macro-F1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


def plot_history(history, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [r for r in history if r["model"] == name]
        for ax, key, ylabel in zip(axes, ("train_loss", "dev_macro_f1"), ("Train loss", "Dev Macro-F1")):
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], marker="o", label=name)
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 子命令
def run(args):
    import numpy as np
    import torch

    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, initial = load_handoff(args.handoff, args.train_csv)
    data = tuple(make_dataset(rows, vocab) for rows in (train, dev, test))
    args.output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test),
                   "dev_removed_test_overlap": removed},
        "label_order": list(LABELS), "seed": args.seed, "epochs": args.epochs,
        "torch": torch.__version__, "python": platform.python_version(),
        "max_length": MAX_LENGTH, "kernels": list(KERNELS), "num_filters": NUM_FILTERS,
        "input_sha256": {name: sha256_file(f) for name, f in
                         (("train", args.train_csv), ("dev", args.dev_csv), ("test", args.test_csv),
                          ("embedding", Path(args.handoff) / "embedding.npy"))},
        "models": {},
    }
    embedding = torch.tensor(np.asarray(initial), dtype=torch.float32)
    history, predictions = [], {}
    for name, init in (("A_random", None), ("B_word2vec", embedding)):
        model, report["models"][name], predictions[name], series = train_arm(
            name, data, init, vocab, args.epochs, args.seed)
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        history.extend(series)

    errors = []
    for review, a, b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a == b == gold:
            continue
        tokens = review.tokens()[:MAX_LENGTH]
        errors.append({"gold": LABELS[gold], "A": LABELS[a], "B": LABELS[b],
                       "title": review.title, "text": review.text,
                       "oov_count": sum(t not in vocab["token_to_id"] for t in tokens)})

    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_table(args.output_dir / "history.csv",
                ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"], history)
    write_table(args.output_dir / "errors.csv",
                ["gold", "A", "B", "title", "text", "oov_count"], errors)
    plot_history(history, args.output_dir / "curves.png")

    for name in ("A_random", "B_word2vec"):
        m = report["models"][name]
        print(f"{name}: best epoch {m['best_dev_epoch']} | test acc {m['accuracy']:.4f} "
              f"| macro-F1 {m['macro_f1']:.4f}")
    delta = report["models"]["B_word2vec"]["macro_f1"] - report["models"]["A_random"]["macro_f1"]
    print(f"delta macro-F1 (B-A) = {delta:+.4f} | errors = {len(errors)} -> {args.output_dir}")


def predict(args):
    import torch
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("请输入至少含一个英文词的评论")
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = build_model(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt",
                                         map_location="cpu", weights_only=True))
        model.eval()
        with torch.inference_mode():
            prob = model(x).softmax(dim=-1)[0]
        detail = {label: round(float(p), 4) for label, p in zip(LABELS, prob)}
        print(f"{name}: {LABELS[int(prob.argmax())]} {detail}")


def main():
    parser = argparse.ArgumentParser(description="实验2：TextCNN 情感分类（A 随机 / B 词向量）")
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    for name in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        tr.add_argument(f"--{name}", required=True, type=Path)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--epochs", type=int, default=10)
    pr = sub.add_parser("predict")
    pr.add_argument("--output-dir", type=Path, required=True)
    pr.add_argument("text")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        sys.exit("缺少 torch：pip install -r requirements.txt（CPU 版即可）")
    torch.set_num_threads(2)
    random.seed(args.seed if args.command == "train" else 0)
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs 至少为 1")
        try:
            run(args)
        except (ValueError, OSError) as error:
            sys.exit(f"实验失败：{error}")
    else:
        predict(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
