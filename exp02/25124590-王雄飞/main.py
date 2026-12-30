"""实验二：TextCNN 情感分类——比较随机词嵌入（A）与实验一的 Word2Vec 词嵌入（B）。"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# 与实验一完全相同的分词规则，保证评论里的词能对上词表
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
TAG_RE = re.compile(r"<[^>]*>")

MAX_LENGTH = 100      # 每条评论固定 100 个词位，不足补 0 (PAD)，超出截断
BATCH_SIZE = 64
KERNELS = (3, 4, 5)   # 三种卷积窗口，各 100 个滤波器
LABELS = ("negative", "positive")


def tokenize(text: str) -> list[str]:
    """转小写、去 HTML 标签后切词。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u2019", "'")
    return TOKEN_RE.findall(TAG_RE.sub(" ", text).lower())


class Review(NamedTuple):
    label: int          # Amazon 标签：1=负面，2=正面
    title: str
    text: str

    def tokens(self) -> list[str]:
        return tokenize(self.title + " " + self.text)

    def key(self) -> str:
        """把标题+正文分词后拼成字符串，用来发现重复评论。"""
        return " ".join(self.tokens())


def read_reviews(path: Path) -> list[Review]:
    """读评论 CSV（label,title,text），带不带表头都行。"""
    reviews = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) == 3 and row[0].strip() in {"1", "2"}:
                reviews.append(Review(int(row[0]), row[1].strip(), row[2].strip()))
    return reviews


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_size, 100, width) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        # (batch, seq) -> (batch, embedding, seq)，卷积沿词序滑动
        embedded = self.embedding(token_ids).transpose(1, 2).contiguous()
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).relu()
            # 卷积窗口不能伸进 PAD：把无效位置的激活置零后再做最大池化
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1)) < valid_starts[:, None]
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


def load_handoff(folder: Path):
    """读实验一导出的 vocab.json 和 embedding.npy（行号就是词 ID）。"""
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    return vocab, torch.tensor(matrix, dtype=torch.float32)


def encode(tokens, vocab):
    """把词转成 ID：未知词用 1 (UNK)，截断到 100，后面补 0 (PAD)。"""
    ids = [vocab["token_to_id"].get(token, vocab["unk_id"]) for token in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def make_dataset(reviews, vocab):
    ids = torch.tensor([encode(r.tokens(), vocab) for r in reviews], dtype=torch.long)
    labels = torch.tensor([r.label - 1 for r in reviews], dtype=torch.long)   # 1/2 -> 0/1
    return TensorDataset(ids, labels)


def metrics(target, prediction):
    """准确率、Macro-F1 和混淆矩阵（行=真实类别，列=预测类别，顺序为负面、正面）。"""
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    total, predictions, targets = 0.0, [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


def train_model(name, data, initial, vocab, epochs, seed):
    """训练一组模型。initial 为 None 表示 A（随机初始化），否则是 B（Word2Vec 初始化）。"""
    train, dev, test = data
    torch.manual_seed(seed)                 # 两组用同一随机种子，保证初始化/打乱顺序可比
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            model.embedding.weight[2:].copy_(initial[2:])   # PAD=0 保持全零，UNK=1 共用随机值

    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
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
        # 按开发集 Macro-F1 保存最好的一轮
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)      # 用开发集选出的最佳模型去测测试集
    score, predictions = evaluate(model, test_loader, loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


def plot_history(history, output):
    """画训练损失和开发集 Macro-F1 随轮次的变化。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for ax, key, ylabel in zip(axes, ("train_loss", "dev_macro_f1"),
                                   ("Train loss", "Dev Macro-F1")):
            ax.plot([row["epoch"] for row in rows], [row[key] for row in rows],
                    marker="o", label=name)
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(args):
    train = read_reviews(args.train_csv)
    dev = read_reviews(args.dev_csv)
    test = read_reviews(args.test_csv)
    # 原版 dev/test 有少量重复评论：从开发集里去掉，测试集保持完整
    test_keys = {r.key() for r in test}
    dev = [r for r in dev if r.key() not in test_keys]
    vocab, embedding = load_handoff(args.handoff)
    data = tuple(make_dataset(rows, vocab) for rows in (train, dev, test))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"counts": {"train": len(train), "dev": len(dev), "test": len(test)},
              "label_order": list(LABELS), "seed": args.seed, "epochs": args.epochs,
              "models": {}}
    history, predictions = [], {}
    # 两组模型：A 用默认随机词嵌入，B 用实验一 window_5 的词向量初始化
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        model, report["models"][name], predictions[name], series = train_model(
            name, data, initial, vocab, args.epochs, args.seed)
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        history.extend(series)

    # 误判样本：任一组判断错误，或两组判断不同（供报告分析转折、反讽、OOV）
    errors = []
    for review, a, b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a == b == gold:
            continue
        tokens = review.tokens()[:MAX_LENGTH]
        errors.append({"gold": LABELS[gold], "A": LABELS[a], "B": LABELS[b],
                       "title": review.title, "text": review.text,
                       "oov_count": sum(t not in vocab["token_to_id"] for t in tokens)})

    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rows in (("history.csv", history), ("errors.csv", errors)):
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["gold", "A", "B", "title", "text", "oov_count"])
            writer.writeheader()
            writer.writerows(rows)
    plot_history(history, args.output_dir / "curves.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


@torch.inference_mode()
def predict(args):
    """用两组模型对同一条新评论输出预测类别和概率。"""
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    x = torch.tensor([encode(tokenize(args.text), vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt",
                                         map_location="cpu", weights_only=True))
        probabilities = model.eval()(x).softmax(dim=-1)[0]
        print(name, LABELS[int(probabilities.argmax())],
              {label: round(float(value), 4) for label, value in zip(LABELS, probabilities)})


def main():
    parser = argparse.ArgumentParser(description="实验二：TextCNN 情感分类")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    for name in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        train.add_argument(f"--{name}", required=True, type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=5)

    inference = sub.add_parser("predict")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("text")

    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args) if args.command == "train" else predict(args)


if __name__ == "__main__":
    main()
