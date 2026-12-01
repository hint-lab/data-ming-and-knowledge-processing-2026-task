"""实验 2：基于 TextCNN 的情感分类（A 随机词嵌入 vs B 实验 1 Word2Vec 初始化）。

本文件把官方参考实现 exp02-textcnn/run_lab.py 与 exp01-word2vec/lab_common.py
的必要部分合并成一个可独立运行的单文件，逻辑、校验、随机种子和输出格式均与参考
实现保持一致。运行前需要实验 1 导出的 window_5 交接目录。

用法（在项目根目录执行）：
    python exp02_提交/main.py train \
        --train-csv data/train_sample.csv \
        --dev-csv data/dev.csv \
        --test-csv data/test.csv \
        --handoff outputs/lab1/window_5 \
        --output-dir outputs/textcnn \
        --epochs 5

    python exp02_提交/main.py predict \
        --output-dir outputs/textcnn \
        "The screen is very clear, but the battery life is terrible."
"""
import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# 一、预处理契约（必须与实验 1 完全一致，否则交接文件校验会失败）
# ---------------------------------------------------------------------------
PREPROCESSING = {
    "version": 1, "language": "English", "unicode": "NFKC",
    "lowercase": True, "html_unescape": True, "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
    "combine": "title + space + text",
}

MAX_LENGTH = 100          # 统一输入 100 个词位，不足补 0（PAD）
BATCH_SIZE = 64
KERNELS = (3, 4, 5)       # 三个卷积窗口
NUM_FILTERS = 100         # 每个窗口 100 个滤波器
LABELS = ("negative", "positive")


def tokenize(text):
    """与实验 1 同版分词：NFKC、去 HTML、转小写，保留否定词与英文缩写。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    label: int          # Amazon 原始标签：1=负面，2=正面；训练时映射为 0/1
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        # 只比较模型可见文本，忽略标签，用于查重和划分重叠检查
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
    """读取无表头 Amazon CSV，或带 label/polarity,title,text 表头的 CSV。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            fields = [s.strip().lower() for s in row]
            if first and fields in (["label", "title", "text"],
                                    ["polarity", "title", "text"],
                                    ["label", "title", "content"]):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: CSV 第 {reader.line_num} 行应为 label 1/2,title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: CSV 第 {reader.line_num} 行没有有效英文内容")
            yield review


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("不能用开发/测试文件训练，请提供训练 CSV。")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 二、TextCNN 模型
# ---------------------------------------------------------------------------
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        # padding_idx=0：PAD 行不参与梯度更新，初始化为零
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        # Conv2d(1, 100, (窗口宽度, 词向量维度))：每个窗口输出 100 个特征图
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, NUM_FILTERS, (width, embedding_size)) for width in KERNELS
        )
        # 三个窗口各做 1-max 池化，拼成 300 维，接 dropout + 线性分类
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(NUM_FILTERS * len(KERNELS), 2))

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)   # (batch, 1, 100, dim)
        # 每条评论的有效词长；窗口越过有效长度的位置不能参与池化
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()   # (batch, 100, 位置数)
            # 短句：至少保留一次补齐后的卷积，避免没有任何合法窗口
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            # 先屏蔽越界窗口再加 0，再沿位置做 1-max 池化
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


# ---------------------------------------------------------------------------
# 三、读取并校验实验 1 的交接文件
# ---------------------------------------------------------------------------
def load_handoff(folder, train_file):
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))
    # 词表和词向量必须来自同一份训练 CSV 的同一版预处理
    if preprocessing != PREPROCESSING or manifest["training_sha256"] != sha256(train_file):
        raise ValueError("词表和词向量必须来自用这份训练 CSV 跑出的实验 1 结果。")
    ids = vocab["token_to_id"]
    tokens = vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("实验 1 词表映射不符合约定（PAD=0，UNK=1）。")
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (matrix.shape != (len(tokens), vocab["vector_size"])
            or not np.isfinite(matrix).all() or matrix[0].any()):
        raise ValueError("实验 1 词向量矩阵不合法（形状、数值或 PAD 行有问题）。")
    return vocab, torch.tensor(matrix, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 四、数据划分与编码
# ---------------------------------------------------------------------------
def load_splits(train_file, dev_file, test_file):
    require_training_file(train_file)
    train, dev, test = (list(read_reviews(p)) for p in (train_file, dev_file, test_file))
    keys = lambda rows: {row.key() for row in rows}
    train_keys, test_keys = keys(train), keys(test)
    if train_keys & (keys(dev) | test_keys):
        raise ValueError("训练集与开发/测试集重叠，请在实验 1 中排除这两个文件后重新抽样。")
    # 原始 dev/test 可能共享评论；保留 test 不动，从 dev 中剔除重复项
    clean_dev = [row for row in dev if row.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} 必须同时包含 Amazon 标签 1 和 2。")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def encode(tokens, vocab):
    """词 → ID；超过 100 截断，不足补 0；未登录词用 UNK=1。"""
    ids = [vocab["token_to_id"].get(token, 1) for token in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def dataset(rows, vocab):
    ids = torch.tensor([encode(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


# ---------------------------------------------------------------------------
# 五、评价指标
# ---------------------------------------------------------------------------
def metrics(target, prediction):
    # 混淆矩阵：行=真实类别，列=预测类别，顺序为负面、正面
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)          # 每类的“预测数 + 真实数”
    f1 = 2 * true_positive / totals.clamp_min(1)    # 每类 F1
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0.0
    predictions, targets = [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


# ---------------------------------------------------------------------------
# 六、训练一组模型
# ---------------------------------------------------------------------------
def train_model(name, data, initial, vocab, epochs, seed):
    train, dev, test = data
    # 每组都重置模型、dropout 和 minibatch 顺序，保证 A/B 只差词嵌入初始化
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # 只拷贝第 2 行以后：PAD 保持全零，UNK 行由两组共享同一随机初值
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_score = -1.0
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
        # 按开发集 Macro-F1 保存最佳轮次
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


# ---------------------------------------------------------------------------
# 七、训练曲线
# ---------------------------------------------------------------------------
def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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


# ---------------------------------------------------------------------------
# 八、主流程
# ---------------------------------------------------------------------------
def run(args):
    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding = load_handoff(args.handoff, args.train_csv)
    data = tuple(dataset(rows, vocab) for rows in (train, dev, test))
    args.output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test),
                   "dev_removed_test_overlap": removed},
        "label_order": list(LABELS), "seed": args.seed, "epochs": args.epochs,
        "input_sha256": {n: sha256(f) for n, f in (("train", args.train_csv),
                          ("dev", args.dev_csv), ("test", args.test_csv),
                          ("embedding", args.handoff / "embedding.npy"))},
        "models": {},
    }
    history, predictions = [], {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        model, report["models"][name], predictions[name], series = train_model(
            name, data, initial, vocab, args.epochs, args.seed
        )
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        history.extend(series)

    # 误判样本：只要 A 或 B 有一个判错就记录，方便对比两组差异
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
    print(json.dumps(report, ensure_ascii=False, indent=2))


@torch.inference_mode()
def predict(args):
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("请输入至少包含一个英文词的评论。")
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt",
                                         map_location="cpu", weights_only=True))
        probabilities = model.eval()(x).softmax(dim=-1)[0]
        print(name, LABELS[int(probabilities.argmax())],
              {label: round(float(value), 4)
               for label, value in zip(LABELS, probabilities)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    torch.set_num_threads(2)
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs 至少为 1")
        run(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
