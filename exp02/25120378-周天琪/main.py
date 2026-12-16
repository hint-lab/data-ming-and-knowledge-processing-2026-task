"""实验 2 · 基于 TextCNN 的文本情感分类（单文件可运行实现）

承接实验 1：沿用同一批 Amazon 评论、同一套分词规则与词表，把实验 1 训练好的词向量
作为 Embedding 的初始权重。受控对照只有一处变量——Embedding 初始化：

    模型 A（A_random）    Embedding 随机初始化，完全从分类任务里学习词义
    模型 B（B_word2vec）  Embedding 加载实验 1 的 window_5 词向量（PAD 为零，UNK 随机）

其余全部一致：输入 100 个词位、卷积核 [3,4,5] 各 100 个、1-Max 池化、Dropout 0.5、
Adam(lr=0.001)、训练轮数、随机种子、训练集 / 验证集 / 测试集完全相同。
测试集只用于最终评估，按验证集 Macro-F1 选择最佳轮次。

用法（训练）：
    python main.py train \
        --train-csv data/train_sample_20k.csv \
        --dev-csv dev.csv --test-csv test.csv \
        --handoff ../exp01/outputs/formal/window_5 \
        --output-dir outputs/formal

用法（现场推理，对比两个模型）：
    python main.py predict --output-dir outputs/formal \
        "The screen is very clear, but the battery life is terrible."

产物（outputs/<run>/）：
    metrics.json      两组测试 Accuracy / Macro-F1 / 混淆矩阵，以及数据校验与训练摘要
    history.csv       每轮训练损失与验证集 Macro-F1
    curves.png        双轨收敛曲线（训练损失 + 验证集 Macro-F1）
    errors.csv        误判或两组判断不同的评论（含 OOV 数量与置信度）
    A_random.pt / B_word2vec.pt   两组模型权重（predict 用）
    vocab.json        词表（与实验 1 交接一致）
    summary.md        结果速览（自动生成，数值来自本次运行）
"""
import argparse
import csv
import hashlib
import html
import json
import platform
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# ============================================================================
# 0. 预处理约定：必须与实验 1 的 preprocessing.json 完全一致
#    （本文件不依赖实验 1 的代码，运行时会逐字段比对，对不上直接报错）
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

LABELS = ("negative", "positive")   # 类别顺序固定：0=负面，1=正面


def tokenize(text):
    """与实验 1 完全一致：NFKC → 反转义 → 去 HTML 标签 → 小写 → 切词 → 去停用词（保留否定词）。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    tokens = re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())
    return [t for t in tokens if t not in BASIC_STOPWORDS]


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV：1=负面，2=正面；训练时映射为 0/1
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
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


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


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


# ============================================================================
# 1. 读取实验 1 的交接文件并校验
# ============================================================================
def load_handoff(folder, train_file):
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest_path = folder.parent / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if preprocessing != PREPROCESSING:
        raise ValueError("preprocessing.json of Lab 1 differs from this script's tokenizer; "
                         "use the Lab 1 handoff produced with the same preprocessing.")
    if manifest and manifest.get("training_sha256") != sha256(train_file):
        raise ValueError("The Lab 1 vectors were not trained on this exact training CSV.")
    ids, tokens = vocab["token_to_id"], vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("Unexpected Lab 1 vocabulary mapping (expect PAD=0, UNK=1, contiguous ids).")
    import numpy as np
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (matrix.shape != (len(tokens), vocab["vector_size"]) or not np.isfinite(matrix).all()
            or matrix[0].any()):
        raise ValueError("Invalid Lab 1 embedding matrix (shape / NaN / PAD row).")
    return vocab, matrix.astype("float32"), (manifest or {}).get("training_sha256")


# ============================================================================
# 2. 数据划分与张量编码
# ============================================================================
def load_splits(train_file, dev_file, test_file):
    require_training_file(train_file)
    train, dev, test = (list(read_reviews(p)) for p in (train_file, dev_file, test_file))
    keys = lambda rows: {row.key() for row in rows}
    train_keys, test_keys = keys(train), keys(test)
    if train_keys & (keys(dev) | test_keys):
        raise ValueError("Training overlaps an evaluation split. Exclude dev/test in Lab 1 data prep.")
    # dev/test 原始文件可能有同文评论：保留测试集不动，只在 dev 中去掉与测试集重复的文本
    clean_dev = [row for row in dev if row.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} must contain both Amazon labels 1 and 2.")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def encode(tokens, vocab, max_len):
    """词 → ID，截断到 max_len，右侧补 0（PAD）；词表外的词记 1（UNK）。"""
    ids = [vocab["token_to_id"].get(token, vocab["unk_id"]) for token in tokens[:max_len]]
    return ids + [0] * (max_len - len(ids))


def build_dataset(rows, vocab, max_len, torch):
    from torch.utils.data import TensorDataset
    ids = torch.tensor([encode(row.tokens(), vocab, max_len) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


# ============================================================================
# 3. TextCNN：Embedding → 多尺寸 Conv2d → 1-Max Pooling → Dropout → Linear(300,2)
# ============================================================================
def build_model_class(torch):
    from torch import nn

    class TextCNN(nn.Module):
        def __init__(self, vocab_size, embedding_size, kernels=(3, 4, 5), num_filters=100, dropout=0.5):
            super().__init__()
            self.kernels = tuple(kernels)
            self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
            # Conv2d(1, 100, (k, 128))：核宽等于词向量维度，输出沿序列方向的 L-k+1 个位置
            self.convolutions = nn.ModuleList(
                nn.Conv2d(1, num_filters, (k, embedding_size)) for k in self.kernels)
            self.classifier = nn.Sequential(nn.Dropout(dropout),
                                            nn.Linear(num_filters * len(self.kernels), 2))

        def forward(self, token_ids):
            embedded = self.embedding(token_ids).unsqueeze(1)  # [B, L, 128] -> [B, 1, L, 128]
            lengths = token_ids.ne(0).sum(dim=1)               # 有效词数（不含 PAD）
            features = []
            for k, conv in zip(self.kernels, self.convolutions):
                activated = conv(embedded).squeeze(-1).relu()  # [B, 100, L-k+1]
                # 池化前屏蔽越界的窗口：最后 k-1 个位置不能跨进 PAD；过短的句子至少保留第一个窗口
                valid_starts = (lengths - k + 1).clamp_min(1)
                valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
                pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)  # 1-Max Pooling
                features.append(pooled)
            return self.classifier(torch.cat(features, dim=1))  # [B, 300] -> [B, 2]

    return TextCNN


# ============================================================================
# 4. 训练与评估
# ============================================================================
def metrics_from_predictions(target, prediction, torch):
    """混淆矩阵 + Accuracy + Macro-F1（行=真实，列=预测，顺序 负面/正面）。"""
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    precision = true_positive / matrix.sum(0).clamp_min(1)
    recall = true_positive / matrix.sum(1).clamp_min(1)
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()),
            "confusion_matrix": matrix.tolist(),
            "per_class": {LABELS[i]: {"precision": float(precision[i]), "recall": float(recall[i]),
                                      "f1": float(f1[i])} for i in range(2)}}


def evaluate(model, loader, loss_fn, torch):
    total, predictions, targets = 0.0, [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            total += loss_fn(logits, y).item() * y.size(0)
            predictions.append(logits.argmax(dim=1))
            targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics_from_predictions(target, prediction, torch), "loss": total / len(target)}, prediction.tolist()


def train_model(name, data, initial, vocab, args, device, torch, TextCNN):
    from torch import nn
    from torch.utils.data import DataLoader

    train, dev, test = data
    torch.manual_seed(args.seed)          # 两组各自重置种子：初始化、Dropout、打乱顺序完全同源
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"], tuple(args.kernels),
                    args.num_filters, args.dropout).to(device)
    if initial is not None:
        with torch.no_grad():
            # PAD(0) 保持全零、UNK(1) 与 A 组共享同一随机初值；从第 2 行起换成实验 1 的词向量
            model.embedding.weight[2:].copy_(initial[2:].to(device))
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    dev_loader = DataLoader(dev, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_score, best_epoch, best_state, history = -1.0, 1, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
        dev_score, _ = evaluate(model, dev_loader, loss_fn, torch)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train),
                        "dev_loss": dev_score["loss"], "dev_accuracy": dev_score["accuracy"],
                        "dev_macro_f1": dev_score["macro_f1"]})
        print(f"{name} epoch {epoch}: train_loss={loss_sum / len(train):.4f} "
              f"dev_macro_f1={dev_score['macro_f1']:.4f}", flush=True)
        if dev_score["macro_f1"] > best_score:
            best_score, best_epoch = dev_score["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)      # 按验证集 Macro-F1 选最佳轮次，测试集只看一次
    test_score, predictions = evaluate(model, test_loader, loss_fn, torch)
    return model, {"best_dev_epoch": best_epoch, **test_score}, predictions, history


# ============================================================================
# 5. 输出与可视化
# ============================================================================
def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for ax, key, ylabel in zip(axes, ("train_loss", "dev_macro_f1"),
                                   ("Train loss", "Dev Macro-F1")):
            ax.plot([row["epoch"] for row in rows], [row[key] for row in rows], marker="o", label=name)
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.legend()
    fig.suptitle("TextCNN: random init (A) vs Lab-1 Word2Vec init (B)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_summary(folder, report, history):
    lines = ["# 实验 2 结果速览（自动生成，数值来自本次运行）", "",
             f"- 训练 / 验证 / 测试：{report['counts']['train']} / {report['counts']['dev']} / "
             f"{report['counts']['test']}（dev 中剔除与测试集同文的 {report['counts']['dev_removed_test_overlap']} 条）",
             f"- 输入长度 {report['config']['max_len']}，卷积核 {report['config']['kernels']}，"
             f"每核 {report['config']['num_filters']} 个滤波器，嵌入 {report['embedding_size']} 维",
             f"- 优化器 Adam lr={report['config']['lr']}，batch={report['config']['batch_size']}，"
             f"轮数 {report['config']['epochs']}，seed={report['config']['seed']}", "",
             "## 测试集结果", "",
             "| 模型 | 最佳轮次 | Accuracy | Macro-F1 | 混淆矩阵（行=真实，列=预测） |",
             "|---|---|---|---|---|"]
    for name in ("A_random", "B_word2vec"):
        m = report["models"][name]
        lines.append(f"| {name} | {m['best_dev_epoch']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m['confusion_matrix']} |")
    lines += ["", "## 逐轮验证集 Macro-F1", "",
              "| epoch | A_random | B_word2vec |", "|---|---|---|"]
    by_epoch = {}
    for row in history:
        by_epoch.setdefault(row["epoch"], {})[row["model"]] = row["dev_macro_f1"]
    for epoch in sorted(by_epoch):
        lines.append(f"| {epoch} | {by_epoch[epoch].get('A_random', 0):.4f} | "
                     f"{by_epoch[epoch].get('B_word2vec', 0):.4f} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================
# 6. 主命令：train
# ============================================================================
def run_train(args):
    import torch
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    TextCNN = build_model_class(torch)

    train_rows, dev_rows, test_rows, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding, handoff_train_sha = load_handoff(args.handoff, args.train_csv)
    embedding = torch.from_numpy(embedding)   # 实验 1 交接的 Embedding 矩阵（float32）
    data = tuple(build_dataset(rows, vocab, args.max_len, torch) for rows in (train_rows, dev_rows, test_rows))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "lab": "exp02-textcnn",
        "status": "running",
        "counts": {"train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows),
                   "dev_removed_test_overlap": removed},
        "label_order": list(LABELS),
        "embedding_size": vocab["vector_size"],
        "vocab_size": len(vocab["id_to_token"]),
        "config": {"max_len": args.max_len, "kernels": list(args.kernels),
                   "num_filters": args.num_filters, "dropout": args.dropout,
                   "batch_size": args.batch_size, "lr": args.lr, "epochs": args.epochs,
                   "seed": args.seed, "optimizer": "Adam"},
        "controlled_variable": "Embedding initialization: random (A) vs Lab-1 Word2Vec (B)",
        "input_sha256": {"train": sha256(args.train_csv), "dev": sha256(args.dev_csv),
                         "test": sha256(args.test_csv),
                         "embedding": sha256(Path(args.handoff) / "embedding.npy")},
        "handoff": {"path": str(args.handoff), "lab1_training_sha256": handoff_train_sha},
        "label_encoding": {"amazon_csv": {"1": "negative", "2": "positive"},
                           "model": {"0": "negative", "1": "positive"}},
        "python": platform.python_version(), "torch": torch.__version__,
        "devices": str(device), "models": {},
    }
    write_json(args.output_dir / "run_manifest.json", report)
    write_json(args.output_dir / "vocab.json", vocab)

    history, predictions = [], {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        model, summary, predictions[name], series = train_model(
            name, data, initial, vocab, args, device, torch, TextCNN)
        report["models"][name] = summary
        history.extend(series)
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")

    # 误判或两组判断不一致的评论：逐条带 OOV 数量，供课堂逐条归因
    errors = []
    for review, a, b in zip(test_rows, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a == b == gold:
            continue
        tokens = review.tokens()[:args.max_len]
        errors.append({"gold": LABELS[gold], "A": LABELS[a], "B": LABELS[b], "title": review.title,
                       "text": review.text, "oov_count": sum(t not in vocab["token_to_id"] for t in tokens),
                       "n_tokens": len(tokens)})
    write_table(args.output_dir / "errors.csv", list(errors[0]) if errors else
                ["gold", "A", "B", "title", "text", "oov_count", "n_tokens"], errors)
    write_json(args.output_dir / "metrics.json", report)
    write_table(args.output_dir / "history.csv", list(history[0]), history)
    plot_history(history, args.output_dir / "curves.png")
    write_summary(args.output_dir, report, history)

    report["status"] = "complete"
    report["errors"] = {"count": len(errors),
                        "A_wrong": sum(e["A"] != e["gold"] for e in errors),
                        "B_wrong": sum(e["B"] != e["gold"] for e in errors),
                        "disagree": sum(e["A"] != e["B"] for e in errors)}
    write_json(args.output_dir / "metrics.json", report)
    print(json.dumps(report["models"], ensure_ascii=False, indent=2))
    print(f"Complete. Metrics, curves, error cases and models are in {args.output_dir}")


def _load_model(path, vocab, config, torch, TextCNN):
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"], tuple(config["kernels"]),
                    config["num_filters"], config["dropout"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


# ============================================================================
# 7. 主命令：predict（现场对比两个模型的输出概率）
# ============================================================================
def run_predict(args):
    import torch
    torch.set_num_threads(args.threads)
    TextCNN = build_model_class(torch)
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    config = json.loads((args.output_dir / "metrics.json").read_text(encoding="utf-8"))["config"]
    max_len = config["max_len"]
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("Enter an English review with at least one token.")
    x = torch.tensor([encode(tokens, vocab, max_len)], dtype=torch.long)
    print(f"tokens ({len(tokens)}, truncated to {max_len}): {' '.join(tokens[:max_len])}")
    oov = [t for t in tokens[:max_len] if t not in vocab["token_to_id"]]
    print(f"OOV: {oov if oov else 'none'}")
    for name in ("A_random", "B_word2vec"):
        model = _load_model(args.output_dir / f"{name}.pt", vocab, config, torch, TextCNN)
        with torch.inference_mode():
            probabilities = model(x).softmax(dim=-1)[0]
        print(f"{name:11s} -> {LABELS[int(probabilities.argmax())]:8s} "
              f"{ {label: round(float(value), 4) for label, value in zip(LABELS, probabilities)} }")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    for name in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        train.add_argument(f"--{name}", required=True, type=Path)
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--max-len", type=int, default=100)
    train.add_argument("--kernels", type=int, nargs="+", default=[3, 4, 5])
    train.add_argument("--num-filters", type=int, default=100)
    train.add_argument("--dropout", type=float, default=0.5)
    train.add_argument("--threads", type=int, default=2)

    inference = sub.add_parser("predict")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("--threads", type=int, default=2)
    inference.add_argument("text")

    args = parser.parse_args()
    try:
        if args.command == "train":
            run_train(args)
        else:
            run_predict(args)
    except (ValueError, OSError, FileNotFoundError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")


if __name__ == "__main__":
    main()
