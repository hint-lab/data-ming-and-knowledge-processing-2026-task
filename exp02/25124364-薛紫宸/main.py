"""实验二：比较随机词向量和 Word2Vec 初始化的 TextCNN。

依据 hint-lab/data-mining-and-knowledge-processing 的 2026-autumn 课程代码整理：
exp01-word2vec/lab_common.py 和 exp02-textcnn/run_lab.py（d11f55de）。
本文件内含分词、训练、预测、两组错例比较和已保存模型的复核，不需要导入课程脚本。
依赖 Python 3.12、numpy、torch；重新训练并绘图另需 matplotlib。
在课程仓库根目录执行 python <本文件> train，使用实验一的训练集与 window_5。
也可通过 --train-csv、--dev-csv、--test-csv、--handoff 和 --output-dir 指定路径。
复核：python <本文件> verify --output-dir 训练结果目录 --test-csv 测试集路径
预测：python <本文件> predict --output-dir 训练结果目录 "It works, but it is so loud."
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


def tokenize(text):
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV: 1=negative, 2=positive. Lab 2 maps these to 0/1.
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        # Compare model-visible text, irrespective of sentiment label.
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
    """Read headerless Amazon CSV or label/polarity,title,text/content header."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            fields = [s.strip().lower() for s in row]
            if first and fields in (
                ["label", "title", "text"],
                ["polarity", "title", "text"],
                ["label", "title", "content"],
            ):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(
                    f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text"
                )
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
            yield review


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
LABELS = ("negative", "positive")


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)
        # 最大池化前屏蔽补零区，过短的句子至少保留一个窗口。
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = (
                torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            )
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


def load_handoff(folder, train_file):
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("实验一未完成，不能使用当前词向量。")
    if preprocessing != PREPROCESSING or manifest["training_sha256"] != sha256(train_file):
        raise ValueError(
            "The vocabulary and vectors must come from Lab 1 trained on this exact training CSV."
        )
    ids = vocab["token_to_id"]
    tokens = vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("Unexpected Lab 1 vocabulary mapping.")
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (
        matrix.shape != (len(tokens), vocab["vector_size"])
        or not np.isfinite(matrix).all()
        or matrix[0].any()
    ):
        raise ValueError("Invalid Lab 1 embedding matrix.")
    return vocab, torch.tensor(matrix, dtype=torch.float32)


def encode(tokens, vocab):
    ids = [vocab["token_to_id"].get(token, 1) for token in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def load_splits(train_file, dev_file, test_file):
    require_training_file(train_file)
    train, dev, test = (list(read_reviews(p)) for p in (train_file, dev_file, test_file))

    def keys(rows):
        return {row.key() for row in rows}

    train_keys, test_keys = keys(train), keys(test)
    if train_keys & (keys(dev) | test_keys):
        raise ValueError(
            "Training overlaps an evaluation split. Exclude both evaluation CSVs in Lab 1."
        )
    # 开发集和测试集重合时，只从开发集中删除，保留完整测试集。
    clean_dev = [row for row in dev if row.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} must contain both Amazon labels 1 and 2.")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def dataset(rows, vocab):
    ids = torch.tensor([encode(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


def metrics(target, prediction):
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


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


def train_model(name, data, initial, vocab, epochs, seed):
    train, dev, test = data
    # 训练前重设随机种子，让两组的数据顺序和随机操作可比较。
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # 两组共用 PAD 和 UNK，只替换有实际词义的向量。
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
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
        history.append(
            {
                "model": name,
                "epoch": epoch,
                "train_loss": loss_sum / len(train),
                "dev_loss": score["loss"],
                "dev_macro_f1": score["macro_f1"],
            }
        )
        print(f"{name} epoch {epoch}: dev macro-F1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


def plot_history(history, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for ax, key, ylabel in zip(
            axes, ("train_loss", "dev_macro_f1"), ("Train loss", "Dev Macro-F1")
        ):
            ax.plot(
                [row["epoch"] for row in rows], [row[key] for row in rows], marker="o", label=name
            )
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(args):
    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding = load_handoff(args.handoff, args.train_csv)
    data = tuple(dataset(rows, vocab) for rows in (train, dev, test))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "counts": {
            "train": len(train),
            "dev": len(dev),
            "test": len(test),
            "dev_removed_test_overlap": removed,
        },
        "label_order": list(LABELS),
        "seed": args.seed,
        "epochs": args.epochs,
        "input_sha256": {
            n: sha256(f)
            for n, f in (
                ("train", args.train_csv),
                ("dev", args.dev_csv),
                ("test", args.test_csv),
                ("embedding", args.handoff / "embedding.npy"),
            )
        },
        "models": {},
    }
    history, predictions = [], {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        model, report["models"][name], predictions[name], series = train_model(
            name, data, initial, vocab, args.epochs, args.seed
        )
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        history.extend(series)
    errors = collect_errors(test, predictions, vocab)
    compare_errors(errors, len(test))
    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_table(
        args.output_dir / "history.csv",
        ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"],
        history,
    )
    write_table(
        args.output_dir / "errors.csv", ["gold", "A", "B", "title", "text", "oov_count"], errors
    )
    plot_history(history, args.output_dir / "curves.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def collect_errors(test, predictions, vocab):
    errors = []
    for review, a, b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a == b == gold:
            continue
        tokens = review.tokens()[:MAX_LENGTH]
        errors.append(
            {
                "gold": LABELS[gold],
                "A": LABELS[a],
                "B": LABELS[b],
                "title": review.title,
                "text": review.text,
                "oov_count": sum(t not in vocab["token_to_id"] for t in tokens),
            }
        )
    return errors


def compare_errors(errors, total):
    """总准确率提高时，仍可能有一些原来判对的评论变成了错例。"""
    a_only = sum(r["gold"] == r["A"] for r in errors)
    b_only = sum(r["gold"] == r["B"] for r in errors)
    print(
        f"两组都对 {total - len(errors)}，两组都错 {len(errors) - a_only - b_only}，"
        f"只有 A 对 {a_only}，只有 B 对 {b_only}，B 净多判对 {b_only - a_only} 条。"
    )


def load_model(folder, name, vocab):
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    state = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def verify(args):
    """用同一份测试集重算两组结果，检查开发集选轮和错例文件。"""
    out = args.output_dir
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    if sha256(args.test_csv) != report["input_sha256"]["test"]:
        raise ValueError("测试集与训练记录不一致。")
    test = list(read_reviews(args.test_csv))
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    loader = DataLoader(dataset(test, vocab), batch_size=BATCH_SIZE)
    with (out / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        history = list(csv.DictReader(f))
    predictions = {}
    for name in ("A_random", "B_word2vec"):
        model = load_model(out, name, vocab)
        score, predictions[name] = evaluate(model, loader, nn.CrossEntropyLoss())
        recorded = report["models"][name]
        epochs = [r for r in history if r["model"] == name]
        best = max(epochs, key=lambda r: float(r["dev_macro_f1"]))
        if int(best["epoch"]) != recorded["best_dev_epoch"]:
            raise ValueError(f"{name} 最佳轮次不一致")
        if score["confusion_matrix"] != recorded["confusion_matrix"] or any(
            abs(score[k] - recorded[k]) > 1e-6 for k in ("accuracy", "macro_f1")
        ):
            raise ValueError(f"{name} 复算结果与保存的指标不一致")
        print(
            f"{name}：第 {best['epoch']} 轮，准确率 {score['accuracy']:.2%}，"
            f"Macro-F1 {score['macro_f1']:.4f}"
        )
    errors = collect_errors(test, predictions, vocab)
    with (out / "errors.csv").open(encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    if saved != [{k: str(v) for k, v in row.items()} for row in errors]:
        raise ValueError("错例表与实测结果不一致")
    compare_errors(errors, len(test))
    print(f"通过：已核对 {len(test)} 条评论及 {len(errors)} 条错误记录。")


@torch.inference_mode()
def predict(args):
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("Enter an English review with at least one token.")
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = load_model(args.output_dir, name, vocab)
        probabilities = model(x).softmax(dim=-1)[0]
        print(
            name,
            LABELS[int(probabilities.argmax())],
            {label: round(float(value), 4) for label, value in zip(LABELS, probabilities)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="对照训练两组 TextCNN")
    check = commands.add_parser("verify", help="使用已保存的两个模型复算测试结果")
    infer = commands.add_parser("predict", help="输入一条英文评论，比较两组输出")
    lab1 = Path("2026-autumn/exp01-word2vec")
    split = Path("2025-spring/exp02-sentiment-classificationn/dataset")
    for action in (train, check, infer):
        action.add_argument("--output-dir", type=Path, default=Path("outputs/textcnn"))
    for action in (train, check):
        action.add_argument("--test-csv", type=Path, default=split / "test.csv")
    train.add_argument("--train-csv", type=Path, default=lab1 / "data/train_sample.csv")
    train.add_argument("--dev-csv", type=Path, default=split / "dev.csv")
    train.add_argument("--handoff", type=Path, default=lab1 / "outputs/skipgram/window_5")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=5)
    infer.add_argument("text")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        if args.epochs < 1:
            parser.error("至少训练一轮")
        run(args)
    elif args.command == "verify":
        verify(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
