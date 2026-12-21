"""实验二  TextCNN 评论分类，比较随机词向量与实验一的 Word2Vec。

依赖 numpy、torch>=2.5、matplotlib。每次训练使用一个新目录。
python main.py train --train-csv train_sample.csv --dev-csv dev.csv --test-csv test.csv --handoff exp01_out/window_5 --output-dir run --epochs 5
python main.py predict --output-dir run "I liked the screen, but the battery died."
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import unicodedata
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn

LIMIT, PAD, UNK = 100, 0, 1
WIDTHS, FILTERS = (3, 4, 5), 100
BATCH, LR, DROPOUT = 64, 0.002, 0.5
GROUPS = ("A_random", "B_word2vec")

# 与实验一及课程 lab_common 的预处理约定一致。保留否定词和缩写。
PATTERN = r"[a-z]+(?:'[a-z]+)?|[0-9]+"


def tokenize(text):
    normalized = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PATTERN, re.sub(r"<[^>]*>", " ", normalized).lower())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_handoff(folder, train_path):
    info = read_json(folder.parent / "run_manifest.json")
    if info["train_sha256"] != sha(train_path):
        raise ValueError("训练文件与实验一不一致")
    for name in ["embedding.npy", "vocab.json", "preprocessing.json"]:
        if info["artifacts"][f"window_5/{name}"] != sha(folder / name):
            raise ValueError(f"实验一 window_5 文件校验失败：{name}")
    rules = read_json(folder / "preprocessing.json")
    expected = dict(version=1, language="English", unicode="NFKC", lowercase=True,
                    html_unescape=True, remove_html_tags=True, token_pattern=PATTERN,
                    remove_stopwords=False, combine="title + space + text")
    if any(rules.get(k) != v for k, v in expected.items()):
        raise ValueError("分词规则与当前程序不一致")
    meta = read_json(folder / "vocab.json")
    words = meta["id_to_token"]
    vectors = np.load(folder / "embedding.npy", allow_pickle=False)
    if (meta["pad_id"] != PAD or meta["unk_id"] != UNK or len(words) < 3
            or len(set(words)) != len(words)
            or meta["token_to_id"] != {w: i for i, w in enumerate(words)}
            or vectors.shape != (len(words), meta["vector_size"])
            or vectors.dtype != np.float32 or not np.isfinite(vectors).all()
            or vectors[PAD].any()):
        raise ValueError("词表与词向量不匹配，或特殊词位异常")
    return meta["token_to_id"], torch.from_numpy(vectors)


def reviews(path):
    records = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not any(v.strip() for v in row):
                continue
            fields = tuple(v.strip().lower() for v in row)
            if not records and fields in {("label", "title", "text"), ("label", "title", "content"),
                                          ("polarity", "title", "text")}:
                continue
            if len(row) != 3 or fields[0] not in ("1", "2"):
                raise ValueError(f"{path} 的第 {len(records)+1} 条记录应有标签 1/2、标题和正文")
            text = " ".join(v.strip() for v in row[1:]).strip()
            key = tuple(tokenize(text))
            if not key:
                raise ValueError(f"{path} 的第 {len(records)+1} 条记录没有有效单词")
            records.append((key, int(row[0]) - 1, text))
    return records


def splits(paths):
    train, dev, test = map(reviews, paths)
    # 去重时忽略标签，按完整分词序列比较，以免不同的标点或大小写掩盖重叠。
    train_keys, test_keys = {r[0] for r in train}, {r[0] for r in test}
    if len(train_keys) != len(train):
        raise ValueError("训练集存在重复评论")
    if train_keys.intersection(test_keys) or any(r[0] in train_keys for r in dev):
        raise ValueError("训练集与开发集或测试集重叠")
    kept = [row for row in dev if row[0] not in test_keys]
    if not train or not kept or not test:
        raise ValueError("过滤后存在空数据集")
    return train, kept, test, len(dev) - len(kept)


def encode(rows, vocab, device):
    ids = [[vocab.get(w, UNK) for w in words[:LIMIT]] for words, _, _ in rows]
    x = [seq + [PAD] * (LIMIT - len(seq)) for seq in ids]
    return torch.tensor(x, device=device), torch.tensor([r[1] for r in rows], device=device)


class TextCNN(nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(matrix.clone(), freeze=False, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(matrix.size(1), FILTERS, k) for k in WIDTHS)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(FILTERS * len(WIDTHS), 2))

    def forward(self, x):
        lengths = x.ne(PAD).sum(1)
        vectors = self.embedding(x).transpose(1, 2)
        features = []
        for k, conv in zip(WIDTHS, self.convs):
            scores = conv(vectors).relu()
            # 有效卷积起点为 0 到 length-k。短句仅保留起点 0 的补齐窗口。
            last = (lengths - k).clamp_min(0)
            invalid = torch.arange(scores.size(2), device=x.device)[None, :] > last[:, None]
            features.append(scores.masked_fill(invalid[:, None, :], -torch.inf).max(2).values)
        return self.classifier(torch.cat(features, dim=1))


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, y = data
    probs = torch.cat([model(part).softmax(1) for part in x.split(BATCH)]).cpu()
    # 行为真实类别，列为预测类别，0 负面、1 正面。空分母按 0 分处理。
    cm = torch.bincount(2 * y.cpu() + probs.argmax(1), minlength=4).reshape(2, 2)
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return dict(accuracy=cm.trace().item() / len(y), macro_f1=f1.mean().item(),
                confusion_matrix=cm.tolist()), probs


def fit(name, initial, train, dev, args, history):
    # 每组重新置种子，卷积、分类层和 dropout 从相同的随机状态开始。
    torch.manual_seed(args.seed)
    model = TextCNN(initial).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    shuffle = torch.Generator().manual_seed(args.seed)
    x, y = train
    best = {"macro_f1": -1}
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=args.device)
        order = torch.randperm(len(y), generator=shuffle).to(args.device)
        for idx in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        score, _ = evaluate(model, dev)
        history.append(dict(group=name, epoch=epoch, train_loss=total.item() / len(y),
                            dev_accuracy=score["accuracy"], dev_macro_f1=score["macro_f1"]))
        print(name, epoch, f"loss={total.item()/len(y):.4f} dev_F1={score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best["macro_f1"]:
            best = dict(epoch=epoch, **score)
            torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
    return best


def restore(folder, name, device="cpu"):
    state = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
    model = TextCNN(state["embedding.weight"])
    model.load_state_dict(state)
    return model.to(device).eval()


def save_history(folder, history):
    from matplotlib.figure import Figure
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    for ax, field, title in zip(fig.subplots(1, 2), ("train_loss", "dev_macro_f1"),
                                ("Training cross-entropy", "Development macro-F1")):
        for name, marker in zip(GROUPS, ("o", "s")):
            series = [row for row in history if row["group"] == name]
            epochs = [r["epoch"] for r in series]
            ax.plot(epochs, [r[field] for r in series], marker=marker, label=name)
        ax.set(title=title, xlabel="Epoch", xticks=epochs)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.savefig(folder / "curves.png", dpi=160)


def train_models(args):
    folder = args.output_dir
    paths = [args.train_csv, args.dev_csv, args.test_csv]
    vocab, vec = load_handoff(args.handoff, args.train_csv)
    train, dev, test, removed = splits(paths)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "vocab.json").write_bytes((args.handoff / "vocab.json").read_bytes())
    report = dict(seed=args.seed, device=args.device, torch_version=str(torch.__version__),
                  epochs=args.epochs, batch_size=BATCH, lr=LR, dropout=DROPOUT, max_length=LIMIT,
                  filters=FILTERS, widths=WIDTHS, vector_size=vec.size(1), vocab_size=len(vocab),
                  handoff_sha256=sha(args.handoff.parent / "run_manifest.json"),
                  csv_sha256=dict(zip(("train", "dev", "test"), map(sha, paths))),
                  train_overlaps=0, removed_from_dev=removed)
    for key, rows in zip(("train", "dev", "test"), (train, dev, test)):
        report[key] = dict(size=len(rows), positive=sum(row[1] for row in rows))
    train_data, dev_data = [encode(rows, vocab, args.device) for rows in (train, dev)]
    # 单独的随机数生成器不会改变卷积层等参数的初值。PAD 和 UNK 沿用同一份。
    random_vec = vec.clone()
    random_vec[2:].normal_(std=0.1, generator=torch.Generator().manual_seed(args.seed))
    history = []
    for name, matrix in zip(GROUPS, (random_vec, vec)):
        report[name] = {"best_dev": fit(name, matrix, train_data, dev_data, args, history)}
    save_history(folder, history)

    # 两组最佳轮次都固定后再计算测试集指标。
    test_data = encode(test, vocab, args.device)
    predictions = []
    for name in GROUPS:
        report[name]["test"], probs = evaluate(restore(folder, name, args.device), test_data)
        predictions.append(probs.argmax(1).tolist())
        print(name, report[name]["test"])
    with (folder / "errors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_id", "true", "A_random", "B_word2vec", "oov_in_input",
                         "full_length", "input_tokens", "text"])
        for i, ((words, y, text), a, b) in enumerate(zip(test, *predictions), start=1):
            if a != y or b != y:
                seen = words[:LIMIT]
                writer.writerow([i, y, a, b, sum(w not in vocab for w in seen),
                                 len(words), " ".join(seen), text])
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def predict(args):
    vocab = read_json(args.output_dir / "vocab.json")["token_to_id"]
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("需要有效的英文评论")
    x, _ = encode([(tokens, 0, args.text)], vocab, "cpu")
    with torch.no_grad():
        for name in GROUPS:
            probs = restore(args.output_dir, name)(x).softmax(1)[0]
            print(name, ("负面", "正面")[probs.argmax().item()], f"P(正面)={probs[1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    tr = subs.add_parser("train")
    for key in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        tr.add_argument("--" + key, type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    pr = subs.add_parser("predict")
    pr.add_argument("--output-dir", type=Path, required=True)
    pr.add_argument("text")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    if args.action == "predict":
        predict(args)
    else:
        if args.epochs < 1:
            parser.error("epochs 必须大于 0")
        if args.device == "auto":
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        train_models(args)


if __name__ == "__main__":
    main()
