"""实验2：基于 TextCNN 的情感分类（独立单文件实现，强制 CPU）。

同一 TextCNN、同一训练/开发/测试数据、同一随机种子与训练预算，只改变词嵌入初始化：
  A_random   : nn.Embedding 随机初始化（由 seed=42 决定）。
  B_word2vec : 先做与 A 完全相同的随机初始化，再把第 2 行起（真实词表）替换为
               实验1 window_5 的 embedding.npy 已训练词向量；PAD=0 全零、UNK=1
               两模型共享同一个随机初始值，训练中两组词嵌入都继续更新。
两组都按开发集 Macro-F1 选最佳 epoch（严格大于才更新，即并列取最早轮次），
载入该轮权重后只对冻结的 test 集评估一次；再给出逐轮 history、混淆矩阵与误判明细。

运行示例（在实验目录内使用已安装 torch、numpy、matplotlib 的 Python）：
  python main.py train --train-csv ../data/train_sample.csv \
    --dev-csv ../data/dev.csv --test-csv ../data/test.csv \
    --handoff ../exp01/outputs/formal/window_5 \
    --output-dir outputs/formal --epochs 5 --seed 42

  python main.py predict --output-dir outputs\\formal "The screen is very clear, but the battery life is terrible."
  python main.py explain --output-dir outputs\\formal "The screen is very clear, but the battery life is terrible."

本文件不 import 参考仓库或实验1的代码：分词、CSV 读取、指标与模型均在本文件内等价实现。
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import platform
import re
import sys
import time
import unicodedata

# 本机另有任务占用显存：在 import torch 之前就用 -1 屏蔽 CUDA，确保全程只用 CPU。
# （实测空字符串不一定会隐藏设备，-1 会让 torch.cuda.is_available() 为 False。）
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 一、预处理与 CSV 契约（与官方 lab_common 同版；不依赖外部模块）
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

MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
NUM_FILTERS = 100
EMBEDDING_DIM = 128
DROPOUT = 0.5
LEARNING_RATE = 0.001
LABELS = ("negative", "positive")
MODEL_NAMES = ("A_random", "B_word2vec")
RESERVED_EVAL_STEMS = {"dev", "test", "valid", "validation"}
HEADER_CANDIDATES = (
    ["label", "title", "text"],
    ["polarity", "title", "text"],
    ["label", "title", "content"],
)


def tokenize(text: str) -> list[str]:
    """官方规则的清洗分词：NFKC → HTML 实体反转义 → 弯撇号转直 → 去标签 → 小写 → 正则。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    """原标签：1=negative，2=positive；训练时映射为 0/1。"""

    label: int
    title: str
    text: str

    def tokens(self) -> list[str]:
        return tokenize(self.title + " " + self.text)

    def key(self) -> bytes:
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path: Path):
    """读取带表头或无表头的三列 Amazon CSV（label/polarity,title,text/content）。"""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = True
        for row in reader:
            if not row or not any(s.strip() for s in row):
                continue
            fields = [s.strip().lower() for s in row]
            if first and fields in HEADER_CANDIDATES:
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
            yield review


def require_training_file(path: Path) -> None:
    if Path(path).stem.lower() in RESERVED_EVAL_STEMS:
        raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 二、模型：Embedding → 单通道多尺寸 Conv2d → 屏蔽 PAD 的 1-Max → Dropout → Linear
# ---------------------------------------------------------------------------
class TextCNN(nn.Module):
    """张量形状（B=64, L=100, E=128）：
    token_ids [B,L] → Embedding [B,L,E] → unsqueeze(1) [B,1,L,E]
    Conv2d(1,100,(k,128)) 对 k=3/4/5 分别得到 [B,100,98]/[B,100,97]/[B,100,96]
    ReLU 后屏蔽超出有效长度的起始位置，沿时间维取 max → 每个卷积核 [B,100]
    拼接三个尺度 [B,300] → Dropout(0.5) → Linear(300,2) → logits [B,2]。
    """

    def __init__(self, vocab_size: int, embedding_size: int):
        super().__init__()
        if embedding_size != EMBEDDING_DIM:
            raise ValueError("This experiment requires embedding dimension 128.")
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, NUM_FILTERS, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(NUM_FILTERS * len(KERNELS), len(LABELS)))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids).unsqueeze(1)
        # 有效词数按非 PAD 计数；不足卷积核宽度的短句官方约定仍做一次补齐后的卷积。
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            # 屏蔽所有跨入 PAD 的窗口（起点 >= 有效起点数），保证 PAD 不通过卷积进入池化。
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


# ---------------------------------------------------------------------------
# 三、实验1交接物加载、数据编码与评估
# ---------------------------------------------------------------------------
def load_handoff(folder: Path, train_file: Path):
    """校验并加载实验1 window_5 导出的词表与嵌入矩阵。

    检查 preprocessing.json 与本文件完全一致、run_manifest.json 的 training_sha256
    与本次训练 CSV 一致（证明词表/向量来自同一份语料的同一次实验1训练），
    并检查双向词表、PAD=0、UNK=1、矩阵形状/有限性/PAD 全零。
    """
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Lab 1 run_manifest.json is not complete; finish Lab 1 before training Lab 2.")
    if preprocessing != PREPROCESSING or manifest.get("preprocessing") != PREPROCESSING:
        raise ValueError("The preprocessing contract does not match between the handoff and this script.")
    if manifest.get("training_sha256") != sha256(train_file):
        raise ValueError("The vocabulary and vectors must come from Lab 1 trained on this exact training CSV.")
    ids, tokens = vocab["token_to_id"], vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {t: i for i, t in enumerate(tokens)}:
        raise ValueError("Unexpected Lab 1 vocabulary mapping.")
    if int(vocab["vector_size"]) != EMBEDDING_DIM:
        raise ValueError("The handoff embedding dimension must be 128.")
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (
        matrix.shape != (len(tokens), vocab["vector_size"])
        or not np.isfinite(matrix).all()
        or matrix[0].any()
    ):
        raise ValueError("Invalid Lab 1 embedding matrix.")
    return vocab, torch.tensor(matrix, dtype=torch.float32)


def encode(tokens: list[str], vocab: dict) -> list[int]:
    """截断/补齐到 100 个位置：OOV（含实验1被 min_count 过滤的词）映射为 UNK=1，补零为 PAD。"""
    ids = [vocab["token_to_id"].get(token, 1) for token in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def load_splits(train_file: Path, dev_file: Path, test_file: Path):
    """读取三个划分；训练与任一评估集重叠即报错，dev/test 同文只从 dev 剔除。"""
    require_training_file(train_file)
    train, dev, test = (list(read_reviews(p)) for p in (train_file, dev_file, test_file))

    def keys(rows):
        return {row.key() for row in rows}

    train_keys, test_keys = keys(train), keys(test)
    if train_keys & (keys(dev) | test_keys):
        raise ValueError("Training overlaps an evaluation split. Exclude both evaluation CSVs in Lab 1.")
    # 原始 dev/test 可以共享同一条评论：保留 test 不动，只把该文本从 dev 剔除，避免同一评论跨验证/测试。
    clean_dev = [row for row in dev if row.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} must contain both Amazon labels 1 and 2.")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def dataset(rows: list[Review], vocab: dict) -> TensorDataset:
    ids = torch.tensor([encode(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


def metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict:
    """混淆矩阵行=真实类别、列=预测类别，顺序 [negative, positive]。"""
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def per_class_f1(confusion_matrix: list[list[int]]) -> dict:
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = 2 * tp / np.maximum(denom, 1)
    return {label: float(value) for label, value in zip(LABELS, f1)}


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn, return_probabilities: bool = False):
    """在 eval 模式下计算加权平均损失、Accuracy、Macro-F1、混淆矩阵与预测。"""
    model.eval()
    total = 0.0
    predictions, targets, probabilities = [], [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(y)
        if return_probabilities:
            probabilities.append(logits.softmax(dim=-1))
    target, prediction = torch.cat(targets), torch.cat(predictions)
    result = {**metrics(target, prediction), "loss": total / len(target)}
    probs = torch.cat(probabilities).tolist() if return_probabilities else []
    return result, prediction.tolist(), probs


def train_model(name, data, initial, vocab, epochs, seed):
    """训练一个 arm；initial=None 为 A，initial 为实验1矩阵（B 只复制第 2 行起）。"""
    train, dev, test = data
    # 每个 arm 都从同一 seed 重置模型参数、Dropout 与 minibatch 顺序，保证除初始化外完全一致。
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # [0] PAD 与 [1] UNK 保持与 A 相同的随机初始化（PAD 零、UNK 同种子随机）；
            # 仅 [2:] 真实词表加载实验1 window_5 的已训练向量。
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_score = -1.0
    best_epoch = 0
    best_state = None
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
        score, _, _ = evaluate(model, dev_loader, loss_fn)
        history.append({
            "model": name, "epoch": epoch,
            "train_loss": loss_sum / len(train),
            "dev_loss": score["loss"],
            "dev_macro_f1": score["macro_f1"],
        })
        print(f"{name} epoch {epoch}: train_loss {loss_sum / len(train):.4f} "
              f"dev_loss {score['loss']:.4f} dev_macro_f1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best_score:  # 严格大于：并列时保留更早的 epoch
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("No best checkpoint was recorded")
    model.load_state_dict(best_state)
    # 选定最佳 epoch 后，才用冻结的最佳权重对 test 做唯一一次评估（同时记录概率供明细/归因）。
    test_score, predictions, probabilities = evaluate(
        model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn, return_probabilities=True
    )
    result = {
        "best_dev_epoch": best_epoch,
        **test_score,
        "per_class_f1": per_class_f1(test_score["confusion_matrix"]),
        "best_dev_macro_f1": float(best_score),
    }
    return model, result, predictions, history, probabilities


def plot_history(history: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    colors = {"A_random": "#d1495b", "B_word2vec": "#1f6f8b"}
    panels = (("train_loss", "Train loss", axes[0]), ("dev_loss", "Dev loss", axes[1]), ("dev_macro_f1", "Dev Macro-F1", axes[2]))
    for name in MODEL_NAMES:
        rows = [row for row in history if row["model"] == name]
        for key, ylabel, ax in panels:
            xs = [row["epoch"] for row in rows]
            ys = [row[key] for row in rows]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=name, color=colors[name])
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.set_xticks(xs)
            if key == "dev_macro_f1":
                best = max(rows, key=lambda r: (r[key], -r["epoch"]))
                ax.scatter([best["epoch"]], [best[key]], marker="*", s=150, color=colors[name], zorder=5)
    for _, ylabel, ax in panels:
        ax.set_title(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("TextCNN: A random embedding vs B Lab-1 Word2Vec init (stars = selected best epoch)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 四、训练主流程
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding = load_handoff(args.handoff, args.train_csv)
    data = tuple(dataset(rows, vocab) for rows in (train, dev, test))

    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=False)  # 要求新目录：已存在（即使为空）也报错
    logging.basicConfig(
        filename=out / "training.log", level=logging.INFO,
        format="%(asctime)s %(message)s", encoding="utf-8", force=True,
    )
    logger = logging.getLogger("exp02")
    logger.info("Start: rows train=%d dev=%d test=%d removed_from_dev=%d vocab=%d dim=%d",
                len(train), len(dev), len(test), removed, len(vocab["id_to_token"]), vocab["vector_size"])
    handoff_manifest_path = Path(args.handoff).parent / "run_manifest.json"
    handoff_manifest = json.loads(handoff_manifest_path.read_text(encoding="utf-8"))
    matrix_np = np.load(Path(args.handoff) / "embedding.npy", allow_pickle=False)

    # 与官方报告结构一致的骨架；额外信息放在独立键中，不破坏原有字段。
    report = {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test), "dev_removed_test_overlap": removed},
        "label_order": list(LABELS),
        "seed": args.seed,
        "epochs": args.epochs,
        "input_sha256": {
            name: sha256(path) for name, path in (
                ("train", args.train_csv), ("dev", args.dev_csv), ("test", args.test_csv),
                ("embedding", Path(args.handoff) / "embedding.npy"),
            )
        },
        "models": {},
    }
    report["protocol"] = {
        "task": "Sentiment classification (Amazon Polarity), controlled A/B embedding initialization",
        "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "kernels": list(KERNELS),
        "filters_per_kernel": NUM_FILTERS, "embedding_size": EMBEDDING_DIM,
        "conv": "Conv2d(1, 100, (k, 128)) + ReLU; PAD-extending windows masked before 1-max pooling",
        "classifier": "Dropout(0.5) -> Linear(300, 2)",
        "loss": "CrossEntropyLoss", "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "max_epochs": args.epochs, "seed": args.seed,
        "embedding_trainable": {"A_random": True, "B_word2vec": True},
        "initialization": {
            "A_random": "nn.Embedding random init under torch.manual_seed(seed)",
            "B_word2vec": "same seeded init; rows[2:] overwritten by Lab-1 window_5 embedding.npy; rows[0:2] untouched",
            "PAD": "row 0 all zeros in both arms (padding_idx=0)",
            "UNK": "row 1 shared identical seeded random vector in both arms",
        },
        "model_selection": "best epoch by dev Macro-F1 per arm; strict improvement keeps earliest epoch on tie",
        "test_usage": "each arm's selected best state is evaluated on the frozen test set exactly once",
        "label_mapping": {"Amazon 1": "0 negative", "Amazon 2": "1 positive"},
        "device": "cpu (CUDA_VISIBLE_DEVICES=-1 set before torch import)",
    }
    report["split_audit"] = {
        "train_overlap_with_dev_or_test": 0,
        "train_text_duplicates": len(train) - len({row.key() for row in train}),
        "dev_test_shared_texts": removed,
        "removal_policy": "shared dev/test texts are dropped from dev only; test is kept intact and unchanged",
        "original_dev_rows": len(dev) + removed,
        "dev_rows_after_removal": len(dev),
        "test_rows": len(test),
        "label_counts": {
            "train": {LABELS[k - 1]: v for k, v in sorted(Counter(r.label for r in train).items())},
            "original_dev": {LABELS[k - 1]: v for k, v in sorted(Counter(r.label for r in list(read_reviews(args.dev_csv))).items())},
            "dev_used": {LABELS[k - 1]: v for k, v in sorted(Counter(r.label for r in dev).items())},
            "test": {LABELS[k - 1]: v for k, v in sorted(Counter(r.label for r in test).items())},
        },
        "text_key": "sha256(' '.join(tokenize(title + ' ' + text)))",
    }
    report["handoff"] = {
        "directory": str(args.handoff),
        "lab1_training_name": handoff_manifest.get("training_name"),
        "lab1_training_sha256": handoff_manifest.get("training_sha256"),
        "lab1_status": handoff_manifest.get("status"),
        "manifest_sha256": sha256(handoff_manifest_path),
        "vocab_sha256": sha256(Path(args.handoff) / "vocab.json"),
        "preprocessing_sha256": sha256(Path(args.handoff) / "preprocessing.json"),
        "embedding_sha256": sha256(Path(args.handoff) / "embedding.npy"),
        "vocab_size_with_special_tokens": len(vocab["id_to_token"]),
        "trainable_rows": len(vocab["id_to_token"]) - 2,
        "vector_size": int(vocab["vector_size"]),
        "pad_id": int(vocab["pad_id"]), "unk_id": int(vocab["unk_id"]),
        "pad_row_is_zero": bool(not matrix_np[0].any()),
        "unk_row_all_zero": bool(not matrix_np[1].any()),
        "unk_row_l2_norm": float(np.linalg.norm(matrix_np[1])),
        "embedding_dtype": str(matrix_np.dtype),
    }
    report["environment"] = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()), "device": "cpu",
        "torch_num_threads": 2, "platform": platform.platform(),
    }

    history, predictions, probabilities = [], {}, {}
    arm_seconds = {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        arm_start = time.perf_counter()
        model, model_report, pred, series, probs = train_model(name, data, initial, vocab, args.epochs, args.seed)
        arm_seconds[name] = time.perf_counter() - arm_start
        torch.save(model.state_dict(), out / f"{name}.pt")
        report["models"][name] = {**model_report, "train_seconds": round(arm_seconds[name], 4)}
        history.extend(series)
        predictions[name], probabilities[name] = pred, probs
        logger.info("Finished %s: best_epoch=%d accuracy=%.6f macro_f1=%.6f train_seconds=%.4f",
                    name, model_report["best_dev_epoch"], model_report["accuracy"],
                    model_report["macro_f1"], arm_seconds[name])

    # 测试集逐条明细（用于复核指标、误判类型与 OOV 分析）。
    prediction_rows, errors = [], []
    for idx, review in enumerate(test, 1):
        gold = review.label - 1
        a_pred, b_pred = predictions["A_random"][idx - 1], predictions["B_word2vec"][idx - 1]
        full_tokens = review.tokens()
        shown_tokens = full_tokens[:MAX_LENGTH]
        oov_tokens = [t for t in shown_tokens if t not in vocab["token_to_id"]]
        prediction_rows.append({
            "index": idx, "gold": LABELS[gold], "A_pred": LABELS[a_pred], "B_pred": LABELS[b_pred],
            "A_prob_negative": round(probabilities["A_random"][idx - 1][0], 6),
            "A_prob_positive": round(probabilities["A_random"][idx - 1][1], 6),
            "B_prob_negative": round(probabilities["B_word2vec"][idx - 1][0], 6),
            "B_prob_positive": round(probabilities["B_word2vec"][idx - 1][1], 6),
            "A_correct": int(a_pred == gold), "B_correct": int(b_pred == gold),
            "token_count": len(full_tokens), "used_length": len(shown_tokens), "truncated": int(len(full_tokens) > MAX_LENGTH),
            "oov_count": len(oov_tokens), "oov_tokens": " ".join(oov_tokens),
            "title": review.title, "text": review.text,
        })
        if a_pred == b_pred == gold:
            continue
        errors.append({"gold": LABELS[gold], "A": LABELS[a_pred], "B": LABELS[b_pred],
                       "title": review.title, "text": review.text, "oov_count": len(oov_tokens)})

    write_json(out / "metrics.json", report)  # 先写一版，最终写回时补上完整 timings
    write_json(out / "vocab.json", vocab)
    write_table(out / "history.csv", ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"], history)
    write_table(out / "errors.csv", ["gold", "A", "B", "title", "text", "oov_count"], errors)
    write_table(out / "predictions.csv", list(prediction_rows[0].keys()), prediction_rows)
    plot_history(history, out / "curves.png")

    total_seconds = time.perf_counter() - t_start
    report["timings"] = {
        "total_seconds": round(total_seconds, 4), "total_seconds_full": total_seconds,
        "A_random_train_seconds": round(arm_seconds["A_random"], 4),
        "B_word2vec_train_seconds": round(arm_seconds["B_word2vec"], 4),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(out / "metrics.json", report)
    logger.info("Complete: total_seconds=%.4f", total_seconds)
    logging.shutdown()
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# 五、推理与可解释归因（各卷积核最强激活窗口 + 对类别 logit 的精确线性贡献）
# ---------------------------------------------------------------------------
def _load_model(output_dir: Path, name: str, vocab: dict) -> TextCNN:
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    state = torch.load(Path(output_dir) / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _softmax(logits: np.ndarray) -> np.ndarray:
    ex = np.exp(logits - logits.max())
    return ex / ex.sum()


def predict(args: argparse.Namespace) -> None:
    """比较同一新评论在两个已训练模型下的预测标签与概率。OOV 映射为 UNK。"""
    vocab = json.loads((Path(args.output_dir) / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("Enter an English review with at least one token.")
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    for name in MODEL_NAMES:
        model = _load_model(args.output_dir, name, vocab)
        with torch.inference_mode():
            probabilities = model(x).softmax(dim=-1)[0]
        print(name, LABELS[int(probabilities.argmax())],
              {label: round(float(value), 4) for label, value in zip(LABELS, probabilities)})


def attribute_example(model: TextCNN, token_ids: torch.Tensor, display_tokens: list[str], top_windows: int = 3) -> dict:
    """返回单条样本的精确线性分解与每个卷积核的最强激活窗口。

    TextCNN 在推理时的分类头是线性的：z_c = b_c + Σ_j a_j * W[c, j]，
    其中 j∈[0,300) 对应 (卷积核, 通道)，a_j 是该通道在有效起始位置上的最大 ReLU 激活，
    该最大值出现的位置 s_j 就是该通道选中的 n-gram 窗口（并列取最小下标）。
    因此对类别 logit 的贡献 a_j*W[c,j]、以及对 positive-negative 间隔的贡献
    a_j*(W[1,j]-W[0,j]) 都是该前向结果的精确分解，而不是近似热力图。
    """
    model.eval()
    if token_ids.dim() == 1:
        token_ids = token_ids.unsqueeze(0)
    with torch.inference_mode():
        logits = model(token_ids)[0].detach().cpu().numpy()
        embedded = model.embedding(token_ids).unsqueeze(1)
        length = int(token_ids.ne(0).sum().item())
        weight = model.classifier[1].weight.detach().cpu().numpy()  # [2,300]
        bias = model.classifier[1].bias.detach().cpu().numpy()      # [2]
        offset = 0
        channel_records, per_kernel = [], []
        for width, conv in zip(KERNELS, model.convolutions):
            activated = conv(embedded).squeeze(-1).relu()[0].detach().cpu().numpy()  # [100, L-width+1]
            valid_starts = max(1, length - width + 1)
            activated_valid = activated[:, :valid_starts]
            best_starts = activated_valid.argmax(axis=1)
            best_acts = activated_valid.max(axis=1)
            kernel_records = []
            for channel in range(activated_valid.shape[0]):
                activation = float(best_acts[channel])
                start = int(best_starts[channel])
                j = offset + channel
                w_neg, w_pos = float(weight[0, j]), float(weight[1, j])
                record = {
                    "kernel": width, "channel": channel, "start": start, "end": start + width,
                    "window": list(display_tokens[start:start + width]),
                    "activation": activation,
                    "weight_negative": w_neg, "weight_positive": w_pos,
                    "contribution_negative": activation * w_neg,
                    "contribution_positive": activation * w_pos,
                    "margin_contribution": activation * (w_pos - w_neg),
                }
                kernel_records.append(record)
                channel_records.append(record)
            ranked = sorted(kernel_records, key=lambda r: (-r["activation"], r["channel"]))
            per_kernel.append({"kernel": width, "valid_starts": valid_starts,
                               "top_activation": ranked[0], "top_activations": ranked[:3]})
            offset += NUM_FILTERS
        # 把每个赢得 1-max 的通道贡献累加到它所在的 (kernel,start) 窗口，得到短语级证据。
        groups: dict[tuple[int, int], dict] = {}
        for r in channel_records:
            key = (r["kernel"], r["start"])
            g = groups.setdefault(key, {
                "kernel": r["kernel"], "start": r["start"], "end": r["end"],
                "window": list(display_tokens[r["start"]:r["end"]]),
                "margin_contribution": 0.0, "contribution_negative": 0.0,
                "contribution_positive": 0.0, "sum_activation": 0.0,
                "max_activation": 0.0, "num_channels": 0,
            })
            g["margin_contribution"] += r["margin_contribution"]
            g["contribution_negative"] += r["contribution_negative"]
            g["contribution_positive"] += r["contribution_positive"]
            g["sum_activation"] += r["activation"]
            g["max_activation"] = max(g["max_activation"], r["activation"])
            g["num_channels"] += 1
        windows = list(groups.values())
        sum_margin = float(sum(r["margin_contribution"] for r in channel_records))
        sum_neg = float(sum(r["contribution_negative"] for r in channel_records))
        sum_pos = float(sum(r["contribution_positive"] for r in channel_records))
        bias_margin = float(bias[1] - bias[0])
        reconstructed_margin = bias_margin + sum_margin
        return {
            "length": length,
            "logits": {"negative": float(logits[0]), "positive": float(logits[1])},
            "probabilities": {"negative": float(_softmax(logits)[0]), "positive": float(_softmax(logits)[1])},
            "bias": {"negative": float(bias[0]), "positive": float(bias[1])},
            "per_kernel_top_activation": per_kernel,
            "top_positive_windows": sorted(windows, key=lambda g: -g["margin_contribution"])[:top_windows],
            "top_negative_windows": sorted(windows, key=lambda g: g["margin_contribution"])[:top_windows],
            "decomposition": {
                "sum_activation_negative_contribution": sum_neg,
                "sum_activation_positive_contribution": sum_pos,
                "sum_margin_contribution": sum_margin,
                "bias_margin": bias_margin,
                "reconstructed_negative_logit": float(bias[0]) + sum_neg,
                "reconstructed_positive_logit": float(bias[1]) + sum_pos,
                "reconstructed_margin": reconstructed_margin,
                "actual_margin": float(logits[1] - logits[0]),
                "abs_error": abs(reconstructed_margin - float(logits[1] - logits[0])),
            },
        }


def explain(args: argparse.Namespace) -> None:
    """打印一条新评论在 A/B 下的概率、每个卷积核最强窗口及 logit 贡献。"""
    vocab = json.loads((Path(args.output_dir) / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("Enter an English review with at least one token.")
    shown = tokens[:MAX_LENGTH] + ["<PAD>"] * max(0, MAX_LENGTH - len(tokens[:MAX_LENGTH]))
    oov = [t for t in tokens[:MAX_LENGTH] if t not in vocab["token_to_id"]]
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    print(f"tokens ({len(tokens)}, used {min(len(tokens), MAX_LENGTH)}): {tokens[:MAX_LENGTH]}")
    print(f"OOV -> <UNK> ({len(oov)}): {oov}")
    for name in MODEL_NAMES:
        model = _load_model(args.output_dir, name, vocab)
        attribution = attribute_example(model, x, shown, top_windows=args.top)
        probs = attribution["probabilities"]
        predicted = LABELS[int(np.argmax([probs["negative"], probs["positive"]]))]
        print(f"\n[{name}] predicted={predicted} probabilities={{{', '.join(f'{k}: {v:.4f}' for k, v in probs.items())}}}")
        print(f"  logits={attribution['logits']}  margin(pos-neg)={attribution['logits']['positive'] - attribution['logits']['negative']:.4f}")
        for entry in attribution["per_kernel_top_activation"]:
            r = entry["top_activation"]
            print(f"  k={r['kernel']} top activation: window={r['window']} start={r['start']} channel={r['channel']} "
                  f"a={r['activation']:.4f} -> neg_logit={r['contribution_negative']:+.4f} "
                  f"pos_logit={r['contribution_positive']:+.4f} margin={r['margin_contribution']:+.4f}")
        for title, key in (("positive-supporting pooled windows", "top_positive_windows"), ("negative-supporting pooled windows", "top_negative_windows")):
            print(f"  {title}:")
            for g in attribution[key]:
                print(f"    k={g['kernel']} window={g['window']} channels={g['num_channels']} "
                      f"max_a={g['max_activation']:.3f} margin={g['margin_contribution']:+.4f} "
                      f"neg_logit={g['contribution_negative']:+.4f} pos_logit={g['contribution_positive']:+.4f}")
        d = attribution["decomposition"]
        print(f"  exact logit decomposition: bias_margin={d['bias_margin']:+.4f} + sum_margin={d['sum_margin_contribution']:+.4f} "
              f"= {d['reconstructed_margin']:+.4f} vs actual {d['actual_margin']:+.4f} (abs_error={d['abs_error']:.2e})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="训练 A_random 与 B_word2vec 并在冻结测试集评估")
    for name in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        train.add_argument(f"--{name}", required=True, type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=5)

    inference = sub.add_parser("predict", help="预测一条新评论并对比 A/B 概率")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("text", help="原始评论文本，将用官方规则清洗分词")

    explanation = sub.add_parser("explain", help="预测并给出各卷积核最强激活窗口与 logit 贡献")
    explanation.add_argument("--output-dir", type=Path, required=True)
    explanation.add_argument("--top", type=int, default=3, help="每个方向展示的聚合窗口数")
    explanation.add_argument("text")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(2)
    try:
        if args.command == "train":
            if args.epochs < 1 or args.seed < 0:
                print("--epochs must be at least 1 and --seed must be non-negative", file=sys.stderr)
                return 2
            run(args)
        elif args.command == "predict":
            predict(args)
        else:
            if args.top < 1:
                print("--top must be positive", file=sys.stderr)
                return 2
            explain(args)
    except (ValueError, OSError, FileExistsError) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
