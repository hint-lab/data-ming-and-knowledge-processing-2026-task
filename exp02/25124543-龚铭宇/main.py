#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验二：基于 TextCNN 的文本情感分类（A/B 仅改变 Embedding 初始化）。

用法：
    python main.py                        # 自动向上查找实验一的数据、词表与词向量
    python main.py --data-dir ../实验一/data/raw \
                   --vocab ../实验一/outputs/models/vocab_window5.json \
                   --vectors ../实验一/outputs/models/vectors_window5.npy
    python main.py --predict "The screen is very clear, but the battery life is terrible."

产物写入 --output-dir（默认：系统临时目录/exp02_results）：训练日志、指标、混淆矩阵、
全部测试样本的预测与最高贡献窗口、错误案例候选、分类 vs 关系抽取对照表、曲线图与模型。
依赖：torch、numpy、scikit-learn；画图需要 matplotlib（可选）。
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

# ---------------- 固定超参（A/B 共用） ----------------
SEED = 42
EMBED_DIM = 128
NUM_FILTERS = 100
KERNELS = (3, 4, 5)
MAX_LEN = 100
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 10
DROPOUT = 0.5
PAD_ID, UNK_ID = 0, 1
NEG_LABELS, POS_LABELS = {0, 1}, {3, 4}

# ---------------- 与实验一相同的清洗与分词规则 ----------------
NEGATION_KEEP = {
    "not", "no", "nor", "none", "never", "cannot", "n't", "without",
    "nothing", "neither", "nobody", "nowhere", "but", "however", "though",
    "although", "yet", "against",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_KEEP
URL_RE = re.compile(r"https?://\S+|www\.\S+")
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc]")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

TASK_COMPARISON = """维度,句子级情感分类（实验 2）,实体关系抽取（实验 3）
任务定义,判断一条评论的情感极性（0 负 / 1 正）,判断句中一对实体之间的关系类型
输入单元,一条评论的 token 序列（定长 100）,一句话 + 实体在句中的位置（头实体 span、尾实体 span）
输出空间,2 类概率（softmax）,K 类关系 + 无关系（通常是 K+1 类）
标签结构,句子级单标签,实体对级标签（一条句子可产出多个三元组）
监督信号,极性标签（好/坏）,关系标签 + 实体 span 边界
典型模型,TextCNN（本实验）/ BiLSTM / BERT 分类头,PCNN / BERT + 实体标记 / 图网络
损失函数,CrossEntropy,CrossEntropy（关系分类）+ 边界/负采样损失
评价指标,Accuracy、Macro-F1、混淆矩阵,关系级 Precision / Recall / F1（strict 需边界正确）
主要错误类型,转折、反讽、OOV、截断导致 polarity 反转,实体边界错、关系混淆（如 near / located_in）、无关系误报
标注成本,低：整句一个标签,高：需标出实体 span 并判断关系
共享技术底座,词向量表示、卷积/池化特征、Dropout、Adam,同左 + 位置特征、实体对编码、负例构造
衔接关系,实验 1 词向量 → 实验 2 句子分类,实验 2 的句子级标签 → 实验 3 下沉到句内实体对
"""


# ---------------- 基础工具 ----------------
def tokenize(text: str) -> list[str]:
    """与实验一完全相同的分词：小写、统一撇号、去 URL、取词、去单字符与停用词。"""
    text = APOSTROPHE_RE.sub("'", str(text).lower())
    text = URL_RE.sub(" ", text)
    return [w for w in TOKEN_RE.findall(text) if len(w) > 1 and w not in STOP_WORDS]


def set_seed(seed: int = SEED) -> None:
    """固定随机源；cudnn 使用 benchmark 模式（本机 deterministic 会慢约 70 倍）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return torch.device("cuda")
    return torch.device("cpu")


def snapshot_rng() -> dict:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def search(*relative_paths: str) -> Path | None:
    """从当前目录向上查找第一个存在的候选路径。"""
    for root in [Path.cwd(), *Path(__file__).resolve().parents]:
        for rel in relative_paths:
            path = root / rel
            if path.exists():
                return path
    return None


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# ---------------- 数据 ----------------
def read_split(data_dir: Path, split: str):
    """读取一份 jsonl：0,1 → 0（负评），3,4 → 1（正评），2（中性）丢弃。"""
    texts, labels = [], []
    with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            y = record.get("label")
            if y in NEG_LABELS:
                y = 0
            elif y in POS_LABELS:
                y = 1
            else:
                continue
            texts.append(record.get("text", ""))
            labels.append(y)
    return texts, np.asarray(labels, dtype=np.int64)


def encode(texts: list[str], vocab: dict[str, int]):
    """文本 → 定长索引矩阵：0=PAD，1=UNK，实验一词表 id 从 2 开始。"""
    x = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    tokens = 0
    oov = 0
    truncated = 0
    for i, text in enumerate(texts):
        words = tokenize(text)
        tokens += len(words)
        if len(words) > MAX_LEN:
            truncated += 1
        ids = [vocab.get(w, -1) for w in words[:MAX_LEN]]
        for j, word_id in enumerate(ids):
            if word_id < 0:
                x[i, j] = UNK_ID
                oov += 1
            else:
                x[i, j] = word_id + 2
    return x, {"n": len(texts), "tokens": tokens, "oov": oov, "truncated": truncated}


def build_id2word(vocab: dict[str, int]) -> list[str]:
    id2word = ["<PAD>", "<UNK>"] + [""] * len(vocab)
    for word, idx in vocab.items():
        id2word[idx + 2] = word
    return id2word


# ---------------- 模型 ----------------
class TextCNN(nn.Module):
    """[B,100] → Embedding [B,100,128] → 1×Conv(k,128) 三路 → 1-Max 池化 → [B,300] → Linear → [B,2]。"""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(
            nn.Conv2d(1, NUM_FILTERS, (k, EMBED_DIM)) for k in KERNELS
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(NUM_FILTERS * len(KERNELS), 2)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        embedded = self.embedding(x).unsqueeze(1)        # [B, 1, L, E]
        return [torch.relu(conv(embedded)).squeeze(3) for conv in self.convs]  # 各 [B,100,L-k+1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = [f.max(dim=2).values for f in self.features(x)]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


# ---------------- 训练与评估 ----------------
def evaluate(model: TextCNN, x: np.ndarray, y: np.ndarray, device, batch_size: int = 512) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    probs, loss_sum = [], 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start:start + batch_size]).to(device)
            yb = torch.from_numpy(y[start:start + batch_size]).to(device)
            logits = model(xb)
            loss_sum += float(criterion(logits, yb))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    prob = np.concatenate(probs)
    pred = prob.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    neg_n = max(int((y == 0).sum()), 1)
    pos_n = max(int((y == 1).sum()), 1)
    return {
        "loss": loss_sum / max(len(y), 1),
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "cm": matrix, "prob": prob, "pred": pred,
        "precision": precision, "recall": recall, "f1": f1,
        "fn_rate": float(matrix[0, 1] / neg_n),
        "fp_rate": float(matrix[1, 0] / pos_n),
    }


def train_model(tag: str, init: str, initial: TextCNN, init_rng: dict, vectors: np.ndarray,
                data: dict, device, epochs: int, log) -> dict:
    """训练一个模型：按验证集 Macro-F1 选最佳轮；本函数不接触测试集。"""
    restore_rng(init_rng)                       # 让 A/B 的 dropout 随机流从同一位置开始
    model = copy.deepcopy(initial)              # 除 embedding[2:] 外与另一模型逐位相同
    if init == "pretrained":
        with torch.no_grad():
            model.embedding.weight[2:2 + len(vectors)].copy_(torch.as_tensor(vectors))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    x_train, y_train = data["train"]
    x_val, y_val = data["validation"]
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE, shuffle=True, generator=generator,
    )

    history = []
    best = {"macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()
        model.train()
        running, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        val = evaluate(model, x_val, y_val, device)
        row = {
            "model": tag, "epoch": epoch, "train_loss": running / seen,
            "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        log(f"  [{tag} ep{epoch:2d}] train_loss={row['train_loss']:.4f}  val_loss={row['val_loss']:.4f}  "
            f"val_macro_f1={row['val_macro_f1']:.4f}  ({time.perf_counter() - start_time:.1f}s)")
        if val["macro_f1"] > best["macro_f1"]:
            best = {
                "macro_f1": val["macro_f1"], "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }

    model.load_state_dict(best["state"])
    return {"model": model, "history": history, "best_epoch": best["epoch"]}


@torch.no_grad()
def explain_batch(model: TextCNN, x: np.ndarray, id2word: list[str], device, batch_size: int = 256) -> dict:
    """对每条样本给出预测类、正类概率，以及贡献最大的窗口（k、通道、贡献、短语）。

    贡献 = ReLU(卷积响应) × 全连接层对预测类的权重；窗口只在真实 token 内取最大，
    不包含跨 PAD 的窗口。
    """
    model.eval()
    n = len(x)
    out = {
        "pred": np.zeros(n, dtype=np.int64), "p_pos": np.zeros(n, dtype=np.float64),
        "window": [""] * n, "k": np.zeros(n, dtype=np.int64),
        "channel": np.full(n, -1, dtype=np.int64), "contrib": np.full(n, np.nan),
    }
    min_k = min(KERNELS)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(x[start:start + batch_size]).to(device)
        prob = torch.softmax(model(xb), dim=1)
        pred = prob.argmax(dim=1)
        feats = model.features(xb)
        real_len = (xb != PAD_ID).sum(dim=1)                 # [B]

        values, positions, valid_groups = [], [], []
        for k, f in zip(KERNELS, feats):
            length = f.shape[2]
            valid = real_len - k + 1                         # 该样本在k-gram下的合法起点数 [B]
            cols = torch.arange(length, device=device).unsqueeze(0)
            mask = cols < valid.unsqueeze(1)                 # [B, L-k+1]
            masked = f.masked_fill(~mask.unsqueeze(1), -1e9)
            val, pos = masked.max(dim=2)                     # [B, NUM_FILTERS]
            values.append(val)
            positions.append(pos)
            valid_groups.append((valid > 0).unsqueeze(1).expand(-1, NUM_FILTERS))

        all_values = torch.cat(values, dim=1)                # [B, 300]
        all_positions = torch.cat(positions, dim=1)
        is_valid = torch.cat(valid_groups, dim=1)
        weights = model.fc.weight[pred]                      # [B, 300]
        contrib = torch.where(is_valid, all_values * weights, torch.full_like(all_values, -1e9))

        best_channel = contrib.argmax(dim=1)
        rows = torch.arange(len(xb), device=device)
        best_contrib = contrib[rows, best_channel]
        best_pos = all_positions[rows, best_channel]
        best_k = torch.tensor(KERNELS, device=device)[best_channel // NUM_FILTERS]

        for i in range(len(xb)):
            idx = start + i
            out["pred"][idx] = int(pred[i].item())
            out["p_pos"][idx] = float(prob[i, 1].item())
            if int(real_len[i].item()) < min_k:              # 清洗后不足 3 个 token，没有合法窗口
                continue
            pos = int(best_pos[i].item())
            k = int(best_k[i].item())
            ids = xb[i, pos:pos + k].cpu().tolist()
            phrase = " ".join(id2word[t] for t in ids if t not in (PAD_ID, UNK_ID)) or "<PAD>"
            out["window"][idx] = phrase
            out["k"][idx] = k
            out["channel"][idx] = int(best_channel[i].item())
            out["contrib"][idx] = float(best_contrib[i].item())
    return out


def mcnemar_exact(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray):
    """精确 McNemar（二项检验）：只统计两模型判断不一致的样本。"""
    a_right_b_wrong = int(((pred_a == y) & (pred_b != y)).sum())
    a_wrong_b_right = int(((pred_a != y) & (pred_b == y)).sum())
    n = a_right_b_wrong + a_wrong_b_right
    if n == 0:
        return a_right_b_wrong, a_wrong_b_right, 1.0
    tail = sum(math.comb(n, i) for i in range(min(a_right_b_wrong, a_wrong_b_right) + 1)) / (2 ** n)
    return a_right_b_wrong, a_wrong_b_right, min(1.0, 2 * tail)


def plot_curves(history: list[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for tag in ("A", "B"):
        rows = [r for r in history if r["model"] == tag]
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["val_macro_f1"] for r in rows], marker="o", ms=4, label=f"Model {tag}")
        axes[1].plot(epochs, [r["val_loss"] for r in rows], marker="o", ms=4, label=f"Model {tag}")
    axes[0].set(xlabel="epoch", ylabel="val Macro-F1", title="Validation Macro-F1")
    axes[1].set(xlabel="epoch", ylabel="val loss", title="Validation loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 推理 ----------------
def predict_mode(args, device) -> int:
    out_dir = args.output_dir
    vocab_path = args.vocab or (out_dir / "vocab.json")
    if not vocab_path.is_file():
        vocab_path = search("实验一/outputs/models/vocab_window5.json", "outputs/models/vocab_window5.json")
    if not vocab_path or not Path(vocab_path).is_file():
        raise SystemExit("找不到词表，请用 --vocab 指定 vocab_window5.json")
    if not (out_dir / "model_A.pt").is_file() or not (out_dir / "model_B.pt").is_file():
        raise SystemExit(f"{out_dir} 下没有训练好的模型，请先运行 python main.py 或指定 --output-dir")
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    id2word = build_id2word(vocab)
    x, _ = encode([args.predict], vocab)
    print(f"文本: {args.predict}")
    for tag in ("A", "B"):
        checkpoint = torch.load(out_dir / f"model_{tag}.pt", map_location=device, weights_only=False)
        model = TextCNN(checkpoint["vocab_size"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        result = explain_batch(model, x, id2word, device)
        pred = int(result["pred"][0])
        p_pos = result["p_pos"][0]
        label = "正评 (1)" if pred == 1 else "负评 (0)"
        print(f"  [{tag}] 预测：{label}  P(负)={1 - p_pos:.4f}  P(正)={p_pos:.4f}")
        if result["window"][0]:
            print(f"       最高贡献窗口：k={result['k'][0]} 通道={result['channel'][0]} "
                  f"贡献={result['contrib'][0]:+.3f} 「{result['window'][0]}」")
    return 0


# ---------------- 主流程 ----------------
def main() -> int:
    parser = argparse.ArgumentParser(description="实验二：TextCNN 情感分类（A/B 只改变 Embedding 初始化）")
    parser.add_argument("--data-dir", type=Path, default=None, help="含 train/validation/test.jsonl 的目录")
    parser.add_argument("--vocab", type=Path, default=None, help="实验一词表 vocab_window5.json")
    parser.add_argument("--vectors", type=Path, default=None, help="实验一词向量 vectors_window5.npy")
    parser.add_argument("--output-dir", type=Path, default=Path(tempfile.gettempdir()) / "exp02_results",
                        help="模型与结果输出目录（默认：系统临时目录/exp02_results）")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数（A/B 相同，默认 10）")
    parser.add_argument("--predict", default=None, metavar="TEXT", help="用已保存的模型预测一句英文评论")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    if args.predict is not None:
        return predict_mode(args, device)

    data_dir = args.data_dir or search("实验一/data/raw", "data/raw")
    if data_dir is None or not (Path(data_dir) / "train.jsonl").is_file():
        parser.error("找不到数据目录（需含 train/validation/test.jsonl），请用 --data-dir 指定")
    data_dir = Path(data_dir)
    vocab_path = args.vocab or search("实验一/outputs/models/vocab_window5.json", "outputs/models/vocab_window5.json")
    vectors_path = args.vectors or search("实验一/outputs/models/vectors_window5.npy", "outputs/models/vectors_window5.npy")
    if not vocab_path or not Path(vocab_path).is_file():
        parser.error("找不到词表 vocab_window5.json，请用 --vocab 指定")
    if not vectors_path or not Path(vectors_path).is_file():
        parser.error("找不到词向量 vectors_window5.npy，请用 --vectors 指定")

    logs = []

    def log(message: str = "") -> None:
        print(message, flush=True)
        logs.append(str(message))

    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    vectors = np.load(vectors_path)
    assert vectors.shape == (len(vocab), EMBED_DIM), vectors.shape
    id2word = build_id2word(vocab)

    log("=" * 72)
    log(f"实验二 · TextCNN 情感分类   device={device}  epochs={args.epochs}")
    log(f"数据: {data_dir} | 词表: {len(vocab):,} 词 | 向量: {vectors.shape}")
    log(f"超参: dim={EMBED_DIM} filters={NUM_FILTERS} kernels={KERNELS} max_len={MAX_LEN} "
        f"batch={BATCH_SIZE} lr={LR} dropout={DROPOUT} seed={SEED}")
    log("=" * 72)

    data, texts_test, y_test = {}, None, None
    for split in ("train", "validation", "test"):
        texts, labels = read_split(data_dir, split)
        x, stats = encode(texts, vocab)
        data[split] = (x, labels)
        log(f"{split:<10} n={stats['n']:,}  tokens={stats['tokens']:,}  "
            f"OOV={stats['oov']:,} ({stats['oov'] / max(stats['tokens'], 1) * 100:.2f}%)  "
            f"截断={stats['truncated']}  正评={labels.mean() * 100:.1f}%")
        if split == "test":
            texts_test = texts
            y_test = labels

    # 母本模型只建一次，A/B 均从它 deepcopy；B 只覆写 embedding[2:]
    set_seed(SEED)
    initial = TextCNN(vocab_size=len(vocab) + 2)
    init_rng = snapshot_rng()

    results, history = {}, []
    for tag, init in (("A", "random"), ("B", "pretrained")):
        log(f"\n【训练模型 {tag}】init={init}")
        start_time = time.perf_counter()
        res = train_model(tag, init, initial, init_rng, vectors, data, device, args.epochs, log)
        # 选模完成后，测试集只评估一次
        res["test"] = evaluate(res["model"], *data["test"], device)
        res["seconds"] = time.perf_counter() - start_time
        results[tag] = res
        history.extend(res["history"])
        test = res["test"]
        log(f"  最佳轮次 epoch={res['best_epoch']} (按验证集 Macro-F1)  总耗时 {res['seconds']:.1f}s")
        log(f"  测试集: acc={test['acc']:.4f}  macro-F1={test['macro_f1']:.4f}  "
            f"FN={int(test['cm'][0, 1])}  FP={int(test['cm'][1, 0])}")
        torch.save(
            {"state_dict": res["model"].state_dict(), "vocab_size": len(vocab) + 2,
             "best_epoch": res["best_epoch"], "metrics": {"acc": test["acc"], "macro_f1": test["macro_f1"]}},
            args.output_dir / f"model_{tag}.pt",
        )

    # ---- 结果表 ----
    metric_rows = []
    for tag in ("A", "B"):
        test = results[tag]["test"]
        cm = test["cm"]
        metric_rows.append([
            f"模型 {tag}", round(test["acc"], 4), round(test["macro_f1"], 4),
            round(test["precision"][0], 4), round(test["recall"][0], 4), round(test["f1"][0], 4),
            round(test["precision"][1], 4), round(test["recall"][1], 4), round(test["f1"][1], 4),
            results[tag]["best_epoch"], int(cm[0, 1]), int(cm[1, 0]),
            f"{test['fn_rate'] * 100:.2f}%", f"{test['fp_rate'] * 100:.2f}%",
        ])
    write_csv(args.output_dir / "metrics.csv",
              ["模型", "Accuracy", "Macro-F1", "P(负)", "R(负)", "F1(负)", "P(正)", "R(正)", "F1(正)",
               "最佳轮次", "FN", "FP", "FN率", "FP率"], metric_rows)
    for tag in ("A", "B"):
        cm = results[tag]["test"]["cm"]
        write_csv(args.output_dir / f"confusion_{tag}.csv", ["真实\\预测", "预测负评(0)", "预测正评(1)"],
                  [["真实负评(0)", int(cm[0, 0]), int(cm[0, 1])],
                   ["真实正评(1)", int(cm[1, 0]), int(cm[1, 1])]])
    write_csv(args.output_dir / "history.csv",
              ["model", "epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"],
              [[r["model"], r["epoch"], round(r["train_loss"], 4), round(r["val_loss"], 4),
                round(r["val_acc"], 4), round(r["val_macro_f1"], 4)] for r in history])

    b, c, p_value = mcnemar_exact(results["A"]["test"]["pred"], results["B"]["test"]["pred"], y_test)

    # ---- 全部测试样本的预测与最高贡献窗口 ----
    attr = {tag: explain_batch(results[tag]["model"], data["test"][0], id2word, device) for tag in ("A", "B")}
    pred_rows = []
    for i in range(len(texts_test)):
        pred_rows.append([
            i, int(y_test[i]), texts_test[i],
            int(attr["A"]["pred"][i]), f"{attr['A']['p_pos'][i]:.4f}",
            int(attr["A"]["k"][i]), int(attr["A"]["channel"][i]),
            "" if math.isnan(attr["A"]["contrib"][i]) else f"{attr['A']['contrib'][i]:.4f}",
            attr["A"]["window"][i],
            int(attr["B"]["pred"][i]), f"{attr['B']['p_pos'][i]:.4f}",
            int(attr["B"]["k"][i]), int(attr["B"]["channel"][i]),
            "" if math.isnan(attr["B"]["contrib"][i]) else f"{attr['B']['contrib'][i]:.4f}",
            attr["B"]["window"][i],
        ])
    write_csv(args.output_dir / "predictions_test.csv",
              ["idx", "label", "text", "pred_A", "pA_pos", "A_k", "A_channel", "A_contrib", "A_window",
               "pred_B", "pB_pos", "B_k", "B_channel", "B_contrib", "B_window"], pred_rows)

    # ---- 错误案例候选（按类别各取若干条，含证据窗口）----
    label_arr = y_test
    pred_a, pred_b = attr["A"]["pred"], attr["B"]["pred"]
    pa, pb = attr["A"]["p_pos"], attr["B"]["p_pos"]
    groups = [
        ("A错B对", (pred_a != label_arr) & (pred_b == label_arr), np.abs(pb - 0.5)),
        ("B错A对", (pred_a == label_arr) & (pred_b != label_arr), np.abs(pb - 0.5)),
        ("都错_差评判成好评", (label_arr == 0) & (pred_a == 1) & (pred_b == 1), pb),
        ("都错_好评判成差评", (label_arr == 1) & (pred_a == 0) & (pred_b == 0), 1 - pb),
    ]
    case_rows = []
    for group_name, mask, score in groups:
        indices = np.where(mask)[0]
        indices = indices[np.argsort(-score[indices])][:3]
        for i in indices:
            case_rows.append([
                group_name, int(i), int(y_test[i]), texts_test[i],
                int(pred_a[i]), f"{pa[i]:.4f}", int(attr["A"]["k"][i]), int(attr["A"]["channel"][i]),
                "" if math.isnan(attr["A"]["contrib"][i]) else f"{attr['A']['contrib'][i]:.4f}", attr["A"]["window"][i],
                int(pred_b[i]), f"{pb[i]:.4f}", int(attr["B"]["k"][i]), int(attr["B"]["channel"][i]),
                "" if math.isnan(attr["B"]["contrib"][i]) else f"{attr['B']['contrib'][i]:.4f}", attr["B"]["window"][i],
            ])
    write_csv(args.output_dir / "cases_candidates.csv",
              ["类型", "idx", "label", "text", "pred_A", "pA_pos", "A_k", "A_channel", "A_contrib", "A_window",
               "pred_B", "pB_pos", "B_k", "B_channel", "B_contrib", "B_window"], case_rows)

    (args.output_dir / "task_comparison.csv").write_text(TASK_COMPARISON, encoding="utf-8-sig")
    (args.output_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    plot_curves(history, args.output_dir / "training_curves.png")

    log("\n【测试集指标】")
    log(f"模型 A（随机）      acc={results['A']['test']['acc']:.4f}  macro-F1={results['A']['test']['macro_f1']:.4f}")
    log(f"模型 B（预训练）    acc={results['B']['test']['acc']:.4f}  macro-F1={results['B']['test']['macro_f1']:.4f}")
    log(f"McNemar 精确检验: A对B错={b}  A错B对={c}  p={p_value:.4f}")
    log(f"错误方向: A 漏判(FN)={results['A']['test']['fn_rate']*100:.2f}% 误判(FP)={results['A']['test']['fp_rate']*100:.2f}% | "
        f"B 漏判(FN)={results['B']['test']['fn_rate']*100:.2f}% 误判(FP)={results['B']['test']['fp_rate']*100:.2f}%")
    log(f"\n产物目录: {args.output_dir}")
    (args.output_dir / "train.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
