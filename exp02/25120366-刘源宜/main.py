"""实验 2：基于 TextCNN 的情感分类（随机初始化 vs 实验 1 Word2Vec 初始化）。

独立实现说明：
- 严格复用实验 1 相同的预处理契约（PREPROCESSING / tokenize）、训练样本 CSV 与 `window_5` 交接文件
  （`embedding.npy`、`vocab.json`、`preprocessing.json` 及父目录 `run_manifest.json` 哈希校验）
- 数据划分检查：拒绝训练集与 dev/test 文本重叠；若 dev 中出现与 test 同文评论，仅从 dev 剔除并记录
- 同一 TextCNN 结构（max_len=100, kernels=(3,4,5), 各 100 滤波器, padding_idx=0, 池化前屏蔽无效窗口,
  Dropout=0.5, Linear(300,2)）与训练协议（Adam lr=1e-3, batch_size=64, 共享随机种子/批次顺序）
- 对照 A（随机初始化）与 B（实验 1 Word2Vec 初始化），两者共享全零 PAD 行和相同随机 UNK 行，均继续微调；
  各自按 dev Macro-F1 选择最佳轮次，再在冻结 test 上评估一次

用法示例：
    python main.py train \
        --train-csv work/exp01/data/train_sample.csv \
        --dev-csv course-reference/2025-spring/exp02-sentiment-classificationn/dataset/dev.csv \
        --test-csv course-reference/2025-spring/exp02-sentiment-classificationn/dataset/test.csv \
        --handoff work/exp01/outputs/formal/window_5 \
        --output-dir work/exp02/outputs/formal \
        --epochs 5 --seed 42

    python main.py predict \
        --output-dir work/exp02/outputs/formal \
        "The screen is very clear, but the battery life is terrible."
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# 与实验 1 保持逐字段一致的预处理契约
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

HTML_TAG_RE = re.compile(r"<[^>]*>")
TOKEN_RE = re.compile(PREPROCESSING["token_pattern"])
FORBIDDEN_TRAIN_STEMS = {"dev", "test", "valid", "validation"}
KNOWN_HEADERS = (
    ["label", "title", "text"],
    ["polarity", "title", "text"],
    ["label", "title", "content"],
)

MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
FILTERS_PER_KERNEL = 100
LABELS = ("negative", "positive")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", html.unescape(text)).replace("\u2019", "'")
    cleaned = HTML_TAG_RE.sub(" ", normalized).lower()
    return TOKEN_RE.findall(cleaned)


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV: 1=negative, 2=positive -> mapped to 0/1
    title: str
    text: str

    def tokens(self) -> list[str]:
        return tokenize(f"{self.title} {self.text}")

    def fingerprint(self) -> bytes:
        return hashlib.sha256(" ".join(self.tokens()).encode("utf-8")).digest()


def read_reviews(path: Path) -> list[Review]:
    rows: list[Review] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        is_first = True
        for raw in reader:
            if not raw or not any(cell.strip() for cell in raw):
                continue
            normalized = [cell.strip().lower() for cell in raw]
            if is_first and normalized in KNOWN_HEADERS:
                is_first = False
                continue
            is_first = False
            if len(raw) != 3 or raw[0].strip() not in {"1", "2"}:
                raise ValueError(
                    f"{path}: line {reader.line_num}: expected 3 columns with label 1 or 2."
                )
            review = Review(int(raw[0].strip()), raw[1].strip(), raw[2].strip())
            if not review.tokens():
                raise ValueError(
                    f"{path}: line {reader.line_num}: review has no valid English tokens."
                )
            rows.append(review)
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv_table(path: Path, fieldnames: list[str], records: list[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# ---------------------------------------------------------------------------
# 模型定义
# ---------------------------------------------------------------------------
class TextCNN(nn.Module):
    """三尺度一维卷积文本分类器（pool 前严格屏蔽越界 padding 窗口）。"""

    def __init__(self, vocab_size: int, embedding_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, FILTERS_PER_KERNEL, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(FILTERS_PER_KERNEL * len(KERNELS), 2),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids).unsqueeze(1)
        lengths = token_ids.ne(0).sum(dim=1)
        pooled_maps: list[torch.Tensor] = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            valid_starts = (lengths - width + 1).clamp_min(1)
            positions = torch.arange(activated.size(-1), device=token_ids.device)
            valid_mask = positions < valid_starts[:, None]
            pooled = activated.masked_fill(~valid_mask[:, None, :], 0.0).amax(dim=-1)
            pooled_maps.append(pooled)
        return self.classifier(torch.cat(pooled_maps, dim=1))


# ---------------------------------------------------------------------------
# 交接校验与数据编码
# ---------------------------------------------------------------------------
def load_exp1_handoff(handoff_dir: Path, train_csv: Path) -> tuple[dict, torch.Tensor]:
    vocab = json.loads((handoff_dir / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((handoff_dir / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((handoff_dir.parent / "run_manifest.json").read_text(encoding="utf-8"))

    if preprocessing != PREPROCESSING:
        raise ValueError("Exp01 preprocessing.json does not match Exp02 contract.")
    if manifest.get("training_sha256") != file_sha256(train_csv):
        raise ValueError("Exp01 run_manifest.json training_sha256 does not match --train-csv.")

    id_to_token = vocab["id_to_token"]
    token_to_id = vocab["token_to_id"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1):
        raise ValueError("Expected pad_id=0 and unk_id=1 in vocab.json.")
    if token_to_id != {tok: idx for idx, tok in enumerate(id_to_token)}:
        raise ValueError("Inconsistent bidirectional mapping in vocab.json.")

    matrix = np.load(handoff_dir / "embedding.npy", allow_pickle=False)
    expected_shape = (len(id_to_token), int(vocab["vector_size"]))
    if matrix.shape != expected_shape or not np.isfinite(matrix).all() or matrix[0].any():
        raise ValueError("Invalid embedding.npy matrix from Exp01 handoff.")

    return vocab, torch.tensor(matrix, dtype=torch.float32)


def load_and_check_splits(
    train_csv: Path, dev_csv: Path, test_csv: Path
) -> tuple[list[Review], list[Review], list[Review], int]:
    if train_csv.stem.lower() in FORBIDDEN_TRAIN_STEMS:
        raise ValueError(f"Refusing to use eval split '{train_csv}' for training.")

    train = read_reviews(train_csv)
    dev = read_reviews(dev_csv)
    test = read_reviews(test_csv)

    train_keys = {r.fingerprint() for r in train}
    dev_keys = {r.fingerprint() for r in dev}
    test_keys = {r.fingerprint() for r in test}
    if train_keys & (dev_keys | test_keys):
        raise ValueError("Data leakage: training split overlaps with dev/test.")

    clean_dev = [r for r in dev if r.fingerprint() not in test_keys]
    removed_overlap = len(dev) - len(clean_dev)
    for split_name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {r.label for r in rows} != {1, 2}:
            raise ValueError(f"Split '{split_name}' must contain both labels 1 and 2.")
    return train, clean_dev, test, removed_overlap


def encode_tokens(tokens: list[str], vocab: dict) -> list[int]:
    token_to_id = vocab["token_to_id"]
    ids = [token_to_id.get(tok, 1) for tok in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def build_tensor_dataset(rows: list[Review], vocab: dict) -> TensorDataset:
    encoded = [encode_tokens(r.tokens(), vocab) for r in rows]
    labels = [r.label - 1 for r in rows]
    return TensorDataset(
        torch.tensor(encoded, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def compute_metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict:
    cm = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    tp = cm.diag().float()
    row_sums = cm.sum(dim=1).float().clamp_min(1.0)
    col_sums = cm.sum(dim=0).float().clamp_min(1.0)
    precision = tp / col_sums
    recall = tp / row_sums
    f1 = 2.0 * tp / (cm.sum(dim=0) + cm.sum(dim=1)).float().clamp_min(1.0)
    return {
        "accuracy": float(tp.sum() / cm.sum().float()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            LABELS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i in (0, 1)
        },
    }


@torch.inference_mode()
def evaluate_model(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module
) -> tuple[dict, list[int], list[float]]:
    model.eval()
    loss_sum = 0.0
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    pos_probs: list[torch.Tensor] = []
    for x, y in loader:
        logits = model(x)
        loss_sum += loss_fn(logits, y).item() * y.size(0)
        probs = logits.softmax(dim=-1)
        preds.append(logits.argmax(dim=1))
        targets.append(y)
        pos_probs.append(probs[:, 1])
    y_true = torch.cat(targets)
    y_pred = torch.cat(preds)
    p_pos = torch.cat(pos_probs)
    report = compute_metrics(y_true, y_pred)
    report["loss"] = loss_sum / len(y_true)
    return report, y_pred.tolist(), p_pos.tolist()


def train_arm(
    arm_name: str,
    datasets: tuple[TensorDataset, TensorDataset, TensorDataset],
    init_embedding: torch.Tensor | None,
    vocab: dict,
    epochs: int,
    seed: int,
) -> tuple[TextCNN, dict, list[int], list[float], list[dict]]:
    train_ds, dev_ds, test_ds = datasets
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), int(vocab["vector_size"]))
    if init_embedding is not None:
        with torch.no_grad():
            # 保留与 A 组一致的零向量 <PAD> 和同一种子随机 <UNK>
            model.embedding.weight[2:].copy_(init_embedding[2:])

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * y.size(0)

        dev_report, _, _ = evaluate_model(model, dev_loader, loss_fn)
        history.append(
            {
                "model": arm_name,
                "epoch": epoch,
                "train_loss": train_loss_sum / len(train_ds),
                "dev_loss": dev_report["loss"],
                "dev_macro_f1": dev_report["macro_f1"],
            }
        )
        print(
            f"{arm_name} epoch {epoch}/{epochs}: "
            f"train_loss={train_loss_sum / len(train_ds):.4f}, "
            f"dev_loss={dev_report['loss']:.4f}, "
            f"dev_macro_f1={dev_report['macro_f1']:.4f}",
            flush=True,
        )
        if dev_report["macro_f1"] > best_f1:
            best_f1 = dev_report["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_report, test_preds, test_pos_probs = evaluate_model(model, test_loader, loss_fn)
    return (
        model,
        {"best_dev_epoch": best_epoch, "best_dev_macro_f1": best_f1, **test_report},
        test_preds,
        test_pos_probs,
        history,
    )


def save_curves_plot(history: list[dict], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm_name in ("A_random", "B_word2vec"):
        rows = [r for r in history if r["model"] == arm_name]
        xs = [r["epoch"] for r in rows]
        axes[0].plot(xs, [r["train_loss"] for r in rows], marker="o", label=arm_name)
        axes[1].plot(xs, [r["dev_macro_f1"] for r in rows], marker="o", label=arm_name)
    axes[0].set(xlabel="Epoch", ylabel="Train Loss", title="Training Loss")
    axes[1].set(xlabel="Epoch", ylabel="Dev Macro-F1", title="Validation Macro-F1")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output_dir}")

    train_rows, dev_rows, test_rows, removed_dev_overlap = load_and_check_splits(
        args.train_csv, args.dev_csv, args.test_csv
    )
    vocab, init_matrix = load_exp1_handoff(args.handoff, args.train_csv)
    tensor_sets = (
        build_tensor_dataset(train_rows, vocab),
        build_tensor_dataset(dev_rows, vocab),
        build_tensor_dataset(test_rows, vocab),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test": len(test_rows),
            "dev_removed_test_overlap": removed_dev_overlap,
        },
        "label_order": list(LABELS),
        "seed": args.seed,
        "epochs": args.epochs,
        "max_length": MAX_LENGTH,
        "kernels": list(KERNELS),
        "filters_per_kernel": FILTERS_PER_KERNEL,
        "vocab_size": len(vocab["id_to_token"]),
        "embedding_size": int(vocab["vector_size"]),
        "input_sha256": {
            "train": file_sha256(args.train_csv),
            "dev": file_sha256(args.dev_csv),
            "test": file_sha256(args.test_csv),
            "embedding": file_sha256(args.handoff / "embedding.npy"),
        },
        "models": {},
    }

    all_history: list[dict] = []
    all_preds: dict[str, list[int]] = {}
    all_pos_probs: dict[str, list[float]] = {}

    for arm_name, emb in (("A_random", None), ("B_word2vec", init_matrix)):
        model, arm_metrics, preds, pos_probs, hist = train_arm(
            arm_name, tensor_sets, emb, vocab, args.epochs, args.seed
        )
        torch.save(model.state_dict(), args.output_dir / f"{arm_name}.pt")
        report["models"][arm_name] = arm_metrics
        all_preds[arm_name] = preds
        all_pos_probs[arm_name] = pos_probs
        all_history.extend(hist)

    token_to_id = vocab["token_to_id"]
    errors: list[dict[str, object]] = []
    for idx, (review, pa, pb, pprob_a, pprob_b) in enumerate(
        zip(
            test_rows,
            all_preds["A_random"],
            all_preds["B_word2vec"],
            all_pos_probs["A_random"],
            all_pos_probs["B_word2vec"],
        )
    ):
        gold = review.label - 1
        if pa == pb == gold:
            continue
        toks = review.tokens()[:MAX_LENGTH]
        errors.append(
            {
                "test_index": idx,
                "gold": LABELS[gold],
                "A": LABELS[pa],
                "B": LABELS[pb],
                "A_prob_pos": round(pprob_a, 4),
                "B_prob_pos": round(pprob_b, 4),
                "oov_count": sum(1 for t in toks if t not in token_to_id),
                "token_count": len(toks),
                "title": review.title,
                "text": review.text,
            }
        )

    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_csv_table(
        args.output_dir / "history.csv",
        ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"],
        all_history,
    )
    write_csv_table(
        args.output_dir / "errors.csv",
        [
            "test_index",
            "gold",
            "A",
            "B",
            "A_prob_pos",
            "B_prob_pos",
            "oov_count",
            "token_count",
            "title",
            "text",
        ],
        errors,
    )
    save_curves_plot(all_history, args.output_dir / "curves.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved {len(errors)} error/disagreement rows to {args.output_dir / 'errors.csv'}")
    return 0


@torch.inference_mode()
def cmd_predict(args: argparse.Namespace) -> int:
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    toks = tokenize(args.text)
    if not toks:
        raise ValueError("Please provide an English review containing at least one token.")

    oov_tokens = [t for t in toks[:MAX_LENGTH] if t not in vocab["token_to_id"]]
    x = torch.tensor([encode_tokens(toks, vocab)], dtype=torch.long)
    print(f"Input: {args.text}")
    print(f"Tokens ({len(toks[:MAX_LENGTH])}): {toks[:MAX_LENGTH]}")
    print(f"OOV tokens ({len(oov_tokens)}): {oov_tokens}")
    for arm_name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), int(vocab["vector_size"]))
        state = torch.load(
            args.output_dir / f"{arm_name}.pt",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state)
        probs = model.eval()(x).softmax(dim=-1)[0]
        pred_label = LABELS[int(probs.argmax())]
        print(
            f"{arm_name}: pred={pred_label} "
            f"(negative={float(probs[0]):.4f}, positive={float(probs[1]):.4f})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp02: TextCNN random vs Word2Vec init")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and evaluate arms A and B")
    p_train.add_argument("--train-csv", type=Path, required=True)
    p_train.add_argument("--dev-csv", type=Path, required=True)
    p_train.add_argument("--test-csv", type=Path, required=True)
    p_train.add_argument("--handoff", type=Path, required=True)
    p_train.add_argument("--output-dir", type=Path, default=Path("work/exp02/outputs/formal"))
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Compare A vs B prediction on a new review")
    p_pred.add_argument("--output-dir", type=Path, required=True)
    p_pred.add_argument("text", type=str)
    p_pred.set_defaults(func=cmd_predict)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        return int(args.func(args))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
