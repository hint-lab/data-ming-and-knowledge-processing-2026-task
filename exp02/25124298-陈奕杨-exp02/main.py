"""实验二核心代码：TextCNN 情感分类，随机初始化 vs 实验一 Word2Vec 初始化。

只保留能得出结论的最小路径：读数据、建模型、训练、评估、终端打印。
完整版 run_lab02.py 里另有 argparse、模型落盘、曲线图、错例 CSV、单条预测。
"""
import csv
import html
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MAX_LENGTH = 100
BATCH_SIZE = 64
KERNELS = (3, 4, 5)
LABELS = ("negative", "positive")


def tokenize(text):
    # 与实验一 lab_common.tokenize 同一套规则；改规则会让 id 与词向量行号错位
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", re.sub(r"<[^>]*>", " ", text).lower())


def read_csv(path):
    """读 label,title,text，返回 (label, title, text, tokens)。"""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            # 原版遇到非 1/2 标签会抛 ValueError；这里静默跳过表头与空行
            if len(row) == 3 and row[0].strip() in {"1", "2"}:
                title, text = row[1].strip(), row[2].strip()
                rows.append((int(row[0]), title, text, tokenize(title + " " + text)))
    return rows


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv2d(1, 100, (w, embedding_size)) for w in KERNELS)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            # 只保留完整落在真实文本内的窗口，不让 padding 参与 1-max 池化
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1)) < valid_starts[:, None]
            features.append(activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1))
        return self.classifier(torch.cat(features, dim=1))


def encode(tokens, vocab):
    ids = [vocab["token_to_id"].get(t, vocab["unk_id"]) for t in tokens[:MAX_LENGTH]]
    return ids + [vocab["pad_id"]] * (MAX_LENGTH - len(ids))


def to_dataset(rows, vocab):
    ids = torch.tensor([encode(r[3], vocab) for r in rows], dtype=torch.long)
    labels = torch.tensor([r[0] - 1 for r in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


def metrics(target, prediction):
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    diagonal = matrix.diag()
    f1 = 2 * diagonal / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return float(diagonal.sum() / matrix.sum()), float(f1.mean())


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
    return total / len(target), *metrics(target, prediction)


def train_one(name, data, initial, vocab, epochs=5, seed=42):
    """训练一组模型；initial 为 None 表示随机初始化，否则用实验一词向量。"""
    train, dev, test = data
    # 两组都从同一随机种子重来，唯一差别就是 embedding 初值
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # 保留共用：PAD 行全零、UNK 行为同一随机向量，只覆盖 [2:]
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        dev_loss, _, dev_f1 = evaluate(model, dev_loader, loss_fn)
        print(f"{name} epoch {epoch}: dev loss {dev_loss:.4f} | dev macro-F1 {dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1, best_epoch = dev_f1, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # 用 dev 最优轮去评 test，不能拿 test 选模型
    model.load_state_dict(best_state)
    _, accuracy, f1 = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    print(f"{name} test: acc {accuracy:.4f} | macro-F1 {f1:.4f} | 最佳轮次 {best_epoch}")


def main(train_csv, handoff, eval_dir):
    handoff, eval_dir = Path(handoff), Path(eval_dir)
    vocab = json.loads((handoff / "vocab.json").read_text(encoding="utf-8"))
    embedding = torch.tensor(np.load(handoff / "embedding.npy", allow_pickle=False), dtype=torch.float32)

    train, dev, test = read_csv(train_csv), read_csv(eval_dir / "dev.csv"), read_csv(eval_dir / "test.csv")
    test_keys = {(r[1], r[2]) for r in test}
    if {(r[1], r[2]) for r in train} & (test_keys | {(r[1], r[2]) for r in dev}):
        raise ValueError("训练集与评估集重叠：实验一应先排除 dev/test 两份 CSV")
    dev = [r for r in dev if (r[1], r[2]) not in test_keys]  # 原始 dev/test 有 1 条重复，保住 test
    print(f"train {len(train)} | dev {len(dev)} | test {len(test)}")

    data = tuple(to_dataset(rows, vocab) for rows in (train, dev, test))
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        train_one(name, data, initial, vocab)


if __name__ == "__main__":
    # 改本机核数自适应，实测比写死 2 线程快 3.5 倍；只影响速度，不影响结果
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # 三个位置参数：训练集、实验一交接目录、评估数据目录
    defaults = ("../exp01-word2vec/data/train_sample.csv",
                "../exp01-word2vec/outputs/formal/window_5", "data")
    main(*(sys.argv[1:4] or defaults))
