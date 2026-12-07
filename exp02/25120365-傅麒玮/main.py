"""TextCNN 情感分类。依赖 torch、gensim、scikit-learn、numpy 和 matplotlib。"""
import argparse
import copy
import csv
import hashlib
import json
import random
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 42
KEEP = set("no not nor never neither but however yet although though against hardly barely less without only very too".split())
STOP = ENGLISH_STOP_WORDS - KEEP


def existing_asset(*parts):
    for folder in Path(__file__).resolve().parents:
        candidate = folder.joinpath("实验成果", *parts)
        if candidate.is_file():
            return candidate
    return None

def tokens(text):
    text = text.lower().replace("won't", "will not").replace("can't", "can not").replace("n't", " not")
    return [word for word in re.findall("[a-z]+", text) if word not in STOP]

def encode(text, vocab):
    ids = [vocab.get(w, 1) for w in tokens(text)[:100]]
    return ids + [0] * (100 - len(ids))

def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 128, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv2d(1, 100, (k, 128)) for k in (3, 4, 5))
        self.drop = nn.Dropout(0.5)
        self.classifier = nn.Linear(300, 2)

    def features(self, ids):
        embedded = self.embedding(ids).unsqueeze(1)
        return [layer(embedded).squeeze(3).relu().max(dim=2) for layer in self.filters]

    def forward(self, ids):
        pooled = torch.cat([x.values for x in self.features(ids)], dim=1)
        return self.classifier(self.drop(pooled))

@torch.no_grad()
def inspect(model, ids, words):
    features = model.features(ids.unsqueeze(0))
    pooled = torch.cat([x.values for x in features], 1)[0]
    logits = model.classifier(pooled)
    pred = logits.argmax().item()
    weights = model.classifier.weight[pred] - model.classifier.weight[1-pred]
    channel = int((weights * pooled).argmax())
    group, offset = divmod(channel, 100)
    start = features[group].indices[0, offset].item()
    window = (words[:100] + ["<PAD>"] * 100)[start:start+3+group]
    return pred, round(logits.softmax(0)[1].item(), 5), " ".join(window)

def train(archive, out, external):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    with zipfile.ZipFile(archive) as z:
        filename = next((n for n in z.namelist()
                         if n.split("/")[-1] == "amazon_cells_labelled.txt" and "__MACOSX" not in n), None)
        if filename is None:
            raise ValueError("压缩包中缺少 amazon_cells_labelled.txt")
        lines = z.read(filename).decode("utf-8-sig").splitlines()
    unique = {}
    for line in filter(str.strip, lines):
        sentence, label = line.rsplit("\t", 1)
        unique.setdefault(sentence.strip().casefold(), (sentence.strip(), int(label)))
    texts, labels = zip(*unique.values())
    index = np.arange(len(labels))
    tr, held = train_test_split(index, test_size=0.30, stratify=labels, random_state=SEED)
    va, te = train_test_split(held, test_size=0.5, stratify=np.array(labels)[held], random_state=SEED)
    splits = {"train": tr, "val": va, "test": te}
    samples = [tokens(texts[i]) for i in tr]
    if external is not None:
        metadata = external.parent / "训练设置.json"
        if metadata.is_file():
            settings = json.loads(metadata.read_text(encoding="utf-8"))
            if (settings["amazon_zip_sha256"] != hashlib.sha256(archive.read_bytes()).hexdigest()
                    or settings["splits"] != {name: ids.tolist() for name, ids in splits.items()}):
                raise ValueError("实验一模型的 Amazon 数据或划分与实验二不一致")
        vectors = Word2Vec.load(str(external)).wv
        if vectors.vector_size != 128:
            raise ValueError("实验一 Word2Vec 应为 128 维")
        if set(vectors.index_to_key) - {word for text in samples for word in text}:
            raise ValueError("实验一词表含当前训练集中不存在的词，请核对数据隔离")
    else:
        vectors = Word2Vec(samples, vector_size=128, window=5, min_count=1, sg=1,
                           workers=1, seed=SEED, epochs=20).wv
    # 词表与预训练词向量同序。PAD 和 UNK 分别保留索引 0、1。
    vocab = {word: idx + 2 for idx, word in enumerate(vectors.index_to_key)}
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "数据划分.csv", [dict(split=s, id=int(i), text=texts[i], label=labels[i])
                               for s, ids in splits.items() for i in ids])
    (out / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    (out / "初始化设置.json").write_text(json.dumps(dict(
        embedding_source=external.name if external is not None else "independent_word2vec",
        pretrained_words=len(vectors), padding_index=0, unknown_index=1,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    x = torch.tensor([encode(t, vocab) for t in texts])
    y = torch.tensor(labels)
    initial = TextCNN(len(vocab)+2)
    logs, scores, all_preds = [], [], {}
    for arm in ("A","B"):
        model = copy.deepcopy(initial)
        if arm == "B":
            with torch.no_grad():
                model.embedding.weight[2:2+len(vectors)].copy_(torch.from_numpy(vectors.vectors.copy()))
        optim = torch.optim.Adam(model.parameters(), lr=0.001)
        best = -1
        for epoch in range(1, 11):
            torch.manual_seed(SEED+epoch)
            order = np.random.default_rng(SEED+epoch).permutation(tr)
            model.train()
            total = 0.
            for start in range(0, len(order), 64):
                ids = order[start:start+64]
                optim.zero_grad()
                loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
                loss.backward()
                optim.step()
                total += loss.item()*len(ids)
            model.eval()
            with torch.no_grad():
                val = model(x[va])
                val_loss = nn.functional.cross_entropy(val, y[va]).item()
                f1 = f1_score(y[va], val.argmax(1), average="macro")
            logs.append(dict(arm=arm, epoch=epoch, train_loss=total/len(tr), val_loss=val_loss, val_macro_f1=f1))
            if f1 > best:
                best, best_epoch = f1, epoch
                torch.save(model.state_dict(), out / f"{arm}.pt")
        model.load_state_dict(torch.load(out / f"{arm}.pt", weights_only=True, map_location="cpu"))
        outputs = [inspect(model, x[i], [w if w in vocab else "<UNK>" for w in tokens(texts[i])]) for i in te]
        all_preds[arm] = outputs
        preds = [v[0] for v in outputs]
        tn,fp,fn,tp = confusion_matrix(y[te], preds, labels=[0,1]).ravel()
        scores.append(dict(arm=arm, epoch=best_epoch, accuracy=accuracy_score(y[te],preds), macro_f1=f1_score(y[te],preds,average="macro"), TN=tn, FP=fp, FN=fn, TP=tp))
    predictions = []
    for j,i in enumerate(te):
        row = dict(id=int(i), text=texts[i], label=labels[i], oov=" ".join(w for w in tokens(texts[i]) if w not in vocab))
        for arm in ("A","B"):
            row[arm],row[arm+"_p_positive"],row[arm+"_window"] = all_preds[arm][j]
        predictions.append(row)
    save_csv(out / "测试预测.csv", predictions)
    save_csv(out / "训练日志.csv", logs)
    save_csv(out / "对照表.csv", scores)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,key in zip(axes,["train_loss","val_macro_f1"]):
        for arm in ("A","B"):
            rows = [r for r in logs if r["arm"]==arm]
            ax.plot([r["epoch"] for r in rows],[r[key] for r in rows], marker="o", label=arm)
        ax.set(xlabel="Epoch",ylabel=key)
        ax.legend()
    fig.savefig(out / "双轨收敛曲线.png", dpi=150)
    plt.close(fig)
    print(scores)

def predict(out, text):
    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    ids = torch.tensor(encode(text, vocab))
    words = [w if w in vocab else "<UNK>" for w in tokens(text)]
    for arm in ("A", "B"):
        model = TextCNN(len(vocab) + 2)
        weights = torch.load(out / f"{arm}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(weights)
        model.eval()
        label, positive, window = inspect(model, ids, words)
        print(f"{arm} 类别={label}，正评概率={positive:.5f}，贡献最高的局部窗口={window}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--amazon-zip", type=Path,
                     default=existing_asset("数据", "amazon.zip") or Path("amazon.zip"))
    vectors = cli.add_mutually_exclusive_group()
    vectors.add_argument("--word2vec", type=Path, help="实验一生成的本机可信 w2v_window5.model")
    vectors.add_argument("--independent", action="store_true", help="使用早期实验二报告的独立预训练配置")
    cli.add_argument("--output-dir", type=Path, default=Path(tempfile.gettempdir()) / "dm-exp02",
                     help="模型、图表和预测输出目录，预测时使用同一个目录")
    cli.add_argument("--predict", help="用已训练的 A/B 模型预测一条英文评论")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.predict is not None:
        if not all((args.output_dir / file).is_file() for file in ("vocab.json", "A.pt", "B.pt")):
            cli.error("输出目录缺少模型，请先训练或指定已有的 --output-dir")
        predict(args.output_dir, args.predict)
        return
    if not args.amazon_zip.is_file():
        cli.error("找不到 Amazon 数据，请指定 --amazon-zip")
    word2vec = args.word2vec or existing_asset("实验1", "结果", "w2v_window5.model")
    if not args.independent and (word2vec is None or not word2vec.is_file()):
        cli.error("请指定实验一导出的 --word2vec；复现早期方案用 --independent")
    train(args.amazon_zip, args.output_dir, None if args.independent else word2vec)


if __name__ == "__main__":
    main()
