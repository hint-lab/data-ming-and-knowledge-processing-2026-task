# 关于这份代码的一点说明：
#
# 这份代码其实是我给自己做的一份手敲教程。
# 我先让 GPT 生成了实验代码，然后让它按照我的理解方式，
# 把整个项目拆成一个个步骤，解释每一步在做什么、为什么这么做。
#
# 虽然感觉现在已经很少有人会从头到尾手敲一遍代码了，
# 但我觉得看懂代码和自己写出来还是有一定区别的。
# 所以最后我选择让 GPT 教我，自己跟着一步一步手敲，
# 遇到不理解的地方就继续问，直到理解整个项目的实现过程。
#
# 这也是为什么这份代码的注释会比较多，有些地方甚至显得很基础，
# 因为这些注释本身就是我在学习过程中给自己准备的教程。

"""实验 2 · 同一批评论，对比「随机初始化」与「Word2Vec 预训练初始化」的情感分类效果。
直接运行默认训练两组各 5 轮；可用 --epochs 1 快速跑通流程，--text "..." 现场预测新评论。
若把脚本搬到其他目录运行，可用 --project 指定实验 2 的项目目录。
"""

# ==================== 第 1 步：解析命令行参数并读取评论与标签 ====================
# 目标：复用实验 1 的分词规则读取训练评论，并将 CSV 标签 "1"/"2" 映射为类别下标 0(负面)/1(正面)。
# 核对：运行后先看第一条评论的标签、标题和前 6 个分词结果。
import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--handoff", type=Path, help="实验 1 的 window_5 目录")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--text", default="The screen is clear, but the battery stopped working.")
args = parser.parse_args()
if args.epochs < 1:
    parser.error("--epochs 至少为 1")

project = args.project.resolve()
lab1 = project.parent / "01 词向量表示与相似度分析"
train_file = lab1 / "数据" / "train_sample.csv"
handoff = args.handoff or lab1 / "单文件运行结果" / "正式实验" / "window_5"
output = project / "手敲教程" / "运行结果" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
torch.set_num_threads(2)  # 限制 CPU 线程数，避免多核抢占导致变慢
MAX_LENGTH, BATCH_SIZE = 100, 64  # 每条评论最多截断到前 100 个词，每批 64 条
KERNELS, LABELS = (3, 4, 5), ("negative", "positive")  # 3 种卷积核宽度；0=negative, 1=positive
SEED = 42


def tokenize(text):
    """与实验 1 完全一致的分词规则，保证能按同一个词表查到词 ID。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    text = re.sub(r"<[^>]*>", " ", text).lower()
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text)


def read_reviews(path):
    """读取评论 CSV，返回 [(label_id, title, text, words), ...]。"""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for label, title, text in csv.reader(file):
            if label == "label":  # 跳过表头
                continue
            words = tokenize(title + " " + text)
            if label not in ("1", "2") or not words:
                raise ValueError(f"无效评论，文件 {path.name}，标题 {title}")
            # CSV 里 1=负面、2=正面，减 1 后变成 0 和 1，方便直接对应模型输出的两个类别下标
            rows.append((int(label) - 1, title, text, words))
    return rows


train = read_reviews(train_file)
print("第一条评论", LABELS[train[0][0]], train[0][1], train[0][3][:6])


# ==================== 第 2 步：加载实验 1 词表并校验交接产物，将评论编码为定长 ID ====================
# 目标：
#   1. 检查实验 1 导出的分词规则、词表、矩阵形状及训练集 SHA-256 哈希是否全部对得上；
#   2. 检查 train / dev / test 之间无数据泄漏；
#   3. 将每条评论转成固定长度 100 的整数序列（未知词填 1=<UNK>，不足补 0=<PAD>）。
# 核对：训练/开发/测试条数应为 5,000 / 1,000 / 1,001，词向量矩阵形状为 (11326, 128)。
vocab = json.loads((handoff / "vocab.json").read_text(encoding="utf-8"))
ids = vocab["token_to_id"]
rules = json.loads((handoff / "preprocessing.json").read_text(encoding="utf-8"))
expected = dict(version=1, language="English", unicode="NFKC", lowercase=True, html_unescape=True,
                remove_html_tags=True, remove_stopwords=False, token_pattern=r"[a-z]+(?:'[a-z]+)?|[0-9]+",
                combine="title + space + text")
if rules != expected:
    raise ValueError("实验 1 的分词规则和本文件不一致")

# 校验交接目录确实是由当前这份 train_sample.csv 训练出来的
# 如果手敲版导出目录下没有 run_manifest.json，就先核对它和正式实验的词表/矩阵完全一致，再借用正式实验的清单校验哈希
manifest_path = handoff.parent / "run_manifest.json"
if not manifest_path.exists():
    reference = lab1 / "单文件运行结果" / "正式实验"
    ref_vocab = json.loads((reference / "window_5" / "vocab.json").read_text(encoding="utf-8"))
    ref_matrix = reference / "window_5" / "embedding.npy"
    if vocab != ref_vocab or (handoff / "embedding.npy").read_bytes() != ref_matrix.read_bytes():
        raise ValueError("手敲产物与正式产物不同，请提供本次训练对应的 run_manifest.json")
    manifest_path = reference / "run_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if hashlib.sha256(train_file.read_bytes()).hexdigest() != manifest["training_sha256"]:
    raise ValueError("训练 CSV 与实验 1 的运行清单不一致")

weights = np.load(handoff / "embedding.npy", allow_pickle=False)
# 校验特殊行号（0=<PAD>, 1=<UNK>）、矩阵尺寸、PAD 行全零且无 NaN/Inf
if (ids != {w: i for i, w in enumerate(vocab["id_to_token"])} or ids["<PAD>"] != 0 or ids["<UNK>"] != 1
        or weights.shape != (len(ids), vocab["vector_size"]) or weights[0].any() or not np.isfinite(weights).all()):
    raise ValueError("词表行号或交接矩阵有误")


def encode(words):
    """将词列表截断到 MAX_LENGTH=100；未登录词映射为 1(<UNK>)，短于 100 的在右侧补 0(<PAD>)。"""
    numbers = [ids.get(word, 1) for word in words[:MAX_LENGTH]]
    return numbers + [0] * (MAX_LENGTH - len(numbers))


def dataset(rows):
    x = torch.tensor([encode(row[3]) for row in rows], dtype=torch.long)
    y = torch.tensor([row[0] for row in rows], dtype=torch.long)
    return TensorDataset(x, y)


dev = read_reviews(project / "数据" / "dev.csv")
test = read_reviews(project / "数据" / "test.csv")
test_keys = {tuple(row[3]) for row in test}
dev_keys = {tuple(row[3]) for row in dev}
train_keys = {tuple(row[3]) for row in train}
if train_keys & (dev_keys | test_keys):
    raise ValueError("训练集与评测集有重复评论")
# 如果开发集与测试集碰巧有同一条评论，从开发集剔除，保证测试集保持不变
dev = [row for row in dev if tuple(row[3]) not in test_keys]
data = [dataset(rows) for rows in (train, dev, test)]
print("训练、开发、测试条数", len(train), len(dev), len(test))
print("前六个词的 ID", encode(train[0][3])[:6], "矩阵形状", weights.shape)


# ==================== 第 3 步：定义 TextCNN 分类模型 ====================
# 目标：用 3、4、5 三种宽度的 1D 卷积核（通过 Conv2d 实现）提取 3-gram / 4-gram / 5-gram 局部特征，
#       每种宽度各有 100 个卷积核，做最大池化后拼接成 300 维向量，送入线性层输出正负两类的得分。
# 核对：输入 1 条评论时，输出形状应为 (1, 2)。
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        # padding_idx=0 表示 ID=0 (<PAD>) 的向量固定为全零且不参与梯度更新
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        # 输入通道 1，输出通道 100（即 100 个卷积核），核大小 (窗口词数 width, 词向量维度 embedding_size)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size)) for width in KERNELS
        )
        # 3 种宽度 * 100 个通道 = 300 维特征；训练时用 Dropout(0.5) 防止过拟合，最后映射到 2 分类
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        # token_ids: (B, 100) -> embedding: (B, 100, 128) -> unsqueeze(1) 增加通道维: (B, 1, 100, 128)
        embedded = self.embedding(token_ids).unsqueeze(1)
        # 统计每条评论里非 PAD(非 0) 的真实词数，形状 (B,)
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            # conv 输出: (B, 100, 100-width+1, 1) -> squeeze(-1) 去掉末尾的 1 并过 ReLU: (B, 100, L_out)
            activated = conv(embedded).squeeze(-1).relu()
            # 屏蔽掉完全落在右侧 PAD 补齐区域的卷积窗口，防止补齐符干扰最大值池化（amax）
            # 例如有效词长 6、窗口宽 3，合法起始下标只有 0,1,2,3（共 6-3+1=4 个）；超短句至少保留第 0 个窗口
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            # 将无效位置置 0 后在时间维上取最大值（Max-over-Time Pooling），得到 (B, 100)
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        # 拼接三种卷积核的池化结果: (B, 300) -> 分类器输出 logits: (B, 2)
        return self.classifier(torch.cat(features, dim=1))

example_model = TextCNN(len(ids), weights.shape[1])
print("单条输出形状", tuple(example_model(data[0].tensors[0][:1]).shape))


# ==================== 第 4 步：编写评估指标与训练/验证/测试流程 ====================
# 目标：在训练集上更新参数，每轮在开发集上算 Macro-F1 并保存最优权重，全部训练完成后只在测试集上测一次。
# 核对：可对照混淆矩阵（行=真实类别，列=预测类别）验证 Accuracy 与 Macro-F1 的计算。
def metrics(target, prediction):
    # 把 (真实, 预测) 四种组合 (0,0),(0,1),(1,0),(1,1) 编码成 0,1,2,3，用 bincount 统计出 2x2 混淆矩阵
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    # F1 = 2*TP / (预测为该类的总数 + 真实为该类的总数)；clamp_min(1) 防止分母为 0
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()  # 评估阶段关闭梯度计算，省内存且更快
def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0.0
    predictions, targets = [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))  # 取两个得分中较大的下标作为预测类别
        targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


def train_model(name, data, initial, vocab, epochs, seed):
    train, dev, test = data
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    # 两组实验的 <PAD> 和 <UNK> 初值保持一致；B 组从第 2 行起导入实验 1 的 Word2Vec 向量（训练时仍允许微调）
    if initial is not None:
        with torch.no_grad():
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
            optimizer.zero_grad(set_to_none=True)  # 清空上一批的梯度
            loss = loss_fn(model(x), y)            # 前向传播计算交叉熵损失
            loss.backward()                        # 反向传播求梯度
            optimizer.step()                       # 更新模型参数
            loss_sum += loss.item() * y.size(0)
        score, _ = evaluate(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train),
                        "dev_loss": score["loss"], "dev_macro_f1": score["macro_f1"]})
        print(f"{name} epoch {epoch}: dev macro-F1 {score['macro_f1']:.4f}", flush=True)
        # 按开发集 Macro-F1 挑选最佳轮次，深拷贝其权重
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    # 恢复开发集表现最好的一轮权重，再在测试集上做最终评估
    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


# ==================== 第 5 步：正式训练 A（随机初始化）与 B（Word2Vec 初始化）两组模型 ====================
# 目标：用完全相同的超参数、数据和随机种子跑完两组实验，保存模型权重、训练历史和评测指标。
# 核对：可先加 --epochs 1 快速验证流程；正式 5 轮会输出各组最佳轮次、Accuracy、Macro-F1 和混淆矩阵。
def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


output.mkdir(parents=True)
history, scores, predictions, models = [], {}, {}, {}
for name, initial in (("A_random", None), ("B_word2vec", torch.from_numpy(weights))):
    model, score, predicted, series = train_model(name, data, initial, vocab, args.epochs, SEED)
    models[name] = model.eval()
    scores[name], predictions[name] = score, predicted
    history.extend(series)
    torch.save(model.state_dict(), output / f"{name}.pt")
    print(name, "最佳轮次", score["best_dev_epoch"], "测试 Accuracy", round(score["accuracy"], 4),
          "Macro-F1", round(score["macro_f1"], 4), "混淆矩阵", score["confusion_matrix"])
report = {"seed": SEED, "epochs": args.epochs, "counts": [len(train), len(dev), len(test)],
          "label_order": LABELS, "models": scores}
(output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
write_table(output / "history.csv", list(history[0]), history)


# ==================== 第 6 步：导出错题样本，结合原文定位误判原因 ====================
# 目标：把任一组判错的测试评论保存为 errors.csv，并检查典型错例（如转折句、否定词、超长被截断、OOV 词等）。
# 核对：打开 errors.csv 查看真实标签与 A/B 预测对比，关注前 100 词内的否定/转折表达。
errors = []
# 将测试集原文、A 组预测、B 组预测按位置对齐；只要至少有一组判错就记录下来
for (gold, title, text, words), a, b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
    if a == b == gold:
        continue
    errors.append(dict(gold=LABELS[gold], A=LABELS[a], B=LABELS[b], title=title, text=text,
                       oov_count=sum(word not in ids for word in words[:MAX_LENGTH])))  # 只统计截断后实际输入模型的 OOV 词数
write_table(output / "errors.csv", ["gold", "A", "B", "title", "text", "oov_count"], errors)
for row in errors[:5]:
    print(f"真实 {row['gold']} | A {row['A']} | B {row['B']} | 未登录 {row['oov_count']} 词")
    print(row["title"], "—", row["text"][:170])

# 预设几个代表性错例的定位线索，辅助人工复核（如“先扬后抑”转折、双重否定、截断丢失关键句等）
clues = {
    "Loud - Don't get unless you plan on wearing ear plugs": ("but is loud", "转折后作者抱怨噪声，前半句承认能用。"),
    "A different anime": ("I return to each episode", "查看这句赞扬在输入的前 100 词内是否完整。"),
    "THE BEST": ("does not come off", "否定的是脱妆，在这条评论里是夸奖。"),
    "its fiction/faction": ("making up the stories", "作者指责内容失实，留意后面的正面形容词。"),
    "Mars? Venus? Go Back Home!": ("It not good", "这句省略动词的否定表达直接透露了态度。"),
}
for row in errors:
    if row["title"] in clues:
        quote, hint = clues[row["title"]]
        if quote.lower() in row["text"].lower():
            print(f"复核 {row['title']} | 真实 {row['gold']}，A {row['A']}，B {row['B']} | {quote} | {hint}")


# ==================== 第 7 步：绘制训练曲线，并现场预测一条新评论 ====================
# 目标：画出 A/B 两组每轮的训练损失与开发集 Macro-F1 曲线（curves.png），并用两组模型共同预测 --text 传入的句子。
# 核对：查看 curves.png，并在终端对比 A、B 对同一句新评论的分类标签与正面概率。
def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for ax, key, ylabel in zip(axes, ("train_loss", "dev_macro_f1"), ("Train loss", "Dev Macro-F1")):
            ax.plot([row["epoch"] for row in rows], [row[key] for row in rows], marker="o", label=name)
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


plot_history(history, output / "curves.png")
new_words = tokenize(args.text)
if not new_words:
    parser.error("--text 需要至少一个英文词或数字")

with torch.inference_mode():
    for name, model in models.items():
        # encode() 返回一维列表，套一层 [] 变成 (1, 100) 的单条批输入；softmax 把 logits 转成概率分布
        probs = model(torch.tensor([encode(new_words)])).softmax(dim=1)[0]
        print(name, args.text, LABELS[int(probs.argmax())], "正面概率", round(probs[1].item(), 4))
print("本轮目录", output)
