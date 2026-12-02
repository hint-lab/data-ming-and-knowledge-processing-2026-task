"""实验 2 自写版：TextCNN 情感分类，对比两种词向量起点。

实验设计：
- 完全复用实验 1 的分词规则与词表（复用是硬性要求）；
- 用同一个模型结构、同一个随机种子训练两组模型，控制一切随机因素，
  唯一的区别是嵌入表的初始值：A 组随机初始化，B 组加载实验 1 的词向量；
- 输出 metrics.json / history.csv / errors.csv / curves.png 供报告引用。

用法示例：
    python my_textcnn.py train --train-csv <训练csv> --dev-csv <开发集>
        --test-csv <测试集> --handoff <实验1的window_5目录> --output-dir <新目录> --epochs 5
    python my_textcnn.py predict --output-dir <输出目录> "The screen is clear, but the battery is bad."
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ── 复用实验 1 的公共工具（分词/读表/哈希）。
#    目录布局与老师仓库对齐：本文件在 exp02-mine，工具箱在并列的 exp01-mine，
#    两个实验 import 的是同一份 lab_common.py，分词规则天然一致——
#    复用是硬性要求，这两行不可删，且必须写在 import lab_common 之前 ──
LAB1 = Path(__file__).resolve().parents[1] / "exp01-mine"
sys.path.insert(0, str(LAB1))
from lab_common import (PREPROCESSING, read_reviews, require_training_file,
                        sha256, tokenize, write_json, write_table)

MAX_LEN = 100               # 每条评论统一折算成 100 个词位
BATCH = 64                  # 小批大小：每批 64 条
WINDOW_SIZES = (3, 4, 5)    # 三种短语窗口宽度，每种配 100 个探测器
LABELS = ("negative", "positive")   # 编号 0 / 1 对应的类别名


# ══════════════════════ 一、文本 → 编号 ══════════════════════
def text_to_ids(tokens, vocab):
    """把一条评论折算成恰好 100 个词位的编号序列。

    规则与实验 1 的词表约定对齐：
    - 词表里查得到的用真实编号；
    - 查不到的统一记为 1 号（UNK：真有一个词，只是没见过）；
    - 超过 100 个词只保留前 100 个（评论太长则丢弃尾部）；
    - 不足 100 个在末尾补 0 号（PAD：故意留白的占位符）。
    注意这里输出的是"门牌号"，不是向量——向量要到嵌入层查表才产生。
    """
    used = tokens[:MAX_LEN]
    ids = [vocab["token_to_id"].get(word, 1) for word in used]
    return ids + [0] * (MAX_LEN - len(ids))


# ══════════════════════ 二、模型本体 ══════════════════════
class TextCNN(nn.Module):
    """文本卷积分类器。

    结构件（__init__ 里造，只造一次）：
    - word_table：嵌入表，每行是一个词的向量；第 0 行固定全零（PAD），
      第 1 行是全体未知词共享的 UNK 向量；
    - phrase_filters：三组短语探测器。卷积核"高度 = 窗口宽度、宽度撑满
      整个词向量维度"，即一次完整阅读连续若干个词，只在词序列方向滑动；
    - decision：Dropout(0.5) 防偏科 + 线性层把 300 条短语证据投票成两类得分。

    数据流（forward，每批数据走一遍）：
    (B,100) 编号 → (B,1,100,128) 单通道"图像" → 三支卷积各得匹配分数
    → 越界窗口清零（PAD 的分数不许冒充证据）→ 每个探测器取全场最高分
    → 三支拼接 (B,300) → 投票 (B,2)。
    """

    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.word_table = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.phrase_filters = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size)) for width in WINDOW_SIZES
        )
        self.decision = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        embedded = self.word_table(token_ids).unsqueeze(1)   # 套上"单通道"外壳以配合卷积格式
        real_words = token_ids.ne(0).sum(dim=1)              # 每条评论的真实词数（PAD 不算词）
        scores = []
        for width, conv in zip(WINDOW_SIZES, self.phrase_filters):
            activated = conv(embedded).squeeze(-1).relu()    # 滑窗打分，负分归零
            # 一句有 L 个真词、窗口宽 w 的评论，只有前 L-w+1 个窗口完全落在真词上；
            # 短于窗口的句子 clamp 到 1，保留唯一那个"一次补齐"的窗口
            legal_starts = (real_words - width + 1).clamp_min(1)
            legal = torch.arange(activated.size(-1), device=token_ids.device) < legal_starts[:, None]
            scores.append(activated.masked_fill(~legal[:, None, :], 0).amax(dim=-1))
        return self.decision(torch.cat(scores, dim=1))


# ══════════════════════ 三、实验 1 交货验收 ══════════════════════
def check_handoff(folder, train_csv):
    """加载并校验实验 1 交接的四样材料：词表、预处理口径、运行记录、向量矩阵。

    任何一项不合格都当场报错拒收，保证 B 组的起点材料确实来自
    "用当前这份训练数据、按同一套预处理规则"训练出的实验 1——
    这是"A/B 之间只差嵌入表初始值"这一实验设计成立的前提。
    """
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    saved_rules = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))

    # 校验一：预处理口径一字不差（分词规则没被人改过）
    # 校验二：记录本里的训练数据指纹 = 现场重算的指纹（是同一份数据）
    if saved_rules != PREPROCESSING or manifest["training_sha256"] != sha256(train_csv):
        raise ValueError("The vocabulary and vectors must come from Lab 1 trained on this exact training CSV.")

    word_to_id = vocab["token_to_id"]
    id_to_word = vocab["id_to_token"]
    # 校验三：词表结构符合约定——PAD 必须是 0 号、UNK 必须是 1 号，
    # 且"词→编号"与"编号→词"严格互为逆映射（防止词表文件损坏或版本错配）
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or word_to_id != {w: i for i, w in enumerate(id_to_word)}:
        raise ValueError("Unexpected Lab 1 vocabulary mapping.")

    vectors = np.load(folder / "embedding.npy", allow_pickle=False)   # 关闭 pickle：只收纯数字
    # 校验四：矩阵质量——行数与词表一致、无 nan/inf、第 0 行（PAD）全零
    if (vectors.shape != (len(id_to_word), vocab["vector_size"])
            or not np.isfinite(vectors).all() or vectors[0].any()):
        raise ValueError("Invalid Lab 1 embedding matrix.")
    return vocab, torch.tensor(vectors, dtype=torch.float32)


# ══════════════════════ 四、数据安检与装订 ══════════════════════
def check_and_load_data(train_csv, dev_csv, test_csv):
    """读取三份数据（split）并做安检，返回 train/dev/test 与剔除数量。

    安检四条：
    - 训练文件名不许叫 dev/test（防参数填错、拿考题当教材）；
    - 训练集与两份评估集的评论指纹不许重叠（防泄漏）；
    - 开发集中与测试集重复的评论剔除，测试集保持原样；
    - 三份数据都必须同时包含正面和负面标签。
    """
    require_training_file(train_csv)
    train, dev, test = (list(read_reviews(p)) for p in (train_csv, dev_csv, test_csv))
    fingerprint = lambda rows: {row.key() for row in rows}
    train_keys, test_keys = fingerprint(train), fingerprint(test)
    if train_keys & (fingerprint(dev) | test_keys):
        raise ValueError("Training overlaps an evaluation split. Exclude both evaluation CSVs in Lab 1.")
    kept_dev = [row for row in dev if row.key() not in test_keys]
    for part, rows in (("train", train), ("dev", kept_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{part} must contain both Amazon labels 1 and 2.")
    return train, kept_dev, test, len(dev) - len(kept_dev)


def build_dataset(rows, vocab):
    """把一份 split 的全部评论一次性转成张量数据集。

    分词、查表、截断补零是重复劳动，提前统一做掉，训练时直接用现成的表。
    标签从 Amazon 的 1/2 换算成 0/1，与模型输出层的两个位置对齐。
    """
    ids = torch.tensor([text_to_ids(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


# ══════════════════════ 五、阅卷 ══════════════════════
def score_report(target, prediction):
    """由"正确答案"和"模型预测"两列 0/1 算出成绩单。

    target*2+prediction 把（真值, 预测）的组合编码成 0~3 四个编号，
    统计后摆成 2×2 方阵：行 = 真实类别，列 = 预测类别，顺序为负、正。
    """
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    hits = matrix.diag()                       # 两类各自判对的数量（对角线）
    totals = matrix.sum(0) + matrix.sum(1)     # 每类"命中+误报+漏报"的证据总量
    f1 = 2 * hits / totals.clamp_min(1)
    return {"accuracy": float(hits.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def examine(model, loader, loss_fn):
    """阅卷员：让模型做完整套题，返回（成绩单, 每条评论的预测列表）。

    只考不改：inference_mode 跳过自动求导记账（省内存且防误改权重），
    eval 关闭 Dropout（考试时 300 条证据全部到场）。
    """
    model.eval()
    loss_total = 0.0
    guesses, answers = [], []
    for x, y in loader:
        logits = model(x)
        # loss 是批内平均，乘回条数再累加，最后除总题数才是全局平均
        loss_total += loss_fn(logits, y).item() * y.size(0)
        guesses.append(logits.argmax(dim=1))    # 每题取分高的类别
        answers.append(y)
    target, prediction = torch.cat(answers), torch.cat(guesses)
    return {**score_report(target, prediction), "loss": loss_total / len(target)}, prediction.tolist()


# ══════════════════════ 六、训练一组模型 ══════════════════════
def train_one_arm(name, data, initial_vectors, vocab, epochs, seed):
    """训练一个 arm（一组对照模型）。

    A、B 两组调用同一个函数、经历完全相同的随机环境：每次进入都把种子
    回卷到 seed，于是两组的探测器初始权重、Dropout 蒙眼序列、每轮的
    批次打乱顺序全部一致；唯一的分岔在 ② —— B 组把嵌入表第 2 行以后
    替换成实验 1 的词向量（第 0/1 行是 PAD/UNK 约定行，两组都不动）。
    """
    train, dev, test = data

    # ① 回卷随机数：必须发生在建模型之前，否则两组起点不同，对照失效
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])

    # ② 唯一的组间差别：B 组换上实验 1 的词向量；A 组保持出厂随机
    if initial_vectors is not None:
        with torch.no_grad():
            model.word_table.weight[2:].copy_(initial_vectors[2:])

    # 教具：打乱的训练批（骰子用同一个 seed，两组看到同一套洗牌结果）、
    # 不打乱的考卷、评分尺、每次挪 0.001 步长的权重更新器
    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH)
    loss_fn = nn.CrossEntropyLoss()
    updater = torch.optim.Adam(model.parameters(), lr=0.001)

    best_f1, best_epoch, best_weights = -1.0, 0, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()                       # 开学模式：Dropout 恢复随机蒙眼
        epoch_loss = 0.0
        for x, y in train_loader:
            updater.zero_grad(set_to_none=True)      # 擦掉上一批的旧梯度（不清零会混账）
            loss = loss_fn(model(x), y)              # 前向答题 + 算错账
            loss.backward()                          # 沿账本反向追责
            updater.step()                           # 每个权重真的挪一小步
            epoch_loss += loss.item() * y.size(0)

        # 学完一轮立刻随堂考：考的是从没参与过权重更新的开发集
        dev_score, _ = examine(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch,
                        "train_loss": epoch_loss / len(train),
                        "dev_loss": dev_score["loss"],
                        "dev_macro_f1": dev_score["macro_f1"]})
        print(f"{name} epoch {epoch}: dev macro-F1 {dev_score['macro_f1']:.4f}", flush=True)

        # 分数创新高就把当前全部权重拍快照存档——防"后期开始背题"的退步
        if dev_score["macro_f1"] > best_f1:
            best_f1, best_epoch = dev_score["macro_f1"], epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}

    # 训练结束：把权重倒回历史最佳状态，再考期末（测试集全程唯一一次被使用）
    model.load_state_dict(best_weights)
    test_score, test_predictions = examine(model, DataLoader(test, batch_size=BATCH), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **test_score}, test_predictions, history


def save_curves(history, output):
    """画图员：两组每轮的记录画成左右双格对比图（训练扣分 / 开发集分数）。"""
    import matplotlib
    matplotlib.use("Agg")       # 脚本环境无屏幕，画完直接写文件
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for ax, key, label in zip(axes, ("train_loss", "dev_macro_f1"),
                                  ("Train loss", "Dev Macro-F1")):
            ax.plot([row["epoch"] for row in rows], [row[key] for row in rows],
                    marker="o", label=name)
            ax.set(xlabel="Epoch", ylabel=label)
            ax.legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


# ══════════════════════ 七、总指挥 ══════════════════════
def run_training(args):
    """按顺序串起整个对照实验。

    数据安检 → 验收词向量 → 装订张量 → 建全新输出目录（防覆盖）→
    登记实验条件（条数/标签顺序/种子/轮数/全部输入文件的指纹）→
    A、B 两组先后训练并保存权重 → 汇总两组的分歧案例 → 写出全部结果文件。
    """
    train, dev, test, removed = check_and_load_data(args.train_csv, args.dev_csv, args.test_csv)
    vocab, word_vectors = check_handoff(args.handoff, args.train_csv)
    datasets = tuple(build_dataset(rows, vocab) for rows in (train, dev, test))
    args.output_dir.mkdir(parents=True, exist_ok=False)

    # 先登记实验条件再动手——没有条件记录的结果无法复现，也就无法被相信
    report = {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test),
                   "dev_removed_test_overlap": removed},
        "label_order": list(LABELS),
        "seed": args.seed,
        "epochs": args.epochs,
        "input_sha256": {n: sha256(f) for n, f in (
            ("train", args.train_csv), ("dev", args.dev_csv), ("test", args.test_csv),
            ("embedding", args.handoff / "embedding.npy"))},
        "models": {},
    }

    history, predictions = [], {}
    for name, initial in (("A_random", None), ("B_word2vec", word_vectors)):
        model, arm_score, arm_predictions, arm_history = train_one_arm(
            name, datasets, initial, vocab, args.epochs, args.seed)
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        report["models"][name] = arm_score
        predictions[name] = arm_predictions
        history.extend(arm_history)

    # 只保留"至少一组判错"的评论：两组全对的样本不产生任何区分信息，
    # 实验的价值全在分歧处——这正是后续 5 条错误分析的素材来源
    mistakes = []
    for review, guess_a, guess_b in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if guess_a == guess_b == gold:
            continue
        used_tokens = review.tokens()[:MAX_LEN]
        mistakes.append({"gold": LABELS[gold], "A": LABELS[guess_a], "B": LABELS[guess_b],
                         "title": review.title, "text": review.text,
                         "oov_count": sum(w not in vocab["token_to_id"] for w in used_tokens)})

    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_table(args.output_dir / "history.csv",
                ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"], history)
    write_table(args.output_dir / "errors.csv",
                ["gold", "A", "B", "title", "text", "oov_count"], mistakes)
    save_curves(history, args.output_dir / "curves.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ══════════════════════ 八、现场演示 ══════════════════════
@torch.inference_mode()
def predict_sentiment(args):
    """同一条评论分别问 A、B 两个模型。

    读输出目录里的词表与两组权重，走完整的
    分词 → 编号 → 嵌入 → 卷积 → 投票 流程，打印各自的判断与概率。
    """
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    words = tokenize(args.text)
    if not words:
        raise ValueError("Enter an English review with at least one token.")
    x = torch.tensor([text_to_ids(words, vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt",
                                         map_location="cpu", weights_only=True))
        probs = model.eval()(x).softmax(dim=-1)[0]
        print(name, LABELS[int(probs.argmax())],
              {label: round(float(value), 4) for label, value in zip(LABELS, probs)})


# ══════════════════════ 九、命令行入口 ══════════════════════
def main():
    parser = argparse.ArgumentParser(description="TextCNN 情感分类对照实验（自写版）")
    sub = parser.add_subparsers(dest="command", required=True)
    train_cmd = sub.add_parser("train")
    for key in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        train_cmd.add_argument(f"--{key}", required=True, type=Path)
    train_cmd.add_argument("--seed", type=int, default=42)
    train_cmd.add_argument("--epochs", type=int, default=5)
    predict_cmd = sub.add_parser("predict")
    predict_cmd.add_argument("--output-dir", type=Path, required=True)
    predict_cmd.add_argument("text")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        run_training(args)
    else:
        predict_sentiment(args)


if __name__ == "__main__":
    main()
