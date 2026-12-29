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

"""实验 1 手敲教程：对比 Word2Vec 窗口大小（2 vs 5）对词向量的影响。
按节追加到同一个 main.py，每敲完一节就可以直接运行验证。
"""

# ==================== 第 1 步：读取训练数据，查看样本格式 ====================
# 目标：打开本地训练评论 CSV，了解字段结构（label=情感标签，title=标题，text=正文）。
# 核对：运行后应打印列名 ['label', 'title', 'text']，第二条评论标题为 Sturdy。
import csv
from pathlib import Path

# 定位到实验根目录（当前文件在「手敲教程/main.py」，往上两层即实验 1 根目录）
project = Path(__file__).resolve().parent.parent
train_csv = project / "数据" / "train_sample.csv"

# utf-8-sig 自动去掉文件开头的 BOM 字节；DictReader 会按表头把每行转成字典
with train_csv.open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    first = next(reader)
    second = next(reader)

print("列名", list(first))
print("第二条评论", second["label"], second["title"], second["text"][:36])


# ==================== 第 2 步：文本分词，并演示不同窗口的上下文 ====================
# 目标：清洗 HTML 标签和特殊符号，切分英文单词和数字，并用 "lot" 直观对比 window=2 和 window=5 能看到多少上下文。
# 核对：窗口 2 左右各有 2 个词（holds a | lot | and is）；窗口 5 左右各有 5 个词。
import html
import re
import unicodedata

# 正则匹配：英文单词（允许包含撇号缩写如 don't）或连续数字
token_pattern = r"[a-z]+(?:'[a-z]+)?|[0-9]+"


def tokenize(text):
    # 1. 还原 HTML 转义字符（如 &amp; -> &），做 Unicode 兼容标准化，并把中文/弯引号 ’ 统一为直引号 '
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    # 2. 去掉 <br/> 等 HTML 标签（用空格替换，防止前后单词粘连）并全部转小写
    text = re.sub(r"<[^>]*>", " ", text).lower()
    return re.findall(token_pattern, text)


example = tokenize(second["title"] + " " + second["text"])
print("前 11 个词", example[:11])
center = example.index("lot")
for window in (2, 5):
    # 切片左边界不能小于 0（用 max(0, ...) 保护）；右边界超出列表长度时 Python 会自动截断到末尾
    left = example[max(0, center - window):center]
    right = example[center + 1:center + 1 + window]
    print(f"窗口 {window}", left, "| lot |", right)


# ==================== 第 3 步：构建干净的训练语料（去重与防泄漏检查） ====================
# 目标：将全部训练评论分词存入 corpus，同时确保训练集与实验 2 的验证集/测试集没有重复文本。
# 核对：共读入 5,000 条评论、406,109 个总词元（token），其中负面(1) 2,628 条，正面(2) 2,372 条。
from collections import Counter


def read_reviews(path):
    """逐行读取 CSV，跳过表头，生成器返回 (标签, 分词列表)。"""
    with path.open(encoding="utf-8-sig", newline="") as file:
        for label, title, text in csv.reader(file):
            if label == "label":  # 跳过训练集表头（dev/test 无表头）
                continue
            yield label, tokenize(title + " " + text)


# 收集实验 2 验证集与测试集中的所有评论，防止数据泄漏到词向量训练集中
splits = project.parent / "02 基于 TextCNN 的情感分类" / "数据"
excluded = set()
for name in ("dev.csv", "test.csv"):
    for label, words in read_reviews(splits / name):
        excluded.add(tuple(words))  # list 不可哈希，转为 tuple 才能放入 set

corpus = []
seen = set()
labels = Counter()
counts = Counter()
for label, words in read_reviews(train_csv):
    key = tuple(words)
    if key in excluded or key in seen:
        raise ValueError("训练评论与其他划分或训练集内的评论重复")
    seen.add(key)
    corpus.append(words)
    labels[label] += 1
    counts.update(words)  # 统计每个词在全语料中的总出现次数

print("评论数", len(corpus), "词元数", sum(counts.values()))
print("负面", labels["1"], "正面", labels["2"])


# ==================== 第 4 步：分别训练 window=2 和 window=5 两组 Word2Vec ====================
# 目标：控制变量——除 window 外所有参数完全一致，比较上下文窗口大小对词向量质量的影响。
# 核对：两组模型词表大小与维度应完全一致，输出形状均为 (11324, 128)。
import gensim

models = {}
for window in (2, 5):
    print(f"训练窗口 {window}……", flush=True)
    # sg=0: 使用 CBOW（上下文预测中心词）；vector_size=128: 词向量维度
    # min_count=2: 过滤掉只出现 1 次的生僻词；workers=1 + seed=42: 保证训练结果可复现
    # shrink_windows=False: 固定使用完整窗口大小，不随机缩减窗口；negative=5: 每次负采样 5 个词
    model = gensim.models.Word2Vec(
        sentences=corpus, window=window, sg=0, vector_size=128,
        epochs=10, min_count=2, seed=42, workers=1,
        shrink_windows=False, negative=5, compute_loss=True,
    )
    models[window] = model
    print("词向量矩阵形状", model.wv.vectors.shape)


# ==================== 第 5 步：计算余弦相似度，导出近邻词表 ====================
# 目标：手动验证余弦相似度公式，并批量查询指定词的 Top-5 近邻和词对相似度，保存到 CSV。
# 核对：“公式计算”和“库函数计算”结果应完全一致；可在运行结果目录查看 neighbors.csv。
import numpy as np
from datetime import datetime

vectors = models[2].wv
a = vectors["easy"]
b = vectors["difficult"]
# 余弦相似度公式：cos(θ) = (a · b) / (||a|| * ||b||)，取值范围 [-1, 1]，只看方向不看向量长度
cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print("公式计算", round(float(cosine), 3))
print("库函数计算", round(float(vectors.similarity("easy", "difficult")), 3))

output = Path(__file__).resolve().parent / "运行结果" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
output.mkdir(parents=True)
queries = ["good", "bad", "great", "phone", "battery", "screen", "price", "quality", "easy", "poor"]
pairs = [("good", "great"), ("good", "bad"), ("phone", "battery"),
         ("expensive", "cheap"), ("screen", "battery")]

with (output / "neighbors.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["window", "query", "rank", "neighbor", "similarity", "status"])
    for window, model in models.items():
        for word in queries:
            if word not in model.wv:
                writer.writerow([window, word, "", "", "", "oov"])  # OOV = Out-Of-Vocabulary（未在词表中）
                continue
            for rank, (neighbor, score) in enumerate(model.wv.most_similar(word, topn=5), start=1):
                writer.writerow([window, word, rank, neighbor, score, "ok"])
                if word == "easy":
                    print(f"窗口 {window}  第 {rank} 名  {neighbor:10s}  {score:.3f}")

with (output / "word_pairs.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["window", "word1", "word2", "similarity", "status"])
    for window, model in models.items():
        for left, right in pairs:
            if left in model.wv and right in model.wv:
                writer.writerow([window, left, right, model.wv.similarity(left, right), "ok"])
            else:
                writer.writerow([window, left, right, "", "oov"])
print("本轮文件保存在", output)


# ==================== 第 6 步：结合原文统计与 PCA 降维可视化，解释近邻现象 ====================
# 目标：
#   1. 从语料搭配解释“反义词为何相似”（easy/difficult 常出现在相同句式 "easy to / difficult to" 中）；
#   2. 统计 phone 与 grill 是否共现，观察“同现上下文相似但从未同篇出现”的分布假设现象；
#   3. 用 PCA 把前 200 高频词的 128 维向量降维到 2D 并画图对比。
# 核对：easy to 出现 230 次，difficult to 出现 60 次；生成 pca.png。
bigrams = Counter()
both = 0
for words in corpus:
    # zip(words, words[1:]) 把相邻两个词拼成二元组 (w_i, w_{i+1})，用于统计常见搭配
    bigrams.update(zip(words, words[1:]))
    if "phone" in words and "grill" in words:
        both += 1
print("easy to", bigrams["easy", "to"], "次；difficult to", bigrams["difficult", "to"], "次")
print("phone 出现", counts["phone"], "次；grill 出现", counts["grill"], "次；同篇", both, "条")


import matplotlib
from sklearn.decomposition import PCA

matplotlib.use("Agg")  # 使用无图形界面的后端，直接保存图片文件
import matplotlib.pyplot as plt

# 按词频从高到低取前 200 个词（词频相同时按字母序）
words_to_plot = sorted(counts, key=lambda word: (-counts[word], word))[:200]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
for ax, (window, model) in zip(axes, models.items()):
    # 注意：左右两张图是各自独立做 PCA 投影的，坐标系不同，不能直接跨图比较坐标位移
    coords = PCA(n_components=2, svd_solver="full").fit_transform(model.wv[words_to_plot])
    ax.scatter(coords[:, 0], coords[:, 1], color="#a7b8be", s=15, alpha=0.7)
    for word in ("easy", "good", "bad"):
        if word in words_to_plot:
            x, y = coords[words_to_plot.index(word)]
            ax.scatter(x, y, color="#16646a", s=24)
            ax.annotate(word, (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set(title=f"Window {window}", xlabel="PC1", ylabel="PC2", aspect="equal")
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig(output / "pca.png", dpi=180)
plt.close(fig)


# ==================== 第 7 步：导出 window=5 词向量与词表，交接给实验 2 ====================
# 目标：保存词表索引、预处理规则和嵌入矩阵；前两行专门预留给 <PAD>（补齐符）和 <UNK>（未登录词）。
# 核对：导出矩阵形状为 (11326, 128)，即 11,324 个词 + 2 个特殊行，并校验读取后向量无误。
import json

model = models[5]
folder = output / "window_5"
folder.mkdir()
vocab = ["<PAD>", "<UNK>"] + model.wv.index_to_key
ids = {word: i for i, word in enumerate(vocab)}
matrix = np.zeros((len(vocab), model.vector_size), dtype=np.float32)
# 第 0 行 <PAD> 保持全 0；第 1 行 <UNK> 用固定种子生成小幅随机向量；第 2 行起复制训练好的词向量
matrix[1] = np.random.default_rng(42).normal(0, 0.05, model.vector_size)
matrix[2:] = model.wv.vectors
np.save(folder / "embedding.npy", matrix)

vocab_info = dict(id_to_token=vocab, token_to_id=ids, pad_id=0, unk_id=1, vector_size=model.vector_size)
rules = dict(version=1, language="English", unicode="NFKC", lowercase=True, html_unescape=True,
             remove_html_tags=True, remove_stopwords=False, token_pattern=token_pattern, combine="title + space + text")
for name, data in [("vocab.json", vocab_info), ("preprocessing.json", rules)]:
    (folder / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
model.save(str(folder / "word2vec.model"))
model.wv.save(str(folder / "vectors.kv"))

# 回读验证：确认保存后的矩阵行号与原词向量完全一一对应
saved = np.load(folder / "embedding.npy", allow_pickle=False)
assert np.array_equal(saved[ids["easy"]], model.wv["easy"])
print("交接矩阵", saved.shape, "；已核对 easy 所在行")
