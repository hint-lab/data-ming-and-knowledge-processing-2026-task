"""Amazon 评论的词向量对照实验。依赖 gensim、numpy、scikit-learn 和 matplotlib。"""

import argparse
import csv
import hashlib
import json
import re
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

SEED = 42
WINDOWS = (2, 5)
MIN_COUNT = 3
EPOCHS = 10
DIMENSION = 128
KEEP = set("no not nor never neither but however yet although though against hardly barely less without only very too".split())
STOP = ENGLISH_STOP_WORDS - KEEP
PAIRS = (("good", "great"), ("good", "bad"), ("phone", "battery"),
         ("hot", "cold"), ("cheap", "expensive"))
SUPPLEMENTARY_PAIRS = (("screen", "display"), ("good", "terrible"))
QUERY_WORDS = "good great bad phone battery price quality charger headset display".split()


def default_data():
    for folder in Path(__file__).resolve().parents:
        path = folder / "实验成果" / "数据" / "amazon.zip"
        if path.is_file():
            return path
    return Path("amazon.zip")


def tokenize(text):
    text = text.lower().replace("won't", "will not").replace("can't", "can not").replace("n't", " not")
    return [word for word in re.findall("[a-z]+", text) if word not in STOP]


def load_corpus(archive):
    with zipfile.ZipFile(archive) as source:
        member = next((name for name in source.namelist()
                       if name.split("/")[-1] == "amazon_cells_labelled.txt" and "__MACOSX" not in name), None)
        if member is None:
            raise ValueError("压缩包中缺少 amazon_cells_labelled.txt")
        lines = source.read(member).decode("utf-8-sig").splitlines()
    unique = {}
    for line in filter(str.strip, lines):
        sentence, label = line.rsplit("\t", 1)
        unique.setdefault(sentence.strip().casefold(), (sentence.strip(), int(label)))
    texts, labels = zip(*unique.values())
    indices = np.arange(len(texts))
    train, held = train_test_split(indices, test_size=0.30, stratify=labels, random_state=SEED)
    valid, test = train_test_split(held, test_size=0.5, stratify=np.array(labels)[held], random_state=SEED)
    return [tokenize(texts[i]) for i in train], {"train": train, "val": valid, "test": test}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class EpochLog(CallbackAny2Vec):
    def __init__(self, window):
        self.window = window
        self.previous_loss = 0
        self.rows = []

    def on_epoch_begin(self, model):
        self.started = time.perf_counter()

    def on_epoch_end(self, model):
        elapsed = time.perf_counter() - self.started
        total_loss = model.get_latest_training_loss()
        self.rows.append(dict(window=self.window, epoch=len(self.rows) + 1,
                              seconds=round(elapsed, 6), loss=total_loss - self.previous_loss))
        self.previous_loss = total_loss


def train_models(sentences):
    models, training, log = {}, [], []
    for window in WINDOWS:
        callback = EpochLog(window)
        start = time.perf_counter()
        model = Word2Vec(vector_size=DIMENSION, window=window, min_count=MIN_COUNT,
                         sg=1, workers=1, seed=SEED, epochs=EPOCHS, sample=0,
                         negative=5, shrink_windows=False)
        model.build_vocab(sentences)
        if len(model.wv) < 6:
            raise ValueError("低频过滤后词表不足 6 词，无法计算 Top-5")
        model.train(sentences, total_examples=model.corpus_count, epochs=EPOCHS,
                    compute_loss=True, callbacks=[callback])
        log.extend(callback.rows)
        models[window] = model
        unit_vectors = model.wv.get_normed_vectors()
        count = len(unit_vectors)
        centroid_sum = unit_vectors.sum(axis=0)
        mean_cosine = (float(centroid_sum @ centroid_sum) - count) / (count * (count - 1))
        training.append(dict(window=window, seconds=round(time.perf_counter() - start, 6),
                             vocabulary=count, effective_tokens=sum(
                                 int(model.wv.get_vecattr(w, "count")) for w in model.wv.index_to_key),
                             mean_off_diagonal_cosine=round(mean_cosine, 6)))
    if models[2].wv.index_to_key != models[5].wv.index_to_key:
        raise RuntimeError("两组训练词表不一致")
    return models, training, log


def nearby(model, word):
    return [{"neighbor": name, "cosine": round(float(similarity), 6)}
            for name, similarity in model.wv.most_similar(word, topn=5)]


def similarity_tables(models, counts):
    vectors = models[5].wv
    pairs, neighbors = [], []
    for left, right in PAIRS + SUPPLEMENTARY_PAIRS:
        available = left in vectors and right in vectors
        pairs.append(dict(
            kind="指定" if (left, right) in PAIRS else "补充",
            left=left, right=right, left_count=counts[left], right_count=counts[right],
            onehot_cosine=float(left == right) if available else None,
            window2=round(float(models[2].wv.similarity(left, right)), 6) if available else None,
            window5=round(float(vectors.similarity(left, right)), 6) if available else None,
            status="已计算" if available else "OOV",
        ))
    for word in QUERY_WORDS:
        for window, model in models.items():
            found = nearby(model, word) if word in model.wv else [dict(neighbor="", cosine=None)]
            for rank, entry in enumerate(found, 1):
                neighbors.append(dict(word=word, train_count=counts[word], window=window,
                                      rank=rank if entry["neighbor"] else None, **entry))
    return pairs, neighbors


def context_rows(sentences, models):
    """对训练窗口按词计数，供核对近邻和低频现象。"""
    words = set(QUERY_WORDS) | {w for pair in PAIRS + SUPPLEMENTARY_PAIRS for w in pair}
    lookup = set(models[5].wv.index_to_key)
    # 训练时，未入词表的词不占有效上下文序列的位置。
    corpus = [[w for w in row if w in lookup] for row in sentences]
    rows = []
    for window in WINDOWS:
        counters = {w: Counter() for w in words}
        for row in corpus:
            for i, word in enumerate(row):
                if word in counters:
                    counters[word].update(row[max(0, i - window):i])
                    counters[word].update(row[i + 1:i + 1 + window])
        for word in sorted(words):
            counts = counters[word]
            total = sum(counts.values())
            for neighbor, count in counts.most_common():
                rows.append(dict(window=window, word=word, context=neighbor, count=count, context_total=total))
    return rows


def charts(output, models, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for window in WINDOWS:
        rows = [r for r in log if r["window"] == window]
        ax.plot([r["epoch"] for r in rows], [r["loss"] for r in rows],
                marker="o", label=f"Window {window}")
    ax.set(xlabel="Epoch", ylabel="Epoch loss (sum)", title="Skip-gram training")
    ax.legend()
    fig.savefig(output / "训练损失.png", dpi=160)
    plt.close(fig)

    vectors = models[5].wv
    words = vectors.index_to_key[:200]
    matrix = np.stack([vectors.get_vector(word, norm=True) for word in words])
    pca = PCA(n_components=min(30, len(words), DIMENSION), random_state=SEED)
    reduced = pca.fit_transform(matrix)
    xy_tsne = TSNE(n_components=2, perplexity=min(25, (len(words) - 1) / 3),
                   init="pca", learning_rate="auto", random_state=SEED).fit_transform(reduced)
    xy_pca = reduced[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5), layout="constrained")
    offsets = {
        "PCA": {"battery": (-5, -11), "great": (3, 7)},
        "t-SNE": {"battery": (-5, -10), "great": (-5, 5), "good": (-5, -8)},
    }
    for ax, points, name in zip(axes, (xy_pca, xy_tsne), ("PCA", "t-SNE")):
        ax.scatter(*points.T, s=10, alpha=0.36, color="#386a9a")
        for word in ("good", "great", "bad", "phone", "battery", "charger", "price", "display"):
            if word in words:
                x, y = points[words.index(word)]
                ax.scatter(x, y, s=22, color="#b4432e")
                dx, dy = offsets[name].get(word, (4, 3))
                ax.annotate(word, (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha="right" if dx < 0 else "left", fontsize=8)
        ax.margins(x=0.09, y=0.08)
        ax.set(title=name, xlabel="Component 1", ylabel="Component 2")
    fig.suptitle(f"Window 5 • {len(words)} most frequent words • 128D to 2D")
    fig.savefig(output / "PCA与t-SNE.png", dpi=170)
    plt.close(fig)
    save_csv(output / "二维坐标.csv", [dict(word=w, pca_x=p[0], pca_y=p[1], tsne_x=t[0], tsne_y=t[1])
                                      for w, p, t in zip(words, xy_pca, xy_tsne)])


def train(archive, output):
    sentences, splits = load_corpus(archive)
    counts = Counter(w for row in sentences for w in row)
    models, training, log = train_models(sentences)
    pairs, neighbors = similarity_tables(models, counts)
    output.mkdir(parents=True, exist_ok=True)
    for window, model in models.items():
        model.save(str(output / f"w2v_window{window}.model"))
    vectors = models[5].wv
    np.save(output / "word_vectors.npy", vectors.vectors)
    save_json(output / "vocab.json", vectors.key_to_index)
    save_json(output / "token_counts.json", dict(counts.most_common()))
    metadata = dict(amazon_zip_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    splits={name: ids.tolist() for name, ids in splits.items()},
                    raw_train_tokens=sum(counts.values()), dimension=DIMENSION, epochs=EPOCHS,
                    seed=SEED, min_count=MIN_COUNT, mode="skip-gram", windows=list(WINDOWS))
    save_json(output / "训练设置.json", metadata)
    save_csv(output / "训练汇总.csv", training)
    save_csv(output / "训练日志.csv", log)
    save_csv(output / "词对比较.csv", pairs)
    save_csv(output / "Top5近邻.csv", neighbors)
    save_csv(output / "窗口共现.csv", context_rows(sentences, models))
    charts(output, models, log)
    print(f"训练/验证/测试：{[len(v) for v in splits.values()]}。分词后训练 token：{sum(counts.values())}。")
    for row in training:
        print(row)
    print(f"模型、词表、日志和图表保存在 {output.resolve()}")


def query(path, words, interactive):
    model = Word2Vec.load(str(path))
    counts_path = path.parent / "token_counts.json"
    counts = json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.is_file() else None

    def show(word):
        word = word.strip().lower()
        if word in model.wv:
            formatted = "  ".join(f'{r["neighbor"]} {r["cosine"]:.4f}' for r in nearby(model, word))
            print(f"{word}：{formatted}")
        elif counts is None:
            print(f"{word}：OOV")
        else:
            print(f"{word}：OOV，训练词频 {counts.get(word, 0)}，最低入表词频 {model.min_count}")

    for word in words:
        show(word)
    while interactive:
        try:
            word = input("输入英文词查询（空行退出）：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not word:
            break
        show(word)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--amazon-zip", type=Path, default=default_data(),
                     help="UCI Sentiment Labelled Sentences 压缩包")
    cli.add_argument("--output-dir", type=Path, default=Path(tempfile.gettempdir()) / "dm-exp01",
                     help="模型与图表输出目录")
    cli.add_argument("--model", type=Path, help="用于查询的本机可信 gensim 模型")
    cli.add_argument("--word", nargs="+", default=[], help="查询指定词的 Top-5 近邻")
    cli.add_argument("--interactive", action="store_true", help="启动近邻查词")
    args = cli.parse_args()
    if args.word or args.interactive:
        path = args.model or args.output_dir / "w2v_window5.model"
        if not path.is_file():
            cli.error(f"找不到模型：{path}。先训练或指定 --model。")
        query(path, args.word, args.interactive)
    else:
        if not args.amazon_zip.is_file():
            cli.error(f"找不到 Amazon 数据：{args.amazon_zip}。请设置 --amazon-zip。")
        train(args.amazon_zip, args.output_dir)


if __name__ == "__main__":
    main()
