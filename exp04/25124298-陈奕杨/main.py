"""实验四核心代码：抽取结果辅助的文档问答（离线双轨检索对比）。

只保留能得出结论的最小路径：读段落、问题、已核验三元组，TF-IDF 余弦召回 Top-10 候选；
A 路取前 3；B 路给命中已核验实体的段落加 boost 后重排再取前 3，无命中回退 A；最后按题算证据 Recall@3。
完整版 run_lab.py 里另有 Milvus/BGE-M3 后端、模型生成答案、引用校验、人工评分汇总等。

用法：python main.py [paragraphs.jsonl] [questions.jsonl] [verified.json]
默认在 2026-autumn 目录（examples/ 与 outputs/ 所在处）下运行，也可用三个参数指定路径。
"""
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

CANDIDATES = 10        # 两路共享的候选数
TOP_K = 3              # 进入上下文的段落数
BOOST = 0.25           # 命中已核验三元组实体的加分，每段只加一次
RELATIONS = {"治疗", "抑制", "诱发", "突变"}
FIELDS = ("head", "relation", "tail", "doc_id", "para_id", "evidence", "verification")
WORD = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_paragraphs(path):
    paragraphs = []
    for row in read_jsonl(path):
        key = (row["doc_id"], row["para_id"])
        assert key not in [k for k, _ in paragraphs], f"重复段落 {key}"
        paragraphs.append((key, row["text"]))
    return paragraphs


def load_triples(path, paragraphs):
    """只保留能通过溯源检查的已核验三元组：段落存在、证据句是原文子串、头尾实体都在证据句里。"""
    if path and Path(path).exists():
        with open(path, encoding="utf-8-sig") as f:
            rows = json.load(f) if Path(path).suffix.lower() == ".json" else read_jsonl(path)
    else:
        rows = []
    text_of = dict(paragraphs)
    triples, seen, rejected = [], set(), Counter()
    for row in rows:
        if not all(isinstance(row.get(f), str) and row[f].strip() for f in FIELDS):
            rejected["malformed"] += 1
        elif row["verification"] != "已核验":
            rejected["unverified"] += 1
        elif row["relation"] not in RELATIONS:
            rejected["bad_relation"] += 1
        elif (row["doc_id"], row["para_id"]) not in text_of:
            rejected["missing_para"] += 1
        elif row["evidence"] not in text_of[(row["doc_id"], row["para_id"])]:
            rejected["evidence_not_in_text"] += 1
        elif row["head"] not in row["evidence"] or row["tail"] not in row["evidence"]:
            rejected["entity_not_in_evidence"] += 1
        elif tuple(row[f] for f in FIELDS) in seen:
            rejected["duplicate"] += 1
        else:
            seen.add(tuple(row[f] for f in FIELDS))
            triples.append(row)
    return triples, rejected


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def terms(text):
    """英文按词、中文按字 + 相邻二字组统计词频（课程离线基线的字符特征）。"""
    counts = Counter()
    for word in WORD.findall(normalize(text)):
        if word.isascii():
            counts[word] += 1
        else:
            counts.update(word)
            counts.update(word[i:i + 2] for i in range(len(word) - 1))
    return counts


class TFIDF:
    """确定性离线检索：TF-IDF 余弦相似度。"""

    def __init__(self, texts):
        docs = [terms(t) for t in texts]
        df = Counter(t for doc in docs for t in doc)
        self.idf = {t: 1 + math.log((1 + len(texts)) / (1 + c)) for t, c in df.items()}
        self.vectors = [self._vector(doc) for doc in docs]

    def _vector(self, counts):
        weighted = {t: (1 + math.log(c)) * self.idf.get(t, 1) for t, c in counts.items()}
        norm = math.sqrt(math.fsum(v * v for v in weighted.values()))
        return {t: v / norm for t, v in weighted.items()}

    def search(self, query, limit):
        q = self._vector(terms(query))
        scores = [
            (i, math.fsum(w * doc.get(t, 0) for t, w in q.items()))
            for i, doc in enumerate(self.vectors)
        ]
        return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]


def entity_pattern(name):
    """ASCII 实体加字母数字边界（防 EGFR 匹配 EGFR2），中文实体可直接在句中匹配。"""
    name = normalize(name.strip())
    left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", name) else ""
    right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", name) else ""
    return re.compile(left + re.escape(name) + right)


def compare(query, paragraphs, triples, index, boost=BOOST):
    """返回 (A 路 Top-3, B 路 Top-3, 是否回退)。"""
    names = sorted({t[f] for t in triples for f in ("head", "tail")})
    norm = normalize(query)
    matched = {n for n in names if entity_pattern(n).search(norm)}
    by_key = {}
    for t in triples:
        by_key.setdefault((t["doc_id"], t["para_id"]), []).append(t)

    rows = []
    for rank, (i, similarity) in enumerate(index.search(query, CANDIDATES), 1):
        key, _ = paragraphs[i]
        hits = [t for t in by_key.get(key, []) if t["head"] in matched or t["tail"] in matched]
        rows.append({
            "key": key, "baseline_rank": rank, "similarity": similarity,
            "score": similarity + (boost if hits else 0), "hits": len(hits),
        })
    baseline = rows[:TOP_K]
    fallback = not any(r["hits"] for r in rows)
    if fallback:
        return baseline, baseline, matched, True
    enhanced = sorted(rows, key=lambda r: (-r["score"], r["baseline_rank"]))[:TOP_K]
    return baseline, enhanced, matched, False


def main(paragraphs_path, questions_path, evidence_path):
    paragraphs = load_paragraphs(paragraphs_path)
    triples, rejected = load_triples(evidence_path, paragraphs)
    questions = read_jsonl(questions_path)
    index = TFIDF([text for _, text in paragraphs])
    print(f"段落 {len(paragraphs)} | 已核验三元组 {len(triples)}（拒绝 {sum(rejected.values())}）| 问题 {len(questions)}")
    print(f"{'ID':4} {'命中实体':16} {'A R@3':>6} {'B R@3':>6}  回退")

    totals = {"baseline": [], "enhanced": []}
    for q in questions:
        baseline, enhanced, matched, fallback = compare(q["question"], paragraphs, triples, index)
        labels = {(r["doc_id"], r["para_id"]) for r in q["relevant"]}
        recalls = {}
        for name, chosen in (("baseline", baseline), ("enhanced", enhanced)):
            keys = {r["key"] for r in chosen}
            recalls[name] = len(labels & keys) / len(labels) if labels else None
            if recalls[name] is not None:
                totals[name].append(recalls[name])
        cell = lambda v: "   -" if v is None else f"{v:.2f}"
        print(f"{q['id']:4} {'、'.join(sorted(matched)) or '—':16} {cell(recalls['baseline']):>6} "
              f"{cell(recalls['enhanced']):>6}  {'回退(=A)' if fallback else ''}")
    print()
    for name in totals:
        v = totals[name]
        print(f"{'A 普通 RAG' if name == 'baseline' else 'B 知识辅助 RAG'} 证据 Recall@3 = {sum(v) / len(v):.4f}（{len(v)} 道可回答题）")


def resolve(path):
    """相对路径先按当前目录找，找不到再沿脚本所在目录向上找。"""
    p = Path(path)
    if p.exists():
        return p
    for base in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        if (base / p).exists():
            return base / p
    return p


if __name__ == "__main__":
    args = sys.argv[1:4] or (
        "examples/knowledge-rag/paragraphs.jsonl",
        "examples/knowledge-rag/questions.jsonl",
        "outputs/lab3-reviewed/verified.json",
    )
    main(*(resolve(a) for a in args))
