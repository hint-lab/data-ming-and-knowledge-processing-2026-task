"""实验四｜抽取结果辅助的文档问答
python main.py                                     教师样例，离线检索对照
python main.py --backend milvus --generate         BGE-m3 + Milvus Lite + Qwen
streamlit run main.py -- --backend milvus --generate
复制输出的 grades-template.jsonl，按原文人工填写 correct，再以相同参数追加 --rescore --grades 文件名。
默认只使用教师虚构资料及核验表；实测公开摘要时两实验均指定 --data 同一目录。
Python 3.12，Linux/WSL2。离线模式仅标准库。完整模式依赖
pip install torch transformers==4.57.3 sentencepiece pymilvus==2.6.6 milvus-lite==3.2.2 streamlit llama-cpp-python==0.3.22
BGE_PATH 指向 BGE-m3 模型目录，QWEN_PATH 指向 Qwen2.5-1.5B-Instruct Q4_K_M 文件，未指定时自动下载。
"""

import argparse, json, os, urllib.request, hashlib
from pathlib import Path
from functools import lru_cache

# 数据固定到秋季实验所在的提交，默认使用老师发布的虚构样例。
URL = "https://raw.githubusercontent.com/hint-lab/data-mining-and-knowledge-processing/d671f4e87322008b02f3e8d98c4c783f010b0c01/2026-autumn/examples/knowledge-rag/"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def lines(path, rows):
    path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf8"
    )


def read_rows(path):
    return [
        json.loads(s)
        for s in path.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]


def setup(data):
    global base, root
    base = Path(os.getenv("DM_WORK", Path.home() / ".shu_dm_2026")).resolve()
    if data:
        base = base / (
            "custom-"
            + hashlib.sha256(str(Path(data).resolve()).encode()).hexdigest()[:12]
        )
    else:
        base = base / "classroom"
    root = Path(data).resolve() if data else base / "data"
    base.mkdir(parents=True, exist_ok=True)
    if not data:
        root.mkdir(exist_ok=True)


SHA = {
    "predictions-a": "15b303d8c9348133fb98dabf0466a6362b55005bffc9873217b5e324a21eff02",
    "questions": "4bd0cef7763c4581f454d295701848bc84bccb4e7b10c66923227def2305b3f0",
    "paragraphs": "a27c7671dd8dc1eb9940d2aa595db83cb243121b4961ff53bf57c74911f92ee0",
    "gold": "fab3dfd0ba9ae70822044c9348155d58a568f6cbac508fa2d7cf247359ccfa46",
    "predictions-b": "fdc4e72be33214deaa3240abf76597b9469ebd5242970cdd2c3ba5aac8f499a8",
    "review": "4d5d9f88889a8f4c3b9aa4b9a6a2aa860ba986bd51dc3529aa4b2476592f3e5a",
}


def source(name):
    path = root / (name + ".jsonl")
    if not path.exists() and root == base / "data":
        with urllib.request.urlopen(URL + path.name, timeout=60) as r:
            raw = r.read()
        for row in raw.splitlines():
            json.loads(row)
        path.write_bytes(raw)
    if (
        root == base / "data"
        and hashlib.sha256(path.read_bytes()).hexdigest() != SHA[name]
    ):
        raise ValueError("课程样例文件与固定版本不一致：" + path.name)
    return read_rows(path)


def loc(x):
    return (x["doc_id"], x["para_id"])


def documents():
    rows = source("paragraphs")
    docs = {loc(r): r["text"] for r in rows}
    if len(docs) != len(rows):
        raise ValueError("段落编号重复")
    return docs


REL = {"抑制", "治疗", "诱发", "突变"}
TYPES = {"基因", "药物", "疾病"}


def grounded(r, docs):
    s = r.get("evidence", "")
    return bool(
        s
        and s in docs.get(loc(r), "")
        and all(r.get(k) and r[k] in s for k in ("head", "tail"))
    )


def verified(rows, docs):
    out = []
    seen = set()
    for r in rows:
        if r.get("verification") != "已核验":
            continue
        if (
            r.get("relation") not in REL
            or not grounded(r, docs)
            or any(k in r and r[k] not in TYPES for k in ("head_type", "tail_type"))
        ):
            raise ValueError(f"核验记录需检查原文或类型 {loc(r)}")
        rec = {
            k: r[k]
            for k in (
                "head",
                "relation",
                "tail",
                "doc_id",
                "para_id",
                "evidence",
                "verification",
            )
        }
        key = tuple(rec.values())
        if key not in seen:
            out.append(rec)
            seen.add(key)
    return out


@lru_cache(1)
def model():
    from llama_cpp import Llama

    name = os.getenv("QWEN_PATH")
    if not name:
        from huggingface_hub import hf_hub_download

        name = hf_hub_download(
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        )
    return Llama(
        model_path=name,
        n_ctx=4096,
        n_threads=3,
        n_threads_batch=3,
        seed=42,
        verbose=False,
        chat_format="chatml",
    )


def generate(prompt, structured=False):
    result = model().create_chat_completion(
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=240 if structured else 88,
        seed=42,
        response_format={"type": "json_object"} if structured else None,
    )
    return result["choices"][0]["message"]["content"]


import re
from collections import Counter, defaultdict
import math
import tempfile


def terms(s):
    """中文用单字和相邻双字，字母数字按词计数。"""
    import unicodedata

    counts = Counter()
    for word in re.findall(
        "[一-鿿]+|[a-z0-9]+", unicodedata.normalize("NFKC", s).casefold()
    ):
        if word.isascii():
            counts[word] += 1
        else:
            counts.update(word)
            counts.update(a + b for a, b in zip(word, word[1:]))
    return counts


def sparse(s, idf):
    weights = {t: (1 + math.log(n)) * idf.get(t, 1) for t, n in terms(s).items()}
    norm = math.sqrt(math.fsum(v * v for v in weights.values())) or 1
    return {t: v / norm for t, v in weights.items()}


@lru_cache(1)
def encoder():
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.set_num_threads(2)
    path = os.environ.get("BGE_PATH", "BAAI/bge-m3")
    return AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()


def encode(texts):
    import torch, numpy as np

    cache = base / "dense"
    cache.mkdir(exist_ok=True)
    files = [cache / (hashlib.sha256(s.encode()).hexdigest() + ".npy") for s in texts]
    miss = [i for i, path in enumerate(files) if not path.exists()]
    if miss:
        tokenizer, net = encoder()
        with torch.inference_mode():
            for start in range(0, len(miss), 6):
                ids = miss[start : start + 6]
                inputs = tokenizer(
                    [texts[i] for i in ids],
                    padding=True,
                    truncation=True,
                    max_length=2048,
                    return_tensors="pt",
                )
                vectors = torch.nn.functional.normalize(
                    net(**inputs).last_hidden_state[:, 0], dim=-1
                ).numpy()
                assert vectors.shape == (len(ids), 1024)
                for idx, v in zip(ids, vectors):
                    np.save(files[idx], v)
    return np.stack([np.load(f, allow_pickle=False) for f in files])


def get_evidence(docs):
    shared = base / "verified.jsonl"
    if shared.exists():
        return verified(read_rows(shared), docs)
    if base.name == "classroom":
        return verified(source("review"), docs)
    raise FileNotFoundError("自备资料请先在实验三导出核验表")


class Retriever:
    def __init__(self, docs, evidence, backend):
        self.docs = docs
        self.keys = list(docs)
        self.links = defaultdict(set)
        for row in evidence:
            for side in ("head", "tail"):
                self.links[row[side].casefold()].add(loc(row))
        self.backend = backend
        self.client = None
        if backend == "milvus":
            from pymilvus import MilvusClient

            vectors = encode(list(docs.values()))
            self.tmp = tempfile.TemporaryDirectory()
            self.client = MilvusClient(str(Path(self.tmp.name) / "rag.db"))
            self.client.create_collection(
                "passages", dimension=1024, metric_type="COSINE"
            )
            self.client.insert(
                "passages",
                [dict(id=i, vector=v.tolist()) for i, v in enumerate(vectors)],
            )
            self.client.flush("passages")
        else:
            df = Counter(t for text in docs.values() for t in terms(text))
            self.idf = {
                t: 1 + math.log((len(docs) + 1) / (f + 1)) for t, f in df.items()
            }
            self.vectors = [sparse(s, self.idf) for s in docs.values()]

    def close(self):
        if self.client is not None:
            self.client.close()
            self.tmp.cleanup()

    def rank(self, q):
        if self.client is not None:
            hits = self.client.search(
                "passages",
                data=encode([q]).tolist(),
                limit=10,
                search_params={"metric_type": "COSINE", "params": {}},
            )[0]
            items = [(self.keys[h["id"]], float(h["distance"])) for h in hits]
        else:
            v = sparse(q, self.idf)
            scored = [
                (k, sum(x * d.get(t, 0) for t, x in v.items()))
                for k, d in zip(self.keys, self.vectors)
            ]
            items = sorted(scored, key=lambda x: -x[1])[:10]
        # 先冻结候选，知识只能改变顺序，不得增加候选或上下文。
        baseline = []
        for i, (key, sim) in enumerate(items, 1):
            terms = [
                t
                for t, places in self.links.items()
                if key in places and t in q.casefold()
            ]
            baseline.append(
                dict(
                    doc_id=key[0],
                    para_id=key[1],
                    rank=i,
                    cos=sim,
                    terms=terms,
                    score=sim,
                )
            )
        enhanced = [
            dict(r, score=r["cos"] + (0.25 if r["terms"] else 0)) for r in baseline
        ]
        return {
            "baseline": baseline,
            "enhanced": sorted(enhanced, key=lambda r: -r["score"]),
        }


REFUSAL = "资料不足，无法回答"


def answer(q, rows, docs):
    blocks = "\n".join(
        f"[{r['doc_id']}/{r['para_id']}] {docs[loc(r)]}" for r in rows[:3]
    )
    prompt = f"""只根据三段资料简短回答问题。不要把推测、未证实的作用或仅列出标题的索引当作研究结论。若缺少所问的信息，只输出“{REFUSAL}”。否则在答案后标明对应的[文档号/段落号]。\n{blocks}\n问题：{q}\n答："""
    cache = base / "answers"
    cache.mkdir(exist_ok=True)
    f = cache / (hashlib.sha256(prompt.encode()).hexdigest() + ".txt")
    if not f.exists():
        f.write_text(generate(prompt).strip(), encoding="utf8")
    return f.read_text(encoding="utf8")


def compare(engine, q, do_answer):
    ranks = engine.rank(q)
    output = {}
    for track, rows in ranks.items():
        result = answer(q, rows, engine.docs) if do_answer else None
        # 同时接受方括号内和紧随模板标签的真实文档/段落编号。
        refs = re.findall(r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", result or "")
        output[track] = dict(
            candidates=rows,
            top3=[loc(r) for r in rows[:3]],
            answer=result,
            citations=refs,
            citations_in_context=bool(refs)
            and all(x in [loc(r) for r in rows[:3]] for x in refs),
        )
    return output


def summary(logs, grades):
    scores = {}
    for mode in ("baseline", "enhanced"):
        recall = []
        refusal = []
        correct = []
        for x in logs:
            ans = x[mode]["answer"]
            gold = set(map(tuple, x["required"]))
            if gold:
                recall.append(
                    len(gold.intersection(map(tuple, x[mode]["top3"]))) / len(gold)
                )
            elif ans is not None:
                refusal.append(ans.strip().rstrip("。") == REFUSAL)
            grade = grades.get((x["id"], mode))
            if ans is not None and isinstance(grade, bool):
                correct.append(grade)
        mean = lambda s: sum(s) / len(s) if s else None
        scores[mode] = dict(
            recall_at_3=mean(recall),
            accuracy=mean(correct),
            graded=len(correct),
            total=len(logs),
            correct_refusal=mean(refusal),
            refusal_cases=len(refusal),
        )
    return scores


def batch(args):
    out = base / (args.backend + ("_generation" if args.generate else "_retrieval"))
    out.mkdir(exist_ok=True)
    log = out / "logs.jsonl"
    if not args.rescore:
        docs = documents()
        qs = source("questions")
        engine = Retriever(docs, get_evidence(docs), args.backend)
        dump(
            out / "mapping.json", {t: sorted(locs) for t, locs in engine.links.items()}
        )
        if args.backend == "milvus":
            encode([x["question"] for x in qs])
        logs = []
        try:
            for x in qs:
                result = compare(engine, x["question"], args.generate)
                filtered = [loc(p) for p in x["relevant"]]
                item = dict(
                    id=x["id"],
                    kind=x["kind"],
                    question=x["question"],
                    required=filtered,
                    fallback=not any(
                        r["terms"] for r in result["baseline"]["candidates"]
                    ),
                    **result,
                )
                logs.append(item)
                print(
                    x["id"],
                    *[result[t]["answer"] or result[t]["top3"] for t in result],
                    flush=True,
                )
                lines(out / "in_progress.jsonl", logs)
        finally:
            engine.close()
        (out / "in_progress.jsonl").replace(log)
        lines(
            out / "grades-template.jsonl",
            [
                dict(id=x["id"], track=m, correct=None)
                for x in logs
                for m in ("baseline", "enhanced")
            ],
        )
    grades = {}
    if args.grades:
        for r in read_rows(Path(args.grades)):
            grades[(r["id"], r["track"])] = r["correct"]
    metrics = summary(read_rows(log), grades)
    dump(out / "metrics.json", metrics)
    print(out, metrics)


def interface(args):
    import streamlit as st

    st.set_page_config(page_title="段落检索对照", layout="wide")
    st.title("普通检索与知识辅助检索")
    st.caption("相同 Top-10 候选，仅对核验段加分，最多 0.25。资料仅供教学。")

    @st.cache_resource
    def build(folder, backend, review_hash):
        docs = documents()
        return Retriever(docs, get_evidence(docs), backend)

    q = st.text_input("输入问题", source("questions")[0]["question"])
    if st.button("运行对照") and q.strip():
        rows = get_evidence(documents())
        engine = build(
            str(base), args.backend, hashlib.sha256(str(rows).encode()).hexdigest()
        )
        result = compare(engine, q, args.generate)
        for col, (m, v) in zip(st.columns(2), result.items()):
            with col:
                st.subheader("向量排序" if m == "baseline" else "知识辅助")
                st.write(v["answer"] or "当前只比较检索，启用 --generate 可生成答案。")
                if (
                    v["answer"]
                    and v["answer"] != REFUSAL
                    and not v["citations_in_context"]
                ):
                    st.warning("未找到有效的上下文引用，请核对原文。")
                for j, r in enumerate(v["candidates"][:3], 1):
                    key = loc(r)
                    with st.expander(
                        f"{j} · {key[0]}/{key[1]}　原第 {r['rank']} 名", expanded=j == 1
                    ):
                        st.write(engine.docs[key])
                        st.caption(
                            f"余弦 {r['cos']:.4f}　加分 {r['score']-r['cos'] if m=='enhanced' else 0:.2f}"
                        )
                        if m == "enhanced":
                            st.write("匹配实体：" + "、".join(r["terms"]))
                        url = next(
                            (
                                p.get("source_url")
                                for p in source("paragraphs")
                                if loc(p) == key
                            ),
                            None,
                        )
                        if url:
                            st.link_button("查看来源", url)
                with st.expander("完整候选与分值"):
                    st.dataframe(v["candidates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", help="自备 paragraphs.jsonl、questions.jsonl 的目录，和实验三相同"
    )
    parser.add_argument("--backend", choices=["offline", "milvus"], default="offline")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--grades", help="人工逐题判定 JSONL")
    parser.add_argument("--rescore", action="store_true", help="只重新汇总已有日志")
    args = parser.parse_args()
    setup(args.data)
    if "streamlit" in __import__("sys").modules:
        from streamlit.runtime import exists

        if exists():
            interface(args)
        else:
            batch(args)
    else:
        batch(args)
