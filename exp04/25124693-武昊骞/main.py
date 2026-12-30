import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from collections import defaultdict

import numpy as np
import onnxruntime as ort
from llama_cpp import Llama, LlamaGrammar
from milvus_lite import MilvusLite, CollectionSchema, DataType, FieldSchema
from tokenizers import Tokenizer, Truncation

DATA = Path("data")
MODELS = Path("models")
OUT = Path("results")
LLM = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
BOOST = 0.25
REFUSAL = "资料不足，无法回答"
PROMPT = """你是中文阅读助手。只使用所给文献回答，不推测，不提供诊疗建议。
只有文献明确写出所问信息时才能作答。缺少信息时选文献[0]，回答“资料不足，无法回答”。"""
FORMAT = r'''root ::= "文献" ("[0]，资料不足，无法回答" | cite cite? "，中文回答：" [^\n\[\]]{1,110})
cite ::= "[" [123] "]"'''


def read_rows(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(row):
    return row["doc_id"] + "#" + row["para_id"]


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def entity_map(docs):
    """在对照原句筛选的基础上，再检查段落位置和实体原文。"""
    mapping = defaultdict(lambda: defaultdict(list))
    for row in read_rows("triples.jsonl"):
        evidence = row["evidence"]
        if (row["verification"] != "已核验" or key(row) not in docs
                or evidence not in docs[key(row)]["text"]
                or row["head"] not in evidence or row["tail"] not in evidence):
            continue
        for name in (row["head"], row["tail"]):
            mapping[normalize(name)][key(row)].append(row["source_row"])
    return mapping


def rerank(candidates, question, mapping):
    hits = defaultdict(set)
    matched = []
    query = normalize(question)
    for name, records in mapping.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", query):
            matched.append(name)
            for ref, rows in records.items():
                hits[ref].update(rows)
    # 每段最多加一次分，同分时保留原顺序。
    rows = []
    for rank, (ref, cosine) in enumerate(candidates, 1):
        bonus = BOOST if hits[ref] else 0.0
        rows.append(dict(ref=ref, cosine=cosine, bonus=bonus, score=cosine + bonus,
                         hits=sorted(hits[ref]), rank_a=rank))
    for rank, row in enumerate(sorted(rows, key=lambda r: -r["score"]), 1):
        row["rank_b"] = rank
    return rows, matched


class Reader:
    def __init__(self):
        self.docs = {key(d): d for d in read_rows("paragraphs.jsonl")}
        self.mapping = entity_map(self.docs)
        tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=1024)
        self.tok = tokenizer.compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.encoder = ort.InferenceSession(str(MODELS / "model_int8.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.db = MilvusLite("index.db")
        self.collection = self.build_index()
        self.llm = Llama(model_path=str(MODELS / LLM), chat_format="chatml",
                         n_ctx=3072, n_threads=6, seed=42, verbose=False)
        self.grammar = LlamaGrammar.from_string(FORMAT, verbose=False)

    def encode(self, text):
        tokens = self.tok.encode(text)
        inputs = {"input_ids": np.array([tokens.ids], dtype=np.int64),
                  "attention_mask": np.array([tokens.attention_mask], dtype=np.int64)}
        # BGE-M3 稠密表示取首个 token 的隐状态并归一化。
        vec = self.encoder.run(None, inputs)[0][0, 0]
        if vec.shape != (1024,) or not np.isfinite(vec).all() or np.linalg.norm(vec) == 0:
            raise ValueError("请检查 BGE-M3 模型输出")
        return (vec / np.linalg.norm(vec)).tolist()

    def build_index(self):
        corpus = (DATA / "paragraphs.jsonl").read_bytes()
        name = "bge_m3_int8_" + hashlib.sha256(corpus).hexdigest()[:16]
        if self.db.has_collection(name):
            collection = self.db.get_collection(name)
        else:
            schema = CollectionSchema(fields=[
                FieldSchema("id", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=1024),
            ])
            vectors = [{"id": i, "vector": self.encode(d["text"])}
                       for i, d in enumerate(self.docs.values())]
            collection = self.db.create_collection(name, schema)
            collection.insert(vectors)
            collection.flush()
            collection.create_index("vector", {"index_type": "FLAT", "metric_type": "COSINE"})
        collection.load()
        return collection

    def answer(self, question, refs):
        context = "\n\n".join(f"文献[{i}] {self.docs[ref]['text']}" for i, ref in enumerate(refs, 1))
        task = (f"请阅读下面三篇文献，回答问题：{question}\n\n{context}\n\n问题：{question}\n"
                "请给出支持答案的文献序号并用中文简短作答。保留数字和药名原文。比较两个病例时分别说明。"
                "如果文献没有提供答案，选文献[0]，只回答资料不足，无法回答。")
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": task}]
        res = self.llm.create_chat_completion(messages=messages, grammar=self.grammar,
                                              temperature=0, max_tokens=180)
        raw = res["choices"][0]["message"]["content"].strip()
        # 0 是拒答选项，不对应段落。原始输出始终保留，便于逐题检查。
        answer = REFUSAL if raw == "文献[0]，" + REFUSAL else raw
        cites = re.findall(r"\[([123])\]", answer)
        return dict(context=refs, raw=raw, answer=answer, citations=[refs[int(n)-1] for n in cites])

    def compare(self, question):
        keys = list(self.docs)
        found = self.collection.search([self.encode(question)], top_k=10, metric_type="COSINE")[0]
        candidates = [(keys[h["id"]], float(h["distance"])) for h in found]
        if len(set(ref for ref, _ in candidates)) != 10:
            raise ValueError("需要 10 个不同的候选段落")
        rows, matched = rerank(candidates, question, self.mapping)
        a = [r["ref"] for r in rows[:3]]
        b = [r["ref"] for r in sorted(rows, key=lambda r: r["rank_b"])[:3]]
        baseline = self.answer(question, a)
        # 同一问题和相同顺序的上下文只生成一次，避免引入采样波动。
        enhanced = baseline if a == b else self.answer(question, b)
        return dict(candidates=rows, entities=matched, fallback=not any(r["hits"] for r in rows),
                    baseline=baseline, enhanced=enhanced)


def evaluate(extra=False):
    reader = Reader()
    OUT.mkdir(exist_ok=True)
    (OUT / "mapping.json").write_text(json.dumps(reader.mapping, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    try:
        log = OUT / ("extra_logs.jsonl" if extra else "logs.jsonl")
        with log.open("w", encoding="utf-8") as f:
            for q in read_rows("extra.jsonl" if extra else "questions.jsonl"):
                result = reader.compare(q["question"])
                gold = {key(d) for d in q["relevant"]}
                for track in ("baseline", "enhanced"):
                    t = result[track]
                    t["recall"] = len(gold.intersection(t["context"])) / len(gold) if gold else None
                    t["refusal_ok"] = normalize(t["answer"]) == normalize(REFUSAL) if not gold else None
                print(json.dumps({**q, **result}, ensure_ascii=False), file=f, flush=True)
                print(q["id"], result["baseline"]["recall"], result["enhanced"]["recall"], flush=True)
    finally:
        reader.db.close()


def interface():
    import streamlit as st
    st.set_page_config(page_title="实验四 · 双轨文档问答", layout="wide")
    st.title("普通 RAG 与知识辅助 RAG")
    st.caption("10 篇实验三摘要 · BGE-M3 / Milvus Lite · 每段最多加 0.25 分 · 仅作资料阅读练习")
    @st.cache_resource
    def load_reader():
        return Reader()

    reader = load_reader()
    with st.form("ask"):
        question = st.text_input("输入问题", "再次使用原剂量 gefitinib 后，患者的肺部不良反应是否复发？")
        ask = st.form_submit_button("对比两路回答")
    if not ask or not question.strip():
        return
    result = reader.compare(question.strip())
    st.write("未命中，沿用 A 的排序" if result["fallback"] else "命中实体　" + "、".join(result["entities"]))
    for col, track, title in zip(st.columns(2), ("baseline", "enhanced"), ("A · 普通检索", "B · 知识重排")):
        with col:
            st.subheader(title)
            t = result[track]
            st.text(t["answer"])
            for i, ref in enumerate(t["context"], 1):
                doc = reader.docs[ref]
                with st.expander(f"[{i}] {ref}"):
                    st.markdown(f"[{doc['title']}]({doc['source_url']})")
                    st.text(doc["text"])
    st.subheader("共同候选与排序变化")
    st.dataframe(result["candidates"], hide_index=True)
    hits = {n for r in result["candidates"] for n in r["hits"]}
    for t in read_rows("triples.jsonl"):
        if t["source_row"] in hits:
            with st.expander(f"记录 {t['source_row']} · {t['head']} → {t['relation']} → {t['tail']}"):
                st.text(key(t) + "\n" + t["evidence"])


if __name__ == "__main__":
    if "ui" in sys.argv:
        interface()
    else:
        evaluate(extra="--extra" in sys.argv)
