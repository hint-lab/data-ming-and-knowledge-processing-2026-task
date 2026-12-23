#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 4：抽取结果辅助的文档问答（RAG）。

课程：数据挖掘与知识处理 · 实验 04（第 15—16 周）

链路（两条链路**共享**同一次向量召回，只改变重排权重）：

    问题 → 向量化 → Top-10 候选（两轨共用）
          ├─ A 普通 RAG    ：按余弦相似度取 Top-3 → 大模型生成回答
          └─ B 知识辅助 RAG：识别问题中的实体 → 命中实验 3 已核验三元组加分
                             → 综合分重排 Top-3 → **同一个**大模型与 Prompt

受控项：文档、切分、向量模型、候选数量(10)、上下文条数(3)、大模型、Prompt 模板全部一致。
唯一差别是 B 多了一项"知识命中加分"。无命中时 B 自动回退为 A。

依赖全部可降级，保证换机器也能跑：
  - 向量模型：本地 BGE-m3 → API embedding（OpenAI 兼容 /embeddings）→ 字符哈希向量
  - 向量库  ：Milvus Lite → numpy .npy 本地索引
  - 回答生成：大模型 → 抽取式回答（直接返回 Top-1 并标注引用）

用法：
    python main.py build --docs ../实验3_实体关系抽取/data/docs.jsonl
    python main.py ask   --question "EGFR T790M 耐药后有哪些治疗选择？"
    python main.py eval  --questions data/questions.jsonl --out outputs/eval.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# ============================================================ 1. 配置

CHUNK_SIZE = 300          # 固定切分长度（字符）
CHUNK_OVERLAP = 50        # 相邻片段重叠，避免答案被切断
TOP_K = 10                # 两轨共享的候选数量
TOP_N = 3                 # 送入大模型的上下文条数
KNOWLEDGE_BONUS = 0.15    # 知识命中加分（余弦 ∈ [-1,1]，0.15 ≈ 10 个名次）
MIN_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.10"))  # 低于该分数视为无答案

BGE_MODEL = os.environ.get("RAG_BGE_MODEL", "BAAI/bge-m3")
API_EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "qwen3-embedding-8b")

REFUSAL_TEXT = "资料中没有找到答案"

# 关键词判定的中文别名：问题是中文、模型可能把英文药名翻成中文，
# 不能因为语言不同把正确答案判错（如 afatinib → 阿法替尼）。
KEYWORD_ALIASES = {
    "afatinib": ("阿法替尼",),
    "dacomitinib": ("达可替尼",),
    "gefitinib": ("吉非替尼",),
    "erlotinib": ("厄洛替尼",),
    "osimertinib": ("奥希替尼",),
    "cetuximab": ("西妥昔单抗",),
    "pemetrexed": ("培美曲塞",),
    "rociletinib": ("罗西替尼",),
}


# ============================================================ 2. 配置读取

def load_dotenv():
    """读项目根目录的 .env（KEY=VALUE），已存在的环境变量优先。"""
    for candidate in (Path(".env"), Path(__file__).resolve().parent / ".env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        break


def llm_env():
    return {
        "base_url": os.environ.get("LLM_BASE_URL", "").rstrip("/"),
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "model": os.environ.get("LLM_MODEL", "glm-5.3-flash"),
    }


def ensure_stdio_safe():
    """Windows 控制台默认 GBK，打印不出来的字符会抛 UnicodeEncodeError 中断实验。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


# ============================================================ 3. 文档与切分

def load_docs(path: Path):
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    if not docs:
        raise SystemExit(f"{path} 里没有文档")
    return docs


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """固定长度切分，但尽量在句末断开——避免把一句话切成两半导致答案碎片化。

    切分长度与重叠对所有文档固定，符合 PPT"固定切分"的受控要求。
    """
    text = text.strip()
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            # 在窗口后半段找最后一个句末标点，找到就切在那儿
            cut = max(window.rfind("。"), window.rfind(". "), window.rfind("；"),
                      window.rfind("; "))
            if cut >= int(size * 0.5):
                end = start + cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_docs(docs):
    """展开成片段，保留 doc_id / para_id，便于引用与知识映射。"""
    chunks = []
    for doc in docs:
        doc_id = doc.get("doc_id") or "unknown"
        for para_id, para in enumerate(doc.get("paragraphs") or []):
            for piece_id, piece in enumerate(split_text(str(para))):
                chunks.append({
                    "chunk_id": f"{doc_id}#p{para_id}#c{piece_id}",
                    "doc_id": doc_id,
                    "para_id": para_id,
                    "piece_id": piece_id,
                    "text": piece,
                })
    return chunks


# ============================================================ 4. 向量化（三种后端）

def _http_json(url, payload=None, headers=None, timeout=90, retries=4):
    """带重试的 JSON 请求。网络抖动（例如梯子切换）时不让整轮实验直接失败。"""
    headers = headers or {}
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers,
                                         method="POST" if body else "GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(f"HTTP {exc.code}：{detail}")
            last = f"HTTP {exc.code} {detail}"
            time.sleep(2 ** attempt)
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    raise RuntimeError(f"重试 {retries} 次仍失败：{last}")


class Embedder:
    """向量化后端：bge（本地 BGE-m3）→ api（OpenAI 兼容 /embeddings）→ hash。

    hash 后端只保证"能跑通"，语义质量明显弱于真模型；报告里应注明实际用的是哪个。
    """

    def __init__(self, backend="auto", api_batch=32):
        self.backend = None
        self.model_name = None
        self.api_batch = api_batch
        order = [backend] if backend != "auto" else ["bge", "api", "hash"]
        for name in order:
            try:
                self._init(name)
                self.backend = name
                break
            except Exception as exc:  # noqa: BLE001
                if backend != "auto":
                    raise
                print(f"  [降级] {name} 后端不可用（{type(exc).__name__}: {exc}）",
                      file=sys.stderr)
        if self.backend is None:
            raise SystemExit("没有任何可用的向量化后端")

    def _init(self, name):
        if name == "bge":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(BGE_MODEL)
            self.dim = (self.model.get_embedding_dimension()
                        if hasattr(self.model, "get_embedding_dimension")
                        else self.model.get_sentence_embedding_dimension())
            self.model_name = BGE_MODEL
        elif name == "api":
            env = llm_env()
            if not env["base_url"] or not env["api_key"]:
                raise RuntimeError("没有配置 LLM_BASE_URL / LLM_API_KEY")
            self.base_url, self.api_key = env["base_url"], env["api_key"]
            self.model_name = API_EMBED_MODEL
            test = self._encode_api(["probe"])
            self.dim = len(test[0])
        elif name == "hash":
            from sklearn.feature_extraction.text import HashingVectorizer
            self.vectorizer = HashingVectorizer(
                n_features=2 ** 12, analyzer="char_wb", ngram_range=(2, 4),
                alternate_sign=False)
            self.dim = 2 ** 12
            self.model_name = "HashingVectorizer(char 2-4)"
        else:
            raise ValueError(name)

    # ------------------------------------------------ 各后端实现
    def _encode_api(self, texts):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": os.environ.get("LLM_USER_AGENT", "lab4-rag-client/1.0"),
            "x-opencode-session": os.environ.get("LLM_SESSION_ID", "lab4-rag"),
        }
        vectors = []
        for start in range(0, len(texts), self.api_batch):
            batch = texts[start:start + self.api_batch]
            data = _http_json(f"{self.base_url}/embeddings",
                              {"model": self.model_name, "input": batch}, headers)
            items = sorted(data.get("data", []), key=lambda d: d.get("index", 0))
            vectors.extend(item["embedding"] for item in items)
        return vectors

    def encode(self, texts):
        if self.backend == "bge":
            raw = self.model.encode(texts, normalize_embeddings=True,
                                    batch_size=16, show_progress_bar=False)
            return np.asarray(raw, dtype=np.float32)
        if self.backend == "api":
            return self._normalize(np.asarray(self._encode_api(texts), dtype=np.float32))
        matrix = self.vectorizer.transform(texts).toarray().astype(np.float32)
        return self._normalize(matrix)

    def encode_query(self, text):
        return self.encode([text])[0]

    @staticmethod
    def _normalize(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
        return (matrix / norms).astype(np.float32)


# ============================================================ 5. 向量库

class VectorStore:
    """优先 Milvus Lite；不可用则落地为 numpy 索引，两者接口一致。"""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.backend = "numpy"
        self.client = None
        self.matrix = None
        self.chunks = []
        self.meta = {}

    def build(self, chunks, vectors, meta=None):
        self.chunks, self.matrix = chunks, vectors
        meta = meta or {}
        try:
            from pymilvus import MilvusClient
            db = self.folder / "milvus_lite.db"
            if db.exists():
                db.unlink()
            client = MilvusClient(str(db))
            client.create_collection(collection_name="chunks",
                                     dimension=int(vectors.shape[1]),
                                     metric_type="COSINE", auto_id=True)
            client.insert("chunks", [
                {"vector": vectors[i].tolist(), "chunk_id": c["chunk_id"],
                 "doc_id": c["doc_id"], "para_id": int(c["para_id"]), "text": c["text"]}
                for i, c in enumerate(chunks)
            ])
            self.client, self.backend = client, "milvus"
        except Exception as exc:  # noqa: BLE001
            print(f"  [降级] Milvus 不可用（{type(exc).__name__}），改用 numpy 索引",
                  file=sys.stderr)
            np.save(self.folder / "vectors.npy", vectors)
            (self.folder / "chunks.jsonl").write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks),
                encoding="utf-8")

        meta = {**meta, "backend": self.backend,
                "chunks": len(chunks), "dim": int(vectors.shape[1])}
        (self.folder / "index_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.meta = meta
        return self.backend

    def load(self):
        if self.matrix is not None or self.client is not None:
            return
        meta_path = self.folder / "index_meta.json"
        if not meta_path.exists():
            raise SystemExit("索引不存在，请先执行 build")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        db = self.folder / "milvus_lite.db"
        if db.exists():
            try:
                from pymilvus import MilvusClient
                self.client, self.backend = MilvusClient(str(db)), "milvus"
                return
            except Exception:  # noqa: BLE001
                pass
        chunks_file = self.folder / "chunks.jsonl"
        if not chunks_file.exists():
            raise SystemExit("索引文件缺失，请重新 build")
        self.chunks = [json.loads(line) for line in
                       chunks_file.read_text(encoding="utf-8").splitlines() if line]
        self.matrix = np.load(self.folder / "vectors.npy").astype(np.float32)
        self.backend = "numpy"

    @property
    def dim(self):
        self.load()
        return int(self.meta.get("dim") or (self.matrix.shape[1] if self.matrix is not None
                                            else 1024))

    def search(self, query_vec, top_k=TOP_K):
        self.load()
        if self.client is not None:
            hits = self.client.search(collection_name="chunks", data=[query_vec.tolist()],
                                      limit=top_k,
                                      output_fields=["chunk_id", "doc_id", "para_id", "text"])[0]
            return [{"chunk_id": h["entity"]["chunk_id"], "doc_id": h["entity"]["doc_id"],
                     "para_id": int(h["entity"]["para_id"]), "text": h["entity"]["text"],
                     "similarity": float(h["distance"])} for h in hits]
        scores = self.matrix @ query_vec
        order = np.argsort(-scores)[:top_k]
        return [{"chunk_id": self.chunks[i]["chunk_id"], "doc_id": self.chunks[i]["doc_id"],
                 "para_id": int(self.chunks[i]["para_id"]), "text": self.chunks[i]["text"],
                 "similarity": float(scores[i])} for i in order]


# ============================================================ 6. 知识映射

def load_knowledge(path: Path):
    """读取实验 3 的已核验三元组，建立 实体 → 段落 的映射。"""
    mapping, triples = {}, []
    path = Path(path)
    if not path.exists():
        return mapping, triples
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("triples", [])
        rows = data
    else:
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    for row in rows:
        if str(row.get("verification", "")).lower() != "verified":
            continue
        triples.append(row)
        key = (row["doc_id"], int(row["para_id"]))
        for entity in (row["head"], row["tail"]):
            name = (entity or "").strip().lower()
            if name:
                mapping.setdefault(name, set()).add(key)
    return mapping, triples


def question_entities(question, mapping):
    """问题里出现了哪些已知实体（贪心最长匹配，避免子串误命中）。"""
    text = question.lower()
    found, taken = [], []

    def overlaps(span):
        return any(not (span[1] <= a or span[0] >= b) for a, b in taken)

    for name in sorted(mapping, key=len, reverse=True):
        for match in re.finditer(re.escape(name), text):
            if overlaps(match.span()):
                continue
            found.append(name)
            taken.append(match.span())
    return found


def knowledge_hits(question, candidate, mapping, triples):
    """候选段落是否被"问题里的实体"通过已核验三元组支持。"""
    entities = question_entities(question, mapping)
    if not entities:
        return []
    key = (candidate["doc_id"], int(candidate["para_id"]))
    hit = []
    for entity in entities:
        if key not in mapping.get(entity, set()):
            continue
        for triple in triples:
            if key != (triple["doc_id"], int(triple["para_id"])):
                continue
            if entity in (triple["head"].strip().lower(), triple["tail"].strip().lower()):
                hit.append(triple)
    # 去重
    seen, unique = set(), []
    for t in hit:
        ident = (t["head"], t["relation"], t["tail"], t["doc_id"], t["para_id"])
        if ident not in seen:
            seen.add(ident)
            unique.append(t)
    return unique


# ============================================================ 7. 双轨重排

def rerank(question, candidates, mapping, triples, track):
    """A：纯相似度；B：知识命中加分后重排。无命中时 B 回退为 A。"""
    if track == "A":
        return sorted(candidates, key=lambda c: -c["similarity"])[:TOP_N]

    enriched, any_hit = [], False
    for candidate in candidates:
        hits = knowledge_hits(question, candidate, mapping, triples)
        bonus = KNOWLEDGE_BONUS if hits else 0.0
        any_hit = any_hit or bool(hits)
        enriched.append({**candidate, "knowledge": hits, "bonus": bonus,
                         "score": candidate["similarity"] + bonus})
    if not any_hit:
        # 记下"回退"这个事实，报告里要区分"没改善"和"压根没命中"
        return [{**c, "knowledge": [], "bonus": 0.0, "score": c["similarity"],
                 "fallback": True}
                for c in sorted(enriched, key=lambda c: -c["similarity"])[:TOP_N]]
    return sorted(enriched, key=lambda c: -c["score"])[:TOP_N]


# ============================================================ 8. 回答生成

def build_answer_prompt(question, contexts):
    """两条链路使用**完全相同**的 Prompt 模板，这是受控要求之一。"""
    material = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(contexts, 1))
    return (
        "你是医学文献问答助手。只根据下面编号资料回答问题，不要补充资料以外的知识。\n"
        "每条事实后面用 [编号] 标注来源。\n"
        f"如果资料不足以回答，只输出这一句：{REFUSAL_TEXT}\n\n"
        f"资料：\n{material}\n\n问题：{question}\n回答："
    )


def sufficiency_check(question, contexts):
    """先问一句"资料够不够"，再决定要不要作答。

    为什么要单独一步：本语料高度同质（12 篇都讲 EGFR-TKI），
    无法回答的问题（费用、孕妇安全性、儿童剂量）与可答问题的余弦相似度完全重叠
    （实测可答 0.556–0.759，不可答 0.604–0.646），**用相似度阈值做拒答是不可能分开的**。
    所以把"够不够"交给模型判断。这一步对 A/B 两轨完全一致，不引入新的受控变量。
    """
    material = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(contexts, 1))
    prompt = (
        "判断下面资料是否包含回答问题所必需的具体事实。\n"
        "只有资料中明确写出的数值、名称或结论才算包含；"
        "需要外部常识、或资料只是主题相关但没写具体内容，都算不包含。\n"
        "只输出一个字：够 或 不够。\n\n"
        f"资料：\n{material}\n\n问题：{question}\n判断："
    )
    try:
        verdict = call_llm(prompt).strip()
    except Exception as exc:  # noqa: BLE001
        print(f"  [警告] 充分性判断失败，按『够』处理：{exc}", file=sys.stderr)
        return True
    low = verdict.lower()
    return not (verdict.startswith("不够") or low.startswith("no") or low.startswith("insufficient"))


def call_llm(prompt):
    env = llm_env()
    payload = {"model": env["model"], "temperature": 0.0,
               "messages": [{"role": "user", "content": prompt}]}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {env['api_key']}",
        "User-Agent": os.environ.get("LLM_USER_AGENT", "lab4-rag-client/1.0"),
        "x-opencode-session": os.environ.get("LLM_SESSION_ID", "lab4-rag"),
    }
    data = _http_json(f"{env['base_url']}/chat/completions", payload, headers)
    return data["choices"][0]["message"]["content"].strip()


def answer(question, contexts):
    """大模型可用就生成；否则退回抽取式回答（直接引用 Top-1）。"""
    if not contexts or contexts[0]["similarity"] < MIN_SCORE:
        return REFUSAL_TEXT
    if llm_env()["base_url"] and llm_env()["api_key"]:
        try:
            if not sufficiency_check(question, contexts):
                return REFUSAL_TEXT
            return call_llm(build_answer_prompt(question, contexts))
        except Exception as exc:  # noqa: BLE001
            print(f"  [警告] 大模型调用失败，退回抽取式回答：{exc}", file=sys.stderr)
    best = contexts[0]
    return f"（抽取式回答）{best['text'][:200]} [1]"


def is_refusal(text):
    return REFUSAL_TEXT in (text or "")


# ============================================================ 9. 检索与答题

def ask_once(question, index_dir, triples_path, embedder=None):
    embedder = embedder or Embedder()
    store = VectorStore(index_dir)
    store.load()
    mapping, triples = load_knowledge(triples_path)

    query_vec = embedder.encode_query(question)
    candidates = store.search(query_vec, TOP_K)

    result = {}
    for track in ("A", "B"):
        top = rerank(question, candidates, mapping, triples, track)
        result[track] = {
            "contexts": top,
            "answer": answer(question, top),
            "entities": question_entities(question, mapping),
        }
    return result


# ============================================================ 10. 评估

def keyword_hit(answer_text, must_contain):
    """答案是否命中关键信息。忽略大小写、连字符差异，并接受常见中文药名。"""
    if not must_contain:
        return True
    text = (answer_text or "").lower().replace("-", " ")
    for keyword in must_contain:
        key = keyword.lower().replace("-", " ")
        candidates = (key,) + tuple(a.lower() for a in KEYWORD_ALIASES.get(key, ()))
        if not any(alias in text for alias in candidates):
            return False
    return True


def judge(question_row, answer_text, track):
    """判一题是否答对：拒答题看是否拒答，可答题看关键信息是否命中。"""
    if not question_row.get("answerable", True):
        return is_refusal(answer_text), ("correct_refusal" if is_refusal(answer_text)
                                         else "should_refuse")
    if is_refusal(answer_text):
        return False, "refused_answerable"
    if keyword_hit(answer_text, question_row.get("must_contain") or []):
        return True, "keyword_ok"
    return False, "answer_wrong"


def parse_citations(answer_text):
    """解析回答里的 [n] 引用编号。"""
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer_text or "")})


def citation_check(question_row, answer_text, contexts):
    """检查引用是否有效：编号存在、被引段落确实支持答案、拒答不带引用。

    返回 (引用编号列表, 是否有效, 问题说明)。这里的"支持"用题目关键词在
    被引段落中是否出现来判断，可答/拒答分开处理。
    """
    citations = parse_citations(answer_text)
    top = contexts or []
    if answer_text is None or answer_text == "":
        return citations, "", ""
    if is_refusal(answer_text):
        valid = not citations
        return citations, valid, ("" if valid else "refusal_with_citation")
    if not question_row.get("answerable", True):
        valid = bool(citations) and all(1 <= c <= len(top) for c in citations)
        issue = "" if valid else ("no_citation" if not citations else "out_of_range")
        return citations, valid, issue
    if not citations:
        return citations, False, "no_citation"
    bad = [c for c in citations if not 1 <= c <= len(top)]
    if bad:
        return citations, False, "out_of_range:" + ",".join(map(str, bad))
    cited_text = " ".join(top[c - 1]["text"] for c in citations)
    if not keyword_hit(cited_text, question_row.get("must_contain") or []):
        return citations, False, "citation_not_supporting"
    return citations, True, ""


def cmd_build(args):
    docs = load_docs(Path(args.docs))
    chunks = chunk_docs(docs)
    print(f"[build] {len(docs)} 篇文档 → {len(chunks)} 个片段（{CHUNK_SIZE}/{CHUNK_OVERLAP}）")
    embedder = Embedder(backend=args.embedder)
    print(f"[build] 向量后端 {embedder.backend} ｜ 模型 {embedder.model_name} ｜ 维度 {embedder.dim}")
    vectors = embedder.encode([c["text"] for c in chunks])
    store = VectorStore(Path(args.index))
    backend = store.build(chunks, vectors, meta={
        "embedder": embedder.backend,
        "embed_model": embedder.model_name,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "docs": len(docs),
    })
    print(f"[build] 索引完成：向量库 {backend} → {args.index}")


def cmd_ask(args):
    result = ask_once(args.question, Path(args.index), Path(args.triples))
    for track in ("A", "B"):
        print(f"\n===== 链路 {track} =====")
        for i, ctx in enumerate(result[track]["contexts"], 1):
            flag = "*" if ctx.get("bonus") else " "
            print(f" {flag}[{i}] {ctx['doc_id']} p{ctx['para_id']} "
                  f"sim={ctx['similarity']:.4f} bonus={ctx.get('bonus', 0):.2f} "
                  f"total={ctx.get('score', ctx['similarity']):.4f}")
            print(f"      {ctx['text'][:90]}...")
        print(f"  回答：{result[track]['answer'][:300]}")


def cmd_eval(args):
    questions = [json.loads(line) for line in
                 Path(args.questions).read_text(encoding="utf-8").splitlines() if line.strip()]
    embedder = Embedder(backend=args.embedder)
    store = VectorStore(Path(args.index))
    store.load()
    mapping, triples = load_knowledge(Path(args.triples))

    print(f"[eval] {len(questions)} 题 ｜ 向量 {embedder.backend} ｜ 知识 {len(triples)} 条")
    rows, any_lost = [], False
    for question in questions:
        gold = {(d, int(p)) for d, p in (question.get("gold_paras") or [])}
        # 跨段题要求"所有黄金段落都进 Top-3"才算命中，否则只要求命中其一
        require_all = bool(question.get("require_all")) and len(gold) > 1
        query_vec = embedder.encode_query(question["question"])
        candidates = store.search(query_vec, TOP_K)

        for track in ("A", "B"):
            top = rerank(question["question"], candidates, mapping, triples, track)
            if args.retrieval_only:
                text, correct, reason = "", None, "retrieval_only"
                citations, citation_valid, citation_issue = [], "", ""
            else:
                text = answer(question["question"], top)
                correct, reason = judge(question, text, track)
                citations, citation_valid, citation_issue = citation_check(question, text, top)
            if not gold:
                hit = ""
            else:
                found = {(c["doc_id"], int(c["para_id"])) for c in top} & gold
                hit = (len(found) == len(gold)) if require_all else bool(found)
            cited = sum(1 for c in top if c.get("bonus"))
            rows.append({
                "qid": question["qid"],
                "type": question.get("type", ""),
                "track": track,
                "question": question["question"],
                "answerable": question.get("answerable", True),
                "evidence_hit": hit,
                "knowledge_cited": cited,
                "fallback": bool(top and top[0].get("fallback")),
                "top1_sim": round(top[0]["similarity"], 4) if top else "",
                "top3_sim_min": round(min(c["similarity"] for c in top), 4) if top else "",
                "refused": is_refusal(text),
                "correct": correct,
                "reason": reason,
                "top1": f"{top[0]['doc_id']}#p{top[0]['para_id']}" if top else "",
                "top3": ";".join(f"{c['doc_id']}#p{c['para_id']}" for c in top),
                "citations": ";".join(str(c) for c in citations),
                "citation_valid": citation_valid,
                "citation_issue": citation_issue,
                "answer": text,
            })
        print(f"  {question['qid']} ({question.get('type','')}) 完成")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.retrieval_only:
        # 只统计检索质量，方便调阈值/换问法时快速迭代（不消耗 API 额度）
        groups = {}
        for row in rows:
            key = ("可答" if row["answerable"] else "拒答", row["track"])
            groups.setdefault(key, []).append(row["top1_sim"])
        for (kind, track), sims in sorted(groups.items()):
            vals = [s for s in sims if isinstance(s, (int, float))]
            if vals:
                print(f"  {kind} {track}：top1 相似度 均值 {sum(vals)/len(vals):.4f} "
                      f"最小 {min(vals):.4f} 最大 {max(vals):.4f}")
        print(f"\n检索日志 → {out}")
        return

    summary = summarize(rows, questions)
    (out.parent / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out.parent / "cases.md").write_text(build_cases(rows), encoding="utf-8")

    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n逐题日志 → {out}")
    print(f"汇总 → {out.parent / 'eval_summary.json'}")
    print(f"三类案例 → {out.parent / 'cases.md'}")


def cmd_recheck(args):
    """不调用大模型，重判已有 eval.csv 并补算引用有效性。

    用途：只改了关键词判定（如增加中文药名别名）或引用校验时，不必重跑生成，
    用已有回答重算正确性与指标，保证报告和逐题日志一致。
    """
    questions = [json.loads(line) for line in
                 Path(args.questions).read_text(encoding="utf-8").splitlines() if line.strip()]
    qmap = {q["qid"]: q for q in questions}
    rows = list(csv.DictReader(open(args.eval, encoding="utf-8", newline="")))
    embedder = Embedder(backend=args.embedder)
    store = VectorStore(Path(args.index))
    store.load()
    mapping, triples = load_knowledge(Path(args.triples))
    cache = {}
    for row in rows:
        question = qmap.get(row["qid"])
        if not question:
            continue
        if question["qid"] not in cache:
            candidates = store.search(embedder.encode_query(question["question"]), TOP_K)
            cache[question["qid"]] = {
                track: rerank(question["question"], candidates, mapping, triples, track)
                for track in ("A", "B")}
        top = cache[question["qid"]].get(row["track"], [])
        text = row.get("answer", "")
        row["top3"] = ";".join(f"{c['doc_id']}#p{c['para_id']}" for c in top)
        if text == "":
            row.setdefault("citations", "")
            row.setdefault("citation_valid", "")
            row.setdefault("citation_issue", "")
            continue
        correct, reason = judge(question, text, row["track"])
        citations, citation_valid, citation_issue = citation_check(question, text, top)
        row["correct"] = correct
        row["reason"] = reason
        row["citations"] = ";".join(str(c) for c in citations)
        row["citation_valid"] = citation_valid
        row["citation_issue"] = citation_issue
    # CSV 读进来是字符串，先转回 bool 再汇总（summarize 依赖 bool）
    for row in rows:
        for key in ("answerable", "evidence_hit", "correct", "refused", "fallback",
                    "citation_valid"):
            value = row.get(key)
            if value in ("True", "False"):
                row[key] = (value == "True")
            elif value == "" and key == "correct":
                row[key] = None
    fieldnames = list(rows[0].keys())
    for extra in ("top3", "citations", "citation_valid", "citation_issue"):
        if extra not in fieldnames:
            fieldnames.append(extra)
    out = args.out or args.eval
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, questions)
    (out.parent / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out.parent / "cases.md").write_text(build_cases(rows), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n重判后逐题日志 → {out}")


def summarize(rows, questions):
    """PPT 要求的三项指标：证据段落命中率、回答准确度、正确拒答率。"""
    summary = {}
    for track in ("A", "B"):
        subset = [r for r in rows if r["track"] == track]
        answerable = [r for r in subset if r["answerable"]]
        unanswerable = [r for r in subset if not r["answerable"]]
        hit = [r for r in answerable if r["evidence_hit"] is True]
        correct_ans = [r for r in answerable if r["correct"]]
        correct_refuse = [r for r in unanswerable if r["correct"]]
        answered = [r for r in subset
                    if (r.get("answer") or "").strip() and not r.get("refused")]
        valid_cit = [r for r in subset if r.get("citation_valid") is True]
        valid_answered = [r for r in answered if r.get("citation_valid") is True]
        summary[track] = {
            "questions": len(subset),
            "evidence_hit_rate": round(len(hit) / len(answerable), 4) if answerable else None,
            "answer_accuracy": round(len(correct_ans) / len(answerable), 4) if answerable else None,
            "refusal_accuracy": (round(len(correct_refuse) / len(unanswerable), 4)
                                 if unanswerable else None),
            "overall_accuracy": round(sum(1 for r in subset if r["correct"]) / len(subset), 4),
            "citation_valid_rate": round(len(valid_cit) / len(subset), 4) if subset else None,
            "citation_valid_answered_rate": (round(len(valid_answered) / len(answered), 4)
                                             if answered else None),
            "fallback_count": sum(1 for r in subset if r["fallback"]),
        }
    summary["delta"] = {
        key: (round(summary["B"][key] - summary["A"][key], 4)
              if isinstance(summary["A"].get(key), (int, float))
              and isinstance(summary["B"].get(key), (int, float)) else None)
        for key in ("evidence_hit_rate", "answer_accuracy", "refusal_accuracy",
                    "overall_accuracy", "citation_valid_rate",
                    "citation_valid_answered_rate")
    }
    return summary


def build_cases(rows):
    """按 PPT 的三类案例自动挑样本：有效改善 / 没有改善 / 负面干扰（含拒答失败）。"""
    by_qid = {}
    for row in rows:
        by_qid.setdefault(row["qid"], {})[row["track"]] = row

    improved, unchanged, harmed, refused = [], [], [], []
    for qid, pair in by_qid.items():
        a, b = pair.get("A"), pair.get("B")
        if not a or not b:
            continue
        if b["correct"] and not a["correct"]:
            improved.append((qid, a, b))
        elif a["correct"] and not b["correct"]:
            harmed.append((qid, a, b))
        elif a["correct"] == b["correct"]:
            unchanged.append((qid, a, b))
        if b["refused"] and a["refused"] != b["refused"]:
            refused.append((qid, a, b))

    def render(title, items, note):
        lines = [f"## {title}", "", note, ""]
        if not items:
            lines.append("（本轮没有出现这类案例）\n")
            return lines
        for qid, a, b in items[:3]:
            lines += [
                f"### {qid}　{a['question']}",
                "",
                f"- A：top1 = {a['top1']}，证据命中 = {a['evidence_hit']}，"
                f"判对 = {a['correct']}（{a['reason']}）",
                f"- B：top1 = {b['top1']}，证据命中 = {b['evidence_hit']}，"
                f"知识引用 {b['knowledge_cited']} 条，判对 = {b['correct']}（{b['reason']}）",
                f"- A 引用：{a.get('citations') or '无'}（有效={a.get('citation_valid')}）",
                f"- B 引用：{b.get('citations') or '无'}（有效={b.get('citation_valid')}）",
                f"- A 回答：{a['answer'][:160]}",
                f"- B 回答：{b['answer'][:160]}",
                "",
            ]
        return lines

    lines = ["# 三类案例归因（自动挑选）", ""]
    lines += render("一、有效改善：B 判对而 A 判错", improved,
                    "说明知识命中把正确段落推进了 Top-3，或补上了 A 漏掉的依据。")
    lines += render("二、没有改善：两轨结果相同", unchanged,
                    "常见原因：问题里的实体没有出现在已核验三元组中（映射落空）、"
                    "正确段落本来就在 Top-3、或同义词未对齐。")
    lines += render("三、负面干扰：A 判对而 B 判错", harmed,
                    "说明知识加分把无关段落提到了前面，属于实体歧义或映射过宽。")
    if refused:
        lines += ["## 附：拒答行为差异", ""]
        for qid, a, b in refused[:3]:
            lines.append(f"- {qid}：A 拒答={a['refused']}，B 拒答={b['refused']}"
                         f"（{a['question']}）")
    return "\n".join(lines)


# ============================================================ 11. 入口

def build_parser():
    parser = argparse.ArgumentParser(
        description="实验4 抽取结果辅助的文档问答（RAG）",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="建向量索引")
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--index", type=Path, default=Path("outputs/index"))
    p.add_argument("--embedder", choices=["auto", "bge", "api", "hash"], default="auto")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("ask", help="单题双轨对比")
    p.add_argument("--question", required=True)
    p.add_argument("--index", type=Path, default=Path("outputs/index"))
    p.add_argument("--triples", type=Path, default=Path("data/verified.json"))
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="20 题逐题评测")
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=Path, default=Path("outputs/index"))
    p.add_argument("--triples", type=Path, default=Path("data/verified.json"))
    p.add_argument("--embedder", choices=["auto", "bge", "api", "hash"], default="auto")
    p.add_argument("--retrieval-only", action="store_true",
                   help="只统计检索指标，不调大模型生成回答")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("recheck", help="重判已有评测并检查引用有效性（不调用大模型）")
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--index", type=Path, default=Path("outputs/index"))
    p.add_argument("--triples", type=Path, default=Path("data/verified.json"))
    p.add_argument("--embedder", choices=["auto", "bge", "api", "hash"], default="auto")
    p.set_defaults(func=cmd_recheck)

    return parser


def main(argv=None):
    ensure_stdio_safe()
    load_dotenv()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
