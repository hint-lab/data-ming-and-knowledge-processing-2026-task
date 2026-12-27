# =============================================================================
#  实验四 · 抽取结果辅助的文档问答系统（个人实现）
#  学号 25124404  姓名 徐景文
#
#  这个实验做什么：
#    对同一个问题，让两条链路各从【同一批 10 个候选段落】里挑出 3 段送去大模型答题。
#      · A 链路（普通 RAG）：按向量相似度从高到低取前 3。
#      · B 链路（知识辅助 RAG）：在相同的 10 段里，给"命中实验三已核验三元组"的
#        段落加 0.25 分，重新排序后再取前 3。
#    唯一变量就是"加不加这层知识分"，其余（模型、段落、切分、Prompt、温度）全部锁死。
#
#  本文件把检索后端、双轨重排、指标计算、命令行与网页界面合在一个文件里：
#    python main.py run   --docs ... --facts ... --questions ... --out ...
#    python main.py score --logs ... --questions ... --marks ... --out ...
#    python main.py ask   --docs ... --facts ... --question "..."
#    python main.py ui    --docs ... --facts ...
# =============================================================================
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener


# ---------------------------------------------------------------------------
# 一、受控实验里锁死不变的常量
# ---------------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-m3"          # 嵌入模型：只把文字变成向量，不生成文字
EMBED_DIM = 1024                     # BGE-m3 输出 1024 维密集向量
EMBED_MAX_LEN = 1024                 # 单次编码最大 token 数
POOL_SIZE = 10                       # A/B 共享的候选段落数
CONTEXT_SIZE = 3                     # 最终送入大模型的段落数
FACT_COLS = ("head", "relation", "tail", "doc_id", "para_id", "evidence", "verification")
ALLOWED_REL = frozenset({"治疗", "抑制", "诱发", "突变"})
REFUSAL_LINE = "资料不足，无法回答"   # 无答案题的规定拒答原话，必须一字不差
TRACK_NAMES = ("baseline", "enhanced")
QUESTION_KINDS = ("fact", "cross", "unanswerable")
QUESTION_MIX = dict(zip(QUESTION_KINDS, (12, 4, 4)))
TOKEN_SPLIT = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
CITE_RE = re.compile(r"\[([^\[\]\s]+#[^\[\]\s]+)\]")

# 两条链路共享的答题规范（A/B 用完全相同的一段，不制造第二个变量）
SHARED_RULES = (
    "回答只能依据题目附带的证据段落，不得使用资料之外的知识。\n"
    f"若证据不足以作答，整段回答必须恰为：{REFUSAL_LINE}\n"
    "在相关句子旁标注该段的 citation，格式为 [文档ID#段落ID]。\n"
    "只引用本次给出的段落，不要编造出处或结论。"
)
BASE_PROMPT = (
    "你是课堂资料阅读助手，只依据题目附带的段落作答。请用简洁中文说明资料中的明确结论，"
    "需要时区分明确发现、假设、否定表述与适用条件；遇到跨段问题，先核对不同段落是否确实"
    "在讨论同一对象。保留资料原有的限定范围，不把研究记录延伸成临床建议。"
)


# ---------------------------------------------------------------------------
# 二、三个不可变的数据盒子（建好后不能改，防止 A/B 共用对象时被互相污染）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FactCard:
    """实验三人工核验通过的一条三元组"""
    head: str
    relation: str
    tail: str
    doc_id: str
    para_id: str
    evidence: str
    verification: str

    @property
    def address(self):
        return self.doc_id, self.para_id


@dataclass(frozen=True)
class PassageRow:
    """一个候选段落，把 A/B 两条链路要用到的数字都装在一起"""
    doc_id: str
    para_id: str
    text: str
    similarity: float        # 向量相似度（A 只看这个）
    score: float             # 综合分（B = 相似度 + 知识加分）
    matched: tuple           # 命中的 FactCard 列表
    rank: int                # 当前链路里的名次
    vector_rank: int         # 在 A 链路里的原始名次，用来看"从第几名顶上来"


@dataclass(frozen=True)
class DualResult:
    """一次双轨比较的完整结果"""
    pool: tuple              # 共享的 10 个候选
    plain: tuple             # A 取前 3
    assisted: tuple          # B 取前 3
    entities: tuple          # 问题里命中的已核验实体
    fell_back: bool          # 是否一个都没命中、回退成 A


# ---------------------------------------------------------------------------
# 三、读文件的通用工具
# ---------------------------------------------------------------------------
def read_lines(path):
    """把 jsonl 文件一行行读成字典列表；空行跳过，坏行报出第几行"""
    p = Path(path)
    rows = []
    with p.open(encoding="utf-8-sig") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p} 第 {number} 行不是合法 JSON") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{p} 第 {number} 行不是 JSON 对象")
            rows.append(item)
    return rows


def load_passages(path):
    """读段落文件，做成 {(doc_id, para_id): 原文} 的门牌号字典"""
    corpus = {}
    for number, row in enumerate(read_lines(path), 1):
        for field in ("doc_id", "para_id", "text"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"第 {number} 条段落缺少或非空的 {field}")
        key = (row["doc_id"], row["para_id"])
        if key in corpus:
            raise ValueError(f"第 {number} 条段落门牌重复：{key}")
        corpus[key] = row["text"]
    if not corpus:
        raise ValueError("段落文件为空")
    return corpus


def load_fact_cards(path, corpus):
    """读实验三核验产物并复查，返回 (合格卡片元组, 审计报告)"""
    rows = [] if path is None else _read_fact_file(path)
    cards, seen, rejected = [], set(), Counter()
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(col), str) and row[col].strip() for col in FACT_COLS
        ):
            rejected["malformed_row"] += 1
            continue
        card = FactCard(*(row[col] for col in FACT_COLS))
        if card.verification != "已核验":
            rejected["unverified"] += 1
        elif card.relation not in ALLOWED_REL:
            rejected["unsupported_relation"] += 1
        elif card.address not in corpus:
            rejected["missing_paragraph"] += 1
        elif card.evidence not in corpus[card.address]:
            rejected["evidence_not_in_paragraph"] += 1
        elif card.head not in card.evidence or card.tail not in card.evidence:
            rejected["entities_not_in_evidence"] += 1
        elif card in seen:
            rejected["duplicate"] += 1
        else:
            cards.append(card)
            seen.add(card)
    audit = {
        "total": len(rows),
        "approved": len(cards),
        "rejected": sum(rejected.values()),
        "reasons": dict(rejected),
    }
    return tuple(cards), audit


def _read_fact_file(path):
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        with p.open(encoding="utf-8-sig") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(f"{p} 的 JSON 导出应为数组")
        return data
    if suffix == ".jsonl":
        return read_lines(p)
    if suffix == ".csv":
        with p.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not set(FACT_COLS).issubset(reader.fieldnames or ()):
                raise ValueError(f"{p} 的 CSV 导出缺少必填列")
            return list(reader)
    raise ValueError("核验产物应为 .json、.jsonl 或 .csv")


def norm(text):
    """全角转半角 + 统一大小写"""
    return unicodedata.normalize("NFKC", text).casefold()


def entity_regex(name):
    """把实体名编译成正则，ASCII 实体加边界，防止 EGFR 误配到 EGFR2"""
    clean = norm(name.strip())
    left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", clean) else ""
    right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", clean) else ""
    return re.compile(left + re.escape(clean) + right)


def split_terms(text):
    """离线检索用的切词：英文整词 + 中文单字 + 中文相邻两字"""
    freq = Counter()
    for piece in TOKEN_SPLIT.findall(norm(text)):
        if piece.isascii():
            freq[piece] += 1
        else:
            freq.update(piece)
            freq.update(piece[i:i + 2] for i in range(len(piece) - 1))
    return freq


# ---------------------------------------------------------------------------
# 四、两种检索后端（对外都是 search(question, k) → [(段落下标, 相似度), ...]）
# ---------------------------------------------------------------------------
class LexicalIndex:
    """离线 TF-IDF 余弦检索：不联网、不需要模型，用于练习跑通全流程"""

    name = "offline-tfidf"

    def __init__(self, texts):
        docs = [split_terms(text) for text in texts]
        df = Counter(term for doc in docs for term in doc)
        self._idf = {term: 1 + math.log((1 + len(texts)) / (1 + count)) for term, count in df.items()}
        self._vecs = [self._vector(doc) for doc in docs]

    def _vector(self, freq):
        weighted = {t: (1 + math.log(c)) * self._idf.get(t, 1) for t, c in freq.items()}
        length = math.sqrt(math.fsum(v * v for v in weighted.values()))
        return {t: v / length for t, v in weighted.items()}

    def search(self, question, limit):
        qvec = self._vector(split_terms(question))
        scores = [
            (i, math.fsum(w * doc.get(t, 0) for t, w in qvec.items()))
            for i, doc in enumerate(self._vecs)
        ]
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:limit]

    def close(self):
        pass


class DenseEncoder:
    """BGE-m3 编码器：把文字变成 1024 维向量（Milvus 模式才用）"""

    name = EMBED_MODEL
    dim = EMBED_DIM

    def __init__(self, device):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError("Milvus 模式需要安装 FlagEmbedding 及模型依赖") from exc
        self._model = BGEM3FlagModel(EMBED_MODEL, devices=device, use_fp16=False)
        self.signature = (self.name, self.dim, EMBED_MAX_LEN, version("FlagEmbedding"))

    def encode(self, texts):
        vecs = self._model.encode(
            texts, batch_size=16, max_length=EMBED_MAX_LEN, return_dense=True,
            return_sparse=False, return_colbert_vecs=False,
        )["dense_vecs"].tolist()
        if len(vecs) != len(texts) or any(
            len(v) != self.dim or not all(math.isfinite(x) for x in v) for v in vecs
        ):
            raise RuntimeError(f"BGE-m3 应为每项返回 {self.dim} 维有限数值向量")
        return vecs


class VectorStore:
    """Milvus Lite 本地向量库：FLAT 精确检索 + 余弦相似度"""

    def __init__(self, items, encoder, db_path=None):
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as exc:
            raise RuntimeError("Milvus 模式需要安装 pymilvus 和 milvus-lite") from exc
        self._encoder = encoder
        self.name = encoder.name
        self._client = None
        self._tmp = TemporaryDirectory(prefix="exp04-index-") if db_path is None else None
        try:
            target = Path(self._tmp.name) / "store.db" if db_path is None else Path(db_path).expanduser()
            if target.suffix.lower() != ".db":
                raise ValueError("Milvus Lite 数据库需要本地 .db 路径")
            target.parent.mkdir(parents=True, exist_ok=True)
            self._client = MilvusClient(uri=str(target.resolve()))
            sig = json.dumps([encoder.signature, items], ensure_ascii=False, separators=(",", ":"))
            self._collection = "dual_rank_" + sha256(sig.encode("utf-8")).hexdigest()
            self._count = len(items)

            if not self._client.has_collection(self._collection):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field("id", DataType.INT64, is_primary=True)
                schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=encoder.dim)
                idx = self._client.prepare_index_params()
                idx.add_index("embedding", index_type="FLAT", metric_type="COSINE")
                self._client.create_collection(self._collection, schema=schema, index_params=idx)
            if self._rows() < self._count:
                for start in range(0, self._count, 64):
                    batch = [text for _, text in items[start:start + 64]]
                    vecs = encoder.encode(batch)
                    self._client.upsert(self._collection, [
                        {"id": start + off, "embedding": vec} for off, vec in enumerate(vecs)
                    ])
                self._client.flush(self._collection)
            if self._rows() != self._count:
                raise RuntimeError("本地索引段落数与语料不一致，请换一个数据库路径")
            self._client.load_collection(self._collection)
        except Exception:
            self.close()
            raise

    def _rows(self):
        return int(self._client.get_collection_stats(self._collection)["row_count"])

    def search(self, question, limit):
        hits = self._client.search(
            self._collection, data=self._encoder.encode([question]), anns_field="embedding",
            search_params={"metric_type": "COSINE", "params": {}},
            consistency_level="Strong", limit=min(limit, self._count),
        )[0]
        scores = [(int(hit["id"]), float(hit["distance"])) for hit in hits]
        if len({i for i, _ in scores}) != min(limit, self._count) or any(
            not 0 <= i < self._count or not math.isfinite(s) for i, s in scores
        ):
            raise RuntimeError("Milvus 返回的候选索引或相似度不完整")
        return sorted(scores, key=lambda x: (-x[1], x[0]))

    def close(self):
        try:
            if self._client is not None:
                self._client.close()
                self._client = None
        finally:
            if self._tmp is not None:
                self._tmp.cleanup()
                self._tmp = None


# ---------------------------------------------------------------------------
# 五、双轨检索引擎：核心就一句——共享 Top-10，B 给命中知识的段落加分重排
# ---------------------------------------------------------------------------
class DualRetriever:
    def __init__(self, corpus, fact_path=None, *, engine="offline",
                 db_path=None, bonus=0.25, device="cpu"):
        if not corpus:
            raise ValueError("语料至少需要一段")
        if not math.isfinite(bonus) or bonus < 0:
            raise ValueError("知识加分必须是有限的非负数")
        if engine not in ("offline", "milvus"):
            raise ValueError("检索后端只能用 offline 或 milvus")
        self.engine = engine
        self.bonus = bonus
        self._items = tuple(sorted(corpus.items()))       # 编号固定，保证可复现
        cards, self.fact_audit = load_fact_cards(fact_path, corpus)

        # 建"实体正则"和"段落 → 命中卡片"两张查表
        self._entity_re = {}
        self._cards_at = {}
        for card in cards:
            self._cards_at.setdefault(card.address, []).append(card)
            for name in (card.head, card.tail):
                if name not in self._entity_re:
                    self._entity_re[name] = entity_regex(name)

        if engine == "offline":
            self._index = LexicalIndex([text for _, text in self._items])
        else:
            self._index = VectorStore(self._items, DenseEncoder(device), db_path)
        self.vector_name = self._index.name
        self._closed = False

    def rank_both(self, question):
        """一次检索同时得出 A 的 Top-3 和 B 的 Top-3"""
        if self._closed:
            raise RuntimeError("检索引擎已关闭")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("问题不能为空")
        question = question.strip()

        # ① 共享召回：A/B 完全是同一批 10 段
        order = self._index.search(question, POOL_SIZE)
        qnorm = norm(question)
        # ② 在问题里认出哪些已核验实体被提到了
        hits_entities = {name for name, rx in self._entity_re.items() if rx.search(qnorm)}

        plain_pool, boosted_pool = [], []
        for rank, (idx, sim) in enumerate(order, 1):
            (doc_id, para_id), text = self._items[idx]
            # A：分数就是相似度，没有命中卡片
            base = PassageRow(doc_id, para_id, text, sim, sim, (), rank, rank)
            plain_pool.append(base)
            # B：只认"问题提到实体参与的三元组"，命中则固定加 bonus（不按条数累加）
            matched = tuple(
                card for card in self._cards_at.get((doc_id, para_id), ())
                if card.head in hits_entities or card.tail in hits_entities
            )
            boosted_pool.append(
                replace(base, score=sim + (self.bonus if matched else 0), matched=matched)
            )

        plain = tuple(plain_pool[:CONTEXT_SIZE])
        # ③ 一个都没命中 → 回退成 A，绝不硬加
        fell_back = not (self.bonus and any(row.matched for row in boosted_pool))
        if fell_back:
            assisted = plain
        else:
            reranked = sorted(boosted_pool, key=lambda row: (-row.score, row.vector_rank))
            assisted = tuple(
                replace(row, rank=rank) for rank, row in enumerate(reranked[:CONTEXT_SIZE], 1)
            )
        return DualResult(tuple(boosted_pool), plain, assisted,
                          tuple(sorted(hits_entities)), fell_back)

    def close(self):
        if not self._closed:
            self._closed = True
            self._index.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---------------------------------------------------------------------------
# 六、大模型调用（OpenAI 兼容的 Chat Completions 接口，地址和密钥读环境变量）
# ---------------------------------------------------------------------------
class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise HTTPError(args[0].full_url, 403, "禁止重定向", {}, None)


def call_chat(messages, *, model, temperature=0.0):
    base = os.environ.get("LAB_LLM_BASE_URL", "").strip().rstrip("/")
    url = urlsplit(base)
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise ValueError("请把 LAB_LLM_BASE_URL 设为 HTTPS 地址或本机 HTTP 地址，例如 http://127.0.0.1:8000/v1")
    if not model or not model.strip():
        raise ValueError("请提供模型名称")

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token = os.environ.get("LAB_LLM_API_KEY", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode()
    req = Request(base + "/chat/completions", payload, headers, method="POST")
    try:
        with build_opener(_NoRedirect()).open(req, timeout=90) as resp:
            data = json.load(resp)
    except HTTPError as exc:
        raise RuntimeError(f"模型服务返回 HTTP {exc.code}，请检查地址、权限和模型名") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError("连接模型服务失败或超时") from exc
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise RuntimeError("模型服务未返回有效 JSON") from exc
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("模型响应缺少 choices[0].message.content") from exc
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("模型未返回文本内容")
    return text


# ---------------------------------------------------------------------------
# 七、问题集、评分与指标
# ---------------------------------------------------------------------------
def passage_key(row):
    doc, para = row.get("doc_id"), row.get("para_id")
    if not all(isinstance(x, str) and x.strip() for x in (doc, para)):
        raise ValueError("段落引用需要非空 doc_id 和 para_id")
    return doc, para


def load_questions(rows):
    questions = {}
    for row in rows:
        qid, kind, text, relevant = row.get("id"), row.get("kind"), row.get("question"), row.get("relevant")
        if not isinstance(qid, str) or not qid.strip() or qid in questions:
            raise ValueError("题号必须非空且唯一")
        if kind not in QUESTION_KINDS or not isinstance(text, str) or not text.strip():
            raise ValueError(f"{qid} 的题型或题干无效")
        if not isinstance(relevant, list) or not all(isinstance(x, dict) for x in relevant):
            raise ValueError(f"{qid} 的 relevant 应是段落引用列表")
        keys = {passage_key(x) for x in relevant}
        if len(keys) != len(relevant):
            raise ValueError(f"{qid} 的参考段落重复")
        min_count = 2 if kind == "cross" else 1
        if (kind == "unanswerable" and keys) or (kind != "unanswerable" and len(keys) < min_count):
            raise ValueError(f"{qid} 的参考段落数量与题型不匹配")
        questions[qid] = row
    if not questions:
        raise ValueError("问题集不能为空")
    return questions


def load_marks(rows, questions):
    marks = {}
    for row in rows:
        qid, track, ok = row.get("id"), row.get("track"), row.get("correct")
        if qid not in questions or track not in TRACK_NAMES:
            raise ValueError(f"评分记录未匹配题号或链路：{qid} / {track}")
        if ok is not None and type(ok) is not bool:
            raise ValueError(f"{qid} / {track} 的 correct 只能是 true、false 或 null")
        key = (qid, track)
        if key in marks:
            raise ValueError(f"评分记录重复：{qid} / {track}")
        marks[key] = ok
    return marks


def is_refusal(answer):
    """拒答必须恰好等于规定原话，多一个解释字都不算"""
    return norm(answer).strip() == norm(REFUSAL_LINE)


def fraction(values, total):
    return {
        "value": sum(values) / len(values) if values else None,
        "correct": sum(values),
        "scored": len(values),
        "total": total,
    }


def score_all(logs, questions, marks=None):
    """逐题算 Recall@3，并汇总准确度、正确拒答率；不重跑检索或模型"""
    marks = marks or {}
    if len(logs) != len(questions) or {r["id"] for r in logs} != set(questions):
        raise ValueError("日志与问题集必须一一对应")
    counts = Counter(q["kind"] for q in questions.values())
    summary = {
        "question_counts": {k: counts[k] for k in QUESTION_KINDS},
        "matches_standard_question_mix": all(counts[k] == n for k, n in QUESTION_MIX.items()),
        "tracks": {},
    }
    annotated = []
    for row in logs:
        qid = row["id"]
        q = questions[qid]
        if row["question"] != q["question"] or row["kind"] != q["kind"]:
            raise ValueError(f"{qid} 的题干或题型与冻结日志不一致")
        labels = {passage_key(x) for x in q["relevant"]}
        if labels != {passage_key(x) for x in row["relevant"]}:
            raise ValueError(f"{qid} 的参考段落与冻结日志不一致")
        kind = q["kind"]
        tracks = {}
        for track in TRACK_NAMES:
            res = row["tracks"][track]
            chosen = {passage_key(x) for x in res["evidence"]}
            answer = res.get("answer")
            generated = res.get("answer_status") == "generated" and isinstance(answer, str)
            human = marks.get((qid, track))
            if human is not None and not generated:
                raise ValueError(f"{qid} / {track} 没有模型回答，不能计入人工准确度")
            tracks[track] = {
                **res,
                "relevant_hits": [
                    {"doc_id": d, "para_id": p} for d, p in sorted(labels & chosen)
                ],
                "evidence_recall_at_3": len(labels & chosen) / len(labels) if labels else None,
                "human_correct": human if kind != "unanswerable" else None,
                "correct_refusal": is_refusal(answer) if kind == "unanswerable" and generated else None,
            }
        annotated.append({**row, "tracks": tracks})

    answerable = counts["fact"] + counts["cross"]
    for track in TRACK_NAMES:
        items = [r["tracks"][track] for r in annotated]
        recalls = [x["evidence_recall_at_3"] for x in items if x["evidence_recall_at_3"] is not None]
        graded = [x["human_correct"] for x in items if x["human_correct"] is not None]
        refusals = [x["correct_refusal"] for x in items if x["correct_refusal"] is not None]
        summary["tracks"][track] = {
            "evidence_recall_at_3": {
                "value": sum(recalls) / len(recalls) if recalls else None,
                "scored": len(recalls), "total": answerable,
            },
            "answer_accuracy": fraction(graded, answerable),
            "correct_refusal_rate": fraction(refusals, counts["unanswerable"]),
            "answer_status_counts": dict(Counter(x["answer_status"] for x in items)),
        }
    return annotated, summary


# ---------------------------------------------------------------------------
# 八、逐题跑双轨、打包日志
# ---------------------------------------------------------------------------
def make_catalog(rows):
    sources = {}
    for row in rows:
        key = passage_key(row)
        url = row.get("source_url") or row.get("url")
        if not isinstance(url, str):
            url = None
        if url:
            try:
                parsed = urlsplit(url)
                if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                        or parsed.username or parsed.password):
                    url = None
            except ValueError:
                url = None
        title = row.get("title")
        sources[key] = {
            "title": title.strip() if isinstance(title, str) and title.strip() else key[0],
            "source_url": url,
        }
    return sources


def cite_tag(doc_id, para_id):
    return quote(doc_id, safe="") + "#" + quote(para_id, safe="")


def row_to_log(row, catalog):
    key = (row.doc_id, row.para_id)
    return {
        "doc_id": row.doc_id,
        "para_id": row.para_id,
        "title": catalog.get(key, {}).get("title", row.doc_id),
        "source_url": catalog.get(key, {}).get("source_url"),
        "citation": cite_tag(*key),
        "text": row.text,
        "rank": row.rank,
        "baseline_rank": row.vector_rank,
        "similarity": float(row.similarity),
        "score": float(row.score),
        "hits": [
            {
                "head": c.head, "relation": c.relation, "tail": c.tail,
                "doc_id": c.doc_id, "para_id": c.para_id,
                "evidence": c.evidence, "verification": c.verification,
            }
            for c in row.matched
        ],
    }


def ask_model(question, evidence, prompt, model):
    if not model:
        return {
            "answer_status": "evidence-only", "answer": None, "error": None,
            "citations": [], "invalid_citations": [], "explicit_refusal": None,
        }
    content = json.dumps({
        "question": question,
        "evidence": [{"citation": x["citation"], "text": x["text"]} for x in evidence],
    }, ensure_ascii=False)
    try:
        raw = call_chat(
            [{"role": "system", "content": prompt}, {"role": "user", "content": content}],
            model=model, temperature=0.0,
        )
        if not raw.strip():
            raise ValueError("模型服务返回空回答")
    except (ValueError, RuntimeError, OSError) as exc:
        return {
            "answer_status": "error", "answer": None, "error": str(exc),
            "citations": [], "invalid_citations": [], "explicit_refusal": None,
        }
    cites = list(dict.fromkeys(CITE_RE.findall(raw)))
    allowed = {x["citation"] for x in evidence}
    return {
        "answer_status": "generated",
        "answer": raw,
        "error": None,
        "citations": [c for c in cites if c in allowed],
        "invalid_citations": [c for c in cites if c not in allowed],
        "explicit_refusal": is_refusal(raw),
    }


def question_log(engine, row, catalog, prompt, model):
    """四道断言守住受控实验的公平性，再让 A/B 各自生成回答"""
    result = engine.rank_both(row["question"])
    pool = [row_to_log(x, catalog) for x in result.pool]
    if len(pool) != POOL_SIZE or len({passage_key(x) for x in pool}) != POOL_SIZE:
        raise RuntimeError("共享召回必须产生 10 个不同的候选段落")
    tracks = {
        "baseline": [row_to_log(x, catalog) for x in result.plain],
        "enhanced": [row_to_log(x, catalog) for x in result.assisted],
    }
    plain_keys = [passage_key(x) for x in tracks["baseline"]]
    if plain_keys != [passage_key(x) for x in pool[:CONTEXT_SIZE]]:
        raise RuntimeError("A 链路必须取向量召回的前 3 个段落")
    for ev in tracks.values():
        keys = {passage_key(x) for x in ev}
        if len(ev) != CONTEXT_SIZE or len(keys) != CONTEXT_SIZE or not keys.issubset({passage_key(x) for x in pool}):
            raise RuntimeError("两条链路必须分别从共享候选中截取 3 个不同段落")
    if result.fell_back and plain_keys != [passage_key(x) for x in tracks["enhanced"]]:
        raise RuntimeError("回退时 B 的段落与顺序必须与 A 完全一致")

    out = {}
    for track in TRACK_NAMES:
        out[track] = {
            "evidence": tracks[track],
            **ask_model(row["question"], tracks[track], prompt, model),
        }
    return {
        "id": row["id"],
        "kind": row["kind"],
        "question": row["question"],
        "relevant": row["relevant"],
        "candidates": pool,
        "matched_entities": list(result.entities),
        "fallback": result.fell_back,
        "tracks": out,
        "config": {
            "backend": engine.engine,
            "embedding_model": engine.vector_name,
            "answer_model": model,
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
            "temperature": 0.0,
            "candidate_limit": POOL_SIZE,
            "context_limit": CONTEXT_SIZE,
        },
    }


def build_engine(args):
    corpus = load_passages(args.docs)
    if len(corpus) < POOL_SIZE:
        raise ValueError("受控比较至少需要 10 个不同段落")
    catalog = make_catalog(read_lines(args.docs))
    engine = DualRetriever(
        corpus, args.facts, engine=args.engine, db_path=args.db,
        bonus=args.bonus, device=args.device,
    )
    return engine, catalog


def load_prompt(path):
    text = (BASE_PROMPT if path is None else Path(path).read_text(encoding="utf-8").strip())
    if not text.strip():
        raise ValueError("提示词不能为空")
    return text.strip() + "\n\n" + SHARED_RULES


def save_outputs(directory, logs, metrics):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "logs.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in logs), encoding="utf-8"
    )
    (directory / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 九、命令行入口
# ---------------------------------------------------------------------------
def add_common_args(parser):
    parser.add_argument("--docs", type=Path, required=True, help="段落 jsonl（与实验三同一批）")
    parser.add_argument("--facts", type=Path, help="实验三核验三元组 json/jsonl/csv，可省略以观察回退")
    parser.add_argument("--engine", choices=("offline", "milvus"), default="offline")
    parser.add_argument("--db", type=Path, help="Milvus Lite 本地 .db 路径")
    parser.add_argument("--bonus", type=float, default=0.25, help="命中已核验三元组的加分")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", help="回答模型名；省略则只演示检索")
    parser.add_argument("--prompt", type=Path, help="可选：自定义答题提示词")


def cmd_run(args):
    questions = load_questions(read_lines(args.questions))
    marks = load_marks(read_lines(args.marks), questions) if args.marks else {}
    prompt = load_prompt(args.prompt)
    engine, catalog = build_engine(args)
    try:
        logs = [question_log(engine, row, catalog, prompt, args.model) for row in questions.values()]
        scored, metrics = score_all(logs, questions, marks)
        metrics["evidence_report"] = engine.fact_audit
    finally:
        engine.close()
    save_outputs(args.out, scored, metrics)
    return metrics


def cmd_score(args):
    questions = load_questions(read_lines(args.questions))
    marks = load_marks(read_lines(args.marks), questions) if args.marks else {}
    scored, metrics = score_all(read_lines(args.logs), questions, marks)
    save_outputs(args.out, scored, metrics)
    return metrics


def cmd_ask(args):
    engine, catalog = build_engine(args)
    prompt = load_prompt(args.prompt)
    try:
        row = {"id": "interactive", "kind": "unlabelled", "question": args.question, "relevant": []}
        record = question_log(engine, row, catalog, prompt, args.model)
    finally:
        engine.close()
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return None


def cmd_ui(args):
    import streamlit as st
    st.set_page_config(page_title="知识辅助文档问答", layout="wide")
    st.title("抽取结果辅助的文档问答系统")
    st.caption("A/B 共享 Top-10 候选，各取 Top-3 送入同一个回答模型与提示词。")
    with st.form("q"):
        question = st.text_area("输入一个问题")
        go = st.form_submit_button("双轨比较", type="primary")
    if go:
        if not question.strip():
            st.error("请输入问题")
        else:
            with st.spinner("检索并比较两路排序…"):
                engine, catalog = build_engine(args)
                prompt = load_prompt(args.prompt)
                try:
                    row = {"id": "interactive", "kind": "unlabelled", "question": question.strip(), "relevant": []}
                    st.session_state["record"] = question_log(engine, row, catalog, prompt, args.model)
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
                finally:
                    engine.close()
    rec = st.session_state.get("record")
    if not rec:
        return
    if rec["fallback"]:
        st.caption("没有命中已核验知识，B 已回退到 A 的排序。")
    if rec["matched_entities"]:
        st.text("问题命中实体：" + "、".join(rec["matched_entities"]))

    def table(items):
        return [
            {
                "名次": x["rank"], "原向量名次": x["baseline_rank"],
                "段落": x["citation"], "相似度": round(x["similarity"], 4),
                "综合分": round(x["score"], 4), "命中三元组数": len(x["hits"]),
            }
            for x in items
        ]

    with st.expander("共享的 10 个候选段落"):
        st.dataframe(table(rec["candidates"]), hide_index=True)
    for col, track, label in zip(st.columns(2), TRACK_NAMES, ("A 普通 RAG", "B 知识辅助 RAG"), strict=True):
        with col:
            st.subheader(label)
            items = rec["tracks"][track]["evidence"]
            st.dataframe(table(items), hide_index=True)
            res = rec["tracks"][track]
            if res["answer_status"] == "generated":
                st.text(res["answer"])
            else:
                st.info("本次只运行检索，未生成模型回答。")
            for item in items:
                with st.expander(f'{item["rank"]}. {item["citation"]}'):
                    st.text(item["text"])
                    for c in item["hits"]:
                        st.text(f'{c["head"]} → {c["relation"]} → {c["tail"]}')
                        st.text(c["evidence"])
    st.download_button("下载本题 JSON 日志", data=json.dumps(rec, ensure_ascii=False, indent=2),
                       file_name="rag-question.json", mime="application/json")
    return None


def main():
    parser = argparse.ArgumentParser(description="实验四：知识辅助的文档问答双轨对照")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="跑完整双轨并输出逐题日志与指标")
    add_common_args(p_run)
    p_run.add_argument("--questions", type=Path, required=True)
    p_run.add_argument("--marks", type=Path)
    p_run.add_argument("--out", type=Path, default=Path("results"))
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="基于冻结日志重新汇总指标")
    p_score.add_argument("--logs", type=Path, required=True)
    p_score.add_argument("--questions", type=Path, required=True)
    p_score.add_argument("--marks", type=Path)
    p_score.add_argument("--out", type=Path, default=Path("results"))
    p_score.set_defaults(func=cmd_score)

    p_ask = sub.add_parser("ask", help="单题双轨比较")
    add_common_args(p_ask)
    p_ask.add_argument("--question", required=True)
    p_ask.set_defaults(func=cmd_ask)

    p_ui = sub.add_parser("ui", help="启动 Streamlit 双轨网页界面")
    add_common_args(p_ui)
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    try:
        metrics = args.func(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if metrics is not None:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        if not metrics["matches_standard_question_mix"]:
            print("当前问题集仅用于演示；正式数据应含 12 事实 + 4 跨段 + 4 拒答。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
