#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 3：医学文档实体与关系抽取（Prompt A / B 受控对比）。

课程：数据挖掘与知识处理 · 实验 03（第 12—13 周）

本文件是整个实验的"核心代码"，只用 Python 标准库即可运行，不依赖 requests / pandas，
方便在任意机器上复现。六个子命令对应 PPT 里的四步工作流：

    fetch     从 PubMed 抓取公开摘要，生成 data/docs.jsonl（数据来源可追溯）
    extract   解析文档 + Schema → 运行 Prompt A 或 B → 校验证据 → 导出 CSV/JSON
    evaluate  与人工黄金集对比，算实体/关系 P/R/F1、非法关系比例、无证据记录数
    compare   A / B 两版提示词的受控对比表（唯一变量＝证据约束）
    finalize  人工核验后，导出可直接交给实验 4 的高质量三元组
    practice  关系判别短练习（10 分钟 5 题，衔接实验 2 的分类思维）

设计要点（也是报告里要讲清的地方）：
1. **受控变量**：A 与 B 的任务描述、Schema、Few-shot 例句、全部硬性要求完全相同，
   唯一差别是 B 额外要求每条三元组附"逐字出现的原句"作为 evidence，且找不到原句就放弃输出。
   连"否定/条件/推测不得改写为确定关系"这一条也是两版共有的，否则对比就不干净了。
2. **两级判定**：schema_ok（关系名、实体类型、类型组合、实体是否出现在原文）
   与 grounded（证据能否在原文逐字定位）分开打分。
   这样 A 版（本来就不输出 evidence）不会因为"没有证据字段"被直接判 0 分，
   两版才能在同一把尺子上比较；证据能力另外单独统计。
3. **可溯源**：evidence 会换算成原文中的字符区间 [evidence_start, evidence_end)，
   现场被抽到时可以直接按区间在原文里圈出原句，30 秒内可查证。

用法示例：
    python main.py fetch --out data/docs.jsonl
    python main.py extract --docs data/docs.jsonl --prompt A --out outputs/prompt_a
    python main.py extract --docs data/docs.jsonl --prompt B --out outputs/prompt_b
    python main.py evaluate --pred outputs/prompt_b/triples.csv --gold data/gold_triples.csv
    python main.py compare --a outputs/prompt_a/triples.csv --b outputs/prompt_b/triples.csv \
                           --gold data/gold_triples.csv --out outputs/comparison
    python main.py finalize --pred outputs/prompt_b/triples.csv --out outputs/final
    python main.py practice --show

没有大模型 key 时，用 --backend rule 跑规则基线（Route A 的最小实现），先验证整条流水线。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ============================================================ 1. Schema 定义
# 实体类型与关系类型全部受控；PPT 要求"关系名必须来自列表，禁止自造"。
ENTITY_TYPES = {
    "Disease": "疾病",
    "Drug": "药物",
    "Gene": "基因",
    "GeneMutation": "基因突变",
}

RELATIONS = {
    "treats": "治疗",
    "inhibits": "抑制",
    "induces": "诱发",
    "mutates": "突变",
}

# 每种关系允许的 (头实体类型, 尾实体类型)。
# 超出这张表就记为 illegal_type_pair —— 这是实验 2"标签映射"思路在抽取任务上的延伸。
REL_SCHEMA = {
    "treats": {("Drug", "Disease")},
    "inhibits": {("Drug", "Gene"), ("Drug", "GeneMutation")},
    "induces": {("GeneMutation", "Disease"), ("Drug", "Disease")},
    "mutates": {("Gene", "GeneMutation")},
}

# 只容忍大小写与单复数这类纯表面差异；语义不同的新关系名（如 targets、mechanism）
# 一律记为 illegal_relation，用来度量"Schema 漂移"。
REL_SYNONYMS = {
    "treat": "treats",
    "inhibit": "inhibits",
    "induce": "induces",
    "mutate": "mutates",
}

# 输出字段。PPT 明确要求 head、relation、tail、doc_id、para_id、evidence、verification，
# 其余字段是为了评测与答辩抽查额外加的。
FIELDS = [
    "triple_id",
    "head", "head_type", "relation", "tail", "tail_type",
    "doc_id", "para_id",
    "evidence", "evidence_start", "evidence_end",
    "schema_ok", "grounded", "evidence_has_entities",
    "verification", "review_status",
]

# 失败状态码 → 中文说明（报告里直接用这张表）
STATUS_DESC = {
    "verified": "通过 Schema 校验且证据可在原文逐字定位",
    "illegal_relation": "关系名不在 Schema 内（Schema 漂移）",
    "illegal_entity_type": "实体类型不在 Schema 内",
    "illegal_type_pair": "实体类型组合不被该关系允许",
    "missing_entity": "头或尾实体为空",
    "entity_not_in_text": "实体未在原文出现（幻觉实体）",
    "no_evidence": "未提供 evidence 字段（Prompt A 的预期行为）",
    "evidence_not_found": "evidence 无法在原文逐字定位（改写或编造）",
}


# ============================================================ 2. 文本规范化
# 证据核验要求"逐字出现"，但真实摘要里全角/半角、弯引号、各种破折号、连续空格
# 都会造成假阴性，所以先做一层字符级归一化再比对，并保留"归一化下标 → 原文下标"的映射，
# 这样算出来的 evidence_start / evidence_end 仍然指向原始字符串。

_DASH_MAP = {c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"}
_QUOTE_MAP = dict(zip("\u2018\u2019\u201b\u2032", ["'"] * 4))
_QUOTE_MAP.update(dict(zip("\u201c\u201d\u201f\u2033", ['"'] * 4)))
_SPACE_MAP = {c: " " for c in "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
                                 "\u2007\u2008\u2009\u200a\u202f\u205f\u3000"}
_ZERO_WIDTH = set("\u200b\u200c\u200d\ufeff\u2060")


def clean_chars(text: str) -> str:
    """统一破折号／引号／空白，去掉零宽字符。只影响比对，不改变语义。"""
    out = []
    for ch in text:
        if ch in _DASH_MAP:
            out.append(_DASH_MAP[ch])
        elif ch in _QUOTE_MAP:
            out.append(_QUOTE_MAP[ch])
        elif ch in _SPACE_MAP:
            out.append(" ")
        elif ch in _ZERO_WIDTH:
            continue
        else:
            out.append(ch)
    return "".join(out)


def normalize_with_map(text: str):
    """返回 (归一化文本, 下标映射)。归一化＝小写 + 连续空白压成一个空格 + 去首尾空格。"""
    text = clean_chars(str(text or ""))
    chars, index_map = [], []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not chars or prev_space:
                prev_space = True
                continue
            chars.append(" ")
            index_map.append(i)
            prev_space = True
        else:
            chars.append(ch.lower())
            index_map.append(i)
            prev_space = False
    while chars and chars[-1] == " ":
        chars.pop()
        index_map.pop()
    return "".join(chars), index_map


def norm(text: str) -> str:
    """比对用的紧凑形式：连字符也摊平成空格，避免 non-small-cell / non-small cell 判为不同。"""
    s, _ = normalize_with_map(text)
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" .,;:!?()[]{}\"'")


def find_span(paragraph: str, evidence: str):
    """在原文中定位证据原句，返回 (start, end) 或 None。"""
    para_norm, index_map = normalize_with_map(paragraph)
    ev_norm, _ = normalize_with_map(evidence)
    if not ev_norm or not index_map:
        return None
    pos = para_norm.find(ev_norm)
    if pos < 0:
        return None
    start = index_map[pos]
    end = index_map[pos + len(ev_norm) - 1] + 1
    return start, end


# ============================================================ 3. 文档读取

def load_docs(path: Path):
    """读取 jsonl，每行一篇文档：doc_id / title / paragraphs[]。"""
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                docs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no} 不是合法 JSON：{exc}")
    if not docs:
        raise SystemExit(f"{path} 里没有任何文档")
    return docs


def iter_paragraphs(docs, limit=None):
    """展开成 (doc_id, para_id, text)。para_id 从 0 开始，PPT 要求的"段落号"就是它。"""
    items = []
    for doc in docs:
        doc_id = doc.get("doc_id") or doc.get("pmid") or "unknown"
        for para_id, para in enumerate(doc.get("paragraphs") or []):
            text = str(para or "").strip()
            if not text:
                continue  # 空段落不送进模型，省调用也避免污染统计
            items.append((doc_id, para_id, text))
            if limit and len(items) >= limit:
                return items
    return items


# ============================================================ 4. PubMed 抓取
# 数据来源必须可追溯：每篇文档都保留 PMID、期刊、年份，报告里可以直接给出链接。

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_QUERIES = [
    "osimertinib[Title/Abstract] AND EGFR[Title/Abstract] AND NSCLC[Title/Abstract]",
    "T790M[Title/Abstract] AND EGFR[Title/Abstract]",
    "gefitinib[Title/Abstract] AND EGFR[Title/Abstract]",
    "metformin[Title/Abstract] AND type 2 diabetes[Title/Abstract]",
]


def http_get(url: str, timeout: int = 45, retries: int = 4) -> str:
    """带重试的 GET。用标准库，避免额外依赖。"""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "dsh-lab3/1.0 (course assignment)"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1) + random.random())
    raise RuntimeError(f"请求失败：{url}\n{last}")


def esearch(term: str, retmax: int = 8) -> list:
    url = f"{EUTILS}/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": term, "retmode": "json",
         "retmax": retmax, "sort": "relevance"}
    )
    data = json.loads(http_get(url))
    return data.get("esearchresult", {}).get("idlist", [])


def efetch_xml(pmids) -> str:
    url = f"{EUTILS}/efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    )
    return http_get(url, timeout=60)


def _text_of(elem) -> str:
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip() if elem is not None else ""


def parse_pubmed_xml(xml_text: str, min_chars: int = 300):
    """解析 PubMed XML，按摘要小节切段（BACKGROUND / METHODS / RESULTS / CONCLUSIONS）。"""
    root = ET.fromstring(xml_text)
    docs, skipped = [], []
    for art in root.iter("PubmedArticle"):
        pmid = _text_of(art.find(".//PMID")) or "0"
        title = _text_of(art.find(".//ArticleTitle"))
        journal = (_text_of(art.find(".//Journal/ISOAbbreviation"))
                   or _text_of(art.find(".//Journal/Title")))
        year = _text_of(art.find(".//JournalIssue/PubDate/Year")) or _text_of(
            art.find(".//JournalIssue/PubDate/MedlineDate"))

        paragraphs, labels = [], []
        for at in art.findall(".//Abstract/AbstractText"):
            body = _text_of(at)
            if not body:
                continue
            label = (at.get("Label") or "ABSTRACT").strip().upper()
            paragraphs.append(body)
            labels.append(label)

        total = sum(len(p) for p in paragraphs)
        if not paragraphs or total < min_chars:
            skipped.append({"pmid": pmid, "reason": "abstract_too_short", "chars": total})
            continue

        docs.append({
            "doc_id": f"PMID{pmid}",
            "pmid": pmid,
            "title": title,
            "journal": journal,
            "year": year,
            "source": "PubMed",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "section_labels": labels,
            "paragraphs": paragraphs,
        })
    return docs, skipped


def cmd_fetch(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    queries = args.query or DEFAULT_QUERIES
    per_query = max(2, args.retmax // max(1, len(queries)))
    pmids, picked = [], []
    for q in queries:
        ids = esearch(q, per_query)
        picked.append({"query": q, "pmids": ids})
        pmids.extend(ids)
        time.sleep(0.4)  # 遵守 NCBI 建议的请求节奏

    # 去重但保持顺序
    seen, uniq = set(), []
    for p in pmids:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    docs, skipped = [], []
    for i in range(0, len(uniq), 20):
        chunk = uniq[i:i + 20]
        parsed, skip = parse_pubmed_xml(efetch_xml(chunk), min_chars=args.min_chars)
        docs.extend(parsed)
        skipped.extend(skip)
        time.sleep(0.4)

    if args.per_doc and args.per_doc < len(docs):
        docs = docs[: args.per_doc]

    with open(out, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    manifest = {
        "source": "PubMed E-utilities",
        "retrieved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "queries": picked,
        "requested": len(pmids),
        "kept": len(docs),
        "skipped": skipped,
        "doc_ids": [d["doc_id"] for d in docs],
        "paragraphs": sum(len(d["paragraphs"]) for d in docs),
    }
    (out.parent / "pubmed_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已抓取 {len(docs)} 篇摘要、{manifest['paragraphs']} 个段落 → {out}")
    for d in docs:
        print(f"  {d['doc_id']:<14} {d['year']:<5} {d['journal'][:28]:<28} "
              f"{len(d['paragraphs'])} 段  {d['title'][:60]}")


# ============================================================ 5. 两版提示词
# 受控设计的核心：A 与 B 共用一个"骨架"，B 只在骨架后面追加证据约束。
# 这样两版的差别严格等于"是否要求原文证据"。

SCHEMA_BLOCK = """【实体类型】
- Drug 药物：具体药物名，例如 osimertinib、gefitinib、metformin
- Disease 疾病：疾病名，例如 non-small cell lung cancer、type 2 diabetes
- Gene 基因：基因符号，例如 EGFR、KRAS、MET
- GeneMutation 基因突变：具体突变，例如 T790M、C797S、L858R、exon 19 deletion

【关系类型（括号内为允许的实体类型组合，必须成对匹配）】
- treats 治疗：(Drug → Disease)
- inhibits 抑制：(Drug → Gene) 或 (Drug → GeneMutation)
- induces 诱发：(GeneMutation → Disease) 或 (Drug → Disease)
- mutates 突变：(Gene → GeneMutation)"""

# Few-shot 例句是手写的，刻意不与测试语料重合，避免把答案直接泄漏给模型。
FEWSHOT = [
    {
        "paragraph": "In the phase 3 trial, osimertinib significantly prolonged "
                     "progression-free survival compared with placebo in patients with "
                     "unresectable stage III EGFR-mutated non-small cell lung cancer.",
        "triples": [
            {"head": "osimertinib", "head_type": "Drug", "relation": "treats",
             "tail": "non-small cell lung cancer", "tail_type": "Disease",
             "evidence": "osimertinib significantly prolonged progression-free survival "
                         "compared with placebo in patients with unresectable stage III "
                         "EGFR-mutated non-small cell lung cancer."},
        ],
    },
    {
        "paragraph": "Acquired T790M mutation in EGFR confers resistance to first-generation "
                     "inhibitors, whereas third-generation inhibitors such as osimertinib "
                     "inhibit T790M-mutant EGFR.",
        "triples": [
            {"head": "EGFR", "head_type": "Gene", "relation": "mutates",
             "tail": "T790M", "tail_type": "GeneMutation",
             "evidence": "Acquired T790M mutation in EGFR confers resistance to "
                         "first-generation inhibitors, whereas third-generation inhibitors "
                         "such as osimertinib inhibit T790M-mutant EGFR."},
            {"head": "osimertinib", "head_type": "Drug", "relation": "inhibits",
             "tail": "T790M", "tail_type": "GeneMutation",
             "evidence": "Acquired T790M mutation in EGFR confers resistance to "
                         "first-generation inhibitors, whereas third-generation inhibitors "
                         "such as osimertinib inhibit T790M-mutant EGFR."},
        ],
    },
    {
        # 反例：教模型"原文没说的不要补"，两版提示词都会看到这个反例，保证受控。
        "paragraph": "The study did not confirm that erlotinib induces EGFR mutation in "
                     "these patients.",
        "triples": [],
    },
]

RULES_A = """【硬性要求】
1. 只输出一个 JSON 数组，不要输出任何解释、标题或 Markdown 代码块。
2. relation 只能取 treats / inhibits / induces / mutates 之一，禁止自造关系名（例如 targets、mechanism）。
3. head、tail 必须是段落中逐字出现的英文实体字符串，保持原文大小写与写法。
4. 只抽取段落明确陈述的关系；不要用医学常识补全原文没有写的结论。
5. 原文中的否定、条件、推测与假设（did not、failed to、may、might、suggest、in mice 等）不得改写为确定关系。
6. 段落中没有符合 Schema 的关系时，输出 []。"""

RULES_B_EXTRA = """
【证据要求（本版本必须遵守）】
7. 每条三元组必须额外包含 evidence 字段，其值必须是段落中**逐字出现**的一个原句（保留原标点）。
8. evidence 必须直接支持这条关系，并且同时包含 head 与 tail 的字面内容；找不到这样的原句，就放弃这条三元组。"""

FORMAT_A = """[{"head": "药物或基因名", "head_type": "Drug", "relation": "treats", \
"tail": "疾病名", "tail_type": "Disease"}]"""

FORMAT_B = """[{"head": "药物或基因名", "head_type": "Drug", "relation": "treats", \
"tail": "疾病名", "tail_type": "Disease", "evidence": "段落中逐字出现的原句"}]"""


def build_prompt(version: str, paragraph: str) -> str:
    """version 只影响证据约束这一段，其余部分逐字相同。"""
    version = (version or "A").upper()

    def render_examples(with_evidence: bool) -> str:
        blocks = []
        for i, ex in enumerate(FEWSHOT, 1):
            triples = []
            for t in ex["triples"]:
                item = {k: t[k] for k in ("head", "head_type", "relation", "tail", "tail_type")}
                if with_evidence:
                    item["evidence"] = t["evidence"]
                triples.append(item)
            body = json.dumps(triples, ensure_ascii=False)
            blocks.append(f"示例 {i}\n段落：{ex['paragraph']}\n输出：{body}")
        return "\n\n".join(blocks)

    parts = [
        "你是医学文献信息抽取助手。请从下面的英文摘要段落中抽取实体关系三元组。\n",
        SCHEMA_BLOCK, "\n",
        RULES_A,
    ]
    if version == "B":
        parts.append(RULES_B_EXTRA)
    parts += [
        "\n【输出格式（JSON 数组）】\n",
        FORMAT_B if version == "B" else FORMAT_A,
        "\n\n【示例】\n",
        render_examples(with_evidence=(version == "B")),
        "\n\n【待抽取段落】\n",
        paragraph,
        "\n\n只输出 JSON 数组：",
    ]
    return "".join(parts)


# ============================================================ 6. 大模型调用
# 只支持 OpenAI 兼容的 /chat/completions，因为 DeepSeek、通义、Kimi、Ollama
# 都提供这个接口，学生换供应商时只要改环境变量。

def load_dotenv(path=None):
    """极简 .env 读取：每行 KEY=VALUE，忽略注释与空行；已存在的环境变量优先。

    这样 key 可以放在项目根目录的 .env 里，既不用写进代码，也不必每次在命令行里 set。
    .env 不要提交到仓库（提交清单里只有 main.py 与 reflection.md）。
    """
    candidates = [Path(path)] if path else [
        Path(".env"), Path(__file__).resolve().parent / ".env"
    ]
    loaded = None
    for candidate in candidates:
        if not candidate or not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        loaded = candidate
    return loaded


def llm_env():
    return {
        "base_url": os.environ.get("LLM_BASE_URL", "").rstrip("/"),
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
    }


def _default_session_id():
    """OpenCode Go 要求客户端带一个稳定的会话 ID（x-opencode-session），
    用于请求路由与 prompt 缓存优化。这里按工作目录派生，
    保证同一台机器上多次运行拿到同一个 ID（缓存命中率更高）。
    其他 OpenAI 兼容服务收到这个头会直接忽略，没有副作用。
    """
    seed = f"{os.getcwd()}|lab3-ner"
    return "lab3-" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]


class LLMClient:
    """带磁盘缓存、重试与线程锁的极简客户端。

    缓存的意义：受控对比要把 A/B 各跑一遍，调参时也会反复跑；
    命中缓存就不再花钱，也保证"同一输入得到同一结果"，实验可复现。
    """

    def __init__(self, base_url, api_key, model, temperature=0.0,
                 timeout=90, retries=4, cache_path=None, use_cache=True):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.retries = retries
        self.user_agent = os.environ.get("LLM_USER_AGENT", "lab3-ner-extractor/1.0")
        self.session_id = os.environ.get("LLM_SESSION_ID") or _default_session_id()
        self.cache_path = Path(cache_path) if cache_path else None
        self.use_cache = use_cache
        self._lock = threading.Lock()
        self.cache = {}
        self.cache_hits = 0
        self._new_entries = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        if self.use_cache and self.cache_path and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.cache = {}

    # -------------------------------------------------- 缓存
    def _key(self, prompt: str) -> str:
        raw = f"{self.base_url}|{self.model}|{self.temperature}|{prompt}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def save_cache(self):
        if not (self.use_cache and self.cache_path):
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        # 整个写入过程持锁：并发落盘时不会出现两个线程同时写同一文件导致内容损坏
        with self._lock:
            snapshot = dict(self.cache)
            self.cache_path.write_text(
                json.dumps(snapshot, ensure_ascii=False), encoding="utf-8"
            )

    # -------------------------------------------------- 调用
    def chat(self, prompt: str) -> str:
        key = self._key(prompt)
        if self.use_cache:
            with self._lock:
                hit = self.cache.get(key)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                return hit

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"

        last_error = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                        # 下面两个头是 OpenCode Go 的要求：自己的 UA + 稳定会话 ID。
                        # 其他 OpenAI 兼容服务会忽略它们。
                        "User-Agent": self.user_agent,
                        "x-opencode-session": self.session_id,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", "replace"))
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                with self._lock:
                    self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    self.usage["calls"] += 1
                    if self.use_cache:
                        self.cache[key] = content
                        self._new_entries += 1
                    need_flush = self._new_entries >= 8
                if need_flush:
                    # 每 8 条落一次盘：中途被打断也不用重花已完成的调用
                    self._new_entries = 0
                    self.save_cache()
                return content
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:300]
                except Exception:  # noqa: BLE001
                    pass
                last_error = f"HTTP {exc.code} {detail}"
                if exc.code in (401, 403):
                    raise RuntimeError(
                        f"鉴权失败（HTTP {exc.code}）：{detail}\n"
                        "401 = key 无效或没填对；403 = 该 key 未被订阅覆盖，"
                        "或这个模型需要先在控制台开启对应区域/权限。"
                    )
                if exc.code in (400, 404):
                    raise RuntimeError(
                        f"请求被拒绝（HTTP {exc.code}）：{detail}\n"
                        "400 常见于模型 ID 拼错或该模型不支持 chat/completions；"
                        "404 常见于 base_url 少了或多了 /v1。"
                    )
                time.sleep(2 ** attempt + random.random())
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(2 ** attempt + random.random())

        raise RuntimeError(f"重试 {self.retries} 次仍失败：{last_error}")


def extract_json_array(text: str) -> list:
    """从模型输出里抠出 JSON 数组。

    真实模型经常带 ```json 围栏、前后加解释、末尾多逗号，甚至返回 {"triples": [...]}。
    这里做四层兜底：去围栏 → 括号配平切片 → 修尾逗号 → 正则抢救单个对象。
    """

    def strip_fences(s: str) -> str:
        s = s.strip()
        s = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        return s.strip()

    def balanced(s: str, open_ch="{", close_ch="}"):
        start = s.find(open_ch)
        if start < 0:
            return None
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        return s[start:i + 1]
        return None

    def coerce(obj):
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for value in obj.values():
                if isinstance(value, list):
                    return [x for x in value if isinstance(x, dict)]
            return [obj]
        return []

    cleaned = strip_fences(text)
    for candidate in [cleaned, balanced(cleaned, "[", "]"), balanced(cleaned, "{", "}")]:
        if not candidate:
            continue
        for attempt in (candidate, re.sub(r",\s*([\]}])", r"\1", candidate)):
            try:
                return coerce(json.loads(attempt))
            except json.JSONDecodeError:
                continue

    # 最后一招：逐个抢救顶层对象
    salvaged = []
    for match in re.finditer(r"\{[^{}]*\}", cleaned):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                salvaged.append(obj)
        except json.JSONDecodeError:
            continue
    return salvaged


# ============================================================ 7. 校验与证据定位

def resolve_relation(raw: str) -> str:
    rel = str(raw or "").strip().lower()
    return REL_SYNONYMS.get(rel, rel)


def assess(triple: dict, paragraph: str):
    """对一条三元组做两级判定，返回 (summary, status)。

    schema_ok：关系名合法 + 实体类型合法 + 类型组合合法 + 实体非空且确实出现在原文
    grounded ：evidence 非空且能在原文逐字定位
    verification：只有两者都成立才是 verified，否则给出第一个失败原因。
    """
    rel = resolve_relation(triple.get("relation"))
    head = str(triple.get("head", "") or "").strip()
    tail = str(triple.get("tail", "") or "").strip()
    head_type = str(triple.get("head_type", "") or "").strip()
    tail_type = str(triple.get("tail_type", "") or "").strip()
    evidence = str(triple.get("evidence", "") or "").strip()

    status = "verified"
    para_norm = norm(paragraph)

    if rel not in RELATIONS:
        status = "illegal_relation"
    elif head_type not in ENTITY_TYPES or tail_type not in ENTITY_TYPES:
        status = "illegal_entity_type"
    elif (head_type, tail_type) not in REL_SCHEMA[rel]:
        status = "illegal_type_pair"
    elif not head or not tail:
        status = "missing_entity"
    elif norm(head) not in para_norm or norm(tail) not in para_norm:
        # 实体必须是原文里真实出现的字符串，防止模型"凭记忆写实体"
        status = "entity_not_in_text"

    schema_ok = status not in {
        "illegal_relation", "illegal_entity_type", "illegal_type_pair",
        "missing_entity", "entity_not_in_text",
    }

    span = find_span(paragraph, evidence) if evidence else None
    grounded = span is not None
    has_entities = False
    if span is not None:
        ev_norm = norm(evidence)
        has_entities = norm(head) in ev_norm and norm(tail) in ev_norm

    if status == "verified":
        if not evidence:
            status = "no_evidence"
        elif span is None:
            status = "evidence_not_found"

    summary = {
        "head": head,
        "head_type": head_type,
        "relation": rel,
        "tail": tail,
        "tail_type": tail_type,
        "evidence": evidence,
        "evidence_start": span[0] if span else "",
        "evidence_end": span[1] if span else "",
        "schema_ok": schema_ok,
        "grounded": grounded,
        "evidence_has_entities": has_entities,
        "verification": status,
        "review_status": "待核验" if status == "verified" else "自动剔除",
    }
    return summary, status


# ============================================================ 8. 规则基线（无 key 也能跑）
# 这不是实验的主角，只是 Route A（传统判别式）的最小实现：
# 用词典 + 依存模式抽实体对，再用关键词判定关系。
# 有 API key 时请用 --backend llm，报告的正式结果以 llm 为准。

DRUG_TERMS = [
    "osimertinib", "gefitinib", "erlotinib", "afatinib", "dacomitinib", "lazertinib",
    "metformin", "cetuximab", "amivantamab", "sotorasib", "pembrolizumab", "placebo",
    "chemotherapy", "aspirin", "sulfonylurea", "insulin",
]
DISEASE_TERMS = [
    "non-small cell lung cancer", "non-small-cell lung cancer", "NSCLC", "lung cancer",
    "type 2 diabetes", "diabetes mellitus", "type 2 diabetes mellitus", "diabetes",
    "hepatocellular carcinoma", "colorectal cancer", "breast cancer", "tumor", "cancer",
    "chronic myeloid leukemia", "glioblastoma", "metastatic NSCLC", "advanced NSCLC",
]
GENE_TERMS = ["EGFR", "KRAS", "ALK", "ROS1", "MET", "HER2", "ERBB2", "TP53", "BRAF",
              "PIK3CA", "RET", "NRAS"]
MUTATION_RE = re.compile(
    r"\b(T790M|C797S|L858R|L861Q|G719X|G719S|S768I|V600E|Ex19del|exon 19 deletion"
    r"|exon 20 insertion|T790M/C797S|L858R/T790M|L858R/T790M/C797S)\b", re.I)

_ABBREV = ("vs", "e.g", "i.e", "et al", "no", "fig", "ref", "approx", "ca",
           "dr", "prof", "mr", "mrs", "st", "inc", "co", "al", "resp")


def split_sentences(text: str) -> list:
    """按句末标点切句，并把 vs. / e.g. / et al. 这类缩写造成的误切合回去。"""
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    merged = []
    for piece in pieces:
        if merged:
            prev = merged[-1].rstrip()
            tail = prev.rsplit(" ", 1)[-1].lower().strip(".")
            if prev.endswith(".") and tail in _ABBREV:
                merged[-1] = prev + " " + piece
                continue
        merged.append(piece)
    return [p.strip() for p in merged if p.strip()]


def _mentions(text: str, terms) -> list:
    """按原文出现顺序返回实体（长的优先匹配，避免 NSCLC 与 lung cancer 重复计入）。"""
    found, taken = [], []

    def overlaps(span):
        return any(not (span[1] <= a or span[0] >= b) for a, b in taken)

    for term in sorted(terms, key=len, reverse=True):
        for match in re.finditer(re.escape(term), text, re.I):
            if overlaps(match.span()):
                continue
            found.append((match.start(), term))
            taken.append(match.span())
    found.sort()
    return [term for _, term in found]


def rule_extract(paragraph: str, with_evidence: bool = True) -> list:
    """词典 + 关键词规则。抽到就返回三元组；命中否定词则整句跳过。"""
    triples = []
    for sentence in split_sentences(paragraph):
        low = sentence.lower()
        if re.search(r"\b(did not|does not|do not|not confirm|no evidence|failed to|"
                     r"cannot|unable|not significantly)\b", low):
            continue

        drugs = _mentions(sentence, DRUG_TERMS)
        diseases = _mentions(sentence, DISEASE_TERMS)
        genes = _mentions(sentence, GENE_TERMS)
        mutations = [m.group(0) for m in MUTATION_RE.finditer(sentence)]

        def add(head, htype, rel, tail, ttype):
            if not (head and tail):
                return
            # 规则版也要过 Schema，避免输出类型组合不合法的三元组
            if (htype, ttype) not in REL_SCHEMA[rel]:
                return
            item = {"head": head, "head_type": htype, "relation": rel,
                    "tail": tail, "tail_type": ttype}
            if with_evidence:
                item["evidence"] = sentence
            triples.append(item)

        treat_re = re.compile(r"treat|therap|approved|indicated|prolong|improve|benefit|"
                              r"effective|efficacy|response|第一|治疗", re.I)
        inhibit_re = re.compile(r"inhibit|block|suppress|target|sensitiz", re.I)
        induce_re = re.compile(r"induc|cause|lead to|drive|confer|contribut|"
                               r"associated with", re.I)
        mutate_re = re.compile(r"mutat|mutant|variant|alteration", re.I)

        if drugs and diseases and treat_re.search(sentence):
            add(drugs[0], "Drug", "treats", diseases[0], "Disease")
        if drugs and (genes or mutations) and inhibit_re.search(sentence):
            if mutations:
                add(drugs[0], "Drug", "inhibits", mutations[0], "GeneMutation")
            if genes:
                add(drugs[0], "Drug", "inhibits", genes[0], "Gene")
        if mutations and diseases and induce_re.search(sentence):
            add(mutations[0], "GeneMutation", "induces", diseases[0], "Disease")
        if genes and mutations and mutate_re.search(sentence):
            add(genes[0], "Gene", "mutates", mutations[0], "GeneMutation")

    # 同句可能重复命中，按内容去重
    seen, unique = set(), []
    for t in triples:
        key = (t["head"], t["relation"], t["tail"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(t)
    return unique


# ============================================================ 9. 抽取主流程

def extract_paragraph(paragraph, prompt_version, backend, client):
    """返回 (raw_triples, error_message)。错误不抛出，由上层记进错误清单。"""
    if backend == "rule":
        return rule_extract(paragraph, with_evidence=(prompt_version.upper() == "B")), None

    prompt = build_prompt(prompt_version, paragraph)
    try:
        text = client.chat(prompt)
    except Exception as exc:  # noqa: BLE001
        return [], str(exc)
    return extract_json_array(text), None


def run_extract(docs, prompt_version, backend, client, limit=None, workers=4,
                progress=True, delay=0.0):
    items = iter_paragraphs(docs, limit)
    rows, failures = [], []
    done = 0
    total = len(items)

    def work(item):
        doc_id, para_id, text = item
        if delay:
            # 网络不稳定（例如梯子频繁切换）时，用单线程 + 间隔把连接压力降到最低
            time.sleep(delay)
        raw, error = extract_paragraph(text, prompt_version, backend, client)
        return doc_id, para_id, text, raw, error

    if backend == "rule" or workers <= 1:
        results = []
        for item in items:
            results.append(work(item))
            done += 1
            if progress and done % 5 == 0:
                print(f"  进度 {done}/{total}", file=sys.stderr)
    else:
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, item): item for item in items}
            for future in as_completed(futures):
                results.append(future.result())
                done += 1
                if progress and done % 5 == 0:
                    print(f"  进度 {done}/{total}", file=sys.stderr)

    # 按 (doc_id, para_id) 排回去，保证输出顺序稳定、可复现
    order = {f"{d}|{p}": i for i, (d, p, _) in enumerate(items)}
    results.sort(key=lambda r: order.get(f"{r[0]}|{r[1]}", 0))

    for doc_id, para_id, text, raw, error in results:
        if error:
            failures.append({"doc_id": doc_id, "para_id": para_id, "error": error})
        for item in raw:
            if not isinstance(item, dict):
                continue
            summary, _ = assess(item, text)
            summary.update({"doc_id": doc_id, "para_id": para_id})
            rows.append(summary)

    for i, row in enumerate(rows, 1):
        row["triple_id"] = f"t{i:04d}"

    return rows, failures


def write_rows(rows, path: Path, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or FIELDS
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def is_true(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "是"}


def cmd_extract(args):
    docs = load_docs(args.docs)
    version = args.prompt.upper()

    client, backend_desc = None, ""
    if args.backend == "llm":
        env = llm_env()
        base_url, api_key = env["base_url"], env["api_key"]
        model = args.model or env["model"]
        if not base_url or not api_key:
            raise SystemExit(
                "缺少大模型配置。二选一：\n"
                "  (A) 在项目根目录建一个 .env 文件，写三行：\n"
                "      LLM_BASE_URL=https://api.deepseek.com/v1\n"
                "      LLM_API_KEY=sk-xxxxxxxx\n"
                "      LLM_MODEL=deepseek-chat\n"
                "  (B) 在命令行临时设置：\n"
                "      set LLM_BASE_URL=https://api.deepseek.com/v1\n"
                "      set LLM_API_KEY=sk-xxxxxxxx\n"
                "      set LLM_MODEL=deepseek-chat\n"
                "或者先用 --backend rule 跑规则基线验证流水线。"
            )
        client = LLMClient(
            base_url, api_key, model,
            temperature=args.temperature,
            cache_path=args.cache,
            use_cache=not args.no_cache,
        )
        backend_desc = f"llm:{model}"
    else:
        backend_desc = "rule（规则基线）"

    items = iter_paragraphs(docs, args.limit)
    print(f"[extract] 提示词 {version} ｜ 后端 {backend_desc} ｜ "
          f"{len(docs)} 篇文档 / {len(items)} 段")

    # 网络中断会让部分段落失败，而 A/B 必须覆盖同一批段落，否则对比口径就脏了。
    # 这里做成"失败自动补跑"：成功的调用已在缓存里，重跑时瞬间返回、不再花钱，
    # 只有失败的段才真正重新发请求。
    passes = max(1, getattr(args, "retry_passes", 3))
    rows, failures = [], []
    for attempt in range(1, passes + 1):
        rows, failures = run_extract(
            docs, version, args.backend, client,
            limit=args.limit, workers=args.workers, delay=args.delay,
        )
        if not failures:
            break
        if attempt < passes:
            print(f"  [第 {attempt} 轮] {len(failures)} 段失败，"
                  f"等待 3 秒后只补跑这些段（缓存命中不重复计费）…", file=sys.stderr)
            time.sleep(3)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(rows, out / "triples.csv")
    (out / "triples.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        write_rows(failures, out / "failures.csv", fields=["doc_id", "para_id", "error"])
    else:
        # 本轮全部成功时，删掉上一轮留下的 failures.csv，避免误读成"本轮有失败"
        stale = out / "failures.csv"
        if stale.exists():
            stale.unlink()

    # 记录"到底抽了哪些段"，供 compare 检查 A/B 是否覆盖同一批段落
    failed_ids = sorted({(f["doc_id"], str(f["para_id"])) for f in failures})
    coverage = {
        "prompt_version": version,
        "expected_paragraphs": len(items),
        "extracted_paragraphs": len(items) - len(failed_ids),
        "failed_paragraphs": len(failed_ids),
        "failed_ids": [list(x) for x in failed_ids],
    }
    (out / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8")

    if client is not None:
        client.save_cache()

    counts = Counter(r["verification"] for r in rows)
    meta = {
        "prompt_version": version,
        "backend": backend_desc,
        "model": args.model or llm_env()["model"],
        "temperature": args.temperature,
        "documents": len(docs),
        "paragraphs": len(items),
        "records": len(rows),
        "schema_ok": sum(1 for r in rows if r["schema_ok"]),
        "grounded": sum(1 for r in rows if r["grounded"]),
        "verification_counts": dict(counts),
        "failed_paragraphs": len(failures),
        "cache_hits": client.cache_hits if client else 0,
        "usage": client.usage if client else {},
        "prompt_sha1": hashlib.sha1(
            build_prompt(version, "PROBE").encode("utf-8")).hexdigest()[:12],
    }
    (out / "extraction_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[extract] 共 {len(rows)} 条 → {out}")
    print(f"  schema_ok {meta['schema_ok']} ｜ grounded {meta['grounded']} ｜ "
          f"verified {counts.get('verified', 0)}")
    for status, num in counts.most_common():
        print(f"    {status:<22} {num:>4}  {STATUS_DESC.get(status, '')}")
    if failures:
        print(f"  [警告] {len(failures)} 段调用失败，见 {out / 'failures.csv'}", file=sys.stderr)
    if client:
        print(f"  缓存命中 {client.cache_hits} ｜ tokens "
              f"{client.usage['prompt_tokens']}+{client.usage['completion_tokens']}")


# ============================================================ 10. 评测
# 指标设计对应 PPT 的量规：
#   - 三元组 P/R/F1        → "两版提示受控评测 30 分"
#   - 实体 P/R/F1          → 抽取能力（实体定位是新任务）
#   - 关系判别准确率/混淆矩阵 → 从实验 2 迁移过来的多分类视角
#   - 非法关系比例 / 无证据记录数 → PPT 明确要求"不只盯 F1"

def load_aliases(path):
    """实体同义归一：把 NSCLC 与 non-small cell lung cancer 视为同一实体，
    避免用表面写法差异去衡量抽取质量。A/B 与黄金集使用同一张表，公平。"""
    aliases = {}
    if not path or not Path(path).exists():
        return aliases
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            canonical = norm(row.get("canonical", ""))
            alias = norm(row.get("alias", ""))
            if canonical and alias and canonical != alias:
                aliases[alias] = canonical
    return aliases


def canon(text, aliases=None):
    value = norm(text).replace("-", " ")
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^(the|a|an)\s+", "", value)
    if aliases and value in aliases:
        value = aliases[value]
    return value


def triple_key(row, aliases):
    """三元组身份 = (文档, 头实体, 关系, 尾实体)。

    把 doc_id 放进来：判定以"文档级事实"为准，同一条结论出现在 BACKGROUND 还是
    CONCLUSIONS 都算对；但跨文档不能互相顶替，否则多篇论文重复写同一句话会虚高召回。
    """
    return (str(row.get("doc_id", "")),
            canon(row["head"], aliases),
            resolve_relation(row["relation"]),
            canon(row["tail"], aliases))


def entity_set(rows, aliases):
    out = set()
    for row in rows:
        out.add((canon(row["head"], aliases), row.get("head_type", "")))
        out.add((canon(row["tail"], aliases), row.get("tail_type", "")))
    return out


def prf(tp, n_pred, n_gold):
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def classify_error(row, pred_keys, gold_keys, gold_rows, aliases):
    """把假阳性按 PPT 的三类失败模式归类，方便报告里逐条讲。"""
    status = row.get("verification")
    if status == "illegal_relation":
        return "schema_drift"
    head = canon(row["head"], aliases)
    tail = canon(row["tail"], aliases)
    rel = resolve_relation(row["relation"])
    doc = str(row.get("doc_id", ""))
    for g in gold_rows:
        gd, gh, gr, gt = triple_key(g, aliases)
        # 同一篇文档里"关系对、端点错" → 典型的多药/多病长句对应错位
        if gd == doc and rel == gr and (gh == head or gt == tail):
            return "misalignment"
    if status in {"no_evidence", "evidence_not_found"}:
        return "ungrounded"
    return "over_inference"


def evaluate(pred_rows, gold_rows, aliases=None):
    aliases = aliases or {}
    pred_all = [r for r in pred_rows]
    pred = [r for r in pred_rows if is_true(r.get("schema_ok"))]
    gold = [r for r in gold_rows]

    pred_keys = {triple_key(r, aliases) for r in pred}
    gold_keys = {triple_key(r, aliases) for r in gold}
    tp_keys = pred_keys & gold_keys

    p, r, f1 = prf(len(tp_keys), len(pred_keys), len(gold_keys))

    pred_entities = entity_set(pred, aliases)
    gold_entities = entity_set(gold, aliases)
    ep, er, ef1 = prf(len(pred_entities & gold_entities),
                      len(pred_entities), len(gold_entities))

    # 关系判别：只看"模型也找到的实体对"，评估给定实体对时关系标签是否判对。
    # 这一步等价于实验 2 的多分类，只是类别从正/负评变成 4 个关系标签。
    gold_pair = {}
    for g in gold:
        gd, gh, gr, gt = triple_key(g, aliases)
        gold_pair[(gd, gh, gt)] = gr
    pred_pair = defaultdict(list)
    for row in pred:
        pd, ph, pr_, pt = triple_key(row, aliases)
        pred_pair[(pd, ph, pt)].append(pr_)

    matched, correct = 0, 0
    confusion = defaultdict(Counter)
    for pair, gold_rel in gold_pair.items():
        if pair not in pred_pair:
            continue
        matched += 1
        guess = pred_pair[pair][0]
        confusion[gold_rel][guess] += 1
        if guess == gold_rel:
            correct += 1
    relation_accuracy = round(correct / matched, 4) if matched else 0.0

    total_pred = len(pred_all)
    illegal_relation = sum(1 for x in pred_all if x["verification"] == "illegal_relation")
    illegal_type = sum(1 for x in pred_all
                       if x["verification"] in {"illegal_entity_type", "illegal_type_pair"})
    hallucinated_entity = sum(1 for x in pred_all
                              if x["verification"] == "entity_not_in_text")
    no_evidence = sum(1 for x in pred_all if x["verification"] == "no_evidence")
    evidence_not_found = sum(1 for x in pred_all
                             if x["verification"] == "evidence_not_found")
    verified = sum(1 for x in pred_all if x["verification"] == "verified")

    per_relation = {}
    for rel in RELATIONS:
        pk = {k for k in pred_keys if k[2] == rel}
        gk = {k for k in gold_keys if k[2] == rel}
        rp, rr, rf = prf(len(pk & gk), len(pk), len(gk))
        per_relation[rel] = {"precision": rp, "recall": rr, "f1": rf,
                             "pred": len(pk), "gold": len(gk)}

    metrics = {
        "pred_records": total_pred,
        "pred_schema_ok": len(pred_keys),
        "gold_records": len(gold_keys),
        "true_positive": len(tp_keys),
        "precision": p,
        "recall": r,
        "f1": f1,
        "entity_precision": ep,
        "entity_recall": er,
        "entity_f1": ef1,
        "entity_pred": len(pred_entities),
        "entity_gold": len(gold_entities),
        "relation_accuracy": relation_accuracy,
        "relation_pairs_evaluated": matched,
        "illegal_relation": illegal_relation,
        "illegal_relation_ratio": round(illegal_relation / total_pred, 4) if total_pred else 0.0,
        "illegal_type_pair": illegal_type,
        "hallucinated_entity": hallucinated_entity,
        "no_evidence": no_evidence,
        "evidence_not_found": evidence_not_found,
        "verified": verified,
        "verified_rate": round(verified / total_pred, 4) if total_pred else 0.0,
        "per_relation": per_relation,
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }
    return metrics, pred_keys, gold_keys


def build_error_rows(pred_rows, pred_keys, gold_keys, gold_rows, aliases):
    """导出错误清单：假阳性分型 + 漏抽（假阴性）。报告里的 5 条错误分析从这里挑。"""
    rows = []
    gold_by_key = {triple_key(g, aliases): g for g in gold_rows}

    for row in pred_rows:
        key = triple_key(row, aliases)
        if not is_true(row.get("schema_ok")):
            rows.append({
                "error_type": classify_error(row, pred_keys, gold_keys, gold_rows, aliases),
                "detail": row.get("verification", ""),
                "head": row["head"], "relation": row["relation"], "tail": row["tail"],
                "doc_id": row["doc_id"], "para_id": row["para_id"],
                "evidence": row.get("evidence", ""),
                "gold_relation": "", "note": STATUS_DESC.get(row.get("verification", ""), ""),
            })
        elif key not in gold_keys:
            rows.append({
                "error_type": classify_error(row, pred_keys, gold_keys, gold_rows, aliases),
                "detail": "false_positive",
                "head": row["head"], "relation": row["relation"], "tail": row["tail"],
                "doc_id": row["doc_id"], "para_id": row["para_id"],
                "evidence": row.get("evidence", ""),
                "gold_relation": "", "note": "通过 Schema 与证据校验，但不在黄金集中",
            })

    for key, gold in gold_by_key.items():
        if key not in pred_keys:
            rows.append({
                "error_type": "false_negative",
                "detail": "missed",
                "head": gold["head"], "relation": gold["relation"], "tail": gold["tail"],
                "doc_id": gold["doc_id"], "para_id": gold["para_id"],
                "evidence": gold.get("evidence", ""),
                "gold_relation": resolve_relation(gold["relation"]),
                "note": "黄金集有，模型没抽到",
            })
    return rows


def cmd_evaluate(args):
    pred_rows = read_rows(args.pred)
    gold_rows = read_rows(args.gold)
    aliases = load_aliases(args.aliases)

    metrics, pred_keys, gold_keys = evaluate(pred_rows, gold_rows, aliases)
    errors = build_error_rows(pred_rows, pred_keys, gold_keys, gold_rows, aliases)

    out = Path(args.out) if args.out else Path(args.pred).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if errors:
        write_rows(errors, out / "errors.csv",
                   fields=["error_type", "detail", "head", "relation", "tail",
                           "doc_id", "para_id", "evidence", "gold_relation", "note"])

    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in {"per_relation", "confusion"}},
                     ensure_ascii=False, indent=2))
    print(f"\n错误清单 {len(errors)} 条 → {out / 'errors.csv'}")
    dist = Counter(e["error_type"] for e in errors)
    for name, num in dist.most_common():
        print(f"  {name:<16} {num:>3}")


# ============================================================ 11. A/B 受控对比

def _fmt_table(metrics_a, metrics_b):
    rows = [
        ("预测三元组数（通过 Schema）", "pred_schema_ok", 0),
        ("精确率 Precision", "precision", 4),
        ("召回率 Recall", "recall", 4),
        ("F1", "f1", 4),
        ("实体 Precision", "entity_precision", 4),
        ("实体 Recall", "entity_recall", 4),
        ("实体 F1", "entity_f1", 4),
        ("关系判别准确率", "relation_accuracy", 4),
        ("非法关系比例", "illegal_relation_ratio", 4),
        ("非法类型组合数", "illegal_type_pair", 0),
        ("幻觉实体数", "hallucinated_entity", 0),
        ("无证据记录数", "no_evidence", 0),
        ("证据定位失败数", "evidence_not_found", 0),
        ("通过核验记录数", "verified", 0),
        ("可核验率", "verified_rate", 4),
    ]
    lines = ["| 指标 | Prompt A | Prompt B | 差值 (B-A) |", "|---|---:|---:|---:|"]
    for label, key, digits in rows:
        a = metrics_a.get(key, 0)
        b = metrics_b.get(key, 0)
        try:
            if digits:
                delta = f"{float(b) - float(a):+.{digits}f}"
            else:
                delta = f"{int(round(float(b) - float(a))):+d}"
        except (TypeError, ValueError):
            delta = ""
        if digits:
            lines.append(f"| {label} | {a:.{digits}f} | {b:.{digits}f} | {delta} |")
        else:
            lines.append(f"| {label} | {a} | {b} | {delta} |")
    return "\n".join(lines)


def _fmt_relation_table(metrics):
    lines = ["| 关系 | A: P | A: R | A: F1 | B: P | B: R | B: F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for rel in RELATIONS:
        a = metrics["A"]["per_relation"].get(rel, {})
        b = metrics["B"]["per_relation"].get(rel, {})
        lines.append(
            f"| {rel} | {a.get('precision', 0):.3f} | {a.get('recall', 0):.3f} | "
            f"{a.get('f1', 0):.3f} | {b.get('precision', 0):.3f} | "
            f"{b.get('recall', 0):.3f} | {b.get('f1', 0):.3f} |"
        )
    return "\n".join(lines)


def cmd_compare(args):
    gold_rows = read_rows(args.gold)
    aliases = load_aliases(args.aliases)

    results, errors = {}, {}
    for version, path in (("A", args.a), ("B", args.b)):
        pred_rows = read_rows(Path(path))
        metrics, pred_keys, gold_keys = evaluate(pred_rows, gold_rows, aliases)
        results[version] = metrics
        errors[version] = build_error_rows(
            pred_rows, pred_keys, gold_keys, gold_rows, aliases)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 覆盖一致性检查：A/B 若没跑同一批段落，指标就不是受控对比
    coverage, warning = {}, ""
    for version, path in (("A", args.a), ("B", args.b)):
        cov_path = Path(path).parent / "coverage.json"
        if cov_path.exists():
            coverage[version] = json.loads(cov_path.read_text(encoding="utf-8"))
    if len(coverage) == 2:
        fa, fb = coverage["A"]["failed_paragraphs"], coverage["B"]["failed_paragraphs"]
        if fa or fb:
            warning = (
                "> **本轮不是严格的受控对比**：A 有 "
                f"{fa} 段、B 有 {fb} 段因网络失败而未抽取，"
                "两版覆盖的段落不一致，下列指标只能作为临时参考。\n"
                "> 请确认网络后重跑 `python main.py flow ...`（成功的调用走缓存，不重复计费）。\n"
            )
            print("[警告] 两版覆盖不一致，指标仅供临时参考", file=sys.stderr)

    flat_rows = []
    for key in ("precision", "recall", "f1", "entity_precision", "entity_recall",
                "entity_f1", "relation_accuracy", "illegal_relation_ratio",
                "no_evidence", "evidence_not_found", "verified", "verified_rate"):
        flat_rows.append({"metric": key, "A": results["A"].get(key),
                          "B": results["B"].get(key)})
    write_rows(flat_rows, out / "comparison.csv", fields=["metric", "A", "B"])
    (out / "metrics_a.json").write_text(
        json.dumps(results["A"], ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metrics_b.json").write_text(
        json.dumps(results["B"], ensure_ascii=False, indent=2), encoding="utf-8")
    for version in ("A", "B"):
        if errors[version]:
            write_rows(errors[version], out / f"errors_{version}.csv",
                       fields=["error_type", "detail", "head", "relation", "tail",
                               "doc_id", "para_id", "evidence", "gold_relation", "note"])

    report = [
        "# Prompt A / B 受控对比",
        "",
        "同一模型、同一批文档、同一黄金集；两版提示词只有“是否要求原文证据”不同。",
        "",
    ]
    if warning:
        report.append(warning)
    report += [
        "## 总表",
        "",
        _fmt_table(results["A"], results["B"]),
        "",
        "## 分关系指标",
        "",
        _fmt_relation_table(results),
        "",
        "## 失败类型分布",
        "",
        "| 类型 | A | B |",
        "|---|---:|---:|",
    ]
    for name in ("schema_drift", "over_inference", "misalignment",
                 "ungrounded", "false_negative"):
        a = sum(1 for e in errors["A"] if e["error_type"] == name)
        b = sum(1 for e in errors["B"] if e["error_type"] == name)
        report.append(f"| {name} | {a} | {b} |")

    (out / "comparison.md").write_text("\n".join(report), encoding="utf-8")

    print(_fmt_table(results["A"], results["B"]))
    print(f"\n已写出 {out / 'comparison.md'}、comparison.csv、errors_A.csv、errors_B.csv")


# ============================================================ 12. 人工核验后导出

def cmd_finalize(args):
    rows = read_rows(args.pred)
    kept = [r for r in rows if r.get("review_status") == "已核验"]
    dropped = len(rows) - len(kept)

    if args.auto and not kept:
        # --auto：把机器全项通过（schema_ok + grounded）的记录视为已核验，
        # 便于先产出交付物；正式提交前仍建议人工抽查若干条。
        for row in rows:
            if is_true(row.get("schema_ok")) and is_true(row.get("grounded")):
                row["review_status"] = "已核验（自动）"
        kept = [r for r in rows if row_is_kept(r)]
        dropped = len(rows) - len(kept)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(kept, out / "triples_final.csv")
    (out / "triples_final.json").write_text(
        json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")

    # 实验 4 只需要这几个字段，单独出一份精简版。
    # 同时按课件命名补一份 scope_* 字段，标明每条事实的核对范围（文档/段落/证据句）。
    slim = []
    for r in kept:
        row = {k: r[k] for k in ("head", "head_type", "relation", "tail", "tail_type",
                                 "doc_id", "para_id", "evidence", "verification")}
        row["scope_doc_id"] = r["doc_id"]
        row["scope_para_id"] = r["para_id"]
        row["scope_evidence"] = r["evidence"]
        slim.append(row)
    write_rows(slim, out / "triples_for_exp4.csv",
               fields=["head", "head_type", "relation", "tail", "tail_type",
                       "doc_id", "para_id", "evidence", "verification",
                       "scope_doc_id", "scope_para_id", "scope_evidence"])
    # 与课件命名对齐：实验 4 的输入既可用 CSV，也可直接用 verified.json
    (out / "verified.json").write_text(
        json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"保留 {len(kept)} 条，剔除 {dropped} 条 → {out / 'triples_final.csv'}")
    print(f"实验 4 输入 → {out / 'triples_for_exp4.csv'}")
    print(f"实验 4 输入（JSON） → {out / 'verified.json'}")


def cmd_flow(args):
    """一条命令跑完整个实验：A 抽取 → B 抽取 → 受控对比 → 导出交付物。

    配好 .env 之后只需要这一条，避免手工敲五六条命令时把变量弄混——
    受控对比最怕的就是两次运行的参数不一致。
    """
    from types import SimpleNamespace

    out_root = Path(args.out)
    docs, gold = Path(args.docs), Path(args.gold)
    if not docs.exists():
        raise SystemExit(f"找不到文档 {docs}，先跑 python main.py fetch")
    if not gold.exists():
        raise SystemExit(f"找不到黄金集 {gold}")

    print("=" * 72)
    print("步骤 1/4　Prompt A 抽取")
    print("=" * 72)
    for version in ("A", "B"):
        if version == "B":
            print("\n" + "=" * 72)
            print("步骤 2/4　Prompt B 抽取")
            print("=" * 72)
        cmd_extract(SimpleNamespace(
            docs=docs,
            prompt=version,
            out=out_root / f"prompt_{version.lower()}",
            backend=args.backend,
            model=args.model,
            temperature=args.temperature,
            workers=args.workers,
            delay=args.delay,
            retry_passes=args.retry_passes,
            limit=args.limit,
            cache=args.cache,
            no_cache=args.no_cache,
        ))

    print("\n" + "=" * 72)
    print("步骤 3/4　A / B 受控对比")
    print("=" * 72)
    cmd_compare(SimpleNamespace(
        a=out_root / "prompt_a" / "triples.csv",
        b=out_root / "prompt_b" / "triples.csv",
        gold=gold,
        aliases=args.aliases,
        out=out_root / "comparison",
    ))

    print("\n" + "=" * 72)
    print("步骤 4/4　导出可交给实验 4 的三元组")
    print("=" * 72)
    cmd_finalize(SimpleNamespace(
        pred=out_root / "prompt_b" / "triples.csv",
        out=out_root / "final",
        auto=True,
    ))

    print("\n全部完成。")
    print(f"  对比报告　{out_root / 'comparison' / 'comparison.md'}")
    print(f"  错误清单　{out_root / 'comparison' / 'errors_A.csv'} / errors_B.csv")
    print(f"  交付三元组 {out_root / 'final' / 'triples_final.csv'}")
    print(f"  实验4 输入 {out_root / 'final' / 'triples_for_exp4.csv'}")


def row_is_kept(row):
    return str(row.get("review_status", "")).startswith("已核验")


# ============================================================ 13. 关系判别短练习
# PPT 第 01 步：10 分钟判断 5 条已标实体对句子的关系。
# 这是把实验 2 的"多分类"迁移到"关系标签判别"的过渡练习。

def cmd_practice(args):
    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"找不到练习题文件 {path}")
    items = [json.loads(line) for line in
             path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.template:
        template = [{"id": it["id"], "answer": ""} for it in items]
        Path(args.template).write_text(
            json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成答题模板 → {args.template}")
        print("把每题的答案填进 answer 字段，可选值："
              "treats / inhibits / induces / mutates / none")
        return

    print("关系判别短练习：给出一对已标实体，判断它们之间的关系。\n")
    for it in items:
        print(f"[{it['id']}] 句子：{it['sentence']}")
        print(f"      头实体：{it['head']} ({it['head_type']})")
        print(f"      尾实体：{it['tail']} ({it['tail_type']})\n")

    if not args.answers:
        print("把答案写成 JSON（形如 [{\"id\":\"r1\",\"answer\":\"treats\"}]），"
              "再用 --answers 传进来批改；或加 --show-answer 直接看答案。")
        if args.show_answer:
            for it in items:
                print(f"  {it['id']}: {it['gold']}  —— {it.get('why', '')}")
        return

    answers = {str(a["id"]): str(a.get("answer", "")).strip().lower()
               for a in json.loads(Path(args.answers).read_text(encoding="utf-8"))}
    correct, wrong = 0, []
    for it in items:
        gold = it["gold"].lower()
        got = answers.get(str(it["id"]), "")
        if got == gold:
            correct += 1
        else:
            wrong.append((it["id"], gold, got or "（未作答）", it.get("why", "")))

    total = len(items)
    print(f"\n得分 {correct}/{total}（{correct / total:.0%}）")
    for ident, gold, got, why in wrong:
        print(f"  [x] {ident}: 应为 {gold}，你答 {got}")
        if why:
            print(f"     判据：{why}")
    if correct == total:
        print("  全部正确。")


# ============================================================ 14. 演示模式

def cmd_demo(args):
    """无 key 快速自检：规则基线 + A/B + 评测，一条命令跑完整流水线。"""
    docs = load_docs(args.docs)
    out = Path(args.out)
    gold_path = Path(args.gold)
    print(f"[demo] {len(docs)} 篇文档，规则基线，输出到 {out}")

    for version in ("A", "B"):
        rows, _ = run_extract(docs, version, "rule", None,
                              limit=args.limit, progress=False)
        target = out / f"prompt_{version.lower()}"
        write_rows(rows, target / "triples.csv")
        print(f"  Prompt {version}: {len(rows)} 条，"
              f"verified {sum(1 for r in rows if r['verification'] == 'verified')}")

    if gold_path.exists():
        # demo 用同一套 compare，保证演示与正式结果走同一条评测代码
        class _Args:
            pass

        a = _Args()
        a.a = str(out / "prompt_a" / "triples.csv")
        a.b = str(out / "prompt_b" / "triples.csv")
        a.gold = str(gold_path)
        a.aliases = str(args.aliases) if args.aliases else ""
        a.out = str(out / "comparison")
        cmd_compare(a)
    else:
        print(f"  未找到黄金集 {gold_path}，跳过评测")


# ============================================================ 15. 入口

def build_parser():
    parser = argparse.ArgumentParser(
        description="实验3 医学文档实体与关系抽取（Prompt A/B 受控对比）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- fetch
    p = sub.add_parser("fetch", help="从 PubMed 抓取公开摘要")
    p.add_argument("--out", type=Path, default=Path("data/docs.jsonl"))
    p.add_argument("--query", action="append",
                   help="可重复传入；不传则用内置的 4 组主题查询")
    p.add_argument("--retmax", type=int, default=24, help="总共最多抓多少篇")
    p.add_argument("--per-doc", type=int, default=12, help="最终保留多少篇")
    p.add_argument("--min-chars", type=int, default=300)
    p.set_defaults(func=cmd_fetch)

    # ---- extract
    p = sub.add_parser("extract", help="运行 Prompt A 或 B 抽取")
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--prompt", choices=["A", "B", "a", "b"], default="A")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=["llm", "rule"], default="llm")
    p.add_argument("--model", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--delay", type=float, default=0.0,
                   help="每次调用前等待的秒数；网络不稳时用 --workers 1 --delay 1")
    p.add_argument("--retry-passes", type=int, default=3,
                   help="失败段的自动补跑轮数（成功的调用走缓存，不重复计费）")
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 段，调试用")
    p.add_argument("--cache", type=Path, default=Path("outputs/.cache/llm_cache.json"))
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_extract)

    # ---- evaluate
    p = sub.add_parser("evaluate", help="与黄金集对比")
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--aliases", type=Path, default=Path("data/entity_aliases.csv"))
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(func=cmd_evaluate)

    # ---- compare
    p = sub.add_parser("compare", help="A/B 受控对比")
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--aliases", type=Path, default=Path("data/entity_aliases.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/comparison"))
    p.set_defaults(func=cmd_compare)

    # ---- finalize
    p = sub.add_parser("finalize", help="导出人工核验后的三元组")
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--auto", action="store_true",
                   help="把机器全项通过的记录直接标为已核验")
    p.set_defaults(func=cmd_finalize)

    # ---- flow
    p = sub.add_parser("flow", help="一条命令跑完 A/B 抽取 + 对比 + 导出")
    p.add_argument("--docs", type=Path, default=Path("data/docs.jsonl"))
    p.add_argument("--gold", type=Path, default=Path("data/gold_triples.csv"))
    p.add_argument("--aliases", type=Path, default=Path("data/entity_aliases.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--backend", choices=["llm", "rule"], default="llm")
    p.add_argument("--model", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--delay", type=float, default=0.0,
                   help="每次调用前等待的秒数；网络不稳时用 --workers 1 --delay 1")
    p.add_argument("--retry-passes", type=int, default=3,
                   help="失败段的自动补跑轮数")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--cache", type=Path, default=Path("outputs/.cache/llm_cache.json"))
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_flow)

    # ---- practice
    p = sub.add_parser("practice", help="关系判别短练习")
    p.add_argument("--data", type=Path, default=Path("data/relation_practice.jsonl"))
    p.add_argument("--answers", type=Path, default=None)
    p.add_argument("--template", type=Path, default=None)
    p.add_argument("--show-answer", action="store_true")
    p.set_defaults(func=cmd_practice)

    # ---- demo
    p = sub.add_parser("demo", help="无 key 自检：规则基线跑完整流程")
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gold", type=Path, default=Path("data/gold_triples.csv"))
    p.add_argument("--aliases", type=Path, default=Path("data/entity_aliases.csv"))
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_demo)

    return parser


def ensure_stdio_safe():
    """Windows 控制台默认编码是 GBK(cp936)，打印 GBK 编不出来的字符会抛
    UnicodeEncodeError 并直接中断实验（例如数学减号 U+2212）。
    这里把 stdout/stderr 改成"编不出来就替换"，宁可显示成 ? 也不让程序崩在半路。
    设了 PYTHONIOENCODING=utf-8 的环境不受影响，仍按 UTF-8 输出。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main(argv=None):
    ensure_stdio_safe()
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
