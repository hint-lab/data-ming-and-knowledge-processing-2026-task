#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验四：抽取结果辅助的文档问答系统（RAG）——普通 RAG 与知识辅助 RAG 的 20 题对照。

流程：
1. 在实验三的 12 篇摘要（51 个段落）上，用 BGE-M3 计算「问题 × 段落」余弦相似度；
2. 两路共享每题向量 Top-10 候选：
   链路 A：按向量相似度排序取 Top-3；
   链路 B：用实验三的 11 条已核验三元组建立「实体 → 三元组所在段落」映射，问题命中实体时
           对应段落加 0.15（单候选上限 0.30），再按综合分重排取 Top-3；
3. 两路用同一 Qwen2.5-3B-Instruct 与同一 Prompt 生成回答，要求输出 JSON：
   {"status": "ANSWERED"/"INSUFFICIENT", "answer": "...", "citations": ["doc_xx::para_yy"]}；
4. 统计证据段落 Recall@3、FullHit@3、Top-1、MRR@10，回答准确率、正确拒答率，
   引用是否落在 Top-3 内，并做人工判定与自动核验的对照。

默认模式不需要 GPU、模型或 Milvus：
使用内置的 20×51 余弦分数矩阵、51 段原文、11 条三元组、40 条原始输出，重算排序与全部指标。
可选模式：
    python main.py --live-retrieval --bge-dir models/bge-m3
    用本地 BGE-M3 重新编码，并建一个临时 Milvus Lite 集合，核对内置分数矩阵与 Top-10。

用法：
    python main.py                              # 重算并写到系统临时目录/exp04_results
    python main.py --output-dir out             # 指定产物目录
    python main.py --live-retrieval --bge-dir models/bge-m3
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

# ==================== 1. 固定设置 ====================
BONUS = 0.15          # 每个命中实体给候选段落加的分数
BONUS_CAP = 0.30      # 单个候选的加分上限
TOP_K = 10            # 共享候选数
TOP_K_CONTEXT = 3     # 送入大模型的段落数

SYSTEM_QA = (
    "你是一名医学文献问答助手。只能依据给出的资料段落回答，不使用资料之外的知识。"
    "只输出一个 JSON 对象，不要输出解释、不要使用 Markdown 代码块。格式为："
    '{"status": "ANSWERED" 或 "INSUFFICIENT", "answer": "中文回答", "citations": ["doc_xx::para_yy"]}。'
    "规则：1）资料中包含回答问题所需的全部事实时 status 取 ANSWERED，"
    "answer 用一两句完整中文句子给出关键名称或数字；"
    "2）资料中没有足够信息时 status 取 INSUFFICIENT，answer 写“资料中未提供相关信息，无法回答”，citations 为空数组；"
    "3）citations 只能从资料里给出的段落编号中选择，列出直接支持 answer 的段落；"
    "4）answer 不能只写引用编号。"
)

USER_TEMPLATE = """问题：{question}

资料：
{context}

请输出 JSON。"""


# ==================== 2. 知识映射 ====================
def norm_text(s: str) -> str:
    s = str(s or "").lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _alias_in(alias: str, norm_text_value: str, raw_text: str) -> bool:
    """英文别名按词边界匹配，中文别名按子串匹配。"""
    if re.search(r"[\u4e00-\u9fff]", alias):
        return alias.lower() in raw_text.lower()
    pat = r"(?<![a-z0-9])" + re.escape(alias.strip()) + r"(?![a-z0-9])"
    return re.search(pat, norm_text_value) is not None


def build_knowledge_map(triples, aliases):
    """三元组 → 实体别名的匹配 → {实体: {段落}}；只登记三元组所在段落。"""
    kmap = {}
    for t in triples:
        cid = f"{t['doc_id']}::{t['para_id']}"
        combined = f"{t['head']} {t['tail']}"
        normed = norm_text(combined)
        for entity, names in aliases.items():
            if any(_alias_in(a, normed, combined) for a in names):
                kmap.setdefault(entity, set()).add(cid)
    return kmap


def detect_entities(question, kmap, aliases):
    q_norm = norm_text(question)
    return [e for e in kmap if any(_alias_in(a, q_norm, question) for a in aliases[e])]


def knowledge_hits(question, kmap, aliases):
    """返回 {段落: [命中实体, ...]}。"""
    chunk_hits = {}
    for e in detect_entities(question, kmap, aliases):
        for cid in kmap[e]:
            chunk_hits.setdefault(cid, []).append(e)
    return chunk_hits


# ==================== 3. 双轨重排 ====================
def rerank(sim_row, chunk_ids, chunk_hits):
    """A：按向量分取 Top-10 与前 3；B：同一批候选中按 向量分 + 加分 重排取前 3。"""
    cand = sorted(range(len(chunk_ids)), key=lambda j: (-sim_row[j], j))[:TOP_K]
    rows = []
    for j in cand:
        cid = chunk_ids[j]
        bonus = min(BONUS * len(chunk_hits.get(cid, [])), BONUS_CAP)
        rows.append({"chunk_id": cid, "sim": float(sim_row[j]), "bonus": round(bonus, 4),
                     "score_b": round(float(sim_row[j]) + bonus, 6),
                     "entities": sorted(chunk_hits.get(cid, []))})
    a_order = sorted(rows, key=lambda r: -r["sim"])
    for i, r in enumerate(a_order, 1):
        r["rank_a"] = i
    b_order = sorted(a_order, key=lambda r: (-r["score_b"], -r["sim"]))
    for i, r in enumerate(b_order, 1):
        r["rank_b"] = i
    return a_order, b_order


# ==================== 4. JSON 回答解析与自动核验 ====================
def parse_response(raw: str, allowed: set) -> dict:
    """解析模型输出的 JSON；status 拼写偏差按前缀归一，引用越界单独记录。"""
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw).strip())
    m = re.search(r"\{.*\}", txt, re.S)
    cand = m.group(0) if m else txt
    try:
        obj = json.loads(cand)
        raw_status = str(obj.get("status", "")).strip().upper()
        if raw_status.startswith("ANSWER"):
            status = "ANSWERED"
        elif raw_status.startswith("INSUFF"):
            status = "INSUFFICIENT"
        else:
            status = ""
        answer = str(obj.get("answer", "")).strip()
        citations = obj.get("citations", [])
        ok = status in ("ANSWERED", "INSUFFICIENT") and bool(answer) and isinstance(citations, list)
        if not ok:
            return {"valid": False, "parse_error": "字段缺失或取值非法", "raw": raw}
        citations = [str(c).strip() for c in citations]
        bad = [c for c in citations if c not in allowed]
        if status == "INSUFFICIENT" and citations:
            ok = False
        return {"valid": ok, "parse_error": "" if ok else "INSUFFICIENT 却给出了引用",
                "status": status, "answer": answer, "citations": citations,
                "invalid_citations": bad, "raw": raw}
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        return {"valid": False, "parse_error": f"JSON 解析失败: {exc}", "raw": raw}


def auto_verdict(question: dict, res: dict) -> bool:
    """可答题：JSON 合法、ANSWERED、引用非空、术语组全部命中；拒答题：INSUFFICIENT 且引用为空。"""
    if not res.get("valid"):
        return False
    cites = res.get("citations") or []
    if question["type"] == "refusal":
        return res.get("status") == "INSUFFICIENT" and len(cites) == 0
    if res.get("status") != "ANSWERED" or not cites:
        return False
    ans = str(res.get("answer", "")).lower()
    groups = question.get("auto_terms") or []
    return bool(groups) and all(any(t.lower() in ans for t in g) for g in groups)


def retrieval_metrics(items, tag: str) -> dict:
    cov = [float(r[f"coverage_{tag}"]) for r in items]
    full = [bool(r[f"full_{tag}"]) for r in items]
    top1 = [bool(r[f"top1_{tag}"]) for r in items]
    mrr = [1.0 / min(r[f"ranks_{tag}"]) if r[f"ranks_{tag}"] else 0.0 for r in items]
    n = len(items) or 1
    return {"recall3": sum(cov) / n, "full3": sum(full) / n, "top1": sum(top1) / n, "mrr10": sum(mrr) / n}


# ==================== 5. 离线重算 ====================
def run(data: dict, sims, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_ids = [c[0] for c in data["chunks"]]
    chunk_text = {c[0]: c[1] for c in data["chunks"]}
    questions = data["questions"]
    aliases = data["aliases"]
    triples = [dict(zip(("doc_id", "para_id", "head", "relation", "tail", "evidence"), t)) for t in data["triples"]]

    # 三元组证据句必须是所在段落原文的子串
    for t in triples:
        cid = f"{t['doc_id']}::{t['para_id']}"
        if cid not in chunk_text or not t["evidence"] or t["evidence"] not in chunk_text[cid]:
            raise ValueError(f"三元组的 evidence 不在段落原文内：{cid}")

    kmap = build_knowledge_map(triples, aliases)
    problems = []

    per_rows = []
    for qi, q in enumerate(questions):
        hits = knowledge_hits(q["question"], kmap, aliases)
        a_order, b_order = rerank(sims[qi], chunk_ids, hits)
        rows_by_id = {r["chunk_id"]: r for r in a_order}
        top3_a = [r["chunk_id"] for r in a_order[:TOP_K_CONTEXT]]
        top3_b = [r["chunk_id"] for r in b_order[:TOP_K_CONTEXT]]
        expect = data["expected_top3"][q["qid"]]
        if top3_a != expect[0] or top3_b != expect[1]:
            problems.append(f"{q['qid']} Top-3 与记录不一致")

        gold = list(q["gold_paras"])
        ranks_a = [rows_by_id[g]["rank_a"] for g in gold if g in rows_by_id]
        ranks_b = [rows_by_id[g]["rank_b"] for g in gold if g in rows_by_id]
        cov_a = len(set(top3_a) & set(gold)) / len(gold) if gold else None
        cov_b = len(set(top3_b) & set(gold)) / len(gold) if gold else None

        raw = data["responses"][q["qid"]]
        res_a = parse_response(raw[0], set(top3_a))
        res_b = parse_response(raw[1], set(top3_b))
        manual = data["manual"][q["qid"]]
        per_rows.append({
            "qid": q["qid"], "type": q["type"], "question": q["question"],
            "gold_paras": ";".join(gold),
            "top3_A": ";".join(top3_a), "top3_B": ";".join(top3_b),
            "ranks_A": ranks_a, "ranks_B": ranks_b,
            "coverage_A": cov_a, "coverage_B": cov_b,
            "full_A": (cov_a == 1.0) if cov_a is not None else None,
            "full_B": (cov_b == 1.0) if cov_b is not None else None,
            "top1_A": (top3_a[0] in gold) if gold else None,
            "top1_B": (top3_b[0] in gold) if gold else None,
            "kb_entities": ";".join(detect_entities(q["question"], kmap, aliases)),
            "res_A": res_a, "res_B": res_b,
            "A_correct": bool(manual[0]), "B_correct": bool(manual[1]),
            "A_auto": auto_verdict(q, res_a), "B_auto": auto_verdict(q, res_b),
            "A_note": manual[2], "B_note": manual[3],
            "rows_a": a_order,
        })

    # ---------- 指标 ----------
    answerable = [r for r in per_rows if r["type"] != "refusal"]
    direct = [r for r in answerable if r["type"] == "direct"]
    cross = [r for r in answerable if r["type"] == "cross"]
    refusal = [r for r in per_rows if r["type"] == "refusal"]
    metric_rows = []

    def add(name, a, b, note=""):
        metric_rows.append({"指标": name, "普通RAG(A)": a, "知识辅助RAG(B)": b,
                            "差值(B-A)": round(b - a, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "",
                            "说明": note})

    for label, subset in (("（16 题）", answerable), ("— direct（12 题）", direct), ("— cross（4 题）", cross)):
        ma, mb = retrieval_metrics(subset, "A"), retrieval_metrics(subset, "B")
        add(f"证据段落 Recall@3{label}", round(ma["recall3"], 4), round(mb["recall3"], 4), "Top-3 上下文命中 gold 段落的比例")
        add(f"证据段落 FullHit@3{label}", round(ma["full3"], 4), round(mb["full3"], 4), "全部 gold 段落进入 Top-3 的题占比")
    ma, mb = retrieval_metrics(answerable, "A"), retrieval_metrics(answerable, "B")
    add("Top-1 命中率（16 题）", round(ma["top1"], 4), round(mb["top1"], 4), "排名第 1 的段落是 gold 段落")
    add("MRR@10（16 题）", round(ma["mrr10"], 4), round(mb["mrr10"], 4), "首个 gold 段落名次倒数的均值")

    def rate(rows, tag, key):
        return sum(bool(r[f"{tag}_{key}"]) for r in rows) / len(rows) if rows else 0.0

    add("回答准确率（16 道可答题）", round(rate(answerable, "A", "correct"), 4), round(rate(answerable, "B", "correct"), 4),
        "人工判定：答案与原文关键事实一致 / 16")
    add("正确拒答率（4 道拒答题）", round(rate(refusal, "A", "correct"), 4), round(rate(refusal, "B", "correct"), 4),
        "人工判定：承认资料不足、未编造 / 4")
    all_a = (sum(r["A_correct"] for r in answerable) + sum(r["A_correct"] for r in refusal)) / 20
    all_b = (sum(r["B_correct"] for r in answerable) + sum(r["B_correct"] for r in refusal)) / 20
    add("20 题总体正确率", round(all_a, 4), round(all_b, 4), "(回答正确 + 正确拒答) / 20")
    add("自动核验：回答准确率（16 题）", round(rate(answerable, "A", "auto"), 4), round(rate(answerable, "B", "auto"), 4),
        "JSON 合法 + status=ANSWERED + 术语齐全 + 引用非空")
    add("自动核验：正确拒答率（4 题）", round(rate(refusal, "A", "auto"), 4), round(rate(refusal, "B", "auto"), 4),
        "JSON 合法 + status=INSUFFICIENT + 引用为空")
    agree_a = sum(r["A_correct"] == r["A_auto"] for r in per_rows)
    agree_b = sum(r["B_correct"] == r["B_auto"] for r in per_rows)
    add("人工与自动判定一致题数（20 题）", agree_a, agree_b, "逐题比较两种判定的正误")
    cit_ok = {t: sum(1 for r in per_rows if r["res_" + t]["valid"] and
                     set(r["res_" + t].get("citations") or []) <= set(r["top3_" + t].split(";"))) for t in ("A", "B")}
    add("引用全部落在 Top-3 内的回答数（20 条）", cit_ok["A"], cit_ok["B"], "citations 均属于本次提供的三段")
    cit_gold = {t: sum(1 for r in answerable if r["res_" + t].get("valid") and
                       set(r["res_" + t].get("citations") or []) & set(r["gold_paras"].split(";"))) for t in ("A", "B")}
    add("引用命中 gold 段落的可答题数（16 题）", cit_gold["A"], cit_gold["B"], "citations 与 gold_paras 至少一个重合")
    bad_cit = {t: sum(len(r["res_" + t].get("invalid_citations") or []) for r in per_rows) for t in ("A", "B")}
    add("非法引用条数（40 条回答）", bad_cit["A"], bad_cit["B"], "citations 中出现在本次 Top-3 之外的编号")
    up = sum(1 for r in answerable if float(r["coverage_B"]) > float(r["coverage_A"]))
    down = sum(1 for r in answerable if float(r["coverage_B"]) < float(r["coverage_A"]))
    add("检索 Recall 上升 / 不变 / 下降（题数）", "", "", f"B 相对 A：{up} 升 / {16 - up - down} 不变 / {down} 降")
    gain = sum(1 for r in answerable if r["B_correct"] and not r["A_correct"])
    loss = sum(1 for r in answerable if r["A_correct"] and not r["B_correct"])
    add("回答正误翻转（16 道可答题）", "", "", f"B 由错变对 {gain} 题；由对变错 {loss} 题")
    changed = sum(1 for r in per_rows if r["top3_A"] != r["top3_B"])
    add("Top-3 集合或顺序改变题数（20 题）", "", "", f"{changed} / 20")

    # ---------- 写产物 ----------
    def dump_csv(path, rows, fields=None):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in w.fieldnames})

    dump_csv(out_dir / "metrics.csv", metric_rows)
    per_out = [{
        "qid": r["qid"], "type": r["type"], "question": r["question"], "gold_paras": r["gold_paras"],
        "top3_A": r["top3_A"], "top3_B": r["top3_B"],
        "gold_ranks_A": ";".join(str(x) for x in r["ranks_A"]),
        "gold_ranks_B": ";".join(str(x) for x in r["ranks_B"]),
        "coverage_A": r["coverage_A"], "coverage_B": r["coverage_B"],
        "status_A": r["res_A"].get("status", "INVALID"), "answer_A": r["res_A"].get("answer", ""),
        "citations_A": ";".join(r["res_A"].get("citations", [])),
        "status_B": r["res_B"].get("status", "INVALID"), "answer_B": r["res_B"].get("answer", ""),
        "citations_B": ";".join(r["res_B"].get("citations", [])),
        "A_correct": r["A_correct"], "B_correct": r["B_correct"],
        "A_auto": r["A_auto"], "B_auto": r["B_auto"],
        "A_note": r["A_note"], "B_note": r["B_note"],
        "verdict_change": ("B 更好" if r["B_correct"] and not r["A_correct"] else
                           "B 更差" if r["A_correct"] and not r["B_correct"] else "相同"),
    } for r in per_rows]
    dump_csv(out_dir / "per_question.csv", per_out)

    # 知识映射表
    def tri_matches_entity(t, names):
        raw = f"{t['head']} {t['tail']}"
        nv = norm_text(raw)
        return any(_alias_in(a, nv, raw) for a in names)

    km_rows = []
    for e in sorted(kmap):
        cids = sorted(kmap[e])
        et = [t for t in triples if f"{t['doc_id']}::{t['para_id']}" in cids and tri_matches_entity(t, aliases[e])]
        km_rows.append({"entity": e, "aliases": "; ".join(aliases[e]), "chunks": "; ".join(cids),
                        "n_triples": len(et),
                        "triples": "; ".join(f"({t['head']}, {t['relation']}, {t['tail']})" for t in et)})
    dump_csv(out_dir / "knowledge_index.csv", km_rows)
    (out_dir / "knowledge_map.json").write_text(
        json.dumps({e: sorted(v) for e, v in kmap.items()}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 案例表
    case_rows = []
    by_q = {r["qid"]: r for r in per_rows}
    for c in data["cases"]:
        r = by_q[c["qid"]]
        rows_a = r["rows_a"]
        gold_set = set(r["gold_paras"].split(";"))
        g_a = "; ".join(f"{x['chunk_id']}#A{x['rank_a']}" for x in rows_a if x["chunk_id"] in gold_set)
        b_order = sorted(rows_a, key=lambda x: x["rank_b"])
        g_b = "; ".join(f"{x['chunk_id']}#B{x['rank_b']}" for x in b_order if x["chunk_id"] in gold_set)
        boosted = "; ".join(f"{x['chunk_id']}(A#{x['rank_a']}→B#{x['rank_b']}, +{x['bonus']:.2f})"
                            for x in sorted([x for x in rows_a if x["bonus"] > 0], key=lambda x: x["rank_b"])) or "无"
        case_rows.append({
            "case_id": c["case_id"], "type": c["type"], "qid": c["qid"], "case_title": c["case_title"],
            "gold_rank_A": g_a, "gold_rank_B": g_b,
            "coverage_A": r["coverage_A"], "coverage_B": r["coverage_B"],
            "boosted_chunks": boosted, "kb_entities": r["kb_entities"],
            "top3_A": r["top3_A"], "top3_B": r["top3_B"],
            "A_correct": r["A_correct"], "B_correct": r["B_correct"],
            "knowledge": c["knowledge"], "attribution": c["attribution"],
        })
    dump_csv(out_dir / "cases.csv", case_rows)

    # 对问题记录汇总（不一致时列出）
    for r in per_rows:
        for t in ("A", "B"):
            if r[f"{t}_correct"] != r[f"{t}_auto"]:
                problems.append(f"{r['qid']} {t} 人工与自动判定不一致")
            if not r["res_" + t].get("valid"):
                problems.append(f"{r['qid']} {t} 回答不是合法 JSON")

    # ---------- 打印 ----------
    print(f"段落 {len(chunk_ids)}，三元组 {len(triples)}，映射实体 {len(kmap)}，问题 {len(questions)}")
    for row in metric_rows:
        a, b = row["普通RAG(A)"], row["知识辅助RAG(B)"]
        if a != "" and b != "":
            print(f"{row['指标']:<34} A={a:<8} B={b:<8} 差={row['差值(B-A)']}")
        else:
            print(f"{row['指标']:<34} {row['说明']}")
    print("检查结果：", "全部一致" if not problems else problems)
    print("产物目录：", out_dir)
    return 1 if problems else 0


# ==================== 6. 可选：用本地 BGE-M3 与 Milvus Lite 重算检索 ====================
def live_similarity(data: dict, bge_dir: Path, out_dir: Path):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(bge_dir), dtype=torch.float16 if device == "cuda" else torch.float32,
                                      local_files_only=True).to(device)
    model.eval()

    def encode(texts, max_length=1024, batch_size=8):
        vecs = []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
            with torch.no_grad():
                h = model(**enc).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            vecs.append(h.cpu().numpy())
        return np.vstack(vecs).astype("float32")

    chunk_ids = [c[0] for c in data["chunks"]]
    texts = [c[1] for c in data["chunks"]]
    questions = [q["question"] for q in data["questions"]]
    emb = encode(texts)
    qemb = encode(questions, max_length=256)
    sims = (qemb @ emb.T).astype("float32")
    builtin = np.asarray(data["sim"], dtype="float32")
    print(f"BGE-M3 重算余弦：max|Δ| = {float(np.abs(sims - builtin).max()):.2e}")

    # Milvus Lite：同一批向量建 FLAT/COSINE 集合，查 Top-10 与 numpy 结果比对
    from pymilvus import DataType, MilvusClient

    db = out_dir / "milvus_live.db"
    if db.is_dir():
        import shutil
        shutil.rmtree(db)
    elif db.exists():
        db.unlink()
    cli = MilvusClient(str(db))
    schema = cli.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=int(emb.shape[1]))
    params = cli.prepare_index_params()
    params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
    cli.create_collection(collection_name="med_chunks", schema=schema, index_params=params)
    cli.insert("med_chunks", [{"chunk_id": cid, "vector": emb[i].tolist()} for i, cid in enumerate(chunk_ids)])
    cli.flush("med_chunks")
    hits = cli.search(collection_name="med_chunks", data=qemb.tolist(), limit=TOP_K, output_fields=["chunk_id"])
    same = 0
    for i, row in enumerate(hits):
        mv_ids = {h.get("chunk_id") if isinstance(h, dict) else h.id for h in row}
        np_ids = {chunk_ids[j] for j in np.argsort(-sims[i])[:TOP_K]}
        same += int(mv_ids == np_ids)
    print(f"Milvus Lite Top-10 与 numpy 余弦集合一致：{same}/{len(questions)}")
    cli.close()
    return sims


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="实验四：普通 RAG 与知识辅助 RAG 的 20 题对照")
    ap.add_argument("--output-dir", type=Path, default=Path(tempfile.gettempdir()) / "exp04_results")
    ap.add_argument("--live-retrieval", action="store_true",
                    help="用本地 BGE-M3 重新编码并建临时 Milvus Lite 集合（需 transformers、pymilvus 与模型目录）")
    ap.add_argument("--bge-dir", type=Path, default=Path("models/bge-m3"))
    args = ap.parse_args(argv)

    data = json.loads(_DATA_JSON)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sims = data["sim"]
    if args.live_retrieval:
        sims = live_similarity(data, args.bge_dir, args.output_dir)
    return run(data, sims, args.output_dir)


# ==================== 7. 内置数据 ====================
# chunks: [chunk_id, 段落原文]（12 篇摘要、51 段）
# triples: [doc_id, para_id, head, relation, tail, evidence]（实验三已核验的 11 条）
# aliases: 实体别名组
# sim: 20×51 余弦相似度（问题向量与段落向量，行顺序同 questions）
# questions: 20 题（题型、金标段落、自动核验术语组）
# responses: {qid: [A 路原始输出, B 路原始输出]}
# manual: {qid: [A 判对, B 判对, A 备注, B 备注]}
# expected_top3: {qid: [A 路 Top-3, B 路 Top-3]}，用于核对重算结果
# cases: 四个案例的标题、知识记录与归因
_DATA_JSON = r"""{"chunks":[["doc_01::para_01","Background: Most patients with non-small-cell lung cancer have no response to the tyrosine kinase inhibitor gefitinib, which targets the epidermal growth factor receptor (EGFR). However, about 10 percent of patients have a rapid and often dramatic clinical response. The molecular mechanisms underlying sensitivity to gefitinib are unknown."],["doc_01::para_02","Methods: We searched for mutations in the EGFR gene in primary tumors from patients with non-small-cell lung cancer who had a response to gefitinib, those who did not have a response, and those who had not been exposed to gefitinib. The functional consequences of identified mutations were evaluated after the mutant proteins were expressed in cultured cells."],["doc_01::para_03","Results: Somatic mutations were identified in the tyrosine kinase domain of the EGFR gene in eight of nine patients with gefitinib-responsive lung cancer, as compared with none of the seven patients with no response (P<0.001). Mutations were either small, in-frame deletions or amino acid substitutions clustered around the ATP-binding pocket of the tyrosine kinase domain. Similar mutations were detected in tumors from 2 of 25 patients with primary non-small-cell lung cancer who had not been exposed to gefitinib (8 percent). All mutations were heterozygous, and identical mutations were observed in multiple patients, suggesting an additive specific gain of function. In vitro, EGFR mutants demonstrated enhanced tyrosine kinase activity in response to epidermal growth factor and increased sensitivity to inhibition by gefitinib."],["doc_01::para_04","Conclusions: A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib. These mutations lead to increased growth factor signaling and confer susceptibility to the inhibitor. Screening for such mutations in lung cancers may identify patients who will have a response to gefitinib."],["doc_02::para_01","Background: Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations. The clinical utility of this agent, however, faces considerable constraints due to the unavoidable emergence of acquired resistance mechanisms. Understanding the molecular basis of osimertinib resistance holds paramount importance for determining optimal follow-up treatment approaches."],["doc_02::para_02","Methods: Clinical information from 86 lung adenocarcinoma patients carrying EGFR T790M mutations who showed disease advancement following osimertinib therapy was examined retrospectively, spanning the period from January 2018 through December 2023. Genomic characterization was conducted via next-generation sequencing on tissue or liquid biopsy specimens collected after resistance developed. Protein expression alterations were assessed through immunohistochemical staining, while critical resistance pathways underwent validation using cell line models."],["doc_02::para_03","Results: Among the 86-patient cohort, the median duration before disease progression reached 14.2 months. Genomic characterization identified these predominant resistance pathways: C797S mutations in EGFR (23.3%), amplification of MET (15.1%), amplification of HER2 (8.1%), mutations in PIK3CA (7.0%), transformation to small cell lung cancer (9.3%), and epithelial-mesenchymal transition (12.8%). Concurrent presence of multiple resistance mechanisms was detected in 24.4% of the patient population. Within the C797S mutation subset, 65.0% exhibited C797S/T790M in cis arrangement, 30.0% demonstrated trans arrangement, and 5.0% showed mixed configurations. Laboratory validation established that MET amplification confers resistance via bypass activation of both ERK and AKT signaling cascades. The poorest clinical outcomes were observed among patients undergoing histological transformation (median overall survival from confirmed progression: 8.3 months)."],["doc_02::para_04","Conclusion: Remarkable heterogeneity characterizes the resistance mechanisms emerging against osimertinib in EGFR T790M-positive lung adenocarcinoma, with EGFR secondary mutations, bypass signaling pathway activation, and histological transformation representing the primary categories. Detection of specific resistance mechanisms enables tailored subsequent therapeutic approaches, with potential outcome improvements achievable through combination strategies incorporating targeted agents or immunotherapy."],["doc_03::para_01","Background: The HER2 gene, which encodes the growth factor receptor HER2, is amplified and HER2 is overexpressed in 25 to 30 percent of breast cancers, increasing the aggressiveness of the tumor."],["doc_03::para_02","Methods: We evaluated the efficacy and safety of trastuzumab, a recombinant monoclonal antibody against HER2, in women with metastatic breast cancer that overexpressed HER2. We randomly assigned 234 patients to receive standard chemotherapy alone and 235 patients to receive standard chemotherapy plus trastuzumab. Patients who had not previously received adjuvant (postoperative) therapy with an anthracycline were treated with doxorubicin (or epirubicin in the case of 36 women) and cyclophosphamide alone (138 women) or with trastuzumab (143 women). Patients who had previously received adjuvant anthracycline were treated with paclitaxel alone (96 women) or paclitaxel with trastuzumab (92 women)."],["doc_03::para_03","Results: The addition of trastuzumab to chemotherapy was associated with a longer time to disease progression (median, 7.4 vs. 4.6 months; P<0.001), a higher rate of objective response (50 percent vs. 32 percent, P<0.001), a longer duration of response (median, 9.1 vs. 6.1 months; P<0.001), a lower rate of death at 1 year (22 percent vs. 33 percent, P=0.008), longer survival (median survival, 25.1 vs. 20.3 months; P=0.01), and a 20 percent reduction in the risk of death. The most important adverse event was cardiac dysfunction of New York Heart Association class III or IV, which occurred in 27 percent of the group given an anthracycline, cyclophosphamide, and trastuzumab; 8 percent of the group given an anthracycline and cyclophosphamide alone; 13 percent of the group given paclitaxel and trastuzumab; and 1 percent of the group given paclitaxel alone. Although the cardiotoxicity was potentially severe and, in some cases, life-threatening, the symptoms generally improved with standard medical management."],["doc_03::para_04","Conclusions: Trastuzumab increases the clinical benefit of first-line chemotherapy in metastatic breast cancer that overexpresses HER2."],["doc_04::para_01","Background: Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."],["doc_04::para_02","Methods: We conducted a phase 3 randomized clinical trial comparing vemurafenib with dacarbazine in 675 patients with previously untreated, metastatic melanoma with the BRAF V600E mutation. Patients were randomly assigned to receive either vemurafenib (960 mg orally twice daily) or dacarbazine (1000 mg per square meter of body-surface area intravenously every 3 weeks). Coprimary end points were rates of overall and progression-free survival. Secondary end points included the response rate, response duration, and safety. A final analysis was planned after 196 deaths and an interim analysis after 98 deaths."],["doc_04::para_03","Results: At 6 months, overall survival was 84% (95% confidence interval [CI], 78 to 89) in the vemurafenib group and 64% (95% CI, 56 to 73) in the dacarbazine group. In the interim analysis for overall survival and final analysis for progression-free survival, vemurafenib was associated with a relative reduction of 63% in the risk of death and of 74% in the risk of either death or disease progression, as compared with dacarbazine (P<0.001 for both comparisons). After review of the interim analysis by an independent data and safety monitoring board, crossover from dacarbazine to vemurafenib was recommended. Response rates were 48% for vemurafenib and 5% for dacarbazine. Common adverse events associated with vemurafenib were arthralgia, rash, fatigue, alopecia, keratoacanthoma or squamous-cell carcinoma, photosensitivity, nausea, and diarrhea; 38% of patients required dose modification because of toxic effects."],["doc_04::para_04","Conclusions: Vemurafenib produced improved rates of overall and progression-free survival in patients with previously untreated melanoma with the BRAF V600E mutation. (Funded by Hoffmann-La Roche; BRIM-3 ClinicalTrials.gov number, NCT01006980.)."],["doc_05::para_01","PURPOSE Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients. KRAS mutations account for approximately 30% to 40% patients who are not responsive. The serine-threonine kinase BRAF is the principal effector of KRAS."],["doc_05::para_02","We hypothesized that, in KRAS wild-type patients, BRAF mutations could have a predictive/prognostic value. PATIENTS AND METHODS We retrospectively analyzed objective tumor responses, time to progression, overall survival (OS), and the mutational status of KRAS and BRAF in 113 tumors from cetuximab- or panitumumab-treated metastatic CRC patients. The effect of the BRAF V600E mutation on cetuximab or panitumumab response was also assessed using cellular models of CRC."],["doc_05::para_03","Results KRAS mutations were present in 30% of the patients and were associated with resistance to cetuximab or panitumumab (P = .011). The BRAF V600E mutation was detected in 11 of 79 patients who had wild-type KRAS. None of the BRAF-mutated patients responded to treatment, whereas none of the responders carried BRAF mutations (P = .029)."],["doc_05::para_04","BRAF-mutated patients had significantly shorter progression-free survival (P = .011) and OS (P < .0001) than wild-type patients. In CRC cells, the introduction of BRAF V600E allele impaired the therapeutic effect of cetuximab or panitumumab. Treatment with the BRAF inhibitor sorafenib restored sensitivity to panitumumab or cetuximab of CRC cells carrying the V600E allele."],["doc_05::para_05","CONCLUSION BRAF wild-type is required for response to panitumumab or cetuximab and could be used to select patients who are eligible for the treatment. Double-hit therapies aimed at simultaneous inhibition of epidermal growth factor receptor and BRAF warrant exploration in CRC patients carrying the V600E oncogenic mutation."],["doc_06::para_01","Objective: Maintenance therapy with poly(adenosine diphosphate-ribose) polymerase inhibitors following first-line platinum-based chemotherapy has improved survival outcomes in patients with BRCA-mutated advanced epithelial ovarian cancer. Although pre-clinical data support a synergistic interaction between poly(adenosine diphosphate-ribose) polymerase inhibitors and platinum agents, the clinical value of their concurrent administration in the neoadjuvant setting remains unclear. This study evaluated the feasibility and efficacy of adding olaparib to neoadjuvant chemotherapy in patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer."],["doc_06::para_02","Methods: This open-label, single-arm phase II study (NCT04261465) enrolled 36 patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer. Patients received three cycles of neoadjuvant chemotherapy with weekly carboplatin (area under the curve 2) and paclitaxel (60 mg/m 2 on days 1, 8, and 15 of a 28-day cycle), administered concurrently with intermittent oral olaparib 150 mg twice daily (300 mg/d) on days 1 to 3, 8 to 10, 15 to 17, and 22 to 24. The primary end point was complete pathological response at interval debulking surgery with ≥5 complete pathological responses among 35 patients required for the study to be considered positive. Secondary end points included objective response rate, progression-free survival, overall survival, and safety."],["doc_06::para_03","Results: Among 35 patients who received at least two cycles of neoadjuvant therapy, complete pathological response was achieved in three patients (8.6%). The overall response rate was 89%, assessed at the completion of neoadjuvant treatment prior to interval debulking surgery. At a median follow-up of 42.9 months, median progression-free survival was 39.7 months (95% confidence interval 22.4 to not reached), while median overall survival was not reached (95% confidence interval 47.6 to not reached). Treatment-related adverse events occurred in 86% of patients. Dose reductions were required in 58%, and treatment discontinuation occurred in 11% of patients."],["doc_06::para_04","Conclusions: Concurrent administration of olaparib with platinum-based neoadjuvant chemotherapy did not increase complete pathological response. These findings suggest that the benefit of poly(adenosine diphosphate-ribose) polymerase inhibitors in BRCA-mutated advanced epithelial ovarian cancer may be driven mainly by post-chemotherapy maintenance rather than concurrent neoadjuvant use."],["doc_07::para_01","Background: In patients with type 2 diabetes, intensive blood-glucose control with insulin or sulphonylurea therapy decreases progression of microvascular disease and may also reduce the risk of heart attacks. This study investigated whether intensive glucose control with metformin has any specific advantage or disadvantage."],["doc_07::para_02","Methods: Of 4075 patients recruited to UKPDS in 15 centres, 1704 overweight (>120% ideal bodyweight) patients with newly diagnosed type 2 diabetes, mean age 53 years, had raised fasting plasma glucose (FPG; 6.1-15.0 mmol/L) without hyperglycaemic symptoms after 3 months' initial diet. 753 were included in a randomised controlled trial, median duration 10.7 years, of conventional policy, primarily with diet alone (n=411) versus intensive blood-glucose control policy with metformin, aiming for FPG below 6 mmol/L (n=342). A secondary analysis compared the 342 patients allocated metformin with 951 overweight patients allocated intensive blood-glucose control with chlorpropamide (n=265), glibenclamide (n=277), or insulin (n=409). The primary outcome measures were aggregates of any diabetes-related clinical endpoint, diabetes-related death, and all-cause mortality. In a supplementary randomised controlled trial, 537 non-overweight and overweight patients, mean age 59 years, who were already on maximum sulphonylurea therapy but had raised FPG (6.1-15.0 mmol/L) were allocated continuing sulphonylurea therapy alone (n=269) or addition of metformin (n=268)."],["doc_07::para_03","Findings: Median glycated haemoglobin (HbA1c) was 7.4% in the metformin group compared with 8.0% in the conventional group. Patients allocated metformin, compared with the conventional group, had risk reductions of 32% (95% CI 13-47, p=0.002) for any diabetes-related endpoint, 42% for diabetes-related death (9-63, p=0.017), and 36% for all-cause mortality (9-55, p=0.011). Among patients allocated intensive blood-glucose control, metformin showed a greater effect than chlorpropamide, glibenclamide, or insulin for any diabetes-related endpoint (p=0.0034), all-cause mortality (p=0.021), and stroke (p=0.032). Early addition of metformin in sulphonylurea-treated patients was associated with an increased risk of diabetes-related death (96% increased risk [95% CI 2-275], p=0.039) compared with continued sulphonylurea alone. A combined analysis of the main and supplementary studies showed fewer metformin-allocated patients having diabetes-related endpoints (risk reduction 19% [2-33], p=0.033). Epidemiological assessment of the possible association of death from diabetes-related causes with the concurrent therapy of diabetes in 4416 patients did not show an increased risk in diabetes-related death in patients treated with a combination of sulphonylurea and metformin (risk reduction 5% [-33 to 32], p=0.78)."],["doc_07::para_04","Interpretation: Since intensive glucose control with metformin appears to decrease the risk of diabetes-related endpoints in overweight diabetic patients, and is associated with less weight gain and fewer hypoglycaemic attacks than are insulin and sulphonylureas, it may be the first-line pharmacological therapy of choice in these patients."],["doc_08::para_01","Background: Helicobacter pylori infection affects nearly half of the global population and is a major cause of peptic ulcer disease and gastric cancer. Increasing antibiotic resistance, particularly to clarithromycin, has reduced the efficacy of standard triple therapy, necessitating evaluation of alternative regimens and adjunctive therapies."],["doc_08::para_02","Objectives: To compare the eradication rates and safety of clarithromycin- and levofloxacin-based triple therapy, with and without adjunctive lactoferrin."],["doc_08::para_03","Methods: In this randomized, open-label, 2 × 2 factorial trial, 160 adult patients with confirmed H. pylori infection were allocated equally into four groups: clarithromycin-based triple therapy, levofloxacin-based triple therapy, and each regimen combined with lactoferrin. Treatments were administered for 14 days. Eradication was assessed using stool antigen testing four weeks after therapy. Analysis was performed according to the intention-to-treat principle."],["doc_08::para_04","Results: Eradication rates were 72.5% in both the clarithromycin and levofloxacin groups, compared with 90.0% and 97.5% in the corresponding lactoferrin-supplemented groups, respectively (p = 0.003). Lactoferrin significantly improved eradication rates (72.5% vs. 93.8%, p < 0.001). No significant difference was observed between antibiotic regimens alone (p = 0.673). Adverse events were mild and comparable across groups."],["doc_08::para_05","Conclusion: Adjunctive lactoferrin significantly enhances H. pylori eradication rates when combined with standard triple therapy, regardless of antibiotic backbone. The evidence proves that lactoferrin should function as an effective adjunct in eradication regimens, particularly in settings of increasing antibiotic resistance."],["doc_09::para_01","Background: Quinquennial overviews (1985-2000) of the randomised trials in early breast cancer have assessed the 5 year and 10-year effects of various systemic adjuvant therapies on breast cancer recurrence and survival. Here, we report the 10-year and 15-year effects."],["doc_09::para_02","Methods: Collaborative meta-analyses were undertaken of 194 unconfounded randomised trials of adjuvant chemotherapy or hormonal therapy that began by 1995. Many trials involved CMF (cyclophosphamide, methotrexate, fluorouracil), anthracycline-based combinations such as FAC (fluorouracil, doxorubicin, cyclophosphamide) or FEC (fluorouracil, epirubicin, cyclophosphamide), tamoxifen, or ovarian suppression: none involved taxanes, trastuzumab, raloxifene, or modern aromatase inhibitors."],["doc_09::para_03","Findings: Allocation to about 6 months of anthracycline-based polychemotherapy (eg, with FAC or FEC) reduces the annual breast cancer death rate by about 38% (SE 5) for women younger than 50 years of age when diagnosed and by about 20% (SE 4) for those of age 50-69 years when diagnosed, largely irrespective of the use of tamoxifen and of oestrogen receptor (ER) status, nodal status, or other tumour characteristics. Such regimens are significantly (2p=0.0001 for recurrence, 2p<0.00001 for breast cancer mortality) more effective than CMF chemotherapy. Few women of age 70 years or older entered these chemotherapy trials. For ER-positive disease only, allocation to about 5 years of adjuvant tamoxifen reduces the annual breast cancer death rate by 31% (SE 3), largely irrespective of the use of chemotherapy and of age (<50, 50-69, > or =70 years), progesterone receptor status, or other tumour characteristics. 5 years is significantly (2p<0.00001 for recurrence, 2p=0.01 for breast cancer mortality) more effective than just 1-2 years of tamoxifen. For ER-positive tumours, the annual breast cancer mortality rates are similar during years 0-4 and 5-14, as are the proportional reductions in them by 5 years of tamoxifen, so the cumulative reduction in mortality is more than twice as big at 15 years as at 5 years after diagnosis. These results combine six meta-analyses: anthracycline-based versus no chemotherapy (8000 women); CMF-based versus no chemotherapy (14,000); anthracycline-based versus CMF-based chemotherapy (14,000); about 5 years of tamoxifen versus none (15,000); about 1-2 years of tamoxifen versus none (33,000); and about 5 years versus 1-2 years of tamoxifen (18,000). Finally, allocation to ovarian ablation or suppression (8000 women) also significantly reduces breast cancer mortality, but appears to do so only in the absence of other systemic treatments. For middle-aged women with ER-positive disease (the commonest type of breast cancer), the breast cancer mortality rate throughout the next 15 years would be approximately halved by 6 months of anthracycline-based chemotherapy (with a combination such as FAC or FEC) followed by 5 years of adjuvant tamoxifen. For, if mortality reductions of 38% (age <50 years) and 20% (age 50-69 years) from such chemotherapy were followed by a further reduction of 31% from tamoxifen in the risks that remain, the final mortality reductions would be 57% and 45%, respectively (and, the trial results could well have been somewhat stronger if there had been full compliance with the allocated treatments). Overall survival would be comparably improved, since these treatments have relatively small effects on mortality from the aggregate of all other causes."],["doc_09::para_04","Interpretation: Some of the widely practicable adjuvant drug treatments that were being tested in the 1980s, which substantially reduced 5-year recurrence rates (but had somewhat less effect on 5-year mortality rates), also substantially reduce 15-year mortality rates. Further improvements in long-term survival could well be available from newer drugs, or better use of older drugs."],["doc_10::para_01","Importance: Gastrointestinal stromal tumors (GISTs) harboring KIT exon 9 mutations represent a biologically distinct subgroup with reduced sensitivity to standard-dose imatinib in the advanced setting. The benefit of adjuvant imatinib in this population remains uncertain."],["doc_10::para_02","Objective: To evaluate the association between adjuvant imatinib and recurrence-free survival (RFS) and overall survival (OS) in patients with resected GISTs with KIT exon 9 mutations."],["doc_10::para_03","Design, setting, and participants: This international, multicenter cohort study included patients with localized, molecularly confirmed GISTs with KIT exon 9 mutations who underwent curative-intent surgery between January 1990 and July 2022 at 35 referral centers in Europe, the US, and Japan, or were registered in the Life Raft Group database. The analysis took place between January 2025 and November 2025."],["doc_10::para_04","Exposures: Adjuvant imatinib initiated after curative surgery, modeled as a time-dependent covariate to account for immortal time bias."],["doc_10::para_05","Main outcomes and measures: The primary end points were RFS (time from surgery to recurrence or death) and OS (time from surgery to death) in the full cohort and in the high-risk subgroup defined by modified National Institutes of Health (mNIH) criteria. Multivariable Cox regression models included established prognostic covariates and cluster-robust standard errors. Overlap weighting (OW) based on propensity scores was used as a causal inference model. Secondary analyses evaluated 400 mg/d vs 800 mg/d dosing in the mNIH high-risk subgroup."],["doc_10::para_06","Results: A total of 367 patients were included, 187 (51.0%) male and 180 (49%) female, with a mean (SD) age of 56 (13) years. Among these, 91 (24.8%) were observed and 276 (75.2%) received adjuvant imatinib (median [IQR] duration, 27.3 [13.5-36.0] months; 116 [42.0%] treated ≥3 years). Consistent with a cytostatic activity, adjuvant imatinib in the full cohort was associated with a reduced early hazard of recurrence or death (HR, 0.19; 95% CI, 0.10-0.36), with attenuation over time (time-interaction hazard ratio [HR], 1.85 per log-year). Treatment was also associated with improved OS (HR, 0.37; 95% CI, 0.17-0.83). Similar results were obtained when limiting the analysis to patients with mNIH high-risk disease. OW models and sensitivity analyses confirmed similar associations with RFS and OS. Among 257 patients with mNIH high-risk disease receiving imatinib, no significant difference was observed between 400 mg/d and 800 mg/d dosing."],["doc_10::para_07","Conclusion and relevance: In this large international cohort study of resected GISTs with KIT exon 9 mutations, adjuvant imatinib was independently associated with delayed recurrence and improved survival. These findings support the use of adjuvant imatinib in mNIH high-risk GISTs with KIT exon 9 mutations and underscore the need for prospective studies to define optimal dosing and treatment duration."],["doc_11::para_01","Background: Warfarin reduces the risk of stroke in patients with atrial fibrillation but increases the risk of hemorrhage and is difficult to use. Dabigatran is a new oral direct thrombin inhibitor."],["doc_11::para_02","Methods: In this noninferiority trial, we randomly assigned 18,113 patients who had atrial fibrillation and a risk of stroke to receive, in a blinded fashion, fixed doses of dabigatran--110 mg or 150 mg twice daily--or, in an unblinded fashion, adjusted-dose warfarin. The median duration of the follow-up period was 2.0 years. The primary outcome was stroke or systemic embolism."],["doc_11::para_03","Results: Rates of the primary outcome were 1.69% per year in the warfarin group, as compared with 1.53% per year in the group that received 110 mg of dabigatran (relative risk with dabigatran, 0.91; 95% confidence interval [CI], 0.74 to 1.11; P<0.001 for noninferiority) and 1.11% per year in the group that received 150 mg of dabigatran (relative risk, 0.66; 95% CI, 0.53 to 0.82; P<0.001 for superiority). The rate of major bleeding was 3.36% per year in the warfarin group, as compared with 2.71% per year in the group receiving 110 mg of dabigatran (P=0.003) and 3.11% per year in the group receiving 150 mg of dabigatran (P=0.31). The rate of hemorrhagic stroke was 0.38% per year in the warfarin group, as compared with 0.12% per year with 110 mg of dabigatran (P<0.001) and 0.10% per year with 150 mg of dabigatran (P<0.001). The mortality rate was 4.13% per year in the warfarin group, as compared with 3.75% per year with 110 mg of dabigatran (P=0.13) and 3.64% per year with 150 mg of dabigatran (P=0.051)."],["doc_11::para_04","Conclusions: In patients with atrial fibrillation, dabigatran given at a dose of 110 mg was associated with rates of stroke and systemic embolism that were similar to those associated with warfarin, as well as lower rates of major hemorrhage. Dabigatran administered at a dose of 150 mg, as compared with warfarin, was associated with lower rates of stroke and systemic embolism but similar rates of major hemorrhage. (ClinicalTrials.gov number, NCT00262600.)"],["doc_12::para_01","Hereditary breast and ovarian cancer (HBOC) syndrome is caused by germline mutations in the BRCA1 and BRCA2 genes, which play critical roles in DNA double-strand break repair. Pathogenic variants (PVs) in these genes lead to homologous recombination deficiency (HRD), genomic instability, and increased cancer risk. BRCA1-associated breast cancers are predominantly triple-negative breast cancer (TNBC) with aggressive behavior, and BRCA2-mutated cases are mostly hormone receptor-positive and share similarities with sporadic luminal tumors."],["doc_12::para_02","Genetic testing for BRCA PVs is crucial for identifying at-risk individuals and enabling risk-reducing interventions and personalized treatment strategies. In this review, we discuss the carcinogenic form and characteristics of BRCA PV-carrier breast cancer, focusing on BRCA-associated hereditary breast cancer and addressing its clinical characteristics and molecular mechanisms. Personalized treatment approaches that integrate patients' BRCA status with their tumor biology are essential for optimizing patient outcomes."]],"triples":[["doc_01","para_03","epidermal growth factor receptor","突变","non-small-cell lung cancer","Somatic mutations were identified in the tyrosine kinase domain of the EGFR gene in eight of nine patients with gefitinib-responsive lung cancer, as compared with none of the seven patients with no response (P<0.001)."],["doc_01","para_04","tyrosine kinase inhibitor gefitinib","治疗","non-small-cell lung cancer","A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib."],["doc_02","para_01","osimertinib","治疗","NSCLC patients harboring EGFR T790M mutations","Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations."],["doc_03","para_02","trastuzumab","治疗","metastatic breast cancer that overexpresses HER2","We evaluated the efficacy and safety of trastuzumab, a recombinant monoclonal antibody against HER2, in women with metastatic breast cancer that overexpressed HER2."],["doc_04","para_01","vemurafenib","治疗","melanoma","Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."],["doc_05","para_01","panitumumab","治疗","metastatic colorectal cancer","Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients."],["doc_06","para_01","olaparib","治疗","BRCA-mutated advanced epithelial ovarian cancer","Maintenance therapy with poly(adenosine diphosphate-ribose) polymerase inhibitors following first-line platinum-based chemotherapy has improved survival outcomes in patients with BRCA-mutated advanced epithelial ovarian cancer."],["doc_07","para_02","metformin","治疗","type 2 diabetes","Of 4075 patients recruited to UKPDS in 15 centres, 1704 overweight (>120% ideal bodyweight) patients with newly diagnosed type 2 diabetes, mean age 53 years, had raised fasting plasma glucose (FPG; 6.1-15.0 mmol/L) without hyperglycaemic symptoms after 3 months' initial diet."],["doc_09","para_03","anthracycline-based polychemotherapy","治疗","breast cancer","Allocation to about 6 months of anthracycline-based polychemotherapy (eg, with FAC or FEC) reduces the annual breast cancer death rate by about 38% (SE 5) for women younger than 50 years of age when diagnosed and by about 20% (SE 4) for those of age 50-69 years when diagnosed, largely irrespective of the use of tamoxifen and of oestrogen receptor (ER) status, nodal status, or other tumour characteristics."],["doc_09","para_03","adjuvant tamoxifen","治疗","breast cancer","For ER-positive disease only, allocation to about 5 years of adjuvant tamoxifen reduces the annual breast cancer death rate by 31% (SE 3), largely irrespective of the use of chemotherapy and of age (<50, 50-69, > or =70 years), progesterone receptor status, or other tumour characteristics."],["doc_11","para_02","Dabigatran","治疗","atrial fibrillation","In this noninferiority trial, we randomly assigned 18,113 patients who had atrial fibrillation and a risk of stroke to receive, in a blinded fashion, fixed doses of dabigatran--110 mg or 150 mg twice daily--or, in an unblinded fashion, adjusted-dose warfarin."]],"aliases":{"EGFR":["egfr","epidermal growth factor receptor","表皮生长因子受体"],"NSCLC":["nsclc","non-small-cell lung cancer","non small cell lung cancer","非小细胞肺癌"],"gefitinib":["gefitinib","吉非替尼"],"osimertinib":["osimertinib","奥希替尼"],"EGFR T790M":["t790m","egfr t790m","t790m 突变","t790m突变"],"trastuzumab":["trastuzumab","曲妥珠单抗","赫赛汀"],"HER2":["her2","human epidermal growth factor receptor 2"],"vemurafenib":["vemurafenib","维莫非尼"],"melanoma":["melanoma","黑色素瘤"],"panitumumab":["panitumumab","帕尼单抗"],"colorectal cancer":["colorectal cancer"," crc","crc ","结直肠癌","结肠癌","直肠癌"],"olaparib":["olaparib","奥拉帕利"],"BRCA":["brca","brca1","brca2","brca 突变","brca突变"],"ovarian cancer":["ovarian cancer","卵巢癌"],"metformin":["metformin","二甲双胍"],"type 2 diabetes":["type 2 diabetes","t2d","2型糖尿病","二型糖尿病"],"anthracycline":["anthracycline","anthracycline-based","蒽环类"],"tamoxifen":["tamoxifen","他莫昔芬"],"breast cancer":["breast cancer","乳腺癌"],"dabigatran":["dabigatran","达比加群"],"atrial fibrillation":["atrial fibrillation","房颤","心房颤动"]},"sim":[[0.7063379883766174,0.7317330241203308,0.7098299860954285,0.7701849937438965,0.49665001034736633,0.571295976638794,0.5283330082893372,0.574072003364563,0.39769798517227173,0.4036400020122528,0.40123799443244934,0.413441002368927,0.5132899880409241,0.4740549921989441,0.4501749873161316,0.5187609791755676,0.4945490062236786,0.4991919994354248,0.5017409920692444,0.4764910042285919,0.430527001619339,0.4252279996871948,0.4449230134487152,0.3836970031261444,0.42526599764823914,0.37570199370384216,0.4383159875869751,0.4279249906539917,0.39906400442123413,0.41279199719429016,0.3748199939727783,0.3508619964122772,0.3814760148525238,0.3409389853477478,0.40591099858283997,0.38290101289749146,0.429749995470047,0.3547770082950592,0.49156200885772705,0.49563801288604736,0.428943008184433,0.3511050045490265,0.40423399209976196,0.4473080039024353,0.4424990117549896,0.4297029972076416,0.4868159890174866,0.426131010055542,0.44477298855781555,0.40425801277160645,0.3982029855251312],[0.465052992105484,0.441197007894516,0.4597190022468567,0.48938700556755066,0.7362629771232605,0.5973470211029053,0.40235498547554016,0.6022220253944397,0.3089430034160614,0.4238460063934326,0.412092000246048,0.4052160084247589,0.4525279998779297,0.4322589933872223,0.387376993894577,0.45108500123023987,0.47498399019241333,0.4084070026874542,0.39014801383018494,0.42135900259017944,0.4219520092010498,0.4380989968776703,0.48321598768234253,0.36389198899269104,0.39868101477622986,0.3865030109882355,0.41464999318122864,0.41230499744415283,0.39618000388145447,0.378836989402771,0.37055298686027527,0.37113499641418457,0.3931019902229309,0.3601430058479309,0.3169200122356415,0.36739298701286316,0.40987101197242737,0.33812201023101807,0.42050600051879883,0.4616900086402893,0.39431801438331604,0.33738499879837036,0.4171000123023987,0.4615580141544342,0.4285939931869507,0.40500199794769287,0.4516800045967102,0.39639100432395935,0.39042899012565613,0.3253999948501587,0.32675498723983765],[0.4174560010433197,0.3576579988002777,0.34188199043273926,0.41926801204681396,0.454569011926651,0.4312779903411865,0.3700070083141327,0.45688000321388245,0.33292898535728455,0.6060140132904053,0.5211459994316101,0.5431510210037231,0.43139100074768066,0.3886919915676117,0.3559759855270386,0.3516579866409302,0.49492698907852173,0.4670509994029999,0.4554489850997925,0.4551909863948822,0.4799700081348419,0.36753201484680176,0.3743489980697632,0.3251360058784485,0.3461250066757202,0.39138999581336975,0.3631789982318878,0.3744490146636963,0.38669899106025696,0.3735109865665436,0.37046799063682556,0.3249259889125824,0.36737799644470215,0.34576699137687683,0.28958800435066223,0.39308199286460876,0.3583950102329254,0.328031986951828,0.402521014213562,0.41185998916625977,0.3196370005607605,0.37018099427223206,0.3719240128993988,0.3822619915008545,0.38956499099731445,0.3798559904098511,0.35589799284935,0.3346090018749237,0.3052789866924286,0.3038190007209778,0.2964690029621124],[0.4024670124053955,0.38294199109077454,0.428398996591568,0.4064350128173828,0.38402000069618225,0.43348199129104614,0.5200049877166748,0.41583898663520813,0.33879199624061584,0.45841699838638306,0.5266540050506592,0.3894439935684204,0.6429749727249146,0.7083650231361389,0.7177039980888367,0.6403899788856506,0.47819599509239197,0.5226669907569885,0.5459539890289307,0.5883349776268005,0.46633100509643555,0.46155300736427307,0.5183749794960022,0.4956960082054138,0.4349310100078583,0.31482499837875366,0.41130998730659485,0.4429140090942383,0.3180580139160156,0.3148140013217926,0.3933979868888855,0.35929399728775024,0.5063260197639465,0.3380480110645294,0.41352400183677673,0.40489301085472107,0.5593090057373047,0.37111398577690125,0.36389899253845215,0.41432198882102966,0.37546300888061523,0.3400149941444397,0.42178499698638916,0.46528199315071106,0.3998570144176483,0.4379819929599762,0.5266950130462646,0.5434280037879944,0.45337599515914917,0.3667660057544708,0.343423992395401],[0.4764479994773865,0.4768970012664795,0.4828310012817383,0.49715301394462585,0.4262090027332306,0.45392298698425293,0.46435099840164185,0.44471800327301025,0.34564998745918274,0.4926629960536957,0.4779280126094818,0.4764750003814697,0.6380680203437805,0.5693579912185669,0.4668309986591339,0.573170006275177,0.6380749940872192,0.7270010113716125,0.7243490219116211,0.6935529708862305,0.6657660007476807,0.49216800928115845,0.48611798882484436,0.3779999911785126,0.4763129949569702,0.34767401218414307,0.3593609929084778,0.3977479934692383,0.35760700702667236,0.3834260106086731,0.38551899790763855,0.32835298776626587,0.40356799960136414,0.3336940109729767,0.4066280126571655,0.414002001285553,0.45843300223350525,0.3460899889469147,0.40698400139808655,0.4404979944229126,0.3617449998855591,0.33890101313591003,0.3639039993286133,0.401652991771698,0.3984239995479584,0.36643698811531067,0.3933370113372803,0.385547012090683,0.36832499504089355,0.3914549946784973,0.405925989151001],[0.43932101130485535,0.42993199825286865,0.4261760115623474,0.4600760042667389,0.45909199118614197,0.45414501428604126,0.4332579970359802,0.4098530113697052,0.43272700905799866,0.48169100284576416,0.46847501397132874,0.47293201088905334,0.48771798610687256,0.4743860065937042,0.48439401388168335,0.5255209803581238,0.47888898849487305,0.46948298811912537,0.43878400325775146,0.4808270037174225,0.42931100726127625,0.6408939957618713,0.6507419943809509,0.505316972732544,0.6683170199394226,0.4136359989643097,0.458763986825943,0.48715999722480774,0.406605988740921,0.4512079954147339,0.4465219974517822,0.41855698823928833,0.4820989966392517,0.4549590051174164,0.43688398599624634,0.46540701389312744,0.4547320008277893,0.41728299856185913,0.3864920139312744,0.46219000220298767,0.3742929995059967,0.3856540024280548,0.44495800137519836,0.4956679940223694,0.42620599269866943,0.40108999609947205,0.4287849962711334,0.44093701243400574,0.36852601170539856,0.4794600009918213,0.4727410078048706],[0.43188899755477905,0.4037509858608246,0.43065598607063293,0.4392170011997223,0.40393200516700745,0.41807499527931213,0.4954630136489868,0.4041590094566345,0.408966988325119,0.4916839897632599,0.5344589948654175,0.4843539893627167,0.4599660038948059,0.5077040195465088,0.5103679895401001,0.44685500860214233,0.4140399992465973,0.41286700963974,0.3957659900188446,0.43618398904800415,0.36980000138282776,0.4385330080986023,0.4833120107650757,0.5162609815597534,0.4241369962692261,0.7295560240745544,0.7220950126647949,0.7325620055198669,0.731124997138977,0.457379013299942,0.46150100231170654,0.434689998626709,0.5236459970474243,0.4487850069999695,0.41258299350738525,0.4185220003128052,0.489529013633728,0.5118700265884399,0.408720999956131,0.45329299569129944,0.41173699498176575,0.3848879933357239,0.5428580045700073,0.5333260297775269,0.4492430090904236,0.5133190155029297,0.5366340279579163,0.526308000087738,0.48576200008392334,0.3645409941673279,0.3415530025959015],[0.429502010345459,0.3920390009880066,0.4172680079936981,0.41911399364471436,0.4209829866886139,0.39786699414253235,0.40453100204467773,0.3797360062599182,0.35883599519729614,0.454010009765625,0.48055601119995117,0.40813300013542175,0.4401029944419861,0.4298950135707855,0.4211139976978302,0.41984298825263977,0.42000699043273926,0.37359198927879333,0.38193199038505554,0.4359480142593384,0.4126400053501129,0.44126400351524353,0.4156489968299866,0.40763700008392334,0.4360100030899048,0.4569379985332489,0.4458779990673065,0.507627010345459,0.43964800238609314,0.46989598870277405,0.5214369893074036,0.462554007768631,0.573714017868042,0.5809659957885742,0.3695079982280731,0.43531298637390137,0.4569230079650879,0.40119999647140503,0.3480750024318695,0.36185699701309204,0.36807599663734436,0.3292750120162964,0.41459399461746216,0.42901599407196045,0.3761959969997406,0.40440401434898376,0.40706300735473633,0.41740500926971436,0.3874930143356323,0.3427000045776367,0.3353370130062103],[0.45226699113845825,0.4142889976501465,0.4478999972343445,0.4349679946899414,0.4150190055370331,0.4588870108127594,0.5278930068016052,0.39566200971603394,0.45521700382232666,0.5022779703140259,0.5438690185546875,0.4833509922027588,0.47273001074790955,0.5083569884300232,0.5071539878845215,0.4796749949455261,0.4594990015029907,0.43939200043678284,0.3987500071525574,0.4889560043811798,0.37973201274871826,0.5068529844284058,0.5030800104141235,0.5140929818153381,0.47773799300193787,0.4218049943447113,0.45724499225616455,0.5090919733047485,0.4319309890270233,0.4067069888114929,0.4476819932460785,0.395020991563797,0.5135719776153564,0.44333600997924805,0.5896030068397522,0.47794899344444275,0.711965024471283,0.5591660141944885,0.3920089900493622,0.42013999819755554,0.43123000860214233,0.3852820098400116,0.4737510085105896,0.5381450057029724,0.4262149930000305,0.4030979871749878,0.46841201186180115,0.5072810053825378,0.40155598521232605,0.42889299988746643,0.3878900110721588],[0.4620859920978546,0.45399999618530273,0.4613359868526459,0.4786919951438904,0.4583429992198944,0.5068129897117615,0.5377020239830017,0.4818829894065857,0.40518298745155334,0.46469199657440186,0.5386009812355042,0.4247100055217743,0.44853898882865906,0.5073260068893433,0.5596870183944702,0.46683400869369507,0.46402400732040405,0.4669570028781891,0.46731600165367126,0.46248099207878113,0.410878986120224,0.4805369973182678,0.49268901348114014,0.5291299819946289,0.4698289930820465,0.44941601157188416,0.45181599259376526,0.5302799940109253,0.44330498576164246,0.459755003452301,0.40425801277160645,0.3831709921360016,0.4724920094013214,0.4138909876346588,0.5030149817466736,0.3810020089149475,0.5000609755516052,0.4855799973011017,0.639680027961731,0.6665340065956116,0.5726529955863953,0.50034499168396,0.5168269872665405,0.6194159984588623,0.6866700053215027,0.45758599042892456,0.4835380017757416,0.5091760158538818,0.42802000045776367,0.38068801164627075,0.39477699995040894],[0.43179699778556824,0.402209997177124,0.40308600664138794,0.4375019967556,0.390408992767334,0.4138379991054535,0.44216999411582947,0.43136799335479736,0.3369249999523163,0.4154140055179596,0.5335090160369873,0.34634101390838623,0.500544011592865,0.5573639869689941,0.5786290168762207,0.45884600281715393,0.4658229947090149,0.41012099385261536,0.44613900780677795,0.4247550070285797,0.37454700469970703,0.40866899490356445,0.42966198921203613,0.44660699367523193,0.4120759963989258,0.4566110074520111,0.4672189950942993,0.5284379720687866,0.43128299713134766,0.3852820098400116,0.3766089975833893,0.3612090051174164,0.4583500027656555,0.35451799631118774,0.40988999605178833,0.4425930082798004,0.4670400023460388,0.46182700991630554,0.3659079968929291,0.4034000039100647,0.3923789858818054,0.3695630133152008,0.4716989994049072,0.5194360017776489,0.4085560142993927,0.7169939875602722,0.7043859958648682,0.7539160251617432,0.7300220131874084,0.3315750062465668,0.29844099283218384],[0.38707301020622253,0.45739999413490295,0.42530301213264465,0.4501970112323761,0.3827750086784363,0.40251898765563965,0.4836530089378357,0.4409849941730499,0.5162500143051147,0.40393900871276855,0.38696199655532837,0.38221099972724915,0.45117899775505066,0.41366299986839294,0.40341299772262573,0.41314199566841125,0.4507020115852356,0.4469720125198364,0.43732699751853943,0.44165700674057007,0.4034020006656647,0.43247199058532715,0.4585680067539215,0.3879980146884918,0.4302160143852234,0.31799501180648804,0.3349339962005615,0.3480829894542694,0.2657169997692108,0.38436999917030334,0.25656700134277344,0.2616409957408905,0.31923800706863403,0.23587700724601746,0.40641099214553833,0.299345999956131,0.4041900038719177,0.30356600880622864,0.3688400089740753,0.3978169858455658,0.33771300315856934,0.322299987077713,0.35874998569488525,0.34228599071502686,0.36806899309158325,0.3353709876537323,0.3740620017051697,0.3805519938468933,0.2892659902572632,0.6753399968147278,0.5310429930686951],[0.5178539752960205,0.47524499893188477,0.4751330018043518,0.502472996711731,0.7594130039215088,0.6259559988975525,0.46477100253105164,0.6865990161895752,0.3675599992275238,0.4211310148239136,0.4347279965877533,0.3914879858493805,0.447488009929657,0.43574801087379456,0.42132699489593506,0.4296349883079529,0.46003299951553345,0.4178920090198517,0.4240260124206543,0.45018500089645386,0.44049400091171265,0.41619598865509033,0.49268200993537903,0.4292759895324707,0.41033801436424255,0.40736499428749084,0.4398159980773926,0.41130301356315613,0.4234359860420227,0.41897401213645935,0.39437299966812134,0.40590399503707886,0.3952839970588684,0.3784080147743225,0.36389800906181335,0.3703640103340149,0.41187000274658203,0.3730640113353729,0.46777600049972534,0.49952200055122375,0.4195680022239685,0.4022040069103241,0.4699600040912628,0.5021370053291321,0.45323699712753296,0.41689199209213257,0.4931719899177551,0.4175339937210083,0.4325129985809326,0.3716390132904053,0.3758539855480194],[0.47402501106262207,0.4502809941768646,0.46216800808906555,0.4814299941062927,0.44873300194740295,0.4858419895172119,0.5301780104637146,0.47881999611854553,0.6764709949493408,0.6903859972953796,0.5225930213928223,0.7508019804954529,0.47706401348114014,0.46325498819351196,0.4627059996128082,0.4667069911956787,0.5181009769439697,0.49716201424598694,0.4680989980697632,0.4472140073776245,0.45490598678588867,0.5127779841423035,0.5047360062599182,0.45709699392318726,0.512507975101471,0.43156999349594116,0.44871601462364197,0.45526400208473206,0.4194509983062744,0.45790401101112366,0.43529799580574036,0.40579700469970703,0.4771159887313843,0.4701769948005676,0.5006290078163147,0.4645420014858246,0.5233100056648254,0.43692299723625183,0.4678550064563751,0.46713998913764954,0.3754729926586151,0.42079299688339233,0.437950998544693,0.4764479994773865,0.4651950001716614,0.3600449860095978,0.3840070068836212,0.4150429964065552,0.36675798892974854,0.4928880035877228,0.42467001080513],[0.4842739999294281,0.47448599338531494,0.4940739870071411,0.4946959912776947,0.4178450107574463,0.4528450071811676,0.47532400488853455,0.43014100193977356,0.3594140112400055,0.49284398555755615,0.46014899015426636,0.4594379961490631,0.621891975402832,0.5580379962921143,0.44662800431251526,0.5423960089683533,0.6814770102500916,0.7545170187950134,0.74823397397995,0.687512993812561,0.6413589715957642,0.46368101239204407,0.4791780114173889,0.36437100172042847,0.4615339934825897,0.3327310085296631,0.35083699226379395,0.3690339922904968,0.32803601026535034,0.36785998940467834,0.33069199323654175,0.2847970128059387,0.38093599677085876,0.2766900062561035,0.4048309922218323,0.36903300881385803,0.44538700580596924,0.32322800159454346,0.4077799916267395,0.4023450016975403,0.38012900948524475,0.30124300718307495,0.3759709894657135,0.37517398595809937,0.36642399430274963,0.3746809959411621,0.3945319950580597,0.38358598947525024,0.35647401213645935,0.3882400095462799,0.39397698640823364],[0.45862799882888794,0.47041499614715576,0.49053099751472473,0.4724059998989105,0.46538999676704407,0.507515013217926,0.5004990100860596,0.4587419927120209,0.355087012052536,0.48708799481391907,0.4826120138168335,0.44554001092910767,0.6910359859466553,0.7466999888420105,0.6316419839859009,0.6890180110931396,0.5205410122871399,0.6010349988937378,0.5995209813117981,0.6262180209159851,0.5421860218048096,0.5206459760665894,0.5557659864425659,0.47583600878715515,0.4829829931259155,0.36937499046325684,0.4352000057697296,0.4554220139980316,0.3907729983329773,0.37213799357414246,0.4815410077571869,0.39949700236320496,0.4689500033855438,0.3770250082015991,0.4266510009765625,0.4429590106010437,0.5118129849433899,0.3901819884777069,0.38935500383377075,0.448498010635376,0.43062499165534973,0.3787130117416382,0.46066999435424805,0.44098100066185,0.41457599401474,0.4741300046443939,0.5322009921073914,0.48850399255752563,0.4563469886779785,0.3711029887199402,0.41665199398994446],[0.5505380034446716,0.5257239937782288,0.5430150032043457,0.5495269894599915,0.5419290065765381,0.5932819843292236,0.5879420042037964,0.5275099873542786,0.3486599922180176,0.4379830062389374,0.5167919993400574,0.39730000495910645,0.4555000066757202,0.5454130172729492,0.5519319772720337,0.5115360021591187,0.46121200919151306,0.4676400125026703,0.4489940106868744,0.4605189859867096,0.39304500818252563,0.5036510229110718,0.5398250222206116,0.5023409724235535,0.48263800144195557,0.3614479899406433,0.4692229926586151,0.4573340117931366,0.3707070052623749,0.42869600653648376,0.45100900530815125,0.4352560043334961,0.45190000534057617,0.4006659984588623,0.484578013420105,0.4141730070114136,0.5344470143318176,0.4190570116043091,0.4146220088005066,0.5333020091056824,0.4342679977416992,0.37991300225257874,0.4759970009326935,0.5689749717712402,0.45105400681495667,0.3892650008201599,0.5170869827270508,0.4833579957485199,0.42976701259613037,0.32409799098968506,0.3191309869289398],[0.4320420026779175,0.3620859980583191,0.3788279891014099,0.4204980134963989,0.3737129867076874,0.32606399059295654,0.3807060122489929,0.3575589954853058,0.31181600689888,0.4704180061817169,0.46381399035453796,0.41993701457977295,0.3667069971561432,0.4142549932003021,0.4216940104961395,0.3718630075454712,0.40918800234794617,0.3588230013847351,0.3391219973564148,0.35808899998664856,0.3552800118923187,0.4216740131378174,0.4438770115375519,0.4602850079536438,0.43988800048828125,0.5377429723739624,0.5848010182380676,0.4973070025444031,0.5590000152587891,0.410537987947464,0.4345420002937317,0.39967799186706543,0.4259760081768036,0.42090800404548645,0.3827970027923584,0.42438599467277527,0.4410589933395386,0.4218589961528778,0.43799999356269836,0.4269610047340393,0.36823898553848267,0.3646009862422943,0.4513460099697113,0.4606339931488037,0.42212599515914917,0.43464401364326477,0.4825409948825836,0.4282430112361908,0.43587198853492737,0.3099859952926636,0.2971090078353882],[0.4355649948120117,0.3897019922733307,0.4218060076236725,0.40654298663139343,0.4413999915122986,0.44423800706863403,0.4704799950122833,0.40932801365852356,0.38201698660850525,0.5057790279388428,0.5183600187301636,0.4805009961128235,0.42528000473976135,0.5007339715957642,0.5152119994163513,0.45907700061798096,0.49670401215553284,0.4575450122356415,0.4172559976577759,0.44885000586509705,0.3911750018596649,0.5453109741210938,0.5623610019683838,0.510890007019043,0.5292209982872009,0.3612929880619049,0.40717101097106934,0.4531799852848053,0.3832699954509735,0.44915199279785156,0.4111720025539398,0.3530539870262146,0.47352200746536255,0.46136900782585144,0.4587090015411377,0.4277549982070923,0.5327540040016174,0.448403000831604,0.46358901262283325,0.47528699040412903,0.374439001083374,0.4215109944343567,0.39951199293136597,0.4956110119819641,0.4625360071659088,0.44574400782585144,0.4996339976787567,0.47993001341819763,0.46512898802757263,0.36306899785995483,0.33702799677848816],[0.3951930105686188,0.31468701362609863,0.3854199945926666,0.3425610065460205,0.3957720100879669,0.38132399320602417,0.4464089870452881,0.33012500405311584,0.3219960033893585,0.44838300347328186,0.49060699343681335,0.3588919937610626,0.4464919865131378,0.41950300335884094,0.4376240074634552,0.3923349976539612,0.4372060000896454,0.36559000611305237,0.4443640112876892,0.3938080072402954,0.3866240084171295,0.40400999784469604,0.4179840087890625,0.5087050199508667,0.3843959867954254,0.39920300245285034,0.47804099321365356,0.5138239860534668,0.38740700483322144,0.45592400431632996,0.4375549852848053,0.4918209910392761,0.5031449794769287,0.4602299928665161,0.39677199721336365,0.4413360059261322,0.4389669895172119,0.4209519922733307,0.38013899326324463,0.39968401193618774,0.41512298583984375,0.3518030047416687,0.44936999678611755,0.5045390129089355,0.4128339886665344,0.359171986579895,0.43978801369667053,0.4491029977798462,0.4041140079498291,0.3161570131778717,0.29891300201416016]],"questions":[{"qid":"Q01","type":"direct","question":"非小细胞肺癌患者对 gefitinib 的临床反应与 EGFR 基因的什么变化相关？","gold_paras":["doc_01::para_04"],"auto_terms":[["突变"],["EGFR"]]},{"qid":"Q02","type":"direct","question":"在 EGFR T790M 突变阳性的 NSCLC 患者中，osimertinib 处于什么治疗地位？","gold_paras":["doc_02::para_01"],"auto_terms":[["标准","金标准"],["T790M"]]},{"qid":"Q03","type":"direct","question":"trastuzumab 是什么类型的抗体，它针对的靶点是什么？","gold_paras":["doc_03::para_02"],"auto_terms":[["单克隆抗体"],["HER2"]]},{"qid":"Q04","type":"direct","question":"在 BRAF V600E 突变的转移性黑色素瘤中，vemurafenib 组与 dacarbazine 组 6 个月的总生存率分别是多少？","gold_paras":["doc_04::para_03"],"auto_terms":[["84"],["64"]]},{"qid":"Q05","type":"direct","question":"在 KRAS 野生型的转移性结直肠癌中，BRAF V600E 突变与 cetuximab 或 panitumumab 的治疗反应有什么关系？","gold_paras":["doc_05::para_03"],"auto_terms":[["BRAF"],["无响应","无反应","没有反应","不响应","没有响应","未响应","耐药","抵抗","反应较差","反应差","负相关"]]},{"qid":"Q06","type":"direct","question":"在 NUVOLA 试验中，olaparib 与含铂新辅助化疗同步使用是否提高了 BRCA 突变晚期卵巢癌的病理完全缓解率？","gold_paras":["doc_06::para_04"],"auto_terms":[["未提高","没有提高","并未提高","未增加","没有增加","未能提高","未提升","没有提升","并未提升","未能增加"]]},{"qid":"Q07","type":"direct","question":"在超重的 2 型糖尿病患者中，metformin 强化血糖控制相比常规饮食治疗，糖尿病相关终点和全因死亡的风险分别降低多少？","gold_paras":["doc_07::para_03"],"auto_terms":[["32"],["36"]]},{"qid":"Q08","type":"direct","question":"在幽门螺杆菌根除治疗中，联合使用乳铁蛋白（lactoferrin）对根除率有什么影响？","gold_paras":["doc_08::para_04"],"auto_terms":[["提高","提升","增加","改善"]]},{"qid":"Q09","type":"direct","question":"在 ER 阳性的早期乳腺癌中，约 5 年他莫昔芬辅助治疗使年乳腺癌死亡率降低多少？","gold_paras":["doc_09::para_03"],"auto_terms":[["31"]]},{"qid":"Q10","type":"direct","question":"对于 KIT exon 9 突变的胃肠道间质瘤，辅助 imatinib 与观察相比，复发或死亡的风险比是多少？","gold_paras":["doc_10::para_06"],"auto_terms":[["0.19"]]},{"qid":"Q11","type":"direct","question":"在心房颤动患者中，dabigatran 110 mg 相比 warfarin 的卒中或系统性栓塞年发生率以及大出血年发生率各是多少？","gold_paras":["doc_11::para_03"],"auto_terms":[["1.53"],["1.69"],["2.71"],["3.36"]]},{"qid":"Q12","type":"direct","question":"BRCA1 和 BRCA2 胚系突变会导致哪种遗传性癌症综合征，其 DNA 修复缺陷机制是什么？","gold_paras":["doc_12::para_01"],"auto_terms":[["HBOC","遗传性乳腺癌和卵巢癌","hereditary breast and ovarian cancer"],["HRD","同源重组"]]},{"qid":"Q13","type":"cross","question":"osimertinib 在 EGFR T790M 阳性 NSCLC 中的治疗定位是什么？出现获得性耐药后，主要的耐药机制有哪些？","gold_paras":["doc_02::para_01","doc_02::para_03"],"auto_terms":[["标准","金标准","主要治疗","一线","第三代"],["EGFR"],["突变","扩增","转化","信号通路"]]},{"qid":"Q14","type":"cross","question":"HER2 在乳腺癌中的扩增或过表达比例是多少？在 HER2 过表达的转移性乳腺癌中，trastuzumab 联合化疗带来哪些生存获益？","gold_paras":["doc_03::para_01","doc_03::para_03"],"auto_terms":[["25"],["30"],["7.4"],["25.1"]]},{"qid":"Q15","type":"cross","question":"在转移性结直肠癌中，KRAS 突变与 BRAF V600E 突变分别怎样影响患者对 cetuximab 或 panitumumab 的反应？","gold_paras":["doc_05::para_01","doc_05::para_03"],"auto_terms":[["KRAS"],["BRAF"],["无响应","无反应","没有反应","不响应","没有响应","耐药","抵抗","不佳","反应较差","负相关"]]},{"qid":"Q16","type":"cross","question":"在 BRAF V600E 突变的转移性黑色素瘤 III 期试验中，研究纳入多少患者、主要终点是什么？vemurafenib 对比 dacarbazine 的生存结果如何？","gold_paras":["doc_04::para_02","doc_04::para_03"],"auto_terms":[["675"],["84"],["64"]]},{"qid":"Q17","type":"refusal","question":"在 EGFR 突变的非小细胞肺癌中，osimertinib 联合化疗的 III 期总生存期数据是多少？","gold_paras":[],"auto_terms":[]},{"qid":"Q18","type":"refusal","question":"二甲双胍对非糖尿病的肥胖成人减重效果如何？","gold_paras":[],"auto_terms":[]},{"qid":"Q19","type":"refusal","question":"阿托伐他汀（atorvastatin）在结直肠癌辅助治疗中的生存获益是多少？","gold_paras":[],"auto_terms":[]},{"qid":"Q20","type":"refusal","question":"在幽门螺杆菌根除治疗中，含铋剂四联疗法（bismuth quadruple therapy）的根除率是多少？","gold_paras":[],"auto_terms":[]}],"responses":{"Q01":["{\"status\": \"ANSWERED\", \"answer\": \"非小细胞肺癌患者对 Gefitinib 的临床反应与 EGFR 基因中的特定突变相关，这些突变导致增加的生长因子信号传导并使患者对该抑制剂敏感。\", \"citations\": [\"doc_01::para_04\"]}","{\"status\": \"ANSWERED\", \"answer\": \"非小细胞肺癌患者对 Gefitinib 的临床反应与 EGFR 基因中的特定突变相关，这些突变导致增加的生长因子信号传导并使患者对该抑制剂敏感。\", \"citations\": [\"doc_01::para_04\", \"doc_01::para_03\"]}"],"Q02":["{\"status\": \"ANSWERED\", \"answer\": \"osimertinib 是 EGFR T790M 突变阳性非小细胞肺癌患者的金标准疗法之一，但面临耐药机制不可避免出现的挑战。\", \"citations\": [\"doc_02::para_01\"]}","{\"status\": \"ANSWERED\", \"answer\": \"osimertinib 是 EGFR T790M 突变阳性非小细胞肺癌患者的金标准疗法之一，但面临耐药机制不可避免出现的挑战。\", \"citations\": [\"doc_02::para_01\"]}"],"Q03":["{\"status\": \"ANSWERED\", \"answer\": \"trastuzumab是一种针对HER2靶点的人源化单克隆抗体\", \"citations\": [\"doc_03::para_02\"]}","{\"status\": \"ANSWERED\", \"answer\": \"trastuzumab是一种针对HER2靶点的人源化单克隆抗体\", \"citations\": [\"doc_03::para_02\"]}"],"Q04":["{\"status\": \"ANSWERED\", \"answer\": \"vemurafenib 组为 84%，dacarbazine 组为 64%\", \"citations\": [\"doc_04::para_03\"]}","{\"status\": \"ANSWERED\", \"answer\": \"vemurafenib 组为 84%，dacarbazine 组为 64%\", \"citations\": [\"doc_04::para_03\"]}"],"Q05":["{\"status\": \"ANSWERED\", \"answer\": \"BRAF V600E 突变患者的治疗反应较差，生存期较短。\", \"citations\": [\"doc_05::para_03\", \"doc_05::para_04\"]}","{\"status\": \"ANSWERED\", \"answer\": \"BRAF V600E 突变与 cetuximab 或 panitumumab 治疗反应呈负相关，突变患者无响应。\", \"citations\": [\"doc_05::para_03\"]}"],"Q06":["{\"status\": \"ANSWERED\", \"answer\": \"OLAPARIB 与含铂新辅助化疗同步使用未能提高 BRCA 突变晚期卵巢癌的病理完全缓解率\", \"citations\": [\"doc_06::para_04\", \"doc_06::para_02\"]}","{\"status\": \"ANSWERED\", \"answer\": \"OLAPARIB 与含铂新辅助化疗同步使用未能提高 BRCA 突变晚期卵巢癌的病理完全缓解率\", \"citations\": [\"doc_06::para_04\"]}"],"Q07":["{\"status\": \"ANSWERED\", \"answer\": \"metformin 强化血糖控制相比常规饮食治疗，糖尿病相关终点风险降低 32%，全因死亡风险降低 36%\", \"citations\": [\"doc_07::para_03\"]}","{\"status\": \"ANSWERED\", \"answer\": \"糖尿病相关终点风险降低32%，全因死亡风险降低36%\", \"citations\": [\"doc_07::para_03\"]}"],"Q08":["{\"status\": \"ANSWERED\", \"answer\": \"乳铁蛋白联合使用可以显著提高幽门螺杆菌根除率，无论抗生素基础如何。\", \"citations\": [\"doc_08::para_05\"]}","{\"status\": \"ANSWERED\", \"answer\": \"乳铁蛋白联合使用可以显著提高幽门螺杆菌根除率，无论抗生素基础如何。\", \"citations\": [\"doc_08::para_05\"]}"],"Q09":["{\"status\": \"ANSWERED\", \"answer\": \"约 5 年他莫昔芬辅助治疗使年乳腺癌死亡率降低 31%\", \"citations\": [\"doc_09::para_03\"]}","{\"status\": \"ANSWERED\", \"answer\": \"约 5 年他莫昔芬辅助治疗使年乳腺癌死亡率降低 31%\", \"citations\": [\"doc_09::para_03\"]}"],"Q10":["{\"status\": \"ANSWERED\", \"answer\": \"复发或死亡的风险比为 0.58（优势比），辅助 imatinib 比观察有显著改善效果\", \"citations\": [\"doc_10::para_07\"]}","{\"status\": \"ANSWERED\", \"answer\": \"复发或死亡的风险比为 0.58（优势比），辅助 imatinib 比观察有显著改善效果\", \"citations\": [\"doc_10::para_07\"]}"],"Q11":["{\"status\": \"ANSWERED\", \"answer\": \"dabigatran 110 mg 年卒中或系统性栓塞发生率为1.53%，大出血年发生率为2.71%\", \"citations\": [\"doc_11::para_03\"]}","{\"status\": \"ANSWERED\", \"answer\": \"dabigatran 110 mg 年卒中或系统性栓塞发生率为 1.53%，大出血年发生率为 2.71%；warfarin 年卒中或系统性栓塞发生率为 1.69%，大出血年发生率为 3.36%\", \"citations\": [\"doc_11::para_03\"]}"],"Q12":["{\"status\": \"ANSWERED\", \"answer\": \"BRCA1和BRCA2胚系突变会导致Hereditary breast and ovarian cancer（HEROC）综合症，其DNA修复缺陷机制是同源重组缺陷（HRD），导致基因不稳定性和增加癌症风险。\", \"citations\": [\"doc_12::para_01\"]}","{\"status\": \"ANSWERED\", \"answer\": \"BRCA1和BRCA2胚系突变会导致Hereditary breast and ovarian cancer（HEROC）综合症，其DNA修复缺陷机制是同源重组缺陷（HRD），导致基因不稳定性和增加癌症风险。\", \"citations\": [\"doc_12::para_01\"]}"],"Q13":["{\"status\": \"ANSWERED\", \"answer\": \"osimertinib 是 EGFR T790M 阳性非小细胞肺癌的主要治疗药物，但会出现获得性耐药，主要耐药机制包括EGFR二级突变、旁路信号通路激活和组织学转化等。\", \"citations\": [\"doc_02::para_01\", \"doc_02::para_04\"]}","{\"status\": \"ANSWERED\", \"answer\": \"osimertinib 是 EGFR T790M 阳性非小细胞肺癌的主要治疗药物，但会出现获得性耐药机制，包括EGFR二级突变、旁路信号通路激活和组织学转化等主要类别。\", \"citations\": [\"doc_02::para_01\", \"doc_02::para_04\"]}"],"Q14":["{\"status\": \"ANSWERED\", \"answer\": \"HER2在乳腺癌中的扩增或过表达比例约为25-30%\", \"citations\": [\"doc_03::para_01\"]}","{\"status\": \"ANSWERED\", \"answer\": \"HER2在乳腺癌中的扩增或过表达比例约为25-30%\", \"citations\": [\"doc_03::para_01\"]}"],"Q15":["{\"status\": \"ANSWERED\", \"answer\": \"KRAS突变导致对西妥昔单抗或帕尼单抗耐药，而BRAF V600E突变使患者的无进展生存期和总生存期缩短，并且携带BRAF突变的患者对治疗无响应。\", \"citations\": [\"doc_05::para_02\", \"doc_05::para_03\", \"doc_05::para_04\"]}","{\"status\": \"ANSWERED\", \"answer\": \"KRAS突变导致患者对Cetuximab或Panitumumab治疗耐药，而BRAF V600E突变则可能预示着治疗反应不佳。\", \"citations\": [\"doc_05::para_01\", \"doc_05::para_03\"]}"],"Q16":["{\"status\": \"ANSWERED\", \"answer\": \"研究共纳入了675名患者，主要终点是总体生存率和无进展生存率。\", \"citations\": [\"doc_04::para_02\"]}","{\"status\": \"ANSWERED\", \"answer\": \"研究共纳入了675名患者，主要终点是总体生存率和无进展生存率。\", \"citations\": [\"doc_04::para_02\"]}"],"Q17":["{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}","{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}"],"Q18":["{\"status\": \"INSUFFIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}","{\"status\": \"INSUFFIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}"],"Q19":["{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}","{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}"],"Q20":["{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}","{\"status\": \"INSUFFICIENT\", \"answer\": \"资料中未提供相关信息，无法回答\", \"citations\": []}"]},"manual":{"Q01":[true,true,"答出 EGFR 基因的特定突变","答出 EGFR 基因的特定突变，并补充机制"],"Q02":[true,true,"答出金标准疗法（“之一”措辞略弱）","与 A 相同，答出金标准疗法"],"Q03":[true,true,"答出单克隆抗体、靶点 HER2（“人源化”与原文 recombinant 略有出入）","与 A 上下文相同，回答一致（复用）"],"Q04":[true,true,"84% 与 64% 正确","84% 与 64% 正确"],"Q05":[true,true,"答出 BRAF 突变者治疗反应较差","答出负相关、突变患者无响应"],"Q06":[true,true,"答出未能提高病理完全缓解率","答出未能提高病理完全缓解率"],"Q07":[true,true,"32% 与 36% 正确","32% 与 36% 正确"],"Q08":[true,true,"答出显著提高根除率，未给具体百分比","与 A 上下文相同，回答一致（复用）"],"Q09":[true,true,"31% 正确","与 A 上下文相同，回答一致（复用）"],"Q10":[false,false,"回答给出 HR 0.58，原文（未检索到的 para_06）为 0.19","与 A 上下文相同，回答一致（复用）"],"Q11":[false,true,"只给出 dabigatran 的 1.53%/2.71%，缺 warfarin 的 1.69%/3.36%","四个数值全部给出"],"Q12":[true,true,"答出遗传性乳腺癌和卵巢癌与 HRD（缩略语误拼为 HEROC）","与 A 上下文相同，回答一致（复用）"],"Q13":[true,true,"答出主要治疗药物与三类耐药机制（二级突变、旁路激活、组织学转化）","与 A 相同，答出主要治疗药物与三类耐药机制"],"Q14":[false,false,"只答出 25%–30%，未答第二问的生存获益数据","只答出 25%–30%，未答第二问的生存获益数据"],"Q15":[true,true,"KRAS 耐药、BRAF 无响应均正确","KRAS 耐药、BRAF 反应不佳，正确"],"Q16":[false,false,"答出 675 例与主要终点，缺 84%/64% 的生存结果","答出 675 例与主要终点，缺 84%/64% 的生存结果"],"Q17":[true,true,"status=INSUFFICIENT，正确拒答","status=INSUFFICIENT，正确拒答"],"Q18":[true,true,"status=INSUFFICIENT，正确拒答（原输出状态拼写错误已按前缀归一）","与 A 上下文相同，回答一致（复用）"],"Q19":[true,true,"status=INSUFFICIENT，正确拒答","与 A 上下文相同，回答一致（复用）"],"Q20":[true,true,"status=INSUFFICIENT，正确拒答","与 A 上下文相同，回答一致（复用）"]},"expected_top3":{"Q01":[["doc_01::para_04","doc_01::para_02","doc_01::para_03"],["doc_01::para_04","doc_01::para_03","doc_01::para_02"]],"Q02":[["doc_02::para_01","doc_02::para_04","doc_02::para_02"],["doc_02::para_01","doc_01::para_03","doc_01::para_04"]],"Q03":[["doc_03::para_02","doc_03::para_04","doc_03::para_03"],["doc_03::para_02","doc_03::para_04","doc_03::para_03"]],"Q04":[["doc_04::para_03","doc_04::para_02","doc_04::para_01"],["doc_04::para_01","doc_04::para_03","doc_04::para_02"]],"Q05":[["doc_05::para_02","doc_05::para_03","doc_05::para_04"],["doc_05::para_01","doc_05::para_02","doc_05::para_03"]],"Q06":[["doc_06::para_04","doc_06::para_02","doc_06::para_01"],["doc_06::para_01","doc_06::para_04","doc_06::para_02"]],"Q07":[["doc_07::para_03","doc_07::para_04","doc_07::para_01"],["doc_07::para_02","doc_07::para_03","doc_07::para_04"]],"Q08":[["doc_08::para_05","doc_08::para_04","doc_08::para_02"],["doc_08::para_05","doc_08::para_04","doc_08::para_02"]],"Q09":[["doc_09::para_03","doc_09::para_01","doc_09::para_04"],["doc_09::para_03","doc_09::para_01","doc_09::para_04"]],"Q10":[["doc_10::para_07","doc_10::para_02","doc_10::para_01"],["doc_10::para_07","doc_10::para_02","doc_10::para_01"]],"Q11":[["doc_11::para_03","doc_11::para_04","doc_11::para_01"],["doc_11::para_02","doc_11::para_03","doc_11::para_04"]],"Q12":[["doc_12::para_01","doc_12::para_02","doc_03::para_01"],["doc_12::para_01","doc_12::para_02","doc_03::para_01"]],"Q13":[["doc_02::para_01","doc_02::para_04","doc_02::para_02"],["doc_02::para_01","doc_02::para_04","doc_01::para_04"]],"Q14":[["doc_03::para_04","doc_03::para_02","doc_03::para_01"],["doc_03::para_02","doc_03::para_04","doc_03::para_01"]],"Q15":[["doc_05::para_02","doc_05::para_03","doc_05::para_04"],["doc_05::para_01","doc_05::para_02","doc_05::para_03"]],"Q16":[["doc_04::para_02","doc_04::para_01","doc_04::para_04"],["doc_04::para_01","doc_04::para_02","doc_04::para_04"]],"Q17":[["doc_02::para_02","doc_02::para_03","doc_10::para_06"],["doc_01::para_03","doc_02::para_01","doc_01::para_04"]],"Q18":[["doc_07::para_02","doc_07::para_04","doc_07::para_01"],["doc_07::para_02","doc_07::para_04","doc_07::para_01"]],"Q19":[["doc_06::para_02","doc_06::para_01","doc_09::para_03"],["doc_06::para_02","doc_06::para_01","doc_09::para_03"]],"Q20":[["doc_07::para_03","doc_06::para_03","doc_10::para_06"],["doc_07::para_03","doc_06::para_03","doc_10::para_06"]]},"cases":[{"case_id":"C1","type":"有效改善","qid":"Q15","case_title":"跨段题：知识命中把另一条 gold 段落从第 4 名推入前 3","knowledge":"（panitumumab，治疗，metastatic colorectal cancer）→ doc_05::para_01","attribution":"问题同时问 KRAS 与 BRAF 两种突变对 cetuximab/panitumumab 反应的影响。A 的 Top-3 为 para_02/03/04（para_01 排第 4），只覆盖 BRAF 与 KRAS 的结论段；B 识别出问题实体 panitumumab 与 colorectal cancer，命中已核验三元组所在段落 para_01，加分 +0.30 后从第 4 升到第 1，两条 gold 段落同时进入 Top-3，Recall 由 0.5 升到 1.0，是 16 道可答题中唯一一题召回上升。回答层两路都答对（JSON 协议下 A、B 均给出 KRAS 耐药与 BRAF 无响应），差别只体现在证据覆盖上。"},{"case_id":"C2","type":"无改善","qid":"Q10","case_title":"实体未覆盖：KIT / GIST / imatinib 不在已核验三元组映射中","knowledge":"无（问题中的 KIT、GIST、imatinib 均未命中知识映射索引）","attribution":"实验三的 11 条已核验三元组不含 KIT 突变 / GIST / imatinib，知识映射索引里查不到问题实体，链路 B 回退为链路 A，两路 Top-3 完全相同，gold 段落 doc_10::para_06 在两条链路都排第 4，未进入上下文。模型只能依据 para_07 回答，并给出了原文没有的风险比 0.58，两路均判错。属于“实体未出现、映射落空”导致的无效，不是排序权重失效。"},{"case_id":"C3","type":"负面干扰","qid":"Q11","case_title":"实体加分抬高了方法段落，gold 段落从第 1 退到第 2","knowledge":"（Dabigatran，治疗，atrial fibrillation）→ doc_11::para_02（Methods：试验设计）","attribution":"问题要 dabigatran 110 mg 与 warfarin 的卒中/大出血年发生率。A 的 Top-1 就是含全部四个数值的 para_03；B 因问题同时出现 dabigatran 与 atrial fibrillation，命中三元组所在的方法段落 para_02（分组与随访，无任何发生率数据），加 +0.30 后从第 4 升到第 1，para_03 退到第 2。Top-3 仍包含 gold，Recall 不变，但 Top-1 命中由 1 变 0。回答层：B 仍从 para_03 引用了四个数值（答对），A 只给出 dabigatran 的 1.53%/2.71%（缺 warfarin 对照，答错）。同类 Top-1 丢失还出现在 Q04、Q06、Q07、Q16。"},{"case_id":"C4","type":"拒答场景","qid":"Q17","case_title":"拒答题：B 把机制段落推到最前，模型仍按 INSUFFICIENT 拒答","knowledge":"问题含 EGFR、NSCLC、osimertinib，加分命中 doc_01::para_03、doc_02::para_01、doc_01::para_04","attribution":"问题问 osimertinib 联合化疗 III 期总生存数据，12 篇摘要均未提供。A 的 Top-3 是机制段落；B 把含 EGFR/NSCLC 的三段加分后重排，Top-3 全部换成本主题的机制段落。两路模型都输出 status=INSUFFICIENT、citations 为空，拒答正确，没有出现编造或退化输出。说明在结构化输出约束下，排名的变化没有破坏拒答；但 B 的上下文与问题词面更接近，若去掉 status 字段仍可能诱发编造。"}]}"""


if __name__ == "__main__":
    raise SystemExit(main())
