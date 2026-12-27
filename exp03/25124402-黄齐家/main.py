"""实验3：医学文档实体与关系抽取（A/B 两版提示词受控对照）

做什么
------
同一模型、同一温度、同一批段落，只改 system prompt 里的证据要求：
    A 基础版：说明字段与 JSON 格式
    B 强证据版：额外要求逐字引用原文，找不到证据就省略该三元组
然后统计实体与三元组的 P/R/F1、非法关系比例、缺证据数与溯源失败数。

相对参考实现，本脚本增加了"错误归因"：
把多抽与漏抽进一步分成「实体边界差异」与「关系判断错误」，
因为精确匹配会把「EGFR T790M」与「EGFR T790M 突变体」判成一错一对。

用法
----
    # 1) 跑 A/B 抽取（需要 LAB_LLM_BASE_URL；如需鉴权再设 LAB_LLM_API_KEY）
    python3 main.py extract --source data/paragraphs.jsonl --gold data/gold.jsonl \
        --model deepseek-flash --output-dir outputs/model-ab2

    # 2) 人工核验后导出（review.jsonl 里 verification 填「已核验」或「待核验」）
    python3 main.py export --source data/paragraphs.jsonl \
        --review data/review.jsonl --output-dir outputs/verified

    # 3) 只看已有结果的错误归因
    python3 main.py analyse --output-dir outputs/model-ab2 --gold data/gold.jsonl
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # 让 lab.py / lab_support.py 可导入

from lab import (BASE_SYSTEM, EVIDENCE_SYSTEM, EXPORT_FIELDS,
                 candidates_for_review, evaluate, make_messages,
                 parse_response, prepare_reference, verified_records)
from lab_support import chat_completion, load_paragraphs, read_jsonl

TRIPLE_KEYS = ("doc_id", "para_id", "head", "relation", "tail")

# ===== 本次实验使用的数据集（内嵌，保证单个文件即可复现）=====
# 12 篇虚构医学材料、16 个段落；化合物为虚构代号，基因与疾病为公开通用名。
PARAGRAPHS = [
    ('doc_01', 'p01', '在体外激酶实验中，化合物 ZL-1042 对 EGFR T790M 突变体表现出明显抑制作用，半数抑制浓度为 12 纳摩尔每升。'),
    ('doc_02', 'p01', '一项二期临床研究评估了 ZL-1042 用于治疗 EGFR 突变阳性的非小细胞肺癌的疗效与安全性。'),
    ('doc_02', 'p02', '研究共纳入 48 例受试者，中位随访时间为 12 个月。'),
    ('doc_03', 'p01', '与对照组相比，该研究未能证实化合物 KL-7 抑制 ALK 融合蛋白。'),
    ('doc_03', 'p02', '作者认为样本量不足是未能重复该结果的主要原因。'),
    ('doc_04', 'p01', '队列分析提示，KRAS G12C 变体可能诱发胰腺导管腺癌，但该关联仍需前瞻性研究确认。'),
    ('doc_04', 'p02', '调整吸烟史后，该关联仍然存在。'),
    ('doc_05', 'p01', '家系分析显示，BRCA2 致病性变体诱发了该家系中的多例卵巢癌。'),
    ('doc_06', 'p01', 'Sanger 测序确认，患者肿瘤组织中的 PIK3CA 基因发生了 H1047R 突变。'),
    ('doc_07', 'p01', '细胞实验表明，化合物 ZL-2210 可抑制 MET 受体的自身磷酸化。'),
    ('doc_07', 'p02', '该实验独立重复三次，结果一致。'),
    ('doc_08', 'p01', '仅在持续缺氧条件下，ZL-2210 才表现出对 HIF-1α 的抑制作用。'),
    ('doc_09', 'p01', '真实世界研究显示，化合物 ZL-3301 用于治疗 ALK 阳性的非小细胞肺癌，中位无进展生存期为 9.6 个月。'),
    ('doc_10', 'p01', '在 3 例复发患者中检出 ALK 基因的 L1196M 突变。'),
    ('doc_11', 'p01', '综述同时提及化合物 ZL-1042 与 EGFR 通路，但未讨论两者是否存在抑制关系。'),
    ('doc_12', 'p01', '联合用药实验中，ZL-1042 抑制 EGFR T790M，而 ZL-3301 抑制 ALK 融合蛋白，两者靶点不同。'),
]

GOLD_TRIPLES = [
    ('doc_01', 'p01', 'ZL-1042', '药物', '抑制', 'EGFR T790M', '基因', '化合物 ZL-1042 对 EGFR T790M 突变体表现出明显抑制作用'),
    ('doc_02', 'p01', 'ZL-1042', '药物', '治疗', '非小细胞肺癌', '疾病', 'ZL-1042 用于治疗 EGFR 突变阳性的非小细胞肺癌'),
    ('doc_05', 'p01', 'BRCA2 致病性变体', '基因', '诱发', '卵巢癌', '疾病', 'BRCA2 致病性变体诱发了该家系中的多例卵巢癌'),
    ('doc_06', 'p01', 'PIK3CA 基因', '基因', '突变', 'H1047R', '基因', 'PIK3CA 基因发生了 H1047R 突变'),
    ('doc_07', 'p01', 'ZL-2210', '药物', '抑制', 'MET 受体', '基因', '化合物 ZL-2210 可抑制 MET 受体的自身磷酸化'),
    ('doc_09', 'p01', 'ZL-3301', '药物', '治疗', '非小细胞肺癌', '疾病', '化合物 ZL-3301 用于治疗 ALK 阳性的非小细胞肺癌'),
    ('doc_10', 'p01', 'ALK 基因', '基因', '突变', 'L1196M', '基因', '检出 ALK 基因的 L1196M 突变'),
    ('doc_12', 'p01', 'ZL-1042', '药物', '抑制', 'EGFR T790M', '基因', 'ZL-1042 抑制 EGFR T790M'),
    ('doc_12', 'p01', 'ZL-3301', '药物', '抑制', 'ALK 融合蛋白', '基因', 'ZL-3301 抑制 ALK 融合蛋白'),
]

GOLD_ENTITIES = [
    ('doc_03', 'p01', 'KL-7', '药物'),
    ('doc_03', 'p01', 'ALK 融合蛋白', '基因'),
    ('doc_04', 'p01', 'KRAS G12C 变体', '基因'),
    ('doc_04', 'p01', '胰腺导管腺癌', '疾病'),
    ('doc_08', 'p01', 'ZL-2210', '药物'),
    ('doc_08', 'p01', 'HIF-1α', '基因'),
    ('doc_11', 'p01', 'ZL-1042', '药物'),
    ('doc_11', 'p01', 'EGFR', '基因'),
]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def triples_of(rows):
    """只取带关系字段的行，统一成可比较的元组。"""
    out = {}
    for row in rows:
        if "relation" not in row:
            continue
        key = tuple(row.get(k, "") for k in TRIPLE_KEYS)
        out[key] = row
    return out


def _boundary_variant(a, b):
    """两个名称是否只是边界粒度不同（一方包含另一方，或去掉修饰后相同）。"""
    if not a or not b or a == b:
        return False
    return a in b or b in a


def attribute(predicted, gold):
    """把错配分成「实体边界差异」与「关系判断错误」。

    判定依据只有一条：同一段、同一关系下，头或尾实体是否只是边界不同。
    真正的把药配错靶点、或关系方向反了，会落到「关系判断错误」。
    """
    buckets = {"边界差异": [], "关系判断错误": []}

    for key, row in predicted.items():
        if key in gold:
            continue
        doc, para, head, rel, tail = key
        same_slot = [g for g in gold if g[0] == doc and g[1] == para and g[3] == rel]
        if any(_boundary_variant(head, g[2]) or _boundary_variant(tail, g[4]) for g in same_slot):
            buckets["边界差异"].append(("多抽", key, row.get("evidence", "")))
        else:
            buckets["关系判断错误"].append(("多抽", key, row.get("evidence", "")))

    for key, row in gold.items():
        if key in predicted:
            continue
        doc, para, head, rel, tail = key
        same_slot = [p for p in predicted if p[0] == doc and p[1] == para and p[3] == rel]
        if any(_boundary_variant(head, p[2]) or _boundary_variant(tail, p[4]) for p in same_slot):
            buckets["边界差异"].append(("漏抽", key, row.get("evidence", "")))
        else:
            buckets["关系判断错误"].append(("漏抽", key, row.get("evidence", "")))
    return buckets


def report_attribution(version, predictions, gold_triples, out_dir):
    buckets = attribute(triples_of(predictions), gold_triples)
    print(f"\n  {version} 错误归因：边界差异 {len(buckets['边界差异'])} 条，"
          f"关系判断错误 {len(buckets['关系判断错误'])} 条")
    for kind, key, _ in buckets["边界差异"][:4]:
        print(f"    [{kind}] {key[0]} {key[1]}：{key[2]} -{key[3]}-> {key[4]}")
    for kind, key, _ in buckets["关系判断错误"][:4]:
        print(f"    [{kind}] {key[0]} {key[1]}：{key[2]} -{key[3]}-> {key[4]}")
    return {name: [list(item[1]) for item in items] for name, items in buckets.items()}


def cmd_init(args):
    """把内嵌数据集写成 jsonl，方便直接跑 extract / export。"""
    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "paragraphs.jsonl",
                [{"doc_id": d, "para_id": p, "text": t} for d, p, t in PARAGRAPHS])
    rows = [{"doc_id": d, "para_id": p, "head": h, "head_type": ht, "relation": r,
             "tail": tl, "tail_type": tt, "evidence": ev}
            for d, p, h, ht, r, tl, tt, ev in GOLD_TRIPLES]
    rows += [{"doc_id": d, "para_id": p, "entity": e, "entity_type": et}
             for d, p, e, et in GOLD_ENTITIES]
    write_jsonl(out / "gold.jsonl", rows)
    print(f"已写出 {len(PARAGRAPHS)} 个段落、{len(rows)} 条标注至 {out}")


def cmd_extract(args):
    paragraphs = load_paragraphs(args.source)
    gold_rows = read_jsonl(args.gold)
    reference = prepare_reference(gold_rows, paragraphs)     # 黄金集不合法会直接报错

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)                  # 必须是新目录，避免覆盖

    print(f"段落 {len(paragraphs)} 个，模型 {args.model}，温度 {args.temperature}")
    print("A 与 B 交替请求，每段使用同一原文、同一模型、同一温度\n")

    by_version = {"A": [], "B": []}
    raw_log, format_errors = [], []
    for i, ((doc_id, para_id), text) in enumerate(paragraphs.items(), 1):
        for version in ("A", "B"):
            messages = make_messages(doc_id, para_id, text, version)
            raw = chat_completion(messages, model=args.model, temperature=args.temperature)
            raw_log.append({"version": version, "doc_id": doc_id,
                            "para_id": para_id, "response": raw})
            try:
                by_version[version].extend(parse_response(raw, doc_id, para_id))
            except ValueError as error:
                format_errors.append({"version": version, "kind": "模型响应格式无效",
                                      "doc_id": doc_id, "para_id": para_id,
                                      "detail": str(error)})
        print(f"  [{i}/{len(paragraphs)}] {doc_id} {para_id} 完成", flush=True)

    metrics, all_errors = {"mode": "extract"}, []
    for version, rows in by_version.items():
        write_jsonl(out / f"predictions-{version.lower()}.jsonl", rows)
        metrics[version], errors = evaluate(rows, reference, paragraphs, version)
        metrics[version]["diagnostics"]["invalid_response_count"] = sum(
            e["version"] == version for e in format_errors)
        all_errors.extend(errors)

    write_json(out / "metrics.json", metrics)
    write_jsonl(out / "errors.jsonl", all_errors)
    write_jsonl(out / "review_candidates.jsonl", candidates_for_review(by_version))
    write_jsonl(out / "raw_responses.jsonl", raw_log)
    (out / "prompt-a.txt").write_text(BASE_SYSTEM + "\n", encoding="utf-8")
    (out / "prompt-b.txt").write_text(BASE_SYSTEM + EVIDENCE_SYSTEM + "\n", encoding="utf-8")
    write_json(out / "run_metadata.json", {
        "mode": "extract", "model": args.model, "temperature": args.temperature,
        "paragraph_count": len(paragraphs)})

    print("\n" + "=" * 74)
    print(f"{'':<4}{'实体F1':>9}{'三元组F1':>10}{'非法关系':>10}{'缺证据':>8}{'溯源失败':>10}")
    for version in ("A", "B"):
        r = metrics[version]
        d = r["diagnostics"]
        print(f"{version:<4}{r['entities']['f1']:>9.3f}{r['triples']['f1']:>10.3f}"
              f"{d['illegal_relation_rate']:>9.1%}{d['missing_evidence_count']:>8}"
              f"{d['ungrounded_count']:>10}")
    print("=" * 74)

    gold_triples = triples_of(gold_rows)
    attribution = {}
    for version in ("A", "B"):
        attribution[version] = report_attribution(
            version, by_version[version], gold_triples, out)
    write_json(out / "error_attribution.json", attribution)
    print(f"\n结果已写入 {out}")
    print("注意：实体 F1 采用精确匹配，边界粒度不同会被记成一错一对，")
    print("      错误归因把这类情况单独列出，便于区分「标注口径差异」与「真的判断错」。")


def cmd_export(args):
    paragraphs = load_paragraphs(args.source)
    rows = verified_records(read_jsonl(args.review), paragraphs)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "verified.jsonl", rows)
    write_json(out / "verified.json", rows)
    with (out / "verified.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"导出 {len(rows)} 条已核验记录至 {out}")
    print("字段：" + "、".join(EXPORT_FIELDS))


def cmd_analyse(args):
    gold_triples = triples_of(read_jsonl(args.gold))
    out = Path(args.output_dir)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    attribution = {}
    for version in ("A", "B"):
        rows = read_jsonl(out / f"predictions-{version.lower()}.jsonl")
        attribution[version] = report_attribution(version, rows, gold_triples, out)
    write_json(out / "error_attribution.json", attribution)


def main():
    parser = argparse.ArgumentParser(description="实验3 实体关系抽取 A/B 对照")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-data", help="把内嵌数据集写成 jsonl")
    p_init.add_argument("--data-dir", type=Path, default=HERE / "data")

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--source", type=Path, required=True)
    p_ext.add_argument("--gold", type=Path, required=True)
    p_ext.add_argument("--model", required=True)
    p_ext.add_argument("--temperature", type=float, default=0.0)
    p_ext.add_argument("--output-dir", type=Path, required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--source", type=Path, required=True)
    p_exp.add_argument("--review", type=Path, required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)

    p_ana = sub.add_parser("analyse")
    p_ana.add_argument("--output-dir", type=Path, required=True)
    p_ana.add_argument("--gold", type=Path, required=True)

    args = parser.parse_args()
    try:
        {"init-data": cmd_init, "extract": cmd_extract,
         "export": cmd_export, "analyse": cmd_analyse}[args.command](args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"实验三：{error}\n")


if __name__ == "__main__":
    main()
