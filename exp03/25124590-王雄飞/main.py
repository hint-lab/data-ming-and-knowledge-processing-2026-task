"""实验三：医学文档的实体关系抽取与证据核验，比较 A/B 两版提示词并导出已核验记录。"""
import sys
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

TYPES = {"药物", "疾病", "基因"}
RELATIONS = {"治疗", "抑制", "诱发", "突变"}
TRIPLE = ("head", "head_type", "relation", "tail", "tail_type", "evidence")
PRACTICE = [
    ("药物甲用于治疗病型甲。", "药物甲", "病型甲", "治疗"),
    ("药物乙抑制基因乙的表达。", "药物乙", "基因乙", "抑制"),
    ("病型丙由变体甲诱发。", "变体甲", "病型丙", "诱发"),
    ("基因丙发生变体丙突变。", "基因丙", "变体丙", "突变"),
    ("报告未证实药物丁抑制基因丁。", "药物丁", "基因丁", "无明确关系"),
]
PROMPT = """Extract only mentions and assertions in the input medical abstract.
Use exact surface names. For entity types use 药物 for drugs, 疾病 for diseases, 基因 for genes or variants.
For relations use only 治疗 (treats), 抑制 (inhibits), 诱发 (causes), 突变 (mutates).
Keep direction. Omit negated or speculative assertions. Mentioning a trial population or a comparator does not prove treatment.
Return one JSON object: {"entities":[{"entity":"name","entity_type":"type"}],
"triples":[{"head":"name","head_type":"type","relation":"label","tail":"name","tail_type":"type","evidence":""}]}.
Include empty lists when appropriate. Evidence may be empty unless separately required.
Example text: Drug X suppressed ABC1 expression.
Example triple: {"head":"Drug X","head_type":"药物","relation":"抑制","tail":"ABC1","tail_type":"基因","evidence":"Drug X suppressed ABC1 expression."}"""
EVIDENCE = "\nEach triple must quote one exact complete supporting sentence in evidence. Skip the triple when no such sentence directly supports both entities and the relation."


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def location(row):
    return row["doc_id"], row["para_id"]


def source_index(path):
    # 用文档号和段落号定位原文，后续抽取与核验共用这份索引。
    return {location(row): row for row in read_rows(path)}


@lru_cache(maxsize=1)
def local_model(path):
    from llama_cpp import Llama

    return Llama(model_path=path, chat_format="chatml", n_ctx=3072, n_threads=6, verbose=False)


def completion(messages, model=None, gguf=None, max_tokens=900):
    if gguf:
        # 每次推理前重设采样种子，减少两版提示词对比中的随机波动。
        engine = local_model(str(Path(gguf).resolve()))
        engine.set_seed(42)
        result = engine.create_chat_completion(messages=messages, temperature=0, max_tokens=max_tokens)
    else:
        base = os.environ["LAB_LLM_BASE_URL"].rstrip("/")
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("LAB_LLM_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        payload = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens)
        with urlopen(Request(base + "/chat/completions", json.dumps(payload).encode(), headers), timeout=120) as result_stream:
            result = json.load(result_stream)
    return result["choices"][0]["message"]["content"] or ""


def decode(raw, ids):
    # 去掉模型回复可能带的 Markdown 代码围栏，再解析 JSON。
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```") and "\n" in raw:
        raw = raw.split("\n", 1)[1][:-3].strip()
    data = json.loads(raw)
    rows = []
    for key, fields in (("entities", ("entity", "entity_type")), ("triples", TRIPLE)):
        for value in data.get(key, []):
            rows.append(dict(zip(("doc_id", "para_id"), ids)) |
                        {field: value.get(field, "") for field in fields})
    return rows


def entity_key(ids, name, kind):
    if isinstance(name, str) and name.strip() and kind in TYPES:
        return (*ids, name.strip(), kind)


def relation_key(row):
    # 按原文位置、头实体、关系和尾实体构造有方向的三元组键。
    relation = row.get("relation")
    if relation not in RELATIONS:
        return None
    ids = location(row)
    head = entity_key(ids, row.get("head"), row.get("head_type"))
    tail = entity_key(ids, row.get("tail"), row.get("tail_type"))
    if head and tail:
        return (*ids, head[2], relation, tail[2])


def evidence_problem(row, source):
    # 逐字定位证据并检查两个实体是否都在引文里，语义和限定条件留给人工核验。
    text = source.get(location(row), {}).get("text", "")
    quote = row.get("evidence")
    if not isinstance(quote, str) or not quote.strip():
        return "证据为空"
    if quote not in text:
        return "证据无法在该段逐字定位"
    if any(not isinstance(row.get(key), str) or not row[key] or row[key] not in quote
           for key in ("head", "tail")):
        return "证据未同时包含头尾实体"
    return None


def collect(rows, source):
    # 用集合对实体和三元组去重，另按原始输出条数统计格式和溯源问题。
    entities, relations, errors = set(), set(), []
    totals = Counter()
    for row in rows:
        ids = location(row)
        kinds = []
        if ids not in source:
            kinds.append("无效段落编号")
        if "entity" in row:
            key = entity_key(ids, row["entity"], row.get("entity_type"))
            if key and ids in source:
                entities.add(key)
            elif not key:
                kinds.append("非法实体")
        else:
            totals["triple_count"] += 1
            key = relation_key(row)
            if key and ids in source:
                relations.add(key)
            if not isinstance(row.get("relation"), str) or row["relation"] not in RELATIONS:
                totals["illegal_relation"] += 1
                kinds.append("非法关系标签")
            # 将三元组两端的合法实体一并纳入实体评测。
            for field in ("head", "tail"):
                endpoint = entity_key(ids, row.get(field), row.get(field + "_type"))
                if endpoint and ids in source:
                    entities.add(endpoint)
                elif not endpoint:
                    kinds.append(f"非法实体 {field}")
            problem = evidence_problem(row, source)
            if problem:
                totals["ungrounded"] += 1
                totals["missing_evidence"] += problem == "证据为空"
                kinds.append(problem)
        errors.extend({"kind": kind, "row": row} for kind in kinds)
    return entities, relations, errors, totals


def prf(predicted, gold):
    # 按预测集与参考集的交集计算正确数，再求精确率、召回率和 F1。
    tp = len(predicted & gold)
    return {"tp": tp, "predicted": len(predicted), "gold": len(gold),
            "precision": tp / max(1, len(predicted)), "recall": tp / max(1, len(gold)),
            "f1": 2 * tp / max(1, len(predicted) + len(gold))}


def evaluate(rows, gold, source):
    entities, relations, errors, totals = collect(rows, source)
    for kind, a, b in (("实体", entities, gold[0]), ("三元组", relations, gold[1])):
        errors.extend({"kind": kind + "误报", "key": key} for key in sorted(a - b))
        errors.extend({"kind": kind + "漏报", "key": key} for key in sorted(b - a))
    return {"entities": prf(entities, gold[0]), "triples": prf(relations, gold[1]),
            "triple_count": totals["triple_count"],
            "illegal_relation_rate": totals["illegal_relation"] / max(1, totals["triple_count"]),
            "missing_evidence": totals["missing_evidence"], "ungrounded": totals["ungrounded"]}, errors


def compare(args):
    source = source_index(args.source)
    gold = collect(read_rows(args.gold), source)
    archived = {}
    if args.command == "archive":
        for item in read_rows(args.responses):
            archived[(tuple(item["ids"]), item["version"])] = item["response"]
    args.out.mkdir(parents=True, exist_ok=True)
    errors, review = [], {}
    variants = {"A": [], "B": []}
    # 回放模式直接读取两组已有的抽取结果。
    if args.command == "replay":
        variants = {"A": read_rows(args.predictions_a), "B": read_rows(args.predictions_b)}
    else:
        # 两版提示词共用同一段原文，B 版额外要求逐字引用证据。
        prompts = {"A": PROMPT, "B": PROMPT + EVIDENCE}
        for version, prompt in prompts.items():
            (args.out / f"prompt-{version.lower()}.txt").write_text(prompt, encoding="utf-8")
        with (args.out / "responses.jsonl").open("w", encoding="utf-8") as archive:
            for ids, row in source.items():
                for version, prompt in prompts.items():
                    # 回放和实跑共用同一套解析、溯源和计分逻辑，保留格式错误的原始回复。
                    if args.command == "archive":
                        raw = archived[ids, version]
                    else:
                        messages = [{"role": "system", "content": prompt},
                                    {"role": "user", "content": row["text"]}]
                        raw = completion(messages, args.model, args.gguf)
                    # 先保存原始回复，再单独记录解析失败的段落和提示词版本。
                    archive.write(json.dumps({"version": version, "ids": ids, "response": raw},
                                             ensure_ascii=False) + "\n")
                    archive.flush()
                    try:
                        variants[version].extend(decode(raw, ids))
                    except (ValueError, AttributeError, IndexError) as error:
                        errors.append({"version": version, "kind": "响应格式无效", "ids": ids, "error": str(error)})
                print("/".join(ids), "A/B done", flush=True)
    report = {"mode": args.command, "model": args.model or (args.gguf.name if args.gguf else None)}
    if args.command == "archive":
        report["model"] = "Qwen2.5-1.5B-Instruct Q4_K_M (recorded responses)"
    for version, rows in variants.items():
        # 按模型原始输出评分，人工修订只用于后续核验和导出。
        invalid = sum(row["version"] == version and row["kind"] == "响应格式无效" for row in errors)
        report[version], diagnostics = evaluate(rows, gold, source)
        report[version]["invalid_responses"] = invalid
        errors.extend({"version": version, **row} for row in diagnostics)
        write_rows(args.out / f"predictions-{version.lower()}.jsonl", rows)
        for row in rows:
            key = relation_key(row)
            if key is None:
                continue
            # 同一三元组保留不同引文，合并相同候选的提示词来源。
            quote = row.get("evidence") if isinstance(row.get("evidence"), str) else ""
            entry = review.setdefault((*key, quote), dict(row, verification="待核验", prompts=[]))
            if version not in entry["prompts"]:
                entry["prompts"].append(version)
    write_json(args.out / "metrics.json", report)
    write_rows(args.out / "errors.jsonl", errors)
    write_rows(args.out / "review_candidates.jsonl", review.values())
    print(json.dumps(report, ensure_ascii=False, indent=2))


def verify(args):
    source = source_index(args.source)
    fields = ("head", "relation", "tail", "doc_id", "para_id", "evidence", "verification")
    accepted = {}
    # 只导出已核验且能回到原段落定位证据的记录。
    for row in read_rows(args.review):
        if row.get("verification") != "已核验":
            continue
        key = relation_key(row)
        problem = evidence_problem(row, source)
        if not key or problem:
            continue
        # 按三元组去重，将同一批核验结果导出为三种格式。
        accepted.setdefault(key, {field: row[field] for field in fields})
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "verified.jsonl", accepted.values())
    write_json(args.out / "verified.json", list(accepted.values()))
    with (args.out / "verified.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(accepted.values())
    print(f"导出 {len(accepted)} 条已核验记录")



def demo(options):
    from tempfile import mkdtemp

    # 每次创建独立目录，便于重复运行和对照不同批次的输出。
    folder = Path(mkdtemp(prefix="exp03-", dir=Path.cwd()))
    print(f"输出目录 {folder}", flush=True)
    # 将输入和历史回复导出为可逐条复查的 JSONL 文件。
    for name, content in INPUTS.items():
        (folder / name).write_text(content.strip() + "\n", encoding="utf-8")
    # 原始回复与人工核验表分开处理，避免用修正后的三元组计算模型成绩。
    extraction = folder / "extraction"
    args = argparse.Namespace(source=folder / "paragraphs.jsonl", gold=folder / "gold.jsonl",
                              out=extraction, command="extract" if options.gguf or options.model else "archive",
                              model=options.model, gguf=options.gguf)
    if args.command == "archive":
        print("离线回放 24 份历史回复，按原始格式重新解析并评分。")
        args.responses = folder / "responses.jsonl"
    compare(args)
    if args.command == "archive":
        # 仅将原实验复核过的记录交给实验四，新的推理输出需要另行核验。
        verify(argparse.Namespace(source=args.source, review=folder / "reviewed.jsonl", out=folder / "verified"))
    print(f"评测结果 {extraction / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "replay", "verify"):
        action = sub.add_parser(name)
        action.add_argument("--source", type=Path, required=True)
        action.add_argument("--out", type=Path, required=True)
        if name == "verify":
            action.add_argument("--review", type=Path, required=True)
        else:
            action.add_argument("--gold", type=Path, required=True)
            action.set_defaults(model=None, gguf=None)
            if name == "replay":
                action.add_argument("--predictions-a", type=Path, required=True)
                action.add_argument("--predictions-b", type=Path, required=True)
            else:
                group = action.add_mutually_exclusive_group(required=True)
                group.add_argument("--model")
                group.add_argument("--gguf", type=Path)
    exercise = sub.add_parser("exercise")
    exercise.add_argument("--answers", nargs=5)
    demo_parser = sub.add_parser("demo", help="回放历史回复，或用指定模型重新抽取")
    backend = demo_parser.add_mutually_exclusive_group()
    backend.add_argument("--gguf", type=Path)
    backend.add_argument("--model")
    args = parser.parse_args(sys.argv[1:] or ["demo"])
    if args.command == "demo":
        return demo(args)
    if args.command == "exercise":
        for i, (sentence, head, tail, expected) in enumerate(PRACTICE):
            print(f"{i + 1}. {sentence} [{head} → {tail}]")
            if args.answers:
                print("正确" if args.answers[i] == expected else f"再核对，应选 {expected}")
    elif args.command == "verify":
        verify(args)
    else:
        compare(args)


# 每行是一条独立的 JSON 记录。原文段落按 PMID 标明出处，便于从单文件复查实验。


PARAGRAPHS = r'''
{"doc_id": "34170647", "para_id": "p01", "text": "In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks.", "title": "Tirzepatide versus Semaglutide Once Weekly in Patients with Type 2 Diabetes.", "study": "SURPASS-2", "source_url": "https://pubmed.ncbi.nlm.nih.gov/34170647/", "section": "CONCLUSIONS"}
{"doc_id": "34186022", "para_id": "p01", "text": "Tirzepatide showed robust improvements in glycaemic control and bodyweight, without increased risk of hypoglycaemia. The safety profile was consistent with GLP-1 receptor agonists, indicating a potential monotherapy use of tirzepatide for type 2 diabetes treatment.", "title": "Efficacy and safety of a novel dual GIP and GLP-1 receptor agonist tirzepatide in patients with type 2 diabetes (SURPASS-1): a double-blind, randomised, phase 3 trial.", "study": "SURPASS-1", "source_url": "https://pubmed.ncbi.nlm.nih.gov/34186022/", "section": "INTERPRETATION"}
{"doc_id": "34370970", "para_id": "p01", "text": "In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia. Tirzepatide showed a similar safety profile to that of GLP-1 receptor agonists.", "title": "Once-weekly tirzepatide versus once-daily insulin degludec as add-on to metformin with or without SGLT2 inhibitors in patients with type 2 diabetes (SURPASS-3): a randomised, open-label, parallel-group, phase 3 trial.", "study": "SURPASS-3", "source_url": "https://pubmed.ncbi.nlm.nih.gov/34370970/", "section": "INTERPRETATION"}
{"doc_id": "35133415", "para_id": "p01", "text": "Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.", "title": "Effect of Subcutaneous Tirzepatide vs Placebo Added to Titrated Insulin Glargine on Glycemic Control in Patients With Type 2 Diabetes: The SURPASS-5 Randomized Clinical Trial.", "study": "SURPASS-5", "source_url": "https://pubmed.ncbi.nlm.nih.gov/35133415/", "section": "CONCLUSIONS AND RELEVANCE"}
{"doc_id": "37385275", "para_id": "p01", "text": "In this 72-week trial in adults living with obesity and type 2 diabetes, once-weekly tirzepatide 10 mg and 15 mg provided substantial and clinically meaningful reduction in bodyweight, with a safety profile that was similar to other incretin-based therapies for weight management.", "title": "Tirzepatide once weekly for the treatment of obesity in people with type 2 diabetes (SURMOUNT-2): a double-blind, randomised, multicentre, placebo-controlled, phase 3 trial.", "study": "SURMOUNT-2", "source_url": "https://pubmed.ncbi.nlm.nih.gov/37385275/", "section": "INTERPRETATION"}
{"doc_id": "40353578", "para_id": "p01", "text": "Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.", "title": "Tirzepatide as Compared with Semaglutide for the Treatment of Obesity.", "study": "SURMOUNT-5", "source_url": "https://pubmed.ncbi.nlm.nih.gov/40353578/", "section": "CONCLUSIONS"}
{"doc_id": "33567185", "para_id": "p01", "text": "In participants with overweight or obesity, 2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight.", "title": "Once-Weekly Semaglutide in Adults with Overweight or Obesity.", "study": "STEP 1", "source_url": "https://pubmed.ncbi.nlm.nih.gov/33567185/", "section": "CONCLUSIONS"}
{"doc_id": "33667417", "para_id": "p01", "text": "In adults with overweight or obesity, and type 2 diabetes, semaglutide 2·4 mg once a week achieved a superior and clinically meaningful decrease in bodyweight compared with placebo.", "title": "Semaglutide 2·4 mg once a week in adults with overweight or obesity, and type 2 diabetes (STEP 2): a randomised, double-blind, double-dummy, placebo-controlled, phase 3 trial.", "study": "STEP 2", "source_url": "https://pubmed.ncbi.nlm.nih.gov/33667417/", "section": "INTERPRETATION"}
{"doc_id": "35658024", "para_id": "p01", "text": "In this 72-week trial in participants with obesity, 5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight.", "title": "Tirzepatide Once Weekly for the Treatment of Obesity.", "study": "SURMOUNT-1", "source_url": "https://pubmed.ncbi.nlm.nih.gov/35658024/", "section": "CONCLUSIONS"}
{"doc_id": "37622681", "para_id": "p01", "text": "In patients with heart failure with preserved ejection fraction and obesity, treatment with semaglutide (2.4 mg) led to larger reductions in symptoms and physical limitations, greater improvements in exercise function, and greater weight loss than placebo.", "title": "Semaglutide in Patients with Heart Failure with Preserved Ejection Fraction and Obesity.", "study": "STEP-HFpEF", "source_url": "https://pubmed.ncbi.nlm.nih.gov/37622681/", "section": "CONCLUSIONS"}
{"doc_id": "37952131", "para_id": "p01", "text": "In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.", "title": "Semaglutide and Cardiovascular Outcomes in Obesity without Diabetes.", "study": "SELECT", "source_url": "https://pubmed.ncbi.nlm.nih.gov/37952131/", "section": "CONCLUSIONS"}
{"doc_id": "38901554", "para_id": "p01", "text": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively). After RYGB, both AET and DMS significantly decreased (MD: -4.2 [95% CI, -6.1 to -2.3] and -16.6 [95% CI, -25.4 to -7.8], respectively).", "title": "Significant and distinct impacts of sleeve gastrectomy and Roux-en-Y gastric bypass on esophageal acid exposure, esophageal motility, and endoscopic findings: a systematic review and meta-analysis.", "study": "", "source_url": "https://pubmed.ncbi.nlm.nih.gov/38901554/", "section": "RESULTS"}
'''


GOLD = r'''
{"doc_id": "34170647", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "34170647", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "34170647", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "34170647", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks."}
{"doc_id": "34186022", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "34186022", "para_id": "p01", "entity": "hypoglycaemia", "entity_type": "疾病"}
{"doc_id": "34186022", "para_id": "p01", "entity": "Tirzepatide", "entity_type": "药物"}
{"doc_id": "34186022", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "34186022", "para_id": "p01", "entity": "GLP-1 receptor agonists", "entity_type": "药物"}
{"doc_id": "34370970", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "34370970", "para_id": "p01", "entity": "hypoglycaemia", "entity_type": "疾病"}
{"doc_id": "34370970", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "34370970", "para_id": "p01", "entity": "insulin degludec", "entity_type": "药物"}
{"doc_id": "34370970", "para_id": "p01", "entity": "Tirzepatide", "entity_type": "药物"}
{"doc_id": "34370970", "para_id": "p01", "entity": "GLP-1 receptor agonists", "entity_type": "药物"}
{"doc_id": "34370970", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia."}
{"doc_id": "35133415", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "35133415", "para_id": "p01", "entity": "insulin glargine", "entity_type": "药物"}
{"doc_id": "35133415", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "35133415", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks."}
{"doc_id": "37385275", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "37385275", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "37385275", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "37385275", "para_id": "p01", "entity": "incretin-based therapies", "entity_type": "药物"}
{"doc_id": "37385275", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In this 72-week trial in adults living with obesity and type 2 diabetes, once-weekly tirzepatide 10 mg and 15 mg provided substantial and clinically meaningful reduction in bodyweight, with a safety profile that was similar to other incretin-based therapies for weight management."}
{"doc_id": "40353578", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "40353578", "para_id": "p01", "entity": "diabetes", "entity_type": "疾病"}
{"doc_id": "40353578", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "40353578", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "40353578", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72."}
{"doc_id": "33567185", "para_id": "p01", "entity": "overweight", "entity_type": "疾病"}
{"doc_id": "33567185", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "33567185", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "33567185", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In participants with overweight or obesity, 2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight."}
{"doc_id": "33667417", "para_id": "p01", "entity": "overweight", "entity_type": "疾病"}
{"doc_id": "33667417", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "33667417", "para_id": "p01", "entity": "type 2 diabetes", "entity_type": "疾病"}
{"doc_id": "33667417", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "33667417", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In adults with overweight or obesity, and type 2 diabetes, semaglutide 2·4 mg once a week achieved a superior and clinically meaningful decrease in bodyweight compared with placebo."}
{"doc_id": "35658024", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "35658024", "para_id": "p01", "entity": "tirzepatide", "entity_type": "药物"}
{"doc_id": "35658024", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In this 72-week trial in participants with obesity, 5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight."}
{"doc_id": "37622681", "para_id": "p01", "entity": "heart failure with preserved ejection fraction", "entity_type": "疾病"}
{"doc_id": "37622681", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "37622681", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "37622681", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "heart failure with preserved ejection fraction", "tail_type": "疾病", "evidence": "In patients with heart failure with preserved ejection fraction and obesity, treatment with semaglutide (2.4 mg) led to larger reductions in symptoms and physical limitations, greater improvements in exercise function, and greater weight loss than placebo."}
{"doc_id": "37952131", "para_id": "p01", "entity": "cardiovascular disease", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "overweight", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "obesity", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "diabetes", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "myocardial infarction", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "stroke", "entity_type": "疾病"}
{"doc_id": "37952131", "para_id": "p01", "entity": "semaglutide", "entity_type": "药物"}
{"doc_id": "37952131", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "cardiovascular disease", "tail_type": "疾病", "evidence": "In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months."}
'''


REVIEWED = r'''
{"doc_id": "34186022", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "The safety profile was consistent with GLP-1 receptor agonists, indicating a potential monotherapy use of tirzepatide for type 2 diabetes treatment.", "verification": "待核验", "prompts": ["A"], "review_note": "原文写 potential monotherapy use，保留为待核验。"}
{"doc_id": "34370970", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "糖尿病", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia. Tirzepatide showed a similar safety profile to that of GLP-1 receptor agonists.", "verification": "待核验", "prompts": ["A"], "review_note": "与通过核验的同段记录重复，当前候选还翻译了疾病名。"}
{"doc_id": "35133415", "para_id": "p01", "head": "type 2 diabetes", "head_type": "疾病", "relation": "诱发", "tail": "insulin glargine", "tail_type": "药物", "evidence": "Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.", "verification": "待核验", "prompts": ["A"], "review_note": "已有治疗背景被读成疾病诱发药物。"}
{"doc_id": "35133415", "para_id": "p01", "head": "glycemic control", "head_type": "疾病", "relation": "治疗", "tail": "insulin glargine", "tail_type": "药物", "evidence": "Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.", "verification": "待核验", "prompts": ["A"], "review_note": "把结局误作主语，治疗对象误填药物。"}
{"doc_id": "37385275", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In this 72-week trial in adults living with obesity and type 2 diabetes, once-weekly tirzepatide 10 mg and 15 mg provided substantial and clinically meaningful reduction in bodyweight, with a safety profile that was similar to other incretin-based therapies for weight management.", "verification": "已核验", "prompts": ["A", "B"], "review_note": "按完整原句补回研究对象。体重是结局，治疗对象是肥胖。"}
{"doc_id": "33567185", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "lifestyle intervention", "tail_type": "疾病", "evidence": "2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight.", "verification": "待核验", "prompts": ["A"], "review_note": "生活方式干预是同用措施，证据未覆盖研究对象。"}
{"doc_id": "33667417", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "bodyweight", "tail_type": "疾病", "evidence": "semaglutide 2·4 mg once a week achieved a superior and clinically meaningful decrease in bodyweight compared with placebo.", "verification": "待核验", "prompts": ["A"], "review_note": "体重是结局而非疾病，证据片段未覆盖人群，留待核验。"}
{"doc_id": "35658024", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "体重", "tail_type": "疾病", "evidence": "5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight.", "verification": "待核验", "prompts": ["A"], "review_note": "体重是结局，还把实体翻成了原文不存在的中文。"}
{"doc_id": "37622681", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "heart failure with preserved ejection fraction", "tail_type": "疾病", "evidence": "In patients with heart failure with preserved ejection fraction and obesity, treatment with semaglutide (2.4 mg) led to larger reductions in symptoms and physical limitations, greater improvements in exercise function, and greater weight loss than placebo.", "verification": "已核验", "prompts": ["A", "B"], "review_note": "拆开两种疾病，按原句的症状和体能改善核验心衰。"}
{"doc_id": "37952131", "para_id": "p01", "head": "preexisting cardiovascular disease", "head_type": "疾病", "relation": "诱发", "tail": "death from cardiovascular causes", "tail_type": "疾病", "evidence": "In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.", "verification": "待核验", "prompts": ["A"], "review_note": "复合终点被改写成心血管病直接导致死亡。"}
{"doc_id": "37952131", "para_id": "p01", "head": "overweight or obesity", "head_type": "疾病", "relation": "诱发", "tail": "nonfatal myocardial infarction", "tail_type": "疾病", "evidence": "In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.", "verification": "待核验", "prompts": ["A"], "review_note": "纳入条件和非致死性事件被拼成因果关系。"}
{"doc_id": "37952131", "para_id": "p01", "head": "overweight or obesity", "head_type": "疾病", "relation": "诱发", "tail": "nonfatal stroke", "tail_type": "疾病", "evidence": "In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.", "verification": "待核验", "prompts": ["A"], "review_note": "纳入条件和非致死性事件被拼成因果关系。"}
{"doc_id": "38901554", "para_id": "p01", "head": "AET", "head_type": "疾病", "relation": "诱发", "tail": "酸暴露时间", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["A"], "review_note": "指标缩写与全称被读为因果，尾实体又改成了中文。"}
{"doc_id": "38901554", "para_id": "p01", "head": "DMS", "head_type": "疾病", "relation": "诱发", "tail": "酸暴露时间", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["A"], "review_note": "两个并列指标被误读为因果。"}
{"doc_id": "38901554", "para_id": "p01", "head": "SG", "head_type": "药物", "relation": "治疗", "tail": "酸暴露时间", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["A"], "review_note": "手术和测量指标超过本实验药物、疾病、基因的实体范围。"}
{"doc_id": "38901554", "para_id": "p01", "head": "RYGB", "head_type": "药物", "relation": "治疗", "tail": "酸暴露时间", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["A"], "review_note": "手术和测量指标超过本实验药物、疾病、基因的实体范围。"}
{"doc_id": "34170647", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks.", "verification": "已核验", "prompts": ["B"], "review_note": "实体名恢复成原文英文，依据比较中的糖化血红蛋白变化。"}
{"doc_id": "34370970", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia.", "verification": "已核验", "prompts": ["B"], "review_note": "原句支持，保存原有研究条件。"}
{"doc_id": "34370970", "para_id": "p01", "head": "degludec", "head_type": "药物", "relation": "治疗", "tail": "type 2 diabetes", "tail_type": "疾病", "evidence": "In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia.", "verification": "待核验", "prompts": ["B"], "review_note": "比较臂出现在原句中，结论只足以核验优势治疗臂。"}
{"doc_id": "40353578", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.", "verification": "已核验", "prompts": ["B"], "review_note": "实体名恢复成原文英文。仅核验该段明确优于对照的治疗臂。"}
{"doc_id": "40353578", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "肥胖", "tail_type": "疾病", "evidence": "Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.", "verification": "待核验", "prompts": ["B"], "review_note": "句子报告比较结果，当前标注口径仅核验明确获益的治疗臂。"}
{"doc_id": "33567185", "para_id": "p01", "head": "semaglutide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In participants with overweight or obesity, 2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight.", "verification": "已核验", "prompts": ["B"], "review_note": "生活方式干预为联用条件。保留整句，避免把结果归因于单独用药。"}
{"doc_id": "35658024", "para_id": "p01", "head": "tirzepatide", "head_type": "药物", "relation": "治疗", "tail": "obesity", "tail_type": "疾病", "evidence": "In this 72-week trial in participants with obesity, 5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight.", "verification": "已核验", "prompts": ["B"], "review_note": "体重是结局，治疗对象是肥胖。"}
{"doc_id": "38901554", "para_id": "p01", "head": "AET", "head_type": "疾病", "relation": "诱发", "tail": "Acid exposure time", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["B"], "review_note": "AET 是 Acid exposure time 的缩写。"}
{"doc_id": "38901554", "para_id": "p01", "head": "DMS", "head_type": "疾病", "relation": "诱发", "tail": "DeMeester score", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["B"], "review_note": "DMS 是 DeMeester score 的缩写。"}
{"doc_id": "38901554", "para_id": "p01", "head": "SG", "head_type": "药物", "relation": "诱发", "tail": "Acid exposure time", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["B"], "review_note": "手术和测量指标超过本实验药物、疾病、基因的实体范围。"}
{"doc_id": "38901554", "para_id": "p01", "head": "RYGB", "head_type": "疾病", "relation": "诱发", "tail": "DeMeester score", "tail_type": "疾病", "evidence": "Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).", "verification": "待核验", "prompts": ["B"], "review_note": "手术和测量指标超过本实验药物、疾病、基因的实体范围。"}
'''


RESPONSES = r'''
{"version": "A", "ids": ["34170647", "p01"], "response": "{\"entities\":[{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"},{\"entity\":\"semaglutide\",\"entity_type\":\"药物\"}],\n\"triples\":[{\"head\":\"tirzepatide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"糖尿病\",\"tail_type\":\"疾病\",\"evidence\":\"In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks.\"\"},{\"head\":\"semaglutide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"糖尿病\",\"tail_type\":\"疾病\",\"evidence\":\"In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks.\"}]}"}
{"version": "B", "ids": ["34170647", "p01"], "response": "{\"entities\":[{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"},{\"entity\":\"semaglutide\",\"entity_type\":\"药物\"}],\n\"triples\":[{\"head\":\"tirzepatide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"糖尿病\",\"tail_type\":\"疾病\",\"evidence\":\"In patients with type 2 diabetes, tirzepatide was noninferior and superior to semaglutide with respect to the mean change in the glycated hemoglobin level from baseline to 40 weeks.\"}]}"}
{"version": "A", "ids": ["34186022", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"tirzepatide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"type 2 diabetes\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"The safety profile was consistent with GLP-1 receptor agonists, indicating a potential monotherapy use of tirzepatide for type 2 diabetes treatment.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["34186022", "p01"], "response": "```json\n[\n    {\n        \"entities\": [\n            {\n                \"entity\": \"tirzepatide\",\n                \"entity_type\": \"药物\"\n            }\n        ],\n        \"triples\": [\n            {\n                \"head\": \"tirzepatide\",\n                \"head_type\": \"药物\",\n                \"relation\": \"治疗\",\n                \"tail\": \"type 2 diabetes\",\n                \"tail_type\": \"疾病\",\n                \"evidence\": \"The safety profile was consistent with GLP-1 receptor agonists, indicating a potential monotherapy use of tirzepatide for type 2 diabetes treatment.\"\n            }\n        ]\n    }\n]\n```"}
{"version": "A", "ids": ["34370970", "p01"], "response": "{\n  \"entities\": [\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"degludec\",\n      \"entity_type\": \"药物\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"tirzepatide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"糖尿病\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia. Tirzepatide showed a similar safety profile to that of GLP-1 receptor agonists.\"\n    }\n  ]\n}"}
{"version": "B", "ids": ["34370970", "p01"], "response": "{\n  \"entities\": [\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"degludec\",\n      \"entity_type\": \"药物\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"tirzepatide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"type 2 diabetes\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia.\"\n    },\n    {\n      \"head\": \"degludec\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"type 2 diabetes\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with type 2 diabetes, tirzepatide (5, 10, and 15 mg) was superior to titrated insulin degludec, with greater reductions in HbA1c and bodyweight at week 52 and a lower risk of hypoglycaemia.\"\n    }\n  ]\n}"}
{"version": "A", "ids": ["35133415", "p01"], "response": "{\"entities\": [{\"entity\": \"type 2 diabetes\",\"entity_type\": \"疾病\"},{\"entity\": \"insulin glargine\",\"entity_type\": \"药物\"},{\"entity\": \"tirzepatide\",\"entity_type\": \"药物\"},{\"entity\": \"glycemic control\",\"entity_type\": \"疾病\"}],\"triples\": [{\"head\": \"type 2 diabetes\",\"head_type\": \"疾病\",\"relation\": \"诱发\",\"tail\": \"insulin glargine\",\"tail_type\": \"药物\",\"evidence\": \"Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.\"},{\"head\": \"glycemic control\",\"head_type\": \"疾病\",\"relation\": \"治疗\",\"tail\": \"insulin glargine\",\"tail_type\": \"药物\",\"evidence\": \"Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.\"}]}"}
{"version": "B", "ids": ["35133415", "p01"], "response": "{\"entities\":[{\"entity\":\"type 2 diabetes\",\"entity_type\":\"疾病\"},{\"entity\":\"insulin glargine\",\"entity_type\":\"药物\"},{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"}],\"triples\":[{\"head\":\"type 2 diabetes\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"insulin glargine\",\"tail_type\":\"药物\",\"evidence\":\"Among patients with type 2 diabetes and inadequate glycemic control despite treatment with insulin glargine, the addition of subcutaneous tirzepatide, compared with placebo, to titrated insulin glargine resulted in statistically significant improvements in glycemic control after 40 weeks.\"}]}]"}
{"version": "A", "ids": ["37385275", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"bodyweight\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"tirzepatide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"bodyweight\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"once-weekly tirzepatide 10 mg and 15 mg provided substantial and clinically meaningful reduction in bodyweight\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["37385275", "p01"], "response": "{\"entities\":[{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"},{\"entity\":\"bodyweight\",\"entity_type\":\"疾病\"}],\"triples\":[{\"head\":\"tirzepatide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"bodyweight\",\"tail_type\":\"疾病\",\"evidence\":\"once-weekly tirzepatide 10 mg and 15 mg provided substantial and clinically meaningful reduction in bodyweight\"}]}"}
{"version": "A", "ids": ["40353578", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"treatment\",\n      \"entity_type\": \"治疗\"\n    },\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"body weight\",\n      \"entity_type\": \"疾病\"\n    },\n    {\n      \"entity\": \"waist circumference\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"treatment\",\n      \"head_type\": \"治疗\",\n      \"relation\": \"治疗\",\n      \"tail\": \"tirzepatide\",\n      \"tail_type\": \"药物\",\n      \"evidence\": \"Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.\"\n    },\n    {\n      \"head\": \"treatment\",\n      \"head_type\": \"治疗\",\n      \"relation\": \"治疗\",\n      \"tail\": \"semaglutide\",\n      \"tail_type\": \"药物\",\n      \"evidence\": \"Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["40353578", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"tirzepatide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"tirzepatide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"肥胖\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.\"\n    },\n    {\n      \"head\": \"semaglutide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"肥胖\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"Among participants with obesity but without diabetes, treatment with tirzepatide was superior to treatment with semaglutide with respect to reduction in body weight and waist circumference at week 72.\"\n    }\n  ]\n}\n```"}
{"version": "A", "ids": ["33567185", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"lifestyle intervention\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"semaglutide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"lifestyle intervention\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["33567185", "p01"], "response": "{\"entities\":[{\"entity\":\"semaglutide\",\"entity_type\":\"药物\"},{\"entity\":\"lifestyle intervention\",\"entity_type\":\"疾病\"}],\n\"triples\":[{\"head\":\"semaglutide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"lifestyle intervention\",\"tail_type\":\"疾病\",\"evidence\":\"In participants with overweight or obesity, 2.4 mg of semaglutide once weekly plus lifestyle intervention was associated with sustained, clinically relevant reduction in body weight.\"}]}"}
{"version": "A", "ids": ["33667417", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"bodyweight\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"semaglutide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"bodyweight\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"semaglutide 2·4 mg once a week achieved a superior and clinically meaningful decrease in bodyweight compared with placebo.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["33667417", "p01"], "response": "{\"entities\":[{\"entity\":\"semaglutide\",\"entity_type\":\"药物\"},{\"entity\":\"bodyweight\",\"entity_type\":\"疾病\"}],\"triples\":[{\"head\":\"semaglutide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"bodyweight\",\"tail_type\":\"疾病\",\"evidence\":\"semaglutide 2·4 mg once a week achieved a superior and clinically meaningful decrease in bodyweight compared with placebo.\"}]}}"}
{"version": "A", "ids": ["35658024", "p01"], "response": "{\"entities\":[{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"}],\"triples\":[{\"head\":\"tirzepatide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"体重\",\"tail_type\":\"疾病\",\"evidence\":\"5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight.\"}]}"}
{"version": "B", "ids": ["35658024", "p01"], "response": "{\"entities\":[{\"entity\":\"tirzepatide\",\"entity_type\":\"药物\"}],\"triples\":[{\"head\":\"tirzepatide\",\"head_type\":\"药物\",\"relation\":\"治疗\",\"tail\":\"body weight\",\"tail_type\":\"疾病\",\"evidence\":\"In this 72-week trial in participants with obesity, 5 mg, 10 mg, or 15 mg of tirzepatide once weekly provided substantial and sustained reductions in body weight.\"}]}"}
{"version": "A", "ids": ["37622681", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"heart failure with preserved ejection fraction\",\n      \"entity_type\": \"疾病\"\n    },\n    {\n      \"entity\": \"obesity\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"semaglutide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"heart failure with preserved ejection fraction and obesity\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with heart failure with preserved ejection fraction and obesity, treatment with semaglutide (2.4 mg) led to larger reductions in symptoms and physical limitations, greater improvements in exercise function, and greater weight loss than placebo.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["37622681", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"semaglutide\",\n      \"entity_type\": \"药物\"\n    },\n    {\n      \"entity\": \"heart failure with preserved ejection fraction\",\n      \"entity_type\": \"疾病\"\n    },\n    {\n      \"entity\": \"obesity\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"semaglutide\",\n      \"head_type\": \"药物\",\n      \"relation\": \"治疗\",\n      \"tail\": \"heart failure with preserved ejection fraction and obesity\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with heart failure with preserved ejection fraction and obesity, treatment with semaglutide (2.4 mg) led to larger reductions in symptoms and physical limitations, greater improvements in exercise function, and greater weight loss than placebo.\"\n    }\n  ]\n}\n```"}
{"version": "A", "ids": ["37952131", "p01"], "response": "```json\n{\n  \"entities\": [\n    {\n      \"entity\": \"preexisting cardiovascular disease\",\n      \"entity_type\": \"疾病\"\n    },\n    {\n      \"entity\": \"overweight or obesity\",\n      \"entity_type\": \"疾病\"\n    },\n    {\n      \"entity\": \"diabetes\",\n      \"entity_type\": \"疾病\"\n    }\n  ],\n  \"triples\": [\n    {\n      \"head\": \"preexisting cardiovascular disease\",\n      \"head_type\": \"疾病\",\n      \"relation\": \"诱发\",\n      \"tail\": \"death from cardiovascular causes\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.\"\n    },\n    {\n      \"head\": \"overweight or obesity\",\n      \"head_type\": \"疾病\",\n      \"relation\": \"诱发\",\n      \"tail\": \"nonfatal myocardial infarction\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.\"\n    },\n    {\n      \"head\": \"overweight or obesity\",\n      \"head_type\": \"疾病\",\n      \"relation\": \"诱发\",\n      \"tail\": \"nonfatal stroke\",\n      \"tail_type\": \"疾病\",\n      \"evidence\": \"In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.\"\n    }\n  ]\n}\n```"}
{"version": "B", "ids": ["37952131", "p01"], "response": "{\"entities\":[{\"entity\":\"preexisting cardiovascular disease\",\"entity_type\":\"疾病\"},{\"entity\":\"overweight or obesity\",\"entity_type\":\"疾病\"},{\"entity\":\"diabetes\",\"entity_type\":\"疾病\"}],\n\"triples\":[{\"head\":\"preexisting cardiovascular disease\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"patients\",\"tail_type\":\"人群\",\"evidence\":\"In patients with preexisting cardiovascular disease and overweight or obesity but without diabetes, weekly subcutaneous semaglutide at a dose of 2.4 mg was superior to placebo in reducing the incidence of death from cardiovascular causes, nonfatal myocardial infarction, or nonfatal stroke at a mean follow-up of 39.8 months.\"}]}"}
{"version": "A", "ids": ["38901554", "p01"], "response": "{\"entities\": [{\"entity\": \"AET\", \"entity_type\": \"疾病\"}, {\"entity\": \"DMS\", \"entity_type\": \"疾病\"}, {\"entity\": \"SG\", \"entity_type\": \"药物\"}, {\"entity\": \"RYGB\", \"entity_type\": \"药物\"}], \"triples\": [{\"head\": \"AET\", \"head_type\": \"疾病\", \"relation\": \"诱发\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}, {\"head\": \"DMS\", \"head_type\": \"疾病\", \"relation\": \"诱发\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}, {\"head\": \"SG\", \"head_type\": \"药物\", \"relation\": \"治疗\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}, {\"head\": \"RYGB\", \"head_type\": \"药物\", \"relation\": \"治疗\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}, {\"head\": \"RYGB\", \"head_type\": \"药物\", \"relation\": \"治疗\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}, {\"head\": \"RYGB\", \"head_type\": \"药物\", \"relation\": \"治疗\", \"tail\": \"酸暴露时间\", \"tail_type\": \"疾病\", \"evidence\": \"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}]}"}
{"version": "B", "ids": ["38901554", "p01"], "response": "{\"entities\":[{\"entity\":\"AET\",\"entity_type\":\"疾病\"},{\"entity\":\"DMS\",\"entity_type\":\"疾病\"},{\"entity\":\"SG\",\"entity_type\":\"药物\"},{\"entity\":\"RYGB\",\"entity_type\":\"疾病\"}],\n\"triples\":[{\"head\":\"AET\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"Acid exposure time\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"DMS\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"DeMeester score\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"SG\",\"head_type\":\"药物\",\"relation\":\"诱发\",\"tail\":\"Acid exposure time\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"RYGB\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"DeMeester score\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"DMS\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"DeMeester score\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"SG\",\"head_type\":\"药物\",\"relation\":\"诱发\",\"tail\":\"Acid exposure time\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"},\n{\"head\":\"RYGB\",\"head_type\":\"疾病\",\"relation\":\"诱发\",\"tail\":\"DeMeester score\",\"tail_type\":\"疾病\",\"evidence\":\"Acid exposure time (AET) and DeMeester score (DMS) significantly increased after SG (mean difference [MD]: 2.1 [95% CI, 0.3-3.9] and 8.6 [95% CI, 2.0-15.2], respectively).\"}]}"}
'''

INPUTS = {"paragraphs.jsonl": PARAGRAPHS, "gold.jsonl": GOLD,
          "reviewed.jsonl": REVIEWED, "responses.jsonl": RESPONSES}


if __name__ == "__main__":
    main()

