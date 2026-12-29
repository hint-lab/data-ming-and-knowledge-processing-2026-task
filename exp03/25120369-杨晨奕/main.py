# 关于这份代码的一点说明：
#
# 这份代码其实是我给自己做的一份手敲教程。
# 我先让 GPT 生成了实验代码，然后让它按照我的理解方式，
# 把整个项目拆成一个个步骤，解释每一步在做什么、为什么这么做。
#
# 虽然感觉现在已经很少有人会从头到尾手敲一遍代码了，
# 但我觉得看懂代码和自己写出来还是有一定区别的。
# 所以最后我选择让 GPT 教我，自己跟着一步一步手敲，
# 遇到不理解的地方就继续问，直到理解整个项目的实现过程。
#
# 这也是为什么这份代码的注释会比较多，有些地方甚至显得很基础，
# 因为这些注释本身就是我在学习过程中给自己准备的教程。

"""实验 3 · 对比两版提示词（无证据约束 A vs 强制逐字引证 B）在医学文献实体与关系抽取上的差异。
直接运行：读取项目中已保存的 A/B 原始输出，重算指标并生成明细表。
加上 --live：现场请求本地 llama-server 重新抽取（可配 --doc 8701013 只跑单篇）。
人工核验：在生成的「抽取明细.csv」中填写 review=已核验、reviewer 和 qualifier 后，
         可用 --reviewed <CSV路径> 重新运行，将本人确认的三元组导出交接给实验 4。
"""

# ==================== 第 1 步：解析参数，读取医学摘要语料与公开标注 ====================
# 目标：加载 10 篇带段落编号（P01, P02...）的 PubMed 摘要及对应公开标注（published_gold.json）。
# 核对：直接运行显示共 10 篇；加 --doc 8701013 可单独查看法莫替丁病例摘要。
import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--doc", help="PubMed 文献编号，默认处理全部摘要")
parser.add_argument("--live", action="store_true")
parser.add_argument("--reviewed", type=Path, help="自己复核并保存的抽取明细 CSV")
parser.add_argument("--url", default=os.getenv("DM_LLM", "http://127.0.0.1:18067"))
args = parser.parse_args()

project = args.project.resolve()
archive = project / "运行结果"
output = project / "手敲教程" / "运行结果" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


docs = read(project / "数据" / "abstracts.json")
gold = read(project / "数据" / "published_gold.json")
if args.doc:
    if args.doc not in docs:
        parser.error("文献编号不在当前语料中")
    docs = {args.doc: docs[args.doc]}
first = next(iter(docs))
print("共", len(docs), "篇。示例", first, docs[first]["paragraphs"]["P01"])


# ==================== 第 2 步：定义 A/B 两组抽取提示词与合法关系集合 ====================
# 目标：
#   A 组只使用基础提示词（PROMPT），要求抽取实体和四类关系，不强制填写原文证据；
#   B 组在基础上追加 CONSTRAINT，强制把支持关系的原句逐字复制到 evidence，并保留否定/条件等限定语。
# 核对：可对照 PROMPT 中的示例，看清一条关系包含 head、relation、tail、paragraph_id、evidence 五个字段。
PROMPT = """Read the abstract. List English drug, disease and gene names, then extract relationships between named entities. Copy entity names exactly. Use one of these verbs: treats, inhibits, induces, mutates. Return JSON only. Example input: P01 Drug X induced rash. Example output: {"entities":[{"surface":"Drug X","type":"drug"},{"surface":"rash","type":"disease"}],"relations":[{"head":"Drug X","relation":"induces","tail":"rash","paragraph_id":"P01","evidence":""}]}. Do not repeat records. Use an empty list when appropriate."""
CONSTRAINT = """ For every relation copy a verbatim supporting sentence into evidence. Preserve uncertainty, negation and conditions. Omit any relation without a supporting sentence."""
verbs = {"treats", "inhibits", "induces", "mutates"}


# ==================== 第 3 步：构造 JSON Schema 并调用本地模型接口 ====================
# 目标：利用 llama-server 的 json_schema 约束，强制模型严格按指定字段输出合法 JSON，避免格式解析失败。
# 核对：这里仅定义请求函数，实际调用需要第 4 步配合 --live 参数触发。
def records(fields):
    """生成对象数组的 JSON Schema，禁止出现规定之外的多余字段。"""
    return {"type": "array", "items": {"type": "object", "required": fields,
            "properties": {field: {"type": "string"} for field in fields}, "additionalProperties": False}}


def extract(paragraphs, extra):
    """把一篇摘要的所有段落拼接后发给本地 Qwen 模型，返回结构化的实体与关系列表。"""
    text = "\n".join(f"{pid} {sentence}" for pid, sentence in paragraphs.items())
    prompt = PROMPT + extra + "\n\n" + text
    fields = ["head", "relation", "tail", "paragraph_id", "evidence"]
    schema = {"type": "object", "required": ["entities", "relations"], "additionalProperties": False,
              "properties": {"entities": records(["surface", "type"]), "relations": records(fields)}}
    # 按 Qwen ChatML 格式拼接对话；末尾加 /no_think 和空 <think> 块用于关闭思考过程，直接输出 JSON
    formatted = "<|im_start|>user\n" + prompt + "\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    payload = dict(prompt=formatted, temperature=0, seed=42, n_predict=2300, json_schema=schema, stop=["<|im_end|>"])
    request = Request(args.url.rstrip("/") + "/completion", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    # ProxyHandler({}) 显式禁用系统代理，防止访问本地 127.0.0.1 时走代理导致超时或 502
    with build_opener(ProxyHandler({})).open(request, timeout=360) as response:
        reply = json.load(response)
    # 如果达到 max_tokens 上限被截断，JSON 可能残缺或漏掉后半部分关系，直接报错提示
    if reply.get("stopped_limit") or reply.get("stop_type") == "limit":
        raise ValueError("模型达到长度上限，本篇结果不完整")
    value = json.loads(reply["content"])
    return {"entities": [[r["surface"], r["type"]] for r in value["entities"]],
            "relations": [[r[k] for k in fields] for r in value["relations"]]}


# ==================== 第 4 步：获取 A、B 两组的原始抽取结果 ====================
# 目标：让 A、B 两组处理完全相同的摘要；默认从“运行结果/模型原始输出”回放，加 --live 则现场请求模型。
# 核对：终端会打印数据来源，并输出第一篇文献 B 组抽到的前两条实体。
predictions = {"A": {}, "B": {}}
print("数据来源", "本次本地模型生成" if args.live else "项目中已保存的 A/B 模型输出")
for doc_id, doc in docs.items():
    for arm, extra in [("A", ""), ("B", CONSTRAINT)]:
        filename = f"{doc_id}_{arm}.json"
        if args.live:
            result = extract(doc["paragraphs"], extra)
            save(output / "模型原始输出" / filename, result)
        else:
            result = read(archive / "模型原始输出" / filename)
        predictions[arm][doc_id] = result
print("第一篇 B 组的前两条实体", predictions["B"][first]["entities"][:2])


# ==================== 第 5 步：对抽取结果评分，并定位“引文未对上原文”等典型问题 ====================
# 目标：
#   1. 与公开标注比较实体识别与 CID（化学物诱发疾病）文档级关系的 P/R/F1；
#   2. 逐条检查关系词是否合法（legal）、模型引用的 evidence 是否真能在对应原文段落中逐字找到（exact_quote）。
# 核对：回放 10 篇时，A 有 45 条引文未定位，B 有 3 条；终端会打印前 2 条异常记录供排查。
def norm(text):
    """统一转小写并压缩多余空白，用于宽松对齐实体名称。"""
    return " ".join(text.lower().split())


def prf(reference, found):
    """计算精确率 P（预测对了多少）、召回率 R（标准答案找回多少）和 F1。"""
    hits = len(reference & found)
    return {"TP": hits, "pred": len(found), "gold": len(reference),
            "P": hits / max(1, len(found)), "R": hits / max(1, len(reference)),
            "F1": 2 * hits / max(1, len(reference) + len(found))}


details = []
metrics = {}
for arm, documents in predictions.items():
    true_entities, found_entities = set(), set()
    true_cid, found_cid = set(), set()
    for doc_id, prediction in documents.items():
        # 建立「(实体类型, 归一化词面) -> MeSH 概念编号集合」的映射，因为公开 CID 标注按 MeSH 编号记录
        names = defaultdict(set)
        for mention in gold[doc_id]["mentions"]:
            kind = {"Chemical": "drug", "Disease": "disease"}[mention["type"]]
            name = norm(mention["text"])
            true_entities.add((doc_id, name, kind))
            names[kind, name].update(k for k in mention["mesh"].split("|") if k != "-1")
        true_cid.update((doc_id, h, t) for h, t in gold[doc_id]["induced"])

        for surface, kind in prediction["entities"]:
            if norm(kind) != "gene":  # 公开数据集（CDR）只标注了药物和疾病，不评测基因实体
                found_entities.add((doc_id, norm(surface), norm(kind)))

        for head, relation, tail, pid, quote in prediction["relations"]:
            paragraph = docs[doc_id]["paragraphs"].get(pid, "")
            # 空字符串在 Python 里 `"" in paragraph` 永远为 True，因此必须先 strip() 判非空
            quoted = bool(quote.strip()) and quote in paragraph
            if relation == "induces":
                # 若预测实体在标注词典里查不到 MeSH 编号，用 "?词面" 占位，确保误报仍计入 pred 总数
                heads = names.get(("drug", norm(head))) or {"?" + norm(head)}
                tails = names.get(("disease", norm(tail))) or {"?" + norm(tail)}
                found_cid.update((doc_id, h, t) for h in heads for t in tails)
            details.append(dict(arm=arm, doc_id=doc_id, para_id=pid, head=head, relation=relation,
                                tail=tail, evidence=quote, legal=relation in verbs, exact_quote=quoted,
                                paragraph=paragraph, review="待核验", reviewer="", qualifier=""))

    rows = [r for r in details if r["arm"] == arm]
    illegal = sum(not r["legal"] for r in rows)
    missing = sum(not r["exact_quote"] for r in rows)
    metrics[arm] = dict(entity=prf(true_entities, found_entities), CID=prf(true_cid, found_cid),
                        raw_relations=len(rows), illegal=illegal, illegal_rate=illegal / max(1, len(rows)),
                        no_exact_quote=missing)
    print(arm, "实体 P/R/F1", metrics[arm]["entity"], "文档级诱发关系", metrics[arm]["CID"])
    print("关系总数", len(rows), "非法关系", illegal, "引文未定位", missing)
    issues = [r for r in rows if not r["legal"] or not r["exact_quote"]]
    for row in issues[:2]:
        print("复核", row["doc_id"], row["para_id"], row["head"], row["relation"], row["tail"])
        print("模型引文", repr(row["evidence"]), "原段落", row["paragraph"])


# ==================== 第 6 步：保存指标与「抽取明细.csv」，预留人工核验列 ====================
# 目标：将每条抽取记录连同原段落一起写入 CSV，方便人工顺着文献号/段落号核对并填写 review/reviewer/qualifier。
# 核对：打开输出目录中的 抽取明细.csv，可以看到 evidence、paragraph 及末尾三列人工核验字段。
save(output / "metrics.json", {"source": "live" if args.live else "archived", "models": metrics})
fields = ["arm", "doc_id", "para_id", "head", "relation", "tail", "evidence", "legal", "exact_quote",
          "paragraph", "review", "reviewer", "qualifier"]
with (output / "抽取明细.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(details)


# ==================== 第 7 步：校验并导出「交接三元组.json」供实验 4 使用 ====================
# 目标：只允许经人工确认（--reviewed）或通过公开标注与原文双重校验的样例进入实验 4 的知识辅助库。
# 核对：默认运行会导出完整 11 条已校验样例；查看交接三元组.json 确认实体、段落号、引文和限定条件齐全。
handoff = []
if args.reviewed:
    with args.reviewed.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["review"] != "已核验" or row["doc_id"] not in docs:
                continue
            paragraph = docs[row["doc_id"]]["paragraphs"][row["para_id"]]
            # 人工核验记录必须同时满足：关系合法、引文非空且在原段落逐字出现、实体/复核人/限定条件均非空
            if (row["relation"] not in verbs or not row["evidence"].strip() or row["evidence"] not in paragraph
                    or not all(row[k].strip() for k in ("head", "tail", "reviewer", "qualifier"))):
                raise ValueError(f"已核验记录缺少证据、限定或署名，请检查 {row['doc_id']}")
            record = {k: row[k] for k in ("head", "relation", "tail", "doc_id", "para_id", "evidence", "qualifier")}
            record["verification"] = "个人核验：" + row["reviewer"]
            if record not in handoff:
                handoff.append(record)

example_table = archive / "交接三元组.json"
examples = read(example_table) if not args.reviewed and example_table.exists() else []


def concept_ids(mentions, surface, kind):
    """在公开标注中查找指定词面与类型对应的所有 MeSH 编号。"""
    ids = set()
    for mention in mentions:
        if mention["type"] == kind and norm(mention["text"]) == norm(surface):
            ids.update(key for key in mention["mesh"].split("|") if key != "-1")
    return ids


for row in examples:
    doc_id = row["doc_id"]
    if doc_id not in docs:
        continue
    paragraph = docs[doc_id]["paragraphs"][row["para_id"]]
    evidence = row["evidence"]
    mentions = gold[doc_id]["mentions"]
    heads = concept_ids(mentions, row["head"], "Chemical")
    tails = concept_ids(mentions, row["tail"], "Disease")
    # 校验交接样例：必须能对应到公开 CID 标注中的某组 (drug, disease) 关系，且引文逐字出现在原段落并包含头尾实体
    linked = any(h in heads and t in tails for h, t in gold[doc_id]["induced"])
    if not (linked and row["relation"] == "诱发（CID）" and evidence.strip() and evidence in paragraph
            and all(norm(row[k]) in norm(evidence) for k in ("head", "tail"))):
        raise ValueError(f"交接记录与公开标注或原文不一致：{doc_id}")
    handoff.append(row)

save(output / "交接三元组.json", handoff)
print("交接来源", "指定的复核表" if args.reviewed else "既有标注样例", "记录数", len(handoff), "本轮目录", output)
