"""实验三｜从段落抽取实体、关系和原文证据。
python main.py          课程虚构样例回放、五条短练习、导出教师核验示例，仅用标准库
python main.py --live   同一批段落实跑 Qwen2.5-1.5B-Instruct；安装 llama-cpp-python==0.3.22 huggingface-hub
python main.py --live --data 资料目录   切换到自备的10到15篇公开摘要和对应黄金标注
将 review_candidates.jsonl 复制一份，对照原文改正并逐条标记已核验或待核验，
用 python main.py --review 核验表路径 导出；自备资料同时指定相同的 --data。
默认数据为 hint-lab/2026-autumn/examples/knowledge-rag 的12篇模拟文档，非临床资料。
"""

import argparse, csv, json, os, urllib.request, hashlib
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


BASIC = """仅从下文逐字识别实体，类型限药物、疾病、基因。关系限治疗、抑制、诱发、突变。否定、假设、只有共现时不要建立肯定关系。输出JSON，实体行格式为[名称,类型]，关系行格式为[头,头类型,关系,尾,尾类型,证据]。示例 {"entities":[["甲片","药物"],["甲病","疾病"]],"triples":[["甲片","药物","治疗","甲病","疾病",""]]}。允许空数组。"""
STRICT = "对每条关系必须在证据字段逐字引述含头尾的完整原句，保留限定条件；无明确支持则省略该关系。"


def extract(docs, out):
    pred = {"A": [], "B": []}
    fail = []
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    dump(out / "prompts.json", {"A": BASIC, "B": BASIC + STRICT})
    for i, ((doc, para), text) in enumerate(docs.items()):
        for m in ("AB" if i % 2 == 0 else "BA"):
            prompt = BASIC + (STRICT if m == "B" else "") + "\n原文：" + text
            path = (
                raw
                / f"{i:02}{m}-{hashlib.sha256(prompt.encode()).hexdigest()[:12]}.txt"
            )
            if not path.exists():
                path.write_text(generate(prompt, True), encoding="utf8")
            print(doc, para, m, flush=True)
            try:
                result = json.loads(path.read_text(encoding="utf8"))
                pos = dict(doc_id=doc, para_id=para)
                for row in result.get("entities", []):
                    if (
                        isinstance(row, list)
                        and len(row) == 2
                        and all(isinstance(v, str) for v in row)
                    ):
                        pred[m].append(dict(**pos, entity=row[0], entity_type=row[1]))
                    else:
                        fail.append([doc, para, m, "实体格式"])
                for row in result.get("triples", []):
                    if (
                        isinstance(row, list)
                        and len(row) in (5, 6)
                        and all(isinstance(v, str) for v in row)
                    ):
                        pred[m].append(
                            dict(
                                **pos,
                                **dict(
                                    zip(
                                        [
                                            "head",
                                            "head_type",
                                            "relation",
                                            "tail",
                                            "tail_type",
                                            "evidence",
                                        ],
                                        row + [""],
                                    )
                                ),
                            )
                        )
                    else:
                        fail.append([doc, para, m, "关系格式"])
            except (TypeError, ValueError, AttributeError) as e:
                fail.append([doc, para, m, str(e)])
    dump(out / "parse_errors.json", fail)
    for m in pred:
        lines(out / f"{m}.jsonl", pred[m])
    return pred


def unpack(rows):
    """实体保留位置和类型，三元组保留位置和方向；微平均前先去重。"""
    entities = set()
    triples = set()
    for r in rows:
        if "entity" in r:
            entities.add((*loc(r), r["entity"], r["entity_type"]))
            continue
        for side in ("head", "tail"):
            entities.add((*loc(r), r[side], r[side + "_type"]))
        triples.add((*loc(r), r["head"], r["relation"], r["tail"]))
    return entities, triples


def metrics(found, expected):
    n = len(found & expected)
    return dict(
        tp=n,
        pred=len(found),
        gold=len(expected),
        precision=n / max(1, len(found)),
        recall=n / max(1, len(expected)),
        f1=2 * n / max(1, len(found) + len(expected)),
    )


def evaluate(docs, gold, pred, out):
    ge, gt = unpack(gold)
    errors = []
    report = {}
    candidates = []
    for mode, rows in pred.items():
        pe, pt = unpack(rows)
        triples = [r for r in rows if "relation" in r]
        for label, a, b in [("实体", pe, ge), ("关系", pt, gt)]:
            for kind, diff in [("漏抽", b - a), ("多抽", a - b)]:
                for k in sorted(diff):
                    errors.append(
                        dict(mode=mode, issue=kind + label, key=k, text=docs.get(k[:2]))
                    )
        invalid = missing = no_support = 0
        for r in triples:
            issues = []
            if r["relation"] not in REL:
                invalid += 1
                issues.append("非法关系")
            if r["head_type"] not in TYPES or r["tail_type"] not in TYPES:
                issues.append("实体类型错误")
            if not r.get("evidence", "").strip():
                missing += 1
            if not grounded(r, docs):
                issues.append("证据缺失、位置错误或引文未包含头尾")
                no_support += 1
            if issues:
                errors.append(dict(mode=mode, issue=issues, row=r))
            candidates.append(dict(**r, mode=mode, verification="待核验"))
        report[mode] = dict(
            entity=metrics(pe, ge),
            relation=metrics(pt, gt),
            raw=len(triples),
            illegal=invalid,
            illegal_rate=invalid / max(1, len(triples)),
            missing_evidence=missing,
            ungrounded=no_support,
        )
    dump(out / "metrics.json", report)
    lines(out / "errors.jsonl", errors)
    lines(out / "review_candidates.jsonl", candidates)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def export(records, docs):
    good = verified(records, docs)
    lines(base / "verified.jsonl", good)
    dump(base / "verified.json", good)
    with (base / "verified.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="head relation tail doc_id para_id evidence verification".split(),
        )
        writer.writeheader()
        writer.writerows(good)
    print("核验通过", len(good), "条；存放于", base)


def exercise():
    # 对照教学仓库中五个已圈定的实体对。末句的否定不能被删除。
    examples = [
        ("教学代号药品甲在虚构材料中用于治疗病型甲。", "药品甲", "病型甲"),
        ("原句称药品乙可抑制标记基因甲。", "药品乙", "标记基因甲"),
        ("原句称病型乙由变体甲诱发。", "变体甲", "病型乙"),
        ("原句称标记基因乙发生变体乙突变。", "标记基因乙", "变体乙"),
        ("报告未能证实药品甲抑制标记基因乙。", "药品甲", "标记基因乙"),
    ]
    log = []
    for s, h, t in examples:
        label = (
            "无明确关系"
            if "未能证实" in s
            else next((x for x in sorted(REL) if x in s), "无明确关系")
        )
        log.append(dict(text=s, head=h, relation=label, tail=t))
    dump(base / "exercise.json", log)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="自备公开摘要目录，含 paragraphs.jsonl 和 gold.jsonl")
    p.add_argument(
        "--live", action="store_true", help="本机运行同一个 Qwen，A/B 只改变证据要求"
    )
    p.add_argument("--review", help="经本人核对并标记的 JSONL，导出给实验四")
    args = p.parse_args()
    setup(args.data)
    print(exercise())
    docs = documents()
    if args.review:
        export(read_rows(Path(args.review)), docs)
    else:
        out = base / ("live" if args.live else "replay")
        out.mkdir(exist_ok=True)
        print("本地模型" if args.live else "人工构造的回放数据，不代表模型表现", out)
        # 只在首次回放时导出样例，避免覆盖 --review 导入的核验结果。
        if not args.data and not args.live and not (base / "verified.jsonl").exists():
            export(source("review"), docs)
        pred = (
            extract(docs, out)
            if args.live
            else {m: source("predictions-" + m.lower()) for m in "AB"}
        )
        evaluate(docs, source("gold"), pred, out)
