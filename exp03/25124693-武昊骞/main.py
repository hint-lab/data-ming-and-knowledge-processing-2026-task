import argparse
import json
from urllib.request import Request, build_opener
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
course = next(ROOT.parent.glob("data-mining-*/data-mining-*/2026-autumn"))
sys.path.insert(0, str(course / "exp03-medical-knowledge-extraction"))
import run_lab as lab
from lab import EVIDENCE_SYSTEM
from lab_support import _NoRedirect

BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"


def request_json(messages, key):
    payload = dict(model=MODEL, messages=messages, temperature=0, max_tokens=2048,
                   thinking={"type": "disabled"}, response_format={"type": "json_object"})
    req = Request(BASE + "/chat/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with build_opener(_NoRedirect()).open(req, timeout=120) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"], data["usage"]

DATA = ROOT / "data"
OUT = ROOT / "results"


def load_inputs():
    docs = lab.load_paragraphs(DATA / "paragraphs.jsonl")
    prompts = {v: (ROOT / f"prompts/{v}.txt").read_text(encoding="utf8") for v in "AB"}
    if prompts["B"] != prompts["A"] + EVIDENCE_SYSTEM:
        raise ValueError("提示词应只相差证据要求")
    return docs, prompts


def extract(docs, prompts, key, out):
    cache = out / "raw_responses.jsonl"
    raw = lab.read_jsonl(cache) if cache.exists() else []
    done = {(r["doc_id"], r["para_id"], r["version"]) for r in raw}
    if len(done) != len(raw):
        raise ValueError("原始回答有重复，请核对")
    for (doc, para), text in docs.items():
        user = json.dumps(dict(doc_id=doc, para_id=para, text=text), ensure_ascii=False)
        for v, prompt in prompts.items():
            if (doc, para, v) in done:
                continue
            messages = [dict(role="system", content=prompt), dict(role="user", content=user)]
            answer, usage = request_json(messages, key)
            row = dict(doc_id=doc, para_id=para, version=v, response=answer, usage=usage)
            with cache.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw.append(row)
            print(f"{len(raw)}/{2*len(docs)} {doc} {v}", flush=True)
            if len(raw) == 1:
                lab.parse_response(answer, doc, para)
    return raw


def score(docs, prompts, raw, gold, model, out):
    reference = lab.prepare_reference(lab.read_jsonl(gold), docs)
    pred = {"A": [], "B": []}
    errors = []
    for r in raw:
        v = r["version"]
        try:
            pred[v].extend(lab.parse_response(r["response"], r["doc_id"], r["para_id"]))
        except ValueError as e:
            errors.append(dict(version=v, doc_id=r["doc_id"], para_id=r["para_id"],
                               kind="模型响应格式无效", detail=str(e)))
    args = SimpleNamespace(command="extract", model=model, temperature=0.0,
                           source=DATA/"paragraphs.jsonl", gold=gold, output_dir=out)
    lab.write_comparison(args, pred, reference, docs, format_errors=errors)
    for v, text in prompts.items():
        (out/f"prompt-{v.lower()}.txt").write_text(text, encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "run", "score", "verify"])
    args = parser.parse_args()
    docs, prompts = load_inputs()
    gold = DATA / "gold.jsonl"
    if not gold.exists():
        gold = DATA / "gold_draft.jsonl"
        print("使用待人工确认的参考标注，指标仅供初评")
    ref = lab.prepare_reference(lab.read_jsonl(gold), docs)
    print(len(docs), "段", len(ref.entities), "实体", len(ref.triples), "三元组")
    if args.action == "check":
        return
    if args.action == "verify":
        lab.verify(SimpleNamespace(source=DATA/"paragraphs.jsonl", review=OUT/"review.jsonl",
                                   output_dir=ROOT/"verified"))
        return
    config = OUT / "config.json"
    saved = json.loads(config.read_text(encoding="utf8")) if config.exists() else {}
    model, base = MODEL, BASE
    digest = sha256(json.dumps([list(docs.items()), prompts]).encode()).hexdigest()
    params = dict(model=model, base=base, temperature=0, digest=digest, thinking="disabled", max_tokens=2048)
    if saved and params != saved:
        raise ValueError("模型、地址、原文或提示词已改变，不能混用结果")
    if args.action == "run":
        from tkinter import Tk, simpledialog
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        key = simpledialog.askstring("实验三 · 本机输入", f"{base}\n{model}\n仅发送公开摘要，最多 {2*len(docs)} 次请求。\n输入 API Key 后按确定开始，取消则退出。", show="*", parent=root)
        root.destroy()
        if not key or not key.strip():
            sys.exit("已取消")
        if not key.strip().isascii() or any(c.isspace() for c in key.strip()):
            sys.exit("密钥输入格式无效")
        lab.write_json(config, params)
        raw = extract(docs, prompts, key.strip(), OUT)
    else:
        raw = lab.read_jsonl(OUT / "raw_responses.jsonl")
    expected = {(d,p,v) for d,p in docs for v in prompts}
    if len(raw) != len(expected) or {(r["doc_id"],r["para_id"],r["version"]) for r in raw} != expected:
        raise ValueError("A/B 回答不齐，暂不评分")
    score(docs, prompts, raw, gold, model, OUT)


if __name__ == "__main__":
    main()
