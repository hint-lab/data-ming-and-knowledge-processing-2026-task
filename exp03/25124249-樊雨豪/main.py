"""实验3 医学文档实体与关系抽取核心入口。
python main.py replay      # 离线回放 demo 的 A/B 预测
    python main.py extract --model 
    python main.py verify --review 核验表.jsonl

默认源与黄金集使用 2026-autumn/examples/knowledge-rag/ 下的 demo 文件；
extract 需要一个显式配置的 Chat Completions 兼容服务（LAB_LLM_BASE_URL）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from hashlib import sha256
from pathlib import Path

from lab import (
    BASE_SYSTEM,
    EVIDENCE_SYSTEM,
    EXPORT_FIELDS,
    candidates_for_review,
    evaluate,
    make_messages,
    parse_response,
    prepare_reference,
    verified_records,
)
from lab_support import chat_completion, load_paragraphs, read_jsonl

HERE = Path(__file__).resolve().parent
AUTUMN = HERE.parent
REPO = AUTUMN.parent
DEMO = AUTUMN / "examples" / "knowledge-rag"
DEFAULT_SOURCE = DEMO / "paragraphs.jsonl"
DEFAULT_GOLD = DEMO / "gold.jsonl"
DEFAULT_PRED_A = DEMO / "predictions-a.jsonl"
DEFAULT_PRED_B = DEMO / "predictions-b.jsonl"
DEFAULT_REVIEW = DEMO / "review.jsonl"
DEFAULT_OUTPUT = HERE / "outputs" / "main-run"


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def path_fingerprint(path):
    return {"name": Path(path).name, "sha256": sha256(Path(path).read_bytes()).hexdigest()}


def write_prompts(dest):
    (dest / "prompt-a.txt").write_text(BASE_SYSTEM + "\n", encoding="utf-8")
    (dest / "prompt-b.txt").write_text(BASE_SYSTEM + EVIDENCE_SYSTEM + "\n", encoding="utf-8")


def evaluate_and_write(args, mode, by_version, reference, paragraphs, *,
                       raw_responses=None, format_errors=()):
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {
        "mode": mode,
        "source": path_fingerprint(args.source),
        "gold": path_fingerprint(args.gold),
        "paragraph_count": len(paragraphs),
    }
    if mode == "extract":
        metadata.update(model=args.model, temperature=args.temperature)
    else:
        metadata.update(
            predictions_a=path_fingerprint(args.predictions_a),
            predictions_b=path_fingerprint(args.predictions_b),
            provenance="人工模拟输出离线回放；未向模型发送请求。",
        )
    write_json(dest / "run_metadata.json", metadata)

    metrics = {"mode": mode}
    errors = list(format_errors)
    for version, rows in by_version.items():
        write_jsonl(dest / f"predictions-{version.lower()}.jsonl", rows)
        metrics[version], observed = evaluate(rows, reference, paragraphs, version)
        metrics[version]["diagnostics"]["invalid_response_count"] = sum(
            error["version"] == version for error in format_errors
        )
        errors.extend(observed)
    write_json(dest / "metrics.json", metrics)
    write_jsonl(dest / "errors.jsonl", errors)
    write_jsonl(dest / "review_candidates.jsonl", candidates_for_review(by_version))

    if raw_responses is not None:
        write_jsonl(dest / "raw_responses.jsonl", raw_responses)
        write_prompts(dest)

    print("模式：", "模型实跑" if mode == "extract" else "离线回放")
    for version in by_version:
        report = metrics[version]
        diagnostics = report["diagnostics"]
        print(
            f"{version} 实体 F1 {report['entities']['f1']:.3f}"
            f" 三元组 F1 {report['triples']['f1']:.3f}"
            f" 非法关系 {diagnostics['illegal_relation_rate']:.1%}"
            f" 缺少证据 {diagnostics['missing_evidence_count']}"
            f" 溯源未通过 {diagnostics['ungrounded_count']}"
        )
    print("输出：", dest / "metrics.json", dest / "errors.jsonl", dest / "review_candidates.jsonl")
    return metrics


def run_replay(args):
    paragraphs = load_paragraphs(args.source)
    reference = prepare_reference(read_jsonl(args.gold), paragraphs)
    by_version = {
        "A": read_jsonl(args.predictions_a),
        "B": read_jsonl(args.predictions_b),
    }
    evaluate_and_write(args, "replay", by_version, reference, paragraphs)


def run_extract(args):
    paragraphs = load_paragraphs(args.source)
    reference = prepare_reference(read_jsonl(args.gold), paragraphs)
    by_version, raw_responses, format_errors = {"A": [], "B": []}, [], []
    for (doc_id, para_id), text in paragraphs.items():
        for version in ("A", "B"):
            messages = make_messages(doc_id, para_id, text, version)
            raw = chat_completion(messages, model=args.model, temperature=args.temperature)
            raw_responses.append({
                "version": version, "doc_id": doc_id, "para_id": para_id, "response": raw
            })
            try:
                by_version[version].extend(parse_response(raw, doc_id, para_id))
            except ValueError as error:
                format_errors.append({
                    "version": version, "kind": "模型响应格式无效",
                    "doc_id": doc_id, "para_id": para_id, "detail": str(error),
                })
    evaluate_and_write(
        args, "extract", by_version, reference, paragraphs,
        raw_responses=raw_responses, format_errors=format_errors,
    )


def run_verify(args):
    paragraphs = load_paragraphs(args.source)
    rows = verified_records(read_jsonl(args.review), paragraphs)
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / "verified.jsonl", rows)
    write_json(dest / "verified.json", rows)
    with (dest / "verified.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"输出 {len(rows)} 条已核验记录至 {dest}")


def build_parser():
    parser = argparse.ArgumentParser(description="实验3 实体与关系抽取核心入口")
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser("replay", help="离线回放 A/B 预测")
    replay.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    replay.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    replay.add_argument("--predictions-a", type=Path, default=DEFAULT_PRED_A)
    replay.add_argument("--predictions-b", type=Path, default=DEFAULT_PRED_B)
    replay.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    replay.set_defaults(action=run_replay)

    extract = sub.add_parser("extract", help="调用 Chat Completions 服务实跑 A/B")
    extract.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    extract.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    extract.add_argument("--model", required=True)
    extract.add_argument("--temperature", type=float, default=0.0)
    extract.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    extract.set_defaults(action=run_extract)

    verify = sub.add_parser("verify", help="导出人工核验后的固定字段")
    verify.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    verify.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    verify.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    verify.set_defaults(action=run_verify)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "extract" and not os.environ.get("LAB_LLM_BASE_URL", "").strip():
        parser.exit(2, "实验三：未设置 LAB_LLM_BASE_URL，不能实跑模型。\n")
    try:
        args.action(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"实验三：{error}\n")


if __name__ == "__main__":
    main()
