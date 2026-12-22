"""离线复算实验三的 A/B 指标，并检查已核验的交接记录。"""

import argparse
import json
from pathlib import Path
import sys


COURSE_DIR = Path(__file__).resolve().parents[2] / "2026-autumn"
LAB_DIR = COURSE_DIR / "exp03-medical-knowledge-extraction"
DEMO_DIR = COURSE_DIR / "examples" / "knowledge-rag"
VERSIONS = ("A", "B")

sys.path[:0] = [str(LAB_DIR), str(COURSE_DIR)]
from lab import evaluate, parse_response, prepare_reference, triple_key, verified_records
from lab_support import load_paragraphs, read_jsonl
from run_lab import path_fingerprint


def replay_responses(run_dir, source, gold, paragraphs):
    """从真实模型响应复算；检查输入一致性和 A/B 成对覆盖。"""
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["mode"] != "extract":
        raise ValueError("该目录不是正式模型实跑的输出。虚构样例请加 --demo。")
    for input_name, input_path in (("source", source), ("gold", gold)):
        if metadata[input_name]["sha256"] != path_fingerprint(input_path)["sha256"]:
            raise ValueError(f"{input_path.name} 与正式实跑所用文件不一致。")

    missing = {(version, *location) for version in VERSIONS for location in paragraphs}
    predictions = {version: [] for version in VERSIONS}
    invalid = dict.fromkeys(VERSIONS, 0)
    for row in read_jsonl(run_dir / "raw_responses.jsonl"):
        version, doc_id, para_id = row["version"], row["doc_id"], row["para_id"]
        key = (version, doc_id, para_id)
        if key not in missing:
            raise ValueError(f"响应重复或不在本次实验范围内：{key}")
        missing.remove(key)
        try:
            predictions[version].extend(parse_response(row["response"], doc_id, para_id))
        except ValueError:
            invalid[version] += 1
    if missing:
        raise ValueError(f"缺少 {len(missing)} 次 A/B 响应，不能与完整实验成绩比较。")
    return predictions, invalid


def analyze(run_dir, demo):
    data_dir = DEMO_DIR if demo else LAB_DIR / "data"
    source, gold = data_dir / "paragraphs.jsonl", data_dir / "gold.jsonl"
    paragraphs = load_paragraphs(source)
    reference = prepare_reference(read_jsonl(gold), paragraphs)
    if demo:
        predictions = {
            version: read_jsonl(DEMO_DIR / f"predictions-{version.lower()}.jsonl")
            for version in VERSIONS
        }
        invalid = dict.fromkeys(VERSIONS, 0)
        review_path = DEMO_DIR / "review.jsonl"
    else:
        predictions, invalid = replay_responses(run_dir, source, gold, paragraphs)
        review_path = run_dir / "review.jsonl"

    report = {"mode": "demo" if demo else "extract"}
    for version in VERSIONS:
        metrics, _ = evaluate(predictions[version], reference, paragraphs, version)
        metrics["diagnostics"]["invalid_response_count"] = invalid[version]
        report[version] = metrics

    review = read_jsonl(review_path)
    verified = verified_records(review, paragraphs)
    report["review"] = {
        "candidate_rows": len(review),
        "exported_rows": len(verified),
        "unique_triples_by_paragraph": len({triple_key(row) for row in verified}),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=LAB_DIR / "outputs" / "model-ab",
                        help="正式模型实跑的输出目录")
    parser.add_argument("--demo", action="store_true", help="使用仓库自带的虚构样例")
    args = parser.parse_args()
    try:
        report = analyze(args.run_dir, args.demo)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"实验三：{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
