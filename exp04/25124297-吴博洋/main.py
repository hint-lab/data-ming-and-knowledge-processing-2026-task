"""离线回放实验四的双轨排序与评分。运行 main.py 看汇总，附加 --case F02 看单题。"""

import argparse
import json
from pathlib import Path
import sys


COURSE_DIR = Path(__file__).resolve().parents[2] / "2026-autumn"
LAB_DIR = COURSE_DIR / "exp04-evidence-assisted-rag"
RUN_DIR = LAB_DIR / "outputs" / "formal"

sys.path[:0] = [str(LAB_DIR), str(COURSE_DIR)]
from evaluation import TRACKS, paragraph_key, read_grades, read_questions, summarize
from lab_support import read_jsonl


def replay_ranking(row):
    """从正式召回的相似度和核验命中记录重排，不使用日志中的综合分。"""
    candidates = sorted(row["candidates"], key=lambda item: item["baseline_rank"])
    config = row["config"]
    if len({paragraph_key(item) for item in candidates}) != len(candidates):
        raise ValueError(f"{row['id']} 的共享候选有重复")
    if [item["baseline_rank"] for item in candidates] != list(range(1, config["candidate_limit"] + 1)):
        raise ValueError(f"{row['id']} 的候选名次不完整")

    # 同一段命中多条关系仍只加一次；同分时保持原始向量名次。
    def boosted_score(item):
        return item["similarity"] + (0.25 if item["hits"] else 0.0)

    fallback = not any(item["hits"] for item in candidates)
    enhanced = candidates if fallback else sorted(candidates, key=boosted_score, reverse=True)
    limit = config["context_limit"]
    selected = {"baseline": candidates[:limit], "enhanced": enhanced[:limit]}
    if fallback != row["fallback"]:
        raise ValueError(f"{row['id']} 的回退状态与正式日志不符")
    for track, evidence in selected.items():
        recorded = row["tracks"][track]["evidence"]
        if list(map(paragraph_key, evidence)) != list(map(paragraph_key, recorded)):
            raise ValueError(f"{row['id']} / {track} 的 Top-{limit} 与正式日志不符")


def analyze(case_id):
    questions = read_questions(read_jsonl(LAB_DIR / "data" / "questions.jsonl"))
    grades = read_grades(read_jsonl(RUN_DIR / "grades.jsonl"), questions)
    logs = read_jsonl(RUN_DIR / "logs.jsonl")
    for row in logs:
        replay_ranking(row)

    scored, metrics = summarize(logs, questions, grades)
    if case_id is None:
        return metrics
    if case_id not in questions:
        raise ValueError(f"没有题号 {case_id}，可选：{', '.join(questions)}")
    row = next(item for item in scored if item["id"] == case_id)
    case = {"id": case_id, "question": row["question"], "fallback": row["fallback"]}
    for track in TRACKS:
        result = row["tracks"][track]
        case[track] = {
            "evidence": [
                {key: item[key] for key in ("citation", "baseline_rank", "rank", "similarity", "score")}
                for item in result["evidence"]
            ],
            "answer": result["answer"],
            "evidence_recall_at_3": result["evidence_recall_at_3"],
            "answer_correct": result["human_correct"],
            "correct_refusal": result["correct_refusal"],
        }
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=str.upper, metavar="题号", help="查看两路的前三段、回答和判定")
    args = parser.parse_args()
    try:
        report = analyze(args.case)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"实验四：{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
