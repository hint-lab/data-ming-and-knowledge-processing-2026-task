"""Mine directed Python dependency rules from the OpenPick SQLite snapshot."""

import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from plotly import graph_objects as go
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from algorithms.dependency_dataset import DB_PATH, build_dataset

MODES = ("runtime", "runtime_unknown")
SUPPORTS = (0.03, 0.05, 0.08, 0.10)
METRICS = ["antecedent support", "consequent support", "support", "confidence",
           "lift", "leverage", "conviction"]
RULE_FIELDS = ["antecedents", "consequents", "project_count", *METRICS,
               "low_sample_risk", "explanation"]
LOW_SAMPLE_COUNT = 5
HIGH_LIFT = 2.0


def mine_itemsets(
    matrix: pd.DataFrame, min_support: float = 0.05, max_len: int = 3,
    use_colnames: bool = True,
) -> pd.DataFrame:
    """Return frequent itemsets ordered by support, then by their members."""
    if not 0 < min_support <= 1 or max_len < 1:
        raise ValueError("min_support must be in (0, 1] and max_len must be positive")
    if matrix.empty:
        return pd.DataFrame(columns=["support", "itemsets"])
    itemsets = apriori(matrix, min_support=min_support, max_len=max_len,
                       use_colnames=use_colnames, low_memory=True)
    order = sorted(range(len(itemsets)), key=lambda i: (
        -itemsets["support"].iat[i], tuple(sorted(itemsets["itemsets"].iat[i]))))
    return itemsets.iloc[order].reset_index(drop=True)


def generate_rules(
    itemsets: pd.DataFrame, denominator: int, min_threshold: float = 0.5,
    min_lift: float = 1.0, sort_by: str = "lift", limit: int | None = None,
    column_names: pd.Index | None = None,
) -> list[dict]:
    """Return directed rules. Supply column_names for positional itemsets."""
    if not 0 <= min_threshold <= 1 or not math.isfinite(min_lift) or min_lift < 0:
        raise ValueError("confidence must be in [0, 1] and lift must be finite and nonnegative")
    if sort_by not in {"lift", "confidence", "support"} or (limit is not None and limit < 0):
        raise ValueError("invalid rule sort or limit")
    if denominator <= 0 or itemsets.empty or not itemsets["itemsets"].map(len).gt(1).any():
        return []
    raw = association_rules(itemsets, num_itemsets=denominator, metric="confidence",
                            min_threshold=min_threshold, return_metrics=METRICS)

    def names(items: frozenset) -> tuple[str, ...]:
        return tuple(sorted(str(column_names[i] if column_names is not None else i)
                            for i in items))

    unique = {}
    for row in raw.to_dict("records"):
        if row["lift"] < min_lift or row["antecedents"] & row["consequents"]:
            continue
        left, right = names(row["antecedents"]), names(row["consequents"])
        count = round(row["support"] * denominator)
        risk = count < LOW_SAMPLE_COUNT
        unique[left, right] = {
            "antecedents": list(left), "consequents": list(right),
            "project_count": count, **{metric: float(row[metric]) for metric in METRICS},
            "low_sample_risk": risk,
            "explanation": (
                f"含 {' + '.join(left)} 的项目中，{row['confidence']:.1%} 同时含 "
                f"{' + '.join(right)}。两侧共同出现于 {count}/{denominator} 个项目，"
                f"后项在全体事务中的出现率为 {row['consequent support']:.1%}。"
                + ("共同出现项目少于 5 个，存在低样本风险。" if risk else "")
            ),
        }
    priorities = dict.fromkeys((sort_by, "lift", "confidence", "support"))
    rules = sorted(unique.values(), key=lambda r: (
        *(-r[field] for field in priorities), r["antecedents"], r["consequents"]))
    return rules[:limit]


def rule_key(rule: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(rule["antecedents"]), tuple(rule["consequents"])


def label(rule: dict) -> str:
    return " + ".join(rule["antecedents"]) + " → " + " + ".join(rule["consequents"])


def run_mode(conn: sqlite3.Connection, mode: str, args: argparse.Namespace) -> dict:
    _, matrix, metadata = build_dataset(conn, include_unknown=mode == "runtime_unknown")
    # Mine once at the lowest threshold, then reuse the downward-closed result.
    all_sets = mine_itemsets(matrix, min(*SUPPORTS, args.min_support),
                            args.max_len, args.use_colnames)
    counts = {f"{support:.2f}": int((all_sets["support"] >= support).sum())
              for support in SUPPORTS}
    itemsets = all_sets[all_sets["support"] >= args.min_support].copy()
    denominator = metadata["support_denominator"]
    rules = generate_rules(itemsets, denominator, args.min_confidence, args.min_lift,
                           args.sort_by, column_names=None if args.use_colnames else matrix.columns)
    itemsets["project_count"] = (itemsets["support"] * denominator).round().astype(int)
    combinations = [
        (" + ".join(sorted(items if args.use_colnames else (matrix.columns[i] for i in items))),
         count)
        for items, count in zip(itemsets["itemsets"], itemsets["project_count"])
        if len(items) > 1
    ][:20]
    itemsets["itemsets"] = itemsets["itemsets"].map(lambda items: json.dumps(sorted(items)))
    itemsets.to_csv(args.output / f"{mode}_frequent_itemsets.csv", index=False)
    export = pd.DataFrame(rules[:args.limit], columns=RULE_FIELDS)
    for field in ("antecedents", "consequents"):
        export[field] = export[field].map(json.dumps)
    export.to_csv(args.output / f"{mode}_association_rules.csv", index=False,
                  encoding="utf-8-sig")
    modeset = {"valid_transactions", "features", "support_denominator",
               "project_ids_by_transaction"}
    return {
        **{key: metadata[key] for key in sorted(modeset)},
        "itemsets": len(itemsets), "support_sweep": counts,
        "rule_count": len(rules), "exported_rule_count": len(export),
        "low_sample_rule_count": sum(r["low_sample_risk"] for r in rules),
        "top_20": rules[:20],
        "high_lift": sorted((r for r in rules if r["lift"] >= HIGH_LIFT),
                            key=lambda r: (-r["lift"], -r["confidence"], -r["support"],
                                           rule_key(r))),
        "rules": rules,
        "top_combinations": combinations,
    }


def write_charts(results: dict, output: Path) -> None:
    """Write interactive HTML charts using a shared local Plotly bundle."""
    scatter, lift, frequent, sweep = (go.Figure() for _ in range(4))
    for mode, result in results.items():
        rules = result["rules"]
        scatter.add_scatter(
            name=mode, x=[r["support"] for r in rules], y=[r["confidence"] for r in rules],
            text=[f"{label(r)} · {r['project_count']} 项目" for r in rules], mode="markers")
        top = sorted(rules, key=lambda r: (-r["lift"], -r["project_count"], rule_key(r)))[:20]
        lift.add_bar(name=mode, x=[f"{mode} · {label(r)}" for r in top],
                     y=[r["lift"] for r in top])
        combinations = result["top_combinations"]
        frequent.add_bar(name=mode, x=[items for items, _ in combinations],
                         y=[count for _, count in combinations])
        sweep.add_scatter(name=mode, x=list(result["support_sweep"]),
                          y=list(result["support_sweep"].values()), mode="lines+markers")
    (output / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    for filename, figure, title, x_axis, y_axis in [
        ("support_confidence", scatter, "支持度与置信度", "支持度", "置信度"),
        ("lift_ranking", lift, "各模式 Lift 前 20", "关联规则", "Lift"),
        ("frequent_combinations", frequent, "各模式的高频技术组合", "技术组合", "项目数"),
        ("support_sweep", sweep, "最小支持度与频繁项集数量", "最小支持度", "项集数量"),
    ]:
        figure.update_layout(title=title, xaxis_title=x_axis, yaxis_title=y_axis, barmode="group",
                             margin={"b": 230}, xaxis={"automargin": True})
        figure.write_html(output / f"{filename}.html", include_plotlyjs="plotly.min.js",
                          div_id=filename)


def write_report(results: dict, comparison: dict, args: argparse.Namespace) -> None:
    lines = [
        "# OpenPick Apriori 对照实验", "",
        f"本次最小支持度为 {args.min_support:g}，最低置信度为 {args.min_confidence:g}，"
        f"最低 Lift 为 {args.min_lift:g}，最大项集长度为 {args.max_len}。"
        f"Top 20 按 {args.sort_by} 排序。规则保存上限只影响 CSV。", "",
        "| 数据模式 | 支持度分母 | 特征 | 项集 | 规则 | 低样本规则 | Lift ≥ 2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, result in results.items():
        lines.append(f"| {mode} | {result['support_denominator']} | {result['features']} | "
                     f"{result['itemsets']} | {result['rule_count']} | "
                     f"{result['low_sample_rule_count']} | {len(result['high_lift'])} |")
    lines += ["", "## 支持度敏感性", "",
              "| 最小支持度 | " + " | ".join(results) + " |",
              "| --- |" + " ---: |" * len(results)]
    for support in SUPPORTS:
        key = f"{support:.2f}"
        values = [f"{r['support_sweep'][key]}（至少 {math.ceil(support * r['support_denominator'])} 项目）"
                  for r in results.values()]
        lines.append(f"| {key} | " + " | ".join(values) + " |")
    lines += [
        "", "默认 0.05 在覆盖与样本门槛之间折中。较低阈值纳入更多低频组合，"
        "少数项目的增减即可改变其是否达标。较高阈值聚焦常见组合，也会舍弃较少见的候选。"
        "共同出现少于 5 个项目的规则均标记低样本风险。", "",
        "高置信度也可能由常见后项产生。Lift 是置信度除以后项的基线出现率，"
        "刻画相对基线的共现增幅。后项基线较低时，少量共现也可能产生很高的 Lift。"
        "Leverage 衡量观察到的共现率与独立假设下共现率之差。Conviction 为无穷大表示"
        "当前样本内未观察到前项成立而后项缺失。JSON 中用字符串 Infinity 表示此情形。", "",
    ]
    if comparison:
        lines += [
            "## Unknown 对照", "",
            f"按前项和后项的方向精确匹配，共同规则 {len(comparison['shared'])} 条，"
            f"仅 Runtime 有 {len(comparison['runtime_only'])} 条，"
            f"仅 Runtime + Unknown 有 {len(comparison['runtime_unknown_only'])} 条。"
            f"后者独有规则中有 {comparison['unknown_only_low_sample']} 条属于低样本规则。", "",
            f"Runtime + Unknown 独有规则中，有 {comparison['unknown_only_with_scope_dependent_evidence']} 条"
            "至少有一个共同出现项目需要 Unknown 依赖记录才能满足整个组合。"
            "这部分证据的依赖范围尚未确认，存在将非运行时依赖纳入推荐的风险。"
            "两组的事务分母也有变化，规则增减同时受覆盖范围和阈值影响。"
            "汇总结果无法确认 Unknown 记录的实际用途或估计真实误报率。", "",
        ]
    for mode, result in results.items():
        candidates = sorted(
            (r for r in result["rules"] if len(r["consequents"]) == 1
             and r["project_count"] >= 5 and r["lift"] > 1 and r["confidence"] >= 0.7),
            key=lambda r: (-r["project_count"], -r["lift"], rule_key(r)))[:5]
        lines += [
            f"## {mode} Top 20", "",
            "| 规则 | 项目数 | Support | Confidence | Lift | 低样本风险 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for rule in result["top_20"]:
            lines.append(f"| {label(rule)} | {rule['project_count']} | {rule['support']:.4f} | "
                         f"{rule['confidence']:.4f} | {rule['lift']:.4f} | "
                         f"{'是' if rule['low_sample_risk'] else '否'} |")
        high = result["high_lift"][:5]
        high_text = "；".join(f"{label(r)}（Lift {r['lift']:.2f}，{r['project_count']} 项目"
                             f"{'，低样本' if r['low_sample_risk'] else ''}）" for r in high)
        lines += ["", f"高提升度示例（Lift ≥ 2）为 {high_text or '无'}。", "",
                  "推荐候选按共同出现项目数优先列出，采用单技术后项、至少 5 个共同出现项目、"
                  "置信度至少 0.70 且 Lift 大于 1 的实验标准。正式推荐优先采用 Runtime 证据。", ""]
        lines.extend(f"- {label(r)}，{r['project_count']} 个项目，"
                     f"置信度 {r['confidence']:.1%}，Lift {r['lift']:.2f}。" for r in candidates)
        if not candidates:
            lines.append("当前阈值下无候选。")
        lines.append("")
    (args.output / "apriori_report.md").write_text("\n".join(lines), encoding="utf-8")


def compare_modes(results: dict, runtime_transactions: dict[str, set[str]]) -> dict:
    runtime, expanded = ({rule_key(r): r for r in results[mode]["rules"]} for mode in MODES)
    shared = sorted(runtime.keys() & expanded.keys())
    runtime_only = sorted(runtime.keys() - expanded.keys())
    unknown_only = sorted(expanded.keys() - runtime.keys())
    runtime_sets = list(runtime_transactions.values())
    dependent = 0
    for left, right in unknown_only:
        members = set(left + right)
        runtime_count = sum(members <= transaction for transaction in runtime_sets)
        dependent += runtime_count < expanded[left, right]["project_count"]
    return {
        "shared": [{"runtime": runtime[key], "runtime_unknown": expanded[key]} for key in shared],
        "runtime_only": [runtime[key] for key in runtime_only],
        "runtime_unknown_only": [expanded[key] for key in unknown_only],
        "unknown_only_low_sample": sum(expanded[key]["low_sample_risk"] for key in unknown_only),
        "unknown_only_with_scope_dependent_evidence": dependent,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(*MODES, "both"), default="runtime")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "apriori")
    parser.add_argument("--min-support", type=float, default=0.05)
    parser.add_argument("--min-confidence", "--min-threshold", type=float, default=0.5)
    parser.add_argument("--min-lift", type=float, default=1.0)
    parser.add_argument("--max-len", type=int, default=3)
    parser.add_argument("--use-colnames", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sort-by", choices=("lift", "confidence", "support"), default="lift")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        mine_itemsets(pd.DataFrame(), args.min_support, args.max_len)
        generate_rules(pd.DataFrame(), 0, args.min_confidence, args.min_lift, args.sort_by, args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    modes = MODES if args.mode == "both" else (args.mode,)
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        results = {mode: run_mode(conn, mode, args) for mode in modes}
        comparison = compare_modes(results, build_dataset(conn)[0]) if len(modes) == 2 else {}
    config = {key: value for key, value in vars(args).items() if key not in {"db", "output"}}
    summary = {mode: {key: value for key, value in result.items() if key != "rules"}
               for mode, result in results.items()}
    payload = {"config": config, "datasets": summary, "comparison": comparison}
    # Confidence 1 can yield positive infinity for conviction.
    serialized = json.dumps(payload, ensure_ascii=False, indent=2).replace(
        '"conviction": Infinity', '"conviction": "Infinity"')
    (args.output / "apriori_comparison.json").write_text(serialized + "\n", encoding="utf-8")
    write_report(results, comparison, args)
    write_charts(results, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
