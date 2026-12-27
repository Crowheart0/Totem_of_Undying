"""把 mcrl.py eval 产出的评测 json 汇总成三基线对比表（控制台 + Markdown）。

用法：
    python scripts/aggregate_results.py runs/eval/noop.json runs/eval/daytime.json runs/eval/random_macro.json [runs/eval/policy.json ...]
输出：
    控制台摘要 + 可选 Markdown 表（--md 路径）。
口径与作业一致：survival_steps >= 23800 判定「活过一天」（不要用 survived_day 字段）。
"""

import argparse
import json
from collections import Counter
from pathlib import Path

THRESHOLD = 23800


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsons", nargs="+", help="评测 json 路径（noop/daytime/random_macro/policy）")
    parser.add_argument("--md", help="额外输出 Markdown 对比表到该路径")
    args = parser.parse_args(argv)

    rows = []
    for path in args.jsons:
        report = load(path)
        eps = report["episodes"]
        survived = sum(1 for e in eps if e["survival_steps"] >= THRESHOLD)
        causes = Counter(e.get("death_cause") for e in eps if e.get("death_cause"))
        rows.append({
            "agent": report.get("agent") or Path(path).stem,
            "median": report.get("median_survival_steps"),
            "survived": survived,
            "total": len(eps),
            "causes": causes,
            "eps": eps,
            "path": path,
        })

    print("=" * 64)
    print(f"判定口径：survival_steps >= {THRESHOLD} 算「活过一天」")
    print("=" * 64)
    for r in rows:
        cause_str = ", ".join(f"{k}:{v}" for k, v in r["causes"].most_common())
        print(f"[{r['agent']}] 中位存活 {r['median']} | 活过一天 {r['survived']}/{r['total']} | 死因 {cause_str or '无'}")

    print("\n每种子明细（survival_steps）：")
    header = "seed    " + "".join(f"{r['agent'][:12]:>14}" for r in rows)
    print(header)
    for i in range(len(rows[0]["eps"])):
        line = f"{rows[0]['eps'][i]['seed']:<8}"
        for r in rows:
            line += f"{r['eps'][i]['survival_steps']:>14}"
        print(line)

    if args.md:
        lines = ["# 三基线 × 学习策略对比", "",
                 f"> 判定口径：`survival_steps >= {THRESHOLD}` 算「活过一天」。三基线数据来源：`mcrl.py eval`；"
                 "学习策略数据来源：正式 `evaluate(agent)`（`results/policy.json`）。",
                 "", "| 策略 | 中位存活步数 | 活过一天 | 死因分布 |", "| --- | --- | --- | --- |"]
        for r in rows:
            cause_str = ", ".join(f"{k}×{v}" for k, v in r["causes"].most_common())
            if not cause_str:
                cause_str = "未采集（正式 evaluate 无该字段）" if r["agent"] == "policy" else "—"
            lines.append(f"| {r['agent']} | {r['median']} | {r['survived']}/{r['total']} | {cause_str} |")
        lines += ["", "## 每种子明细", "", "| seed | " + " | ".join(r["agent"] for r in rows) + " |",
                  "| --- | " + " | ".join("---" for _ in rows) + " |"]
        for i in range(len(rows[0]["eps"])):
            lines.append(f"| {rows[0]['eps'][i]['seed']} | " +
                         " | ".join(str(r["eps"][i]["survival_steps"]) for r in rows) + " |")
        lines.append("")
        with open(args.md, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        print(f"\nMarkdown 表已写入 {args.md}")


if __name__ == "__main__":
    main()
