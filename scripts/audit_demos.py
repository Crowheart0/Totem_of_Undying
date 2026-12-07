"""Demo 数据集质检脚本：检查种子隔离、验证集比例、任务里程碑、动作覆盖度与阶段噪声。

用法：
    python scripts/audit_demos.py --demos runs/v7_d1/demo_0.npz runs/v7_d2/demo_0.npz [--json-out audit.json]
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mc_rl.features import VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors
from mc_rl.imitation import load_demos, survive_align_eligible
from mc_rl.macros import MACRO_INDEX, MACROS, NUM_MACROS
from mc_rl.tasks import ALL_TASK_NAMES, TASK_INDEX
from survive_day.constants import EVAL_SEEDS, MAX_EPISODE_STEPS

VAL_DIAG_SEEDS = frozenset({1162, 1222, 1242, 10010, 10011, 10012, 10013, 10014, 10015})
DAPG_RESERVED_SEEDS = frozenset(range(1300, 2000))

KEY_SKILL_THRESHOLDS = {
    "chop": 2500,
    "craft_planks": 150,
    "craft_stick": 150,
    "craft_table": 150,
    "place_table": 150,
    "craft_sword": 100,
    "craft_pickaxe": 100,
    "dig_down": 120,
    "seal_above": 40,
    "attack": 200,
    "eat": 80,
    "craft_torch": 30,
    "place_torch": 30,
}


def audit(demo_paths, val_period=20):
    data = load_demos(demo_paths)
    vec, labels, mask = data["vec"], data["labels"], data["mask"]
    groups = data.get("groups")
    n = len(labels)
    valid = (labels >= 0) & (labels < NUM_MACROS)
    valid &= mask[np.arange(n), labels.clip(0, NUM_MACROS - 1)]

    tasks = task_of_vectors(vec)
    align_ok = survive_align_eligible(vec, labels, tasks)

    report = {
        "files": [os.path.abspath(p) for p in demo_paths],
        "total_samples": int(n),
        "valid_samples": int(valid.sum()),
        "invalid_samples": int((~valid).sum()),
        "vec_dim": int(vec.shape[1]),
        "pov_shape": list(data["pov"].shape[1:]),
        "align_eligible_samples": int(align_ok.sum()),
        "warnings": [],
        "errors": [],
    }

    # 1. 种子隔离与 train/val 拆分
    if groups is not None:
        uniq_seeds = sorted(int(s) for s in np.unique(groups))
        overlap_eval = sorted(set(uniq_seeds) & set(EVAL_SEEDS))
        overlap_val = sorted(set(uniq_seeds) & VAL_DIAG_SEEDS)
        overlap_dapg = sorted(set(uniq_seeds) & DAPG_RESERVED_SEEDS)
        is_val = (groups % val_period) == 1
        val_seeds = sorted(int(s) for s in np.unique(groups[is_val]))
        tr_seeds = sorted(int(s) for s in np.unique(groups[~is_val]))
        val_frac = float(is_val.mean()) if n else 0.0
        report["seeds"] = {
            "total_worlds": len(uniq_seeds),
            "train_worlds": len(tr_seeds),
            "val_worlds": len(val_seeds),
            "train_samples": int((~is_val).sum()),
            "val_samples": int(is_val.sum()),
            "val_frac": round(val_frac, 4),
            "val_seed_list": val_seeds,
            "overlap_eval": overlap_eval,
            "overlap_val_diag": overlap_val,
            "overlap_dapg": overlap_dapg,
        }
        if overlap_eval:
            report["errors"].append(f"种子污染官方评测集 EVAL_SEEDS: {overlap_eval}")
        if overlap_val:
            report["errors"].append(f"种子污染独立验证集 VAL_DIAG_SEEDS: {overlap_val}")
        if overlap_dapg:
            report["warnings"].append(f"种子与 DAPG 预留区间 1300-1999 重叠: {len(overlap_dapg)} 个")
        if len(val_seeds) < 3:
            report["warnings"].append(f"离线验证世界数偏少（{len(val_seeds)} 个，建议 >= 6）")
        if not (0.05 <= val_frac <= 0.25):
            report["warnings"].append(f"离线验证样本占比异常：{val_frac * 100:.1f}%（建议 10%–20%）")
    else:
        report["warnings"].append("缺少 groups 字段，无法按世界种子隔离验证集")

    # 2. 分任务样本数与对齐统计
    per_task = {}
    for tid in np.unique(tasks):
        name = ALL_TASK_NAMES[int(tid)]
        sel = tasks == tid
        per_task[name] = {
            "samples": int(sel.sum()),
            "frac": round(float(sel.mean()), 4),
            "align_eligible": int((sel & align_ok).sum()),
        }
    report["tasks"] = per_task

    # 3. 逐局日志统计（若旁路存在 *_episodes.jsonl）
    ep_stats = defaultdict(lambda: {"n": 0, "success": 0, "score_sum": 0.0, "surv_sum": 0.0,
                                    "deaths": Counter(), "milestones": Counter(), "achievements": Counter()})
    for path in demo_paths:
        ep_path = os.path.splitext(path)[0] + "_episodes.jsonl"
        if not os.path.exists(ep_path):
            continue
        with open(ep_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                ep = json.loads(line)
                row = ep_stats[ep["task"]]
                row["n"] += 1
                row["success"] += int(bool(ep.get("success")))
                row["score_sum"] += float(ep.get("score", 0.0))
                row["surv_sum"] += float(ep.get("survival_steps", 0.0))
                if ep.get("death_cause"):
                    row["deaths"][ep["death_cause"]] += 1
                for m in (ep.get("milestones") or {}):
                    row["milestones"][m] += 1
                for a in (ep.get("achievements") or {}):
                    row["achievements"][a] += 1
    report["episodes"] = {
        task: {
            "n": row["n"],
            "success_rate": round(row["success"] / max(row["n"], 1), 4),
            "avg_score": round(row["score_sum"] / max(row["n"], 1), 2),
            "avg_survival": round(row["surv_sum"] / max(row["n"], 1), 1),
            "deaths": dict(row["deaths"]),
            "milestones": dict(row["milestones"]),
            "achievements": dict(row["achievements"]),
        }
        for task, row in ep_stats.items()
    }

    # 4. 动作分布与稀缺技能检查
    counts = np.bincount(labels[valid], minlength=NUM_MACROS)
    total_v = max(int(valid.sum()), 1)
    actions = {
        MACROS[i]: {"count": int(counts[i]), "frac": round(float(counts[i] / total_v), 4)}
        for i in range(NUM_MACROS)
    }
    report["actions"] = actions
    report["scarce_skills"] = [
        {"macro": name, "count": int(counts[MACRO_INDEX[name]]), "target": thr}
        for name, thr in KEY_SKILL_THRESHOLDS.items()
        if int(counts[MACRO_INDEX[name]]) < thr
    ]

    # 5. survive_day / nightfall 分阶段动作与 low_air 检查
    inv_base = len(VECTOR_NAMES) + 2
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
    ticks = vec[:, 11] * float(MAX_EPISODE_STEPS)
    crafted = (vec[:, col_pick] > 0.01) | (vec[:, col_sword] > 0.01)
    low_air = (vec[:, 67] > 0.5) if vec.shape[1] > 67 else ((vec[:, 3] * 300.0) < 292.0)
    surv_mask = np.isin(tasks, [TASK_INDEX["survive_day"], TASK_INDEX["nightfall"]]) & valid

    phases = {}
    phase_defs = [
        ("surv_pre_craft", surv_mask & (~crafted) & (ticks < 10800.0) & (~low_air)),
        ("surv_post_craft", surv_mask & crafted & (ticks < 10800.0) & (~low_air)),
        ("surv_night", surv_mask & (ticks >= 10800.0)),
        ("all_low_air", valid & low_air),
    ]
    focus_macros = ("forward", "forward_jump", "turn_right_big", "turn_left", "turn_right",
                    "chop", "attack", "dig_down", "seal_above", "sneak", "eat", "place_torch")
    for pname, pmask in phase_defs:
        cnt = int(pmask.sum())
        sub = labels[pmask]
        dist = {m: round(float((sub == MACRO_INDEX[m]).mean()), 4) for m in focus_macros if cnt > 0 and (sub == MACRO_INDEX[m]).any()}
        phases[pname] = {"count": cnt, "macros": dist}
    report["phases"] = phases

    if phases["all_low_air"]["count"] < 300:
        report["warnings"].append(f"低氧气脱困样本偏少：{phases['all_low_air']['count']} 条（建议 >= 300）")
    pre_trb = phases["surv_pre_craft"]["macros"].get("turn_right_big", 0.0)
    if phases["surv_pre_craft"]["count"] > 0 and pre_trb > 0.15:
        report["warnings"].append(f"survive_day Pre-craft 段 turn_right_big 偏高：{pre_trb * 100:.1f}%（目标 < 12%）")

    return report


def print_report(report):
    print("=" * 72)
    print(f"Demo 质检报告 | 文件数: {len(report['files'])} | 总样本: {report['total_samples']} "
          f"(有效 {report['valid_samples']}, 无效 {report['invalid_samples']}) | 向量 {report['vec_dim']}D | POV {report['pov_shape']}")
    if "seeds" in report:
        s = report["seeds"]
        print(f"世界种子: 总 {s['total_worlds']} (训练 {s['train_worlds']} / 验证 {s['val_worlds']}, "
              f"验证占比 {s['val_frac']*100:.1f}%) | 冲突: eval={s['overlap_eval']} val={s['overlap_val_diag']} dapg={len(s['overlap_dapg'])}")
    print("-" * 72)
    print("任务分布:")
    for t, info in report["tasks"].items():
        ep = report["episodes"].get(t)
        ep_str = f" | 局 {ep['n']} 成功 {ep['success_rate']*100:.0f}% 均分 {ep['avg_score']:.1f}" if ep else ""
        print(f"  {t:12s}: {info['samples']:6d} ({info['frac']*100:5.1f}%) | 可对齐survive {info['align_eligible']:6d}{ep_str}")
    print("-" * 72)
    print("阶段动作分布:")
    for pname, info in report["phases"].items():
        top = ", ".join(f"{k}={v*100:.1f}%" for k, v in sorted(info["macros"].items(), key=lambda kv: -kv[1])[:7])
        print(f"  {pname:16s}: {info['count']:6d} | {top}")
    print("-" * 72)
    print("关键技能计数:")
    for name, thr in KEY_SKILL_THRESHOLDS.items():
        c = report["actions"][name]["count"]
        flag = "OK" if c >= thr else "LOW"
        print(f"  {name:15s}: {c:6d} / 目标 {thr:4d} [{flag}]")
    if report["errors"]:
        print("ERRORS:")
        for e in report["errors"]:
            print(f"  [FAIL] {e}")
    if report["warnings"]:
        print("WARNINGS:")
        for w in report["warnings"]:
            print(f"  [WARN] {w}")
    print("=" * 72)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", nargs="+", required=True, help="待质检的 .npz 示范文件列表")
    parser.add_argument("--val-period", type=int, default=20)
    parser.add_argument("--json-out", help="可选输出 JSON 路径")
    args = parser.parse_args(argv)
    report = audit(args.demos, val_period=args.val_period)
    print_report(report)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
