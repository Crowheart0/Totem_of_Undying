"""阶段 0 统一确定性短测与老师前缀交接评测器。

支持两种模式：
1. 自然子任务/全天评测（--mode natural）：
   在真实 TaskEnv（或 mock）上用固定种子、deterministic=True、原任务时限评测 wood / tools / hunt / survive_day，
   特权信息仅用于统计“机会数与条件转化率”，策略推理严格只读标准观测。
2. 老师前缀交接评测（--mode handoff）：
   先由特权老师跑到真实触发态（hunt_ready / torch_craft / torch_place），再将控制权无缝切给学生策略
   （仅传递标准 EpisodeMemory，不传任何特权状态），用于快速隔离验证狩猎击杀拾肉、火把合成/放置等闭环。
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mc_rl.agents import PolicyAgent
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, MEAT_ITEMS, pov_array, snapshot, vectorize
from mc_rl.macros import MACRO_INDEX, MACROS, action_mask, expand
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.privileged import ANIMALS, MEAT_DROPS, compute_aux_targets
from mc_rl.render import render_all_replays, save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASK_INDEX, TASKS, get_task
from survive_day.constants import EVAL_SEEDS, DAY_COMPLETION_STEPS


def _copy_standard_memory(src: EpisodeMemory) -> EpisodeMemory:
    """只复制标准观测衍生的记忆字段，不泄露任何特权信息。"""
    dst = EpisodeMemory()
    dst.ticks = int(src.ticks)
    dst.decisions = int(src.decisions)
    dst.spawn = tuple(src.spawn) if src.spawn is not None else None
    dst.table_pos = tuple(src.table_pos) if src.table_pos is not None else None
    dst.furnace_pos = tuple(src.furnace_pos) if src.furnace_pos is not None else None
    dst.sealed = int(src.sealed)
    dst.last_life = float(src.last_life)
    dst.damage_recent = float(src.damage_recent)
    dst.last_pos = tuple(src.last_pos) if src.last_pos is not None else None
    dst.last_yaw = float(src.last_yaw) if src.last_yaw is not None else None
    dst.stuck = int(src.stuck)
    dst.dig_anchor = tuple(src.dig_anchor) if src.dig_anchor is not None else None
    dst.meals = int(src.meals)
    dst.place_table_fails = int(src.place_table_fails)
    dst.no_progress = int(src.no_progress)
    dst._last_progress_sig = src._last_progress_sig
    dst.torches_placed = int(src.torches_placed)
    dst.torch_place_fails = int(src.torch_place_fails)
    return dst


def _handoff_triggered(kind, env: TaskEnv):
    """检查真实世界是否达到老师前缀交接条件。"""
    st = env.state
    priv = env.priv
    if kind == "hunt_ready":
        if st.get("wooden_sword", 0) < 1 or st.get("hand") != "wooden_sword":
            return False
        aux_t, aux_v = compute_aux_targets(st, priv, animal_max_dist=9.0)
        if not (aux_v[1, 0] > 0.5 and aux_t[1, 0] > 0.5):
            return False
        # 确保是 2.0–9.0 格内真实可视动物，避免离太远或卡死
        entities = (priv or {}).get("entities") or []
        for e in entities:
            if e.get("name") in ("Cow", "Pig", "Sheep") and -1.25 <= e.get("dy", 0.0) <= 1.25:
                d = math.hypot(e["dx"], e["dz"])
                if 1.5 <= d <= 9.0:
                    return True
        return False
    if kind == "torch_craft":
        return st.get("coal", 0) >= 1 and st.get("stick", 0) >= 1 and st.get("torch", 0) < 1
    if kind == "torch_place":
        return (st.get("torch", 0) >= 1 and st.get("sky", 1.0) < 0.5
                and st.get("sealed", 0.0) >= 1.0 and st.get("ticks", 0.0) >= 10800.0)
    raise ValueError(kind)


def _select_action(model, obs, device, deterministic=True):
    import torch

    batch = {k: obs[k][None] for k in ("vec", "pov", "mask")}
    with torch.no_grad():
        act, _, _ = model.act(to_tensors(batch, device), deterministic=deterministic)
    return int(act[0])


def _run_one(job):
    (checkpoint, task_name, seed, mode, handoff_kind, max_handoff_ticks, student_ticks,
     action_repeat, deterministic, env_kind, record, out_dir, attack_chase_style, env_vars,
     start_profile, attack_prob_threshold, torch_cooldown, move_temp) = job
    os.environ.update(env_vars or {})
    import torch
    torch.set_num_threads(1)

    import mc_rl.macros as macros_mod
    macros_mod.ATTACK_CHASE_STYLE = attack_chase_style

    model, _ = load_checkpoint(checkpoint, device="cpu")
    model.eval()
    pov_size = int(getattr(model, "pov_size", 64))
    frame_stack = max(1, int(getattr(model, "frame_stack", 1)))
    frame_stack_meta = bool(getattr(model, "frame_stack_meta", True))
    gru_hidden = max(0, int(getattr(model, "gru_hidden", 0)))

    # 复用 PolicyAgent 的推理采样/阈值保护逻辑（含 GRU 隐藏态与火把冷却看门狗）
    helper = PolicyAgent(
        model, task=task_name, device="cpu", deterministic=deterministic, seed=int(seed),
        pov_size=pov_size, move_temp=move_temp, attack_prob_threshold=attack_prob_threshold,
        torch_cooldown=torch_cooldown,
    )
    use_custom_decode = bool(move_temp > 0.0 or attack_prob_threshold > 0.0)

    expert = Expert(seed=int(seed) + 1000, pov_size=pov_size) if mode == "handoff" else None
    factory = make_base_factory(env_kind, privileged=True, action_repeat=action_repeat,
                                resolution=(pov_size, pov_size))
    eff_profile = None if start_profile in (None, "", "none") else start_profile
    env = TaskEnv(factory, action_repeat=action_repeat, record=record, record_every=2,
                  expert=expert, pov_size=pov_size, frame_stack=frame_stack,
                  frame_stack_meta=frame_stack_meta, start_profile=eff_profile)
    t0 = time.time()
    try:
        obs = env.reset(task_name, int(seed))
        done = False
        info = {}
        handoff_ok = mode == "natural"
        handoff_tick = 0
        handoff_meat_before = 0.0
        handoff_torch_before = 0.0
        handoff_coal_before = 0.0
        handoff_species = []
        handoff_min_dist = None

        # ---- 阶段 A（仅 handoff 模式）：老师跑到交接条件
        if mode == "handoff":
            while not done and env.mem.ticks < max_handoff_ticks:
                if _handoff_triggered(handoff_kind, env):
                    handoff_ok = True
                    handoff_tick = int(env.mem.ticks)
                    handoff_meat_before = float(env.state.get("meat", 0.0))
                    handoff_torch_before = float(env.state.get("torch", 0.0))
                    handoff_coal_before = float(env.state.get("coal", 0.0))
                    for e in (env.priv or {}).get("entities") or []:
                        if e.get("name") in ANIMALS:
                            d = math.hypot(e["dx"], e["dz"])
                            if d <= 10.0:
                                handoff_species.append(e["name"])
                                handoff_min_dist = d if handoff_min_dist is None else min(handoff_min_dist, d)
                    break
                obs, _r, done, info = env.step(env.expert_action())

        # ---- 阶段 B：学生独立接管（只读标准 obs，特权仅做旁路诊断统计）
        macro_hist = Counter()
        diag = {
            "student_decisions": 0,
            "seen_log_frames": 0,
            "ray_log_frames": 0,
            "seen_animal_frames": 0,
            "ray_animal_frames": 0,
            "seen_drop_frames": 0,
            "animal_species_seen": set(),
            "min_animal_dist": None,
            "first_log_tick": None,
            "three_log_tick": None,
            "table_crafted_tick": None,
            "table_placed_tick": None,
            "sword_tick": None,
            "pickaxe_tick": None,
            "first_meat_tick": None,
            "max_trb_run": 0,
            "max_chop_run": 0,
            "lr_oscillations": 0,
            "place_table_tries": 0,
            "attack_hits_ray": 0,
        }
        trb_run = 0
        chop_run = 0
        prev_macro = None
        if handoff_ok and not done:
            # 用标准观测重建一份干净的 EpisodeMemory 语义核验（同步回挂到 env.tracker.mem，避免里程碑时钟/封顶计数脱节）
            env.mem = _copy_standard_memory(env.mem)
            env.tracker.mem = env.mem
            hx = None
            torch_cd_left = 0
            seen_torches = int(env.mem.torches_placed)
            limit_tick = (handoff_tick + student_ticks) if mode == "handoff" else env.task.horizon
            while not done and env.mem.ticks < limit_tick:
                aux_t, aux_v = compute_aux_targets(env.state, env.priv, pov_size=pov_size)
                if aux_v[0, 0] > 0.5 and aux_t[0, 0] > 0.5:
                    diag["seen_log_frames"] += 1
                if aux_v[0, 1] > 0.5 and aux_t[0, 1] > 0.5:
                    diag["ray_log_frames"] += 1
                if aux_v[1, 0] > 0.5 and aux_t[1, 0] > 0.5:
                    diag["seen_animal_frames"] += 1
                    for e in (env.priv or {}).get("entities") or []:
                        if e.get("name") in ANIMALS:
                            d = math.hypot(e["dx"], e["dz"])
                            if d <= 10.0:
                                diag["animal_species_seen"].add(e["name"])
                                if diag["min_animal_dist"] is None or d < diag["min_animal_dist"]:
                                    diag["min_animal_dist"] = round(d, 2)
                ray_animal_now = bool(aux_v[1, 1] > 0.5 and aux_t[1, 1] > 0.5)
                if ray_animal_now:
                    diag["ray_animal_frames"] += 1
                if aux_v[2, 0] > 0.5 and aux_t[2, 0] > 0.5:
                    diag["seen_drop_frames"] += 1

                if torch_cooldown > 0:
                    if env.mem.torches_placed > seen_torches:
                        seen_torches = int(env.mem.torches_placed)
                        torch_cd_left = int(torch_cooldown)
                    elif torch_cd_left > 0:
                        torch_cd_left -= 1

                mask_use = obs["mask"].copy()
                if torch_cd_left > 0:
                    mask_use[MACRO_INDEX["place_torch"]] = False
                batch = {"vec": obs["vec"][None], "pov": obs["pov"][None], "mask": mask_use[None]}
                with torch.no_grad():
                    tensors = to_tensors(batch, "cpu")
                    if gru_hidden > 0:
                        logits, _, hx = model.forward_with_state(tensors, hx=hx)
                    else:
                        logits, _ = model(tensors)
                    if use_custom_decode:
                        act_idx = helper._select_action_from_logits(logits[0], mask_use, env.state)
                    elif deterministic:
                        act_idx = int(torch.argmax(logits[0]).item())
                    else:
                        act_idx = int(torch.distributions.Categorical(logits=logits[0]).sample().item())
                mname = MACROS[act_idx]
                macro_hist[mname] += 1
                diag["student_decisions"] += 1
                if mname == "turn_right_big":
                    trb_run += 1
                    diag["max_trb_run"] = max(diag["max_trb_run"], trb_run)
                else:
                    trb_run = 0
                if mname == "chop":
                    chop_run += 1
                    diag["max_chop_run"] = max(diag["max_chop_run"], chop_run)
                else:
                    chop_run = 0
                if prev_macro in ("turn_left", "turn_right") and mname in ("turn_left", "turn_right") and prev_macro != mname:
                    diag["lr_oscillations"] += 1
                if prev_macro in ("turn_left_big", "turn_right_big") and mname in ("turn_left_big", "turn_right_big") and prev_macro != mname:
                    diag["lr_oscillations"] += 1
                if mname == "place_table":
                    diag["place_table_tries"] += 1
                if mname in ("attack", "attack_chase") and ray_animal_now:
                    diag["attack_hits_ray"] += 1
                prev_macro = mname

                obs, _r, done, info = env.step(act_idx)
                col = env.tracker.collected
                ev = env.tracker.events
                tk = int(env.mem.ticks)
                if diag["first_log_tick"] is None and col["log"] >= 1:
                    diag["first_log_tick"] = tk
                if diag["three_log_tick"] is None and col["log"] >= 3:
                    diag["three_log_tick"] = tk
                if diag["table_crafted_tick"] is None and col["crafting_table"] >= 1:
                    diag["table_crafted_tick"] = tk
                if diag["table_placed_tick"] is None and ev["table_placed"] >= 1:
                    diag["table_placed_tick"] = tk
                if diag["sword_tick"] is None and col["wooden_sword"] >= 1:
                    diag["sword_tick"] = tk
                if diag["pickaxe_tick"] is None and col["wooden_pickaxe"] >= 1:
                    diag["pickaxe_tick"] = tk
                if diag["first_meat_tick"] is None and col["meat"] >= 1:
                    diag["first_meat_tick"] = tk

                if mode == "handoff":
                    if handoff_kind == "hunt_ready" and env.state.get("meat", 0.0) > handoff_meat_before:
                        break
                    if handoff_kind == "torch_craft" and env.state.get("torch", 0.0) > handoff_torch_before:
                        break
                    if handoff_kind == "torch_place" and env.state.get("torch", 0.0) < handoff_torch_before:
                        break

        summary = info.get("episode") or env.episode_summary(died=(env.state["alive"] < 0.5))
        if record and env.frames and out_dir:
            save_replay(out_dir, f"{mode}_{task_name}_seed{seed}",
                        {"frames": np.stack(env.frames), "trace": env.trace,
                         "episode": summary, "seed": int(seed)})

        col = summary.get("collected") or {}
        ev = summary.get("events") or {}
        top5 = [[k, round(v / max(diag["student_decisions"], 1) * 100.0, 1)]
                for k, v in macro_hist.most_common(5)]
        handoff_success = False
        if mode == "handoff" and handoff_ok:
            if handoff_kind == "hunt_ready":
                handoff_success = float(env.state.get("meat", 0.0)) > handoff_meat_before
            elif handoff_kind == "torch_craft":
                handoff_success = float(env.state.get("torch", 0.0)) > handoff_torch_before
            elif handoff_kind == "torch_place":
                handoff_success = float(env.state.get("torch", 0.0)) < handoff_torch_before

        row = {
            "seed": int(seed),
            "task": task_name,
            "mode": mode,
            "handoff_kind": handoff_kind if mode == "handoff" else None,
            "handoff_triggered": bool(handoff_ok),
            "handoff_tick": int(handoff_tick),
            "handoff_success": bool(handoff_success) if mode == "handoff" else None,
            "handoff_species": sorted(set(handoff_species)),
            "handoff_min_dist": None if handoff_min_dist is None else round(handoff_min_dist, 2),
            "survival_steps": int(summary["survival_steps"]),
            "completed_day": bool(summary["survival_steps"] >= DAY_COMPLETION_STEPS and not summary["died"]),
            "full_life": bool(summary["survival_steps"] >= DAY_COMPLETION_STEPS and not summary["died"] and summary["life"] >= 20.0),
            "alive": not bool(summary["died"]),
            "life": float(summary["life"]),
            "food": float(summary["food"]),
            "death_cause": summary.get("death_cause"),
            "score": float(summary["score"]),
            "success": bool(summary["success"]),
            "milestones": summary.get("milestones") or {},
            "collected": {k: float(v) for k, v in col.items() if v > 0},
            "events": {k: int(v) for k, v in ev.items() if v > 0},
            "both_tools": bool(col.get("wooden_sword", 0) >= 1 and col.get("wooden_pickaxe", 0) >= 1),
            "diag": {**diag, "animal_species_seen": sorted(diag["animal_species_seen"])},
            "attack_count": int(macro_hist.get("attack", 0)),
            "attack_chase_count": int(macro_hist.get("attack_chase", 0)),
            "chop_count": int(macro_hist.get("chop", 0)),
            "top5_macros": top5,
            "wall_sec": round(time.time() - t0, 1),
        }
        return row
    finally:
        env.close()


def summarize_rows(rows, args):
    n = len(rows)
    completed = sum(1 for r in rows if r["completed_day"])
    full_life = sum(1 for r in rows if r["full_life"])
    log1 = sum(1 for r in rows if r["collected"].get("log", 0) >= 1)
    log3 = sum(1 for r in rows if r["collected"].get("log", 0) >= 3)
    table_craft = sum(1 for r in rows if r["collected"].get("crafting_table", 0) >= 1)
    table_place = sum(1 for r in rows if r["events"].get("table_placed", 0) >= 1)
    sword = sum(1 for r in rows if r["collected"].get("wooden_sword", 0) >= 1)
    pickaxe = sum(1 for r in rows if r["collected"].get("wooden_pickaxe", 0) >= 1)
    both_tools = sum(1 for r in rows if r["both_tools"])
    shelter = sum(1 for r in rows if "shelter" in r["milestones"])
    meat1 = sum(1 for r in rows if r["collected"].get("meat", 0) >= 1)
    meat3 = sum(1 for r in rows if r["collected"].get("meat", 0) >= 3)
    ate = sum(1 for r in rows if r["events"].get("ate", 0) >= 1)
    coal = sum(1 for r in rows if r["collected"].get("coal", 0) >= 1)
    torch_c = sum(1 for r in rows if r["collected"].get("torch", 0) >= 1)
    torch_p = sum(1 for r in rows if r["events"].get("torch_placed", 0) >= 1)
    drown = sum(1 for r in rows if r["death_cause"] == "drown")
    opp_animal = sum(1 for r in rows if r["diag"]["seen_animal_frames"] > 0)
    out = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "task": args.task,
        "mode": args.mode,
        "handoff_kind": args.handoff if args.mode == "handoff" else None,
        "attack_chase_style": args.attack_chase_style,
        "deterministic": bool(args.deterministic),
        "action_repeat": int(args.action_repeat),
        "n": n,
        "success_count": sum(1 for r in rows if r["success"]),
        "avg_score": round(float(np.mean([r["score"] for r in rows])) if rows else 0.0, 2),
        "median_survival_steps": float(np.median([r["survival_steps"] for r in rows])) if rows else 0.0,
        "completed_day_count": completed,
        "full_life_count": full_life,
        "drown_count": drown,
        "skills": {
            "log1": log1, "log3": log3, "table_crafted": table_craft, "table_placed": table_place,
            "sword": sword, "pickaxe": pickaxe, "both_tools": both_tools,
            "shelter": shelter, "meat1": meat1, "meat3": meat3,
            "ate": ate, "coal": coal, "torch_crafted": torch_c, "torch_placed": torch_p,
        },
        "opportunities": {
            "episodes_with_visible_animal": opp_animal,
            "conditional_meat_rate": round(meat1 / max(opp_animal, 1), 3),
        },
        "deaths": dict(Counter(r["death_cause"] for r in rows if r["death_cause"])),
        "episodes": rows,
    }
    if args.mode == "handoff":
        trig = [r for r in rows if r["handoff_triggered"]]
        ok = [r for r in trig if r["handoff_success"]]
        out["handoff_summary"] = {
            "triggered": len(trig),
            "succeeded": len(ok),
            "rate": round(len(ok) / max(len(trig), 1), 3),
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default="hunt")
    parser.add_argument("--mode", choices=("natural", "handoff"), default="natural")
    parser.add_argument("--handoff", choices=("hunt_ready", "torch_craft", "torch_place"), default="hunt_ready")
    parser.add_argument("--max-handoff-ticks", type=int, default=4000)
    parser.add_argument("--student-ticks", type=int, default=1600)
    parser.add_argument("--seeds", required=True, help="逗号分隔的独立未见种子（禁止包含 EVAL_SEEDS）")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--action-repeat", type=int, default=8)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    parser.add_argument("--attack-chase-style", choices=("forward_both", "forward_second"), default="forward_both")
    parser.add_argument("--start-profile", default="none",
                        choices=("none", "auto", "hunt", "eat", "eat_hunt", "torch", "torch_mine", "shelter_torch"))
    parser.add_argument("--attack-prob-threshold", type=float, default=0.0)
    parser.add_argument("--torch-cooldown", type=int, default=0)
    parser.add_argument("--move-temp", type=float, default=0.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", help="报告 JSON 路径（默认 <run>/report.json）")
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.env == "minerl" and (set(seeds) & set(EVAL_SEEDS)):
        raise SystemExit(f"禁止在调参短测中使用官方评测种子: {sorted(set(seeds) & set(EVAL_SEEDS))}")

    if args.env == "minerl":
        from survive_day.survive_specs import require_java8
        require_java8()
        os.environ.setdefault("LP_NUM_THREADS", "2")
        from mc_rl.display import ensure_display
        ensure_display()

    os.makedirs(args.run, exist_ok=True)
    env_vars = {k: os.environ[k] for k in ("DISPLAY", "JAVA_HOME", "PATH", "TMPDIR", "LP_NUM_THREADS") if k in os.environ}
    jobs = [
        (args.checkpoint, args.task, s, args.mode, args.handoff, args.max_handoff_ticks, args.student_ticks,
         args.action_repeat, bool(args.deterministic), args.env, args.record, args.run,
         args.attack_chase_style, env_vars, args.start_profile, args.attack_prob_threshold,
         args.torch_cooldown, args.move_temp)
        for s in seeds
    ]
    if args.workers <= 1 or len(jobs) == 1:
        rows = [_run_one(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(args.workers, len(jobs))) as pool:
            rows = pool.map(_run_one, jobs)

    report = summarize_rows(rows, args)
    out_path = args.out or os.path.join(args.run, "report.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    if args.record:
        render_all_replays(args.run)

    sk = report["skills"]
    print(f"[{args.mode}:{args.task}] n={report['n']} avg_score={report['avg_score']} "
          f"success={report['success_count']}/{report['n']} | "
          f"log1={sk['log1']} log3={sk['log3']} tbl={sk['table_crafted']}/{sk['table_placed']} "
          f"both_tools={sk['both_tools']} meat1={sk['meat1']} meat3={sk['meat3']} "
          f"shelter={sk['shelter']} drown={report['drown_count']} -> {out_path}")
    if "handoff_summary" in report:
        hs = report["handoff_summary"]
        print(f"  handoff({args.handoff}): triggered={hs['triggered']}/{report['n']} "
              f"succeeded={hs['succeeded']}/{hs['triggered']} ({hs['rate']*100:.1f}%)")


if __name__ == "__main__":
    main()
