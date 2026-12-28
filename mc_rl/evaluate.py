"""官方口径评测：未改动的 survive_day.make_env(strip_reward=True)，10 个固定种子并行。

输出字段和 survive_day.evaluate 相同（seed / survival_steps / survived_day / life / food），
额外加 death_cause、宏动作直方图，以及可选的回放（给 HTML 用）。
"""

import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from survive_day.constants import EVAL_SEEDS
from survive_day.scoring import completed_day as completion_rule


def completed_day_from_info(info):
    """Apply the public completion rule to a MineRL wrapper ``info`` row."""
    return completion_rule({
        "survival_steps": int(info.get("survival_steps", 0)),
        "alive": info.get("alive", True),
        "life": info.get("life"),
    })


def _make_agent(kind, checkpoint, task, seed, device, pov_size=64, policy_kwargs=None):
    from mc_rl.agents import DaytimeScript, PolicyAgent, RandomMacroAgent

    if kind in ("policy", "policy_safe"):
        from mc_rl.models import load_checkpoint

        model, _ = load_checkpoint(checkpoint, device)
        return PolicyAgent(model, task=task, device=device, seed=seed, pov_size=pov_size,
                           water_guard=kind == "policy_safe", **(policy_kwargs or {}))
    if kind in ("random_macro", "random_safe"):
        return RandomMacroAgent(task=task, seed=seed, water_guard=kind == "random_safe")
    if kind == "daytime":
        return DaytimeScript(task=task)
    if kind == "noop":
        return None
    raise ValueError(kind)


def run_eval_episode(args):
    (kind, checkpoint, task, seed, action_repeat, record, out_dir, env_kind, env_vars,
     pov_size) = args[:10]
    cache_signature = args[10] if len(args) > 10 else None
    policy_kwargs = args[11] if len(args) > 11 else None
    os.environ.update(env_vars or {})
    import torch
    torch.set_num_threads(1)
    from mc_rl.features import EpisodeMemory, pov_array, snapshot
    from mc_rl.tasks import classify_death

    if env_kind == "mock":
        from mc_rl.mock_env import MockSurviveEnv

        env = MockSurviveEnv(seed=seed, action_repeat=action_repeat, privileged=False)
    else:
        from survive_day import make_env

        env = make_env(seed, action_repeat=action_repeat, strip_reward=True,
                       resolution=(pov_size, pov_size))
    history, frames, trace = [], [], []
    mem = EpisodeMemory()
    info = {"survival_steps": 0, "survived_day": False, "life": None, "food": None}
    start = time.time()
    def progress(row):
        if out_dir:
            path = os.path.join(out_dir, "progress", f"{kind}_seed{seed}.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temporary = path + ".tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump({"env_kind": env_kind, "checkpoint": str(checkpoint),
                           "cache_signature": cache_signature, **row}, handle)
            os.replace(temporary, path)
    try:
        agent = _make_agent(kind, checkpoint, task, seed, "cpu", pov_size=pov_size, policy_kwargs=policy_kwargs)
        observation = env.reset()
        mem.observe(snapshot(observation))
        done = False
        step = 0
        while not done:
            action = env.action_space.no_op() if agent is None else agent(observation, env)
            observation, _reward, done, info = env.step(action)
            step += 1
            mem.ticks = int(info["survival_steps"])
            state = snapshot(observation, mem)
            mem.observe(state)
            history.append(state)
            history = history[-8:]
            if step % 250 == 0 or done:
                progress({"seed": int(seed), "survival_steps": int(info["survival_steps"]),
                          "life": state["life"], "food": state["food"], "air": state["air"],
                          "safety_actions": int(getattr(agent, "safety_actions", 0)),
                          "done": bool(done), "wall_seconds": round(time.time() - start, 1)})
            if record and (step % 2 == 0 or done):
                frames.append(pov_array(observation, pov_size).copy())
                entry = {k: state.get(k) for k in ("life", "food", "sun", "dy", "ticks", "log", "planks",
                                                   "stick", "crafting_table", "dirt", "meat", "hand", "pitch")}
                entry.update(
                    macro=(
                        agent.pending
                        or ("copl_hunt" if getattr(agent, "_copl_active", False) else None)
                    )
                    if agent is not None else "noop",
                    reward=0.0, newly=[], score=0,
                )
                trace.append(entry)
    finally:
        env.close()
    died = not info.get("survived_day") and not info.get("alive", True)
    result = {
        "seed": int(seed),
        "survival_steps": int(info["survival_steps"]),
        "survived_day": bool(info["survived_day"]),
        # Keep CLI evaluation on the same threshold and alive/life checks as
        # the public scoring entry point.
        "completed_day": completed_day_from_info(info),
        "life": None if info.get("life") is None else float(np.asarray(info["life"]).reshape(-1)[0]),
        "food": None if info.get("food") is None else float(np.asarray(info["food"]).reshape(-1)[0]),
        "death_cause": classify_death(history) if died else None,
        "macro_hist": dict(Counter(getattr(agent, "macros", []))) if agent is not None else {},
        "wall_seconds": round(time.time() - start, 1),
        "safety_actions": int(getattr(agent, "safety_actions", 0)),
        "start_position": list(mem.spawn) if mem.spawn is not None else None,
    }
    if record and frames and out_dir:
        from mc_rl.render import save_replay

        episode = {"task": "survive_day", "score": 0, "success": result["completed_day"],
                   "survival_steps": result["survival_steps"], "died": died,
                   "death_cause": result["death_cause"]}
        save_replay(out_dir, f"eval_{kind}_seed{seed}", {"frames": np.stack(frames), "trace": trace,
                                                         "episode": episode, "seed": seed})
    progress({"seed": int(seed), "done": True, "complete_result": result})
    return result


def evaluate_parallel(kind, checkpoint=None, seeds=EVAL_SEEDS, task="survive_day", action_repeat=8,
                      workers=10, record=False, out_dir=None, env_kind="minerl", env_vars=None,
                      pov_size=None, validation=False, policy_kwargs=None):
    from survive_day.scoring import check_seeds, summarize

    seeds = tuple(seeds)
    if validation:
        if set(seeds) & set(EVAL_SEEDS):
            raise ValueError("Validation must not use official evaluation seeds")
    elif env_kind != "mock":
        check_seeds(seeds)
    if kind in ("policy", "policy_safe"):
        from mc_rl.models import load_checkpoint
        model, _ = load_checkpoint(checkpoint)
        expected = int(model.pov_size)
        if pov_size is not None and int(pov_size) != expected:
            raise ValueError(f"Checkpoint POV size is {expected}, requested {pov_size}")
        pov_size = expected
        del model
    pov_size = int(pov_size or 64)
    if not seeds or workers < 1:
        raise ValueError("Need nonempty seeds and positive workers")
    jobs = [(kind, checkpoint, task, s, action_repeat, record, out_dir, env_kind, env_vars,
             pov_size, None, policy_kwargs) for s in seeds]
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs))) as pool:
        episodes = pool.map(run_eval_episode, jobs)
    report = summarize(episodes)
    causes = Counter(e["death_cause"] for e in episodes if e["death_cause"])
    report["death_causes"] = dict(causes)
    report["agent"] = kind
    report["checkpoint"] = checkpoint
    report["action_repeat"] = action_repeat
    report["env_kind"] = env_kind
    report["pov_size"] = pov_size
    report["completed_day_count"] = sum(e["completed_day"] for e in episodes)
    report["evaluation_protocol"] = "validation" if validation else "official_seeds"
    report["water_guard"] = kind in ("policy_safe", "random_safe")
    return report


def write_report(report, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
