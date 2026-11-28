"""多组参数训练调度器。

每个 GPU 槽位同时只运行一组实验；配置数多于 GPU 数时排队，而不是把
多个 Minecraft/PPO 进程堆到同一张卡上。``--gpus auto`` 会发现当前可见的
CUDA 卡；没有 CUDA 时自动退回 CPU 槽位。

  python scripts/sweep.py --preset main --root runs/sweep1 --gpus 0,1,2,3
  python scripts/sweep.py --config my_grid.json --root runs/sweep2

配置是 {名字: {ppo 参数...}} 的字典，键名同 `mcrl.py ppo` 的命令行参数（下划线写法）。
看板：python scripts/mcrl.py dashboard --runs 'runs/sweep1/*' --out runs/sweep1/dashboard.html
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALL = "explore,wood,craft,tools,hunt,eat,shelter,nightfall,survive_day,torch,homing,combat,cook"

PRESETS = {
    # BC 初始化 + PPO + 衰减的模仿辅助损失（主方案）
    "main": {
        "bc_ppo": {"init": "BC", "bc_coef": 0.5, "bc_decay": 0.98, "lr": 1e-4, "ent_coef": 0.01},
        "bc_ppo_lowent": {"init": "BC", "bc_coef": 0.5, "bc_decay": 0.98, "lr": 1e-4, "ent_coef": 0.003},
        "bc_ppo_pure": {"init": "BC", "bc_coef": 0.0, "lr": 1e-4, "ent_coef": 0.005},
        "scratch_ppo_aux": {"bc_coef": 1.0, "bc_decay": 0.99, "lr": 3e-4, "ent_coef": 0.01},
        "scratch_ppo": {"bc_coef": 0.0, "lr": 3e-4, "ent_coef": 0.01},
        "vector_ppo": {"arch": "mlp", "bc_coef": 0.0, "lr": 3e-4, "ent_coef": 0.01, "rollout_steps": 256,
                       "minibatch": 64, "tasks": "survive_day"},
    },
    # 第二轮：安全生存专家 + 分阶段课程，7 组对比，每组一块 GPU（0–6）
    "v2": {
        "dapg_staged": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                        "bc_min": 0.3},
        "dapg_strong_staged": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 2.0, "bc_decay": 1.0,
                               "bc_min": 2.0},
        "dapg_flat": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                      "bc_min": 0.3, "staged": 0},
        "ppo_bc_staged": {"init": "BC", "lr": 1e-4, "ent_coef": 0.003, "bc_coef": 0.5, "bc_decay": 0.98,
                          "bc_min": 0.1},
        "scratch_aux_staged": {"lr": 3e-4, "ent_coef": 0.01, "bc_coef": 1.0, "bc_decay": 0.99, "bc_min": 0.1},
        "vector_ppo_staged": {"arch": "mlp", "lr": 3e-4, "ent_coef": 0.01, "bc_coef": 0.0},
        "vector_ppo_survive": {"arch": "mlp", "lr": 3e-4, "ent_coef": 0.01, "bc_coef": 0.0, "rollout_steps": 256,
                               "minibatch": 64, "tasks": "survive_day"},
    },
    # 第三轮：13 个任务（含扩展）分阶段课程；DAPG 为主，对照：无课程、只用核心任务、更大学习率、向量 PPO
    "v3": {
        "dapg_staged": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                        "bc_min": 0.5, "tasks": ALL},
        "dapg_strong": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 2.0, "bc_decay": 1.0,
                        "bc_min": 2.0, "tasks": ALL},
        "dapg_flat": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                      "bc_min": 0.5, "staged": 0, "tasks": ALL},
        "dapg_core": {"init": "BC", "lr": 3e-5, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                      "bc_min": 0.5},
        "dapg_lr1e4": {"init": "BC", "lr": 1e-4, "ent_coef": 0.001, "bc_coef": 1.0, "bc_decay": 0.995,
                       "bc_min": 0.5, "tasks": ALL},
        "vector_ppo_staged": {"arch": "mlp", "lr": 3e-4, "ent_coef": 0.01, "bc_coef": 0.0, "tasks": ALL},
        "vector_ppo_survive": {"arch": "mlp", "lr": 3e-4, "ent_coef": 0.01, "bc_coef": 0.0, "rollout_steps": 256,
                               "minibatch": 64, "tasks": "survive_day"},
    },
    "smoke": {
        "smoke_a": {"bc_coef": 0.5, "total_ticks": 40000, "rollout_steps": 64, "num_envs": 2},
        "smoke_b": {"bc_coef": 0.0, "total_ticks": 40000, "rollout_steps": 64, "num_envs": 2},
    },
}


def build_command(name, cfg, root, bc_path, env_kind):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "mcrl.py"), "ppo", "--run", os.path.join(root, name),
           "--env", env_kind]
    for key, value in cfg.items():
        if key == "init":
            if value == "BC":
                if not bc_path:
                    raise SystemExit(f"{name} 需要 --bc 检查点")
                value = bc_path
            cmd += ["--init", value]
            continue
        if key == "task_weights":
            value = json.dumps(value)
        cmd += ["--" + key.replace("_", "-"), str(value)]
    return cmd


def parse_gpu_slots(spec, device_count=None):
    """Resolve a user-facing GPU list into scheduler slots.

    The function is deliberately independent of a CUDA runtime so it can be
    tested on CPU-only machines and used by the dry-run path.
    """
    text = str(spec or "auto").strip().lower()
    if text in {"auto", "detect"}:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and device_count is None:
            slots = [item.strip() for item in visible.split(",") if item.strip()]
            if not slots or "-1" in slots:
                return ["cpu"]
            return list(dict.fromkeys(slots))
        if device_count is None:
            try:
                import torch

                device_count = torch.cuda.device_count()
            except Exception:
                device_count = 0
        return [str(i) for i in range(int(device_count))] or ["cpu"]
    slots = [item.strip() for item in str(spec).split(",") if item.strip()]
    slots = ["cpu" if item.lower() == "cpu" else item for item in slots]
    return list(dict.fromkeys(slots)) or ["cpu"]


def assign_gpu_slots(names, slots):
    """Return the deterministic slot order used by the queued scheduler."""
    slots = list(dict.fromkeys(slots)) or ["cpu"]
    return [(name, slots[index % len(slots)]) for index, name in enumerate(names)]


def _command_for_slot(command, slot):
    command = list(command)
    device = "cpu" if slot == "cpu" else "cuda"
    try:
        index = command.index("--device")
    except ValueError:
        return command + ["--device", device]
    if index + 1 == len(command):
        raise ValueError("--device requires a value")
    command[index + 1] = device
    return command


def _write_manifest(path, manifest):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def _cancel_active(active, manifest, manifest_path):
    """Stop every active process group and persist a recoverable manifest."""
    for _name, proc, _out in active.values():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _slot, (name, proc, out) in list(active.items()):
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        out.close()
        manifest[name].update({"status": "cancelled", "returncode": proc.returncode})
    _write_manifest(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="main", choices=sorted(PRESETS))
    parser.add_argument("--config", help="JSON 文件，覆盖 preset")
    parser.add_argument("--only", help="逗号分隔，只跑这些名字")
    parser.add_argument("--root", required=True)
    parser.add_argument("--bc", help="BC 检查点（init=BC 的组用）")
    parser.add_argument("--gpus", default="auto",
                        help="逗号分隔的 GPU ID，或 auto；每张卡同一时间只跑一组")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--total-ticks", type=int, default=3_000_000)
    parser.add_argument("--total-steps", type=int, default=100_000,
                        help="每组策略决策步上限；与游戏刻数分开")
    parser.add_argument("--max-episodes", type=int, default=100,
                        help="每组完整训练局数上限")
    parser.add_argument("--env", default="minerl", choices=("minerl", "mock"))
    parser.add_argument("--stagger", type=float, default=20.0, help="组与组之间的启动间隔（秒）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    grid = dict(PRESETS[args.preset])
    if args.config:
        with open(args.config) as handle:
            grid = json.load(handle)
    # 种子按完整网格里的位置定：用 --only 补跑某几组时种子和第一次一样
    seeds = {name: index for index, name in enumerate(grid)}
    if args.only:
        keep = {item.strip() for item in args.only.split(",") if item.strip()}
        unknown = keep - set(grid)
        if unknown:
            raise SystemExit("未知实验名: " + ", ".join(sorted(unknown)))
        grid = {k: v for k, v in grid.items() if k in keep}
    gpus = parse_gpu_slots(args.gpus)
    slot_by_name = dict(assign_gpu_slots(grid, gpus))
    os.makedirs(args.root, exist_ok=True)
    manifest_path = os.path.join(args.root, "sweep.json")
    manifest = {}
    if args.only and os.path.exists(manifest_path):  # 补跑：保留其余组的记录
        with open(manifest_path) as handle:
            manifest = json.load(handle)
    jobs = []
    for name, cfg in grid.items():
        cfg = dict(cfg)
        cfg.setdefault("num_envs", args.num_envs)
        cfg.setdefault("total_ticks", args.total_ticks)
        cfg.setdefault("total_steps", args.total_steps)
        cfg.setdefault("max_episodes", args.max_episodes)
        cfg.setdefault("seed", seeds[name])
        slot = slot_by_name[name]
        cmd = _command_for_slot(build_command(name, cfg, args.root, args.bc, args.env), slot)
        manifest[name] = {"cmd": cmd, "gpu": slot, "cfg": cfg, "status": "pending"}
        jobs.append((name, cmd, slot))
    _write_manifest(manifest_path, manifest)
    if args.dry_run:
        for name, cmd, slot in jobs:
            print(name, "GPU", slot, " ".join(cmd), flush=True)
        return

    # Queue jobs by slot. This bounds GPU memory and Minecraft processes even
    # when a sweep has more configurations than available cards.
    pending = list(jobs)
    active = {}
    failures = []
    try:
        while pending or active:
            free = [slot for slot in gpus if slot not in active]
            while pending and free:
                name, cmd, slot = pending.pop(0)
                # The planned slot is deterministic, but any currently free slot
                # is safe when an earlier job finishes out of order.
                actual = slot if slot in free else free[0]
                free.remove(actual)
                env = dict(os.environ)
                env.pop("DISPLAY", None)  # 每组自己起 Xvfb
                if actual == "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = ""
                else:
                    env["CUDA_VISIBLE_DEVICES"] = actual
                cmd = _command_for_slot(cmd, actual)
                os.makedirs(os.path.join(args.root, name), exist_ok=True)
                out = open(os.path.join(args.root, name, "stdout.txt"), "a", encoding="utf-8")
                try:
                    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                                            start_new_session=True)
                except Exception as error:
                    out.close()
                    manifest[name].update({"status": "failed",
                                           "error": f"{type(error).__name__}: {error}"})
                    raise
                active[actual] = (name, proc, out)
                manifest[name].update({"gpu": actual, "cmd": cmd, "pid": proc.pid, "status": "running"})
                _write_manifest(manifest_path, manifest)
                print(name, "GPU", actual, "pid", proc.pid, flush=True)
                if args.stagger:
                    time.sleep(args.stagger)
            completed = False
            for slot, (name, proc, out) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                out.close()
                del active[slot]
                manifest[name].update({"status": "done" if code == 0 else "failed", "returncode": code})
                if code != 0:
                    failures.append((name, code))
                _write_manifest(manifest_path, manifest)
                completed = True
            if active and not completed:
                time.sleep(1.0)
    except KeyboardInterrupt:
        _cancel_active(active, manifest, manifest_path)
        raise SystemExit("Sweep cancelled; active process groups were stopped")
    except Exception:
        _cancel_active(active, manifest, manifest_path)
        raise
    if failures:
        raise SystemExit("训练失败: " + ", ".join(f"{name} (exit {code})" for name, code in failures))
    print(f"已完成 {len(jobs)} 组；结果和状态写在 {args.root}/sweep.json")


if __name__ == "__main__":
    main()
