"""命令行入口。

  python scripts/mcrl.py tables                          生成任务得分表（Markdown + HTML）
  python scripts/mcrl.py demo   --out runs/demo ...      采集特权专家示范
  python scripts/mcrl.py bc     --demos a.npz b.npz ...  行为克隆
  python scripts/mcrl.py dagger --run runs/dagger ...    DAgger
  python scripts/mcrl.py ppo    --run runs/ppo_a ...     PPO（可从 BC 初始化，带 BC 辅助损失）
  python scripts/mcrl.py eval   --checkpoint best.pt     10 个评测种子（未改动的 make_env）
  python scripts/mcrl.py render --run runs/ppo_a         把回放 npz 渲染成 HTML
  python scripts/mcrl.py dashboard --runs runs/* --out runs/dashboard.html

--env mock 用替身环境（不启动 Minecraft），用于冒烟测试。
"""

import argparse
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _display_env(args):
    """Minecraft 需要 X 显示。没有 DISPLAY 时自己起一个 Xvfb。"""
    if args.env == "mock":
        return None
    from survive_day.survive_specs import require_java8

    require_java8()
    os.environ.setdefault("LP_NUM_THREADS", "2")  # 软件 OpenGL 不要给每个游戏实例开满所有核
    from mc_rl.display import ensure_display

    return ensure_display()


def _vec(args, expert=True, collect_aux=False, frame_stack=1, frame_stack_meta=True, contact_checkpoint=None,
         teacher_eat_below=None):
    from mc_rl.vec_env import SubprocVecEnv

    start_profile = getattr(args, "start_profile", None)
    if start_profile in (None, "", "none"):
        start_profile = None
    spec = {
        "kind": args.env,
        "privileged": True,
        "expert": expert,
        "collect_aux": bool(collect_aux),
        "contact_checkpoint": contact_checkpoint,
        "action_repeat": args.action_repeat,
        "display": os.environ.get("DISPLAY"),
        "launch_stagger": 0.0 if args.env == "mock" else args.start_delay,
        "pov_size": int(getattr(args, "pov_size", 64) or 64),
        "frame_stack": max(1, int(frame_stack)),
        "frame_stack_meta": bool(frame_stack_meta),
        "start_profile": start_profile,
        "env_vars": {k: os.environ[k] for k in ("JAVA_HOME", "PATH", "MINERL_GRADLE_USER_HOME", "TMPDIR") if k in os.environ},
    }
    expert_kwargs = {}
    if expert and teacher_eat_below is not None:
        expert_kwargs["eat_below"] = teacher_eat_below
    if getattr(args, "chop_reach", None) is not None:
        expert_kwargs["chop_reach"] = float(args.chop_reach)
    if getattr(args, "no_attack_chase", False):
        expert_kwargs["use_attack_chase"] = False
    if expert_kwargs:
        spec["expert_kwargs"] = expert_kwargs
    return SubprocVecEnv(args.num_envs, spec)


def _device(args):
    import torch

    if args.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return args.device


def _model_resolution(args, model):
    expected = int(getattr(model, "pov_size", 64))
    if args.pov_size is not None and args.pov_size != expected:
        raise ValueError(f"Checkpoint expects {expected} pixels, got --pov-size {args.pov_size}")
    args.pov_size = expected


def _log_to(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    handle = open(os.path.join(run_dir, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        handle.write(msg + "\n")
        handle.flush()

    return log


def cmd_tables(args):
    from mc_rl.render import write_score_tables_html
    from mc_rl.tasks import score_series, score_tables_markdown

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "score_tables.md"), "w", encoding="utf-8") as handle:
        handle.write(score_tables_markdown())
    with open(os.path.join(args.out, "score_tables.json"), "w", encoding="utf-8") as handle:
        json.dump(score_series(), handle, ensure_ascii=False, indent=2)
    write_score_tables_html(os.path.join(args.out, "score_tables.html"))
    print("得分表已写入", args.out)


def cmd_demo(args):
    from mc_rl.imitation import collect, summarize_episodes
    from mc_rl.ppo import parse_seeds
    from mc_rl.render import render_all_replays

    assigned = args.fixed_tasks.split(",") if args.fixed_tasks else None
    if assigned is not None and len(assigned) != args.num_envs:
        raise ValueError("--fixed-tasks must assign exactly one task per environment")
    _display_env(args)
    log = _log_to(args.run)
    vec = _vec(args, collect_aux=True)
    try:
        weights = json.loads(args.task_weights) if args.task_weights else None
        _, episodes = collect(vec, None, args.steps, args.tasks.split(","), parse_seeds(args.train_seeds),
                              beta=1.0, seed=args.seed, out_path=os.path.join(args.run, f"demo_{args.seed}.npz"),
                              run_dir=args.run, log_fn=log, task_weights=weights, per_env_tasks=assigned,
                              only_success=args.only_success, target_episodes=args.target_episodes,
                              min_score=args.min_score)
    finally:
        vec.close()
    log(json.dumps(summarize_episodes(episodes), ensure_ascii=False, indent=1))
    render_all_replays(args.run)


def cmd_bc(args):
    import torch

    from mc_rl.imitation import load_demos, train_bc

    log = _log_to(args.run)
    drop = [t for t in (args.drop_tasks or "").split(",") if t]
    all_paths = (
        list(args.demos)
        + list(args.drop_from or [])
        + list(args.drop_day_from or [])
        + list(args.drop_post_craft_from or [])
        + list(args.drop_val_from or [])
    )
    data = load_demos(
        all_paths,
        drop_tasks=drop,
        drop_from=args.drop_from or (),
        drop_day_from=args.drop_day_from or (),
        drop_post_craft_from=args.drop_post_craft_from or (),
        drop_val_from=args.drop_val_from or (),
        drop_dry_stuck_fj=args.drop_dry_stuck_fj,
    )
    if args.pov_size is not None and data["pov"].shape[1:3] != (args.pov_size, args.pov_size):
        raise ValueError("--pov-size differs from the demonstration image size")
    log(f"示范样本 {len(data['labels'])}")
    init = None
    frame_stack_meta = not getattr(args, "no_frame_meta", False)
    gru_hidden = max(0, int(getattr(args, "gru_hidden", 0) or 0))
    if args.init:
        from mc_rl.models import load_checkpoint

        init, _ = load_checkpoint(args.init, _device(args), upgrade=True,
                                  target_frame_stack=args.frame_stack if args.frame_stack > 1 else None,
                                  target_coord_conv=True if args.coord_conv else None,
                                  target_frame_stack_meta=False if args.no_frame_meta else None,
                                  target_gru_hidden=gru_hidden if gru_hidden > 0 else None)
        if init.pov_size != data["pov"].shape[1]:
            raise ValueError("BC initialization checkpoint and demonstrations use different resolutions")
    model, history = train_bc(data, model=init, arch=args.arch, epochs=args.epochs, device=_device(args), log_fn=log,
                              balance=args.balance, lr=args.lr, seed=args.seed,
                              sneak_cap=args.sneak_cap, stuck_dropout=args.stuck_dropout,
                              trb_cap=args.trb_cap, chop_boost=args.chop_boost,
                              attack_boost=args.attack_boost, trb_weight=args.trb_weight,
                              craft_planks_weight=args.craft_planks_weight,
                              focus_vis_select=args.focus_vis_select,
                              align_survive_onehot=args.align_survive_onehot,
                              post_craft_trb_frac=args.post_craft_trb_frac,
                              post_craft_wander_frac=args.post_craft_wander_frac,
                              transition_upsample=args.transition_upsample,
                              aux_coef=args.aux_coef,
                              hunt_engage_upsample=args.hunt_engage_upsample,
                              coord_conv=args.coord_conv,
                              frame_stack=args.frame_stack,
                              frame_stack_meta=frame_stack_meta,
                              gru_hidden=gru_hidden,
                              seq_len=args.seq_len,
                              ensure_rare_val=args.ensure_rare_val,
                              no_progress_aug=not args.disable_no_progress_aug,
                              wood_tools=args.wood_tools)
    best = next((h for h in reversed(history) if h.get("best")), history[-1])
    from mc_rl.models import save_checkpoint
    save_checkpoint(os.path.join(args.run, "bc.pt"), model,
                    {"bc": best, "cfg": {"env_kind": args.env, "seed": args.seed,
                                          "pov_size": model.pov_size}})
    with open(os.path.join(args.run, "bc_history.json"), "w") as handle:
        json.dump(history, handle, indent=1, ensure_ascii=False)


def cmd_dagger(args):
    from mc_rl.imitation import run_dagger
    from mc_rl.models import ActorCritic, load_checkpoint
    from mc_rl.features import stacked_vector_size
    from mc_rl.macros import NUM_MACROS
    from mc_rl.ppo import parse_seeds
    from mc_rl.render import render_all_replays
    from mc_rl.tasks import TASKS

    _display_env(args)
    log = _log_to(args.run)
    device = _device(args)
    frame_stack_meta = not getattr(args, "no_frame_meta", False)
    gru_hidden = max(0, int(getattr(args, "gru_hidden", 0) or 0))
    if args.init:
        model, _ = load_checkpoint(args.init, device, upgrade=True,
                                   target_frame_stack=args.frame_stack if args.frame_stack > 1 else None,
                                   target_coord_conv=True if args.coord_conv else None,
                                   target_frame_stack_meta=False if args.no_frame_meta else None,
                                   target_gru_hidden=gru_hidden if gru_hidden > 0 else None)
        _model_resolution(args, model)
    else:
        model = ActorCritic(stacked_vector_size(args.frame_stack, len(TASKS), include_meta=frame_stack_meta),
                            NUM_MACROS, arch=args.arch,
                            pov_size=args.pov_size or 64, frame_stack=args.frame_stack,
                            coord_conv=args.coord_conv, frame_stack_meta=frame_stack_meta,
                            gru_hidden=gru_hidden).to(device)
    vec = _vec(args, collect_aux=True, frame_stack=int(getattr(model, "frame_stack", 1)),
               frame_stack_meta=bool(getattr(model, "frame_stack_meta", True)))
    try:
        run_dagger(vec, model, args.rounds, args.steps, args.tasks.split(","), parse_seeds(args.train_seeds),
                   args.run, device=device, epochs=args.epochs, beta0=args.beta0, beta_decay=args.beta_decay,
                   demo_paths=args.demos or (), log_fn=log, lr=args.lr, balance=args.balance,
                   task_weights=json.loads(args.task_weights) if args.task_weights else None,
                   stuck_dropout=args.stuck_dropout, trb_cap=args.trb_cap, chop_boost=args.chop_boost,
                   attack_boost=args.attack_boost, trb_weight=args.trb_weight,
                   craft_planks_weight=args.craft_planks_weight,
                   filter_student_trb=args.filter_student_trb, focus_vis_select=args.focus_vis_select,
                   align_survive_onehot=args.align_survive_onehot, only_success=args.only_success,
                   post_craft_trb_frac=args.post_craft_trb_frac,
                   post_craft_wander_frac=args.post_craft_wander_frac,
                   transition_upsample=args.transition_upsample,
                   aux_coef=args.aux_coef, hunt_engage_upsample=args.hunt_engage_upsample,
                   drop_dry_stuck_fj=args.drop_dry_stuck_fj,
                   seq_len=args.seq_len, ensure_rare_val=args.ensure_rare_val)
    finally:
        vec.close()
    render_all_replays(args.run)


def cmd_ppo(args):
    from mc_rl.models import load_checkpoint
    from mc_rl.ppo import train_ppo
    from mc_rl.render import render_all_replays, render_dashboard

    _display_env(args)
    log = _log_to(args.run)
    device = _device(args)
    init = None
    gru_hidden = max(0, int(getattr(args, "gru_hidden", 0) or 0))
    if args.init:
        init, _ = load_checkpoint(args.init, device, upgrade=True,
                                  target_gru_hidden=gru_hidden if gru_hidden > 0 else None)
        _model_resolution(args, init)
        log(f"从 {args.init} 初始化")
    fs = int(getattr(init, "frame_stack", 1)) if init is not None else max(1, int(getattr(args, "frame_stack", 1)))
    fs_meta = bool(getattr(init, "frame_stack_meta", True)) if init is not None else (not getattr(args, "no_frame_meta", False))
    eff_gru = int(getattr(init, "gru_hidden", 0)) if init is not None else gru_hidden
    cfg = {k: getattr(args, k) for k in ("num_envs", "rollout_steps", "epochs", "minibatch", "gamma", "lam", "clip",
                                         "lr", "ent_coef", "vf_coef", "bc_coef", "bc_decay", "bc_min", "total_ticks",
                                         "tasks", "arch", "seed", "train_seeds", "replay_every", "action_repeat",
                                         "curriculum_floor", "staged", "start_stage", "critic_warmup")}
    cfg["staged"] = bool(cfg["staged"])
    cfg.update(total_steps=args.total_steps, max_episodes=args.max_episodes,
               pov_size=args.pov_size or 64, frame_stack=fs, frame_stack_meta=fs_meta,
               coord_conv=bool(getattr(init, "coord_conv", getattr(args, "coord_conv", False))),
               gru_hidden=eff_gru, start_profile=getattr(args, "start_profile", "none"),
               env_kind=args.env)
    if args.task_weights:
        cfg["task_weights"] = json.loads(args.task_weights)
    centered = init is not None and init.config().get("hunt_centered", False)
    if centered:
        cfg["base_action_repeat"] = 1
        log("狩猎使用逐刻环境反馈，普通宏动作仍按指定重复次数展开")
    # Keep the online survival teacher aligned with the H4F offline meal labels.
    below = getattr(args, "teacher_eat_below", None)
    if below is None and getattr(init, "meal_branch", None) is not None:
        below = 18
    if args.bc_coef > 0 and below is not None:
        cfg["teacher_eat_below"] = below
        log(f"在线生存教师的进食条件为饱食度低于 {below}，保留避险优先级")
    vec = _vec(args, expert=args.bc_coef > 0, frame_stack=fs, frame_stack_meta=fs_meta,
               contact_checkpoint=args.init if centered else None, teacher_eat_below=below)
    try:
        train_ppo(vec, cfg, args.run, init=init, device=device, log_fn=log)
    finally:
        vec.close()
    render_all_replays(args.run)
    render_dashboard([args.run], os.path.join(args.run, "dashboard.html"))


def cmd_eval(args):
    from mc_rl.evaluate import evaluate_parallel, write_report
    from mc_rl.render import render_all_replays
    from survive_day.constants import EVAL_SEEDS

    _display_env(args)
    seeds = EVAL_SEEDS if not args.seeds else tuple(int(s) for s in args.seeds.split(","))
    env_vars = {k: os.environ[k] for k in ("DISPLAY", "JAVA_HOME", "PATH", "TMPDIR") if k in os.environ}
    policy_kwargs = {}
    if getattr(args, "deterministic", False):
        policy_kwargs["deterministic"] = True
    if getattr(args, "move_temp", 0.0):
        policy_kwargs["move_temp"] = float(args.move_temp)
    if getattr(args, "attack_prob_threshold", 0.0):
        policy_kwargs["attack_prob_threshold"] = float(args.attack_prob_threshold)
    if getattr(args, "attack_chase_style", None) is not None:
        if args.agent not in ("policy", "policy_safe"):
            raise ValueError("--attack-chase-style requires a policy agent")
        policy_kwargs["attack_chase_style"] = args.attack_chase_style
    locator = getattr(args, "hunt_locator", None)
    if getattr(args, "hunt_tracking", False):
        if locator is None:
            raise ValueError("--hunt-tracking requires --hunt-locator")
        policy_kwargs["hunt_tracking"] = True
    if locator is not None:
        if args.agent not in ("policy", "policy_safe") or args.task not in ("hunt", "survive_day"):
            raise ValueError("--hunt-locator requires a hunt or survive_day policy")
        if args.action_repeat != 1 or args.pov_size not in (None, 64):
            raise ValueError("--hunt-locator requires --action-repeat 1 and 64px observations")
        with open(locator, "rb") as f:
            locator_digest = hashlib.sha256(f.read()).hexdigest()
        policy_kwargs["hunt_locator"] = locator
    if getattr(args, "torch_cooldown", 0):
        policy_kwargs["torch_cooldown"] = int(args.torch_cooldown)
    report = evaluate_parallel(args.agent, args.checkpoint, seeds=seeds, task=args.task,
                               action_repeat=args.action_repeat, workers=args.workers, record=args.record,
                               out_dir=args.run, env_kind=args.env, env_vars=env_vars,
                               pov_size=args.pov_size, validation=args.validation,
                               policy_kwargs=policy_kwargs or None)
    if "attack_chase_style" in policy_kwargs:
        report["attack_chase_style"] = policy_kwargs["attack_chase_style"]
    if locator is not None:
        report.update(hunt_locator=locator, locator_sha256=locator_digest)
        report["hunt_tracking"] = policy_kwargs.get("hunt_tracking", False)
    out = args.out or os.path.join(args.run, f"eval_{args.agent}.json")
    write_report(report, out)
    print(f"{args.agent} ({args.env}): 中位存活 {report['median_survival_steps']}，活过一天 {report['completed_day_count']}/"
          f"{len(report['episodes'])}，死因 {report['death_causes']} -> {out}")
    if args.record:
        render_all_replays(args.run)


def cmd_render(args):
    from mc_rl.render import render_all_replays, render_replay

    if args.npz:
        print(render_replay(args.npz))
    else:
        for path in render_all_replays(args.run):
            print(path)


def cmd_dashboard(args):
    from mc_rl.render import render_all_replays, render_dashboard

    runs = []
    for pattern in args.runs:
        runs += [p for p in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(p, "metrics.jsonl"))]
    for run in runs:
        render_all_replays(run)
    evals = []
    for pattern in args.evals or []:
        evals += sorted(glob.glob(pattern))
    print(render_dashboard(runs, args.out, eval_files=evals))


def main(argv=None):
    from mc_rl.ppo import DEFAULTS
    from mc_rl.tasks import TASK_NAMES

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, envs=True):
        p.add_argument("--env", choices=("minerl", "mock"), default="minerl")
        p.add_argument("--action-repeat", type=int, default=8)
        p.add_argument("--device", default="auto")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--pov-size", type=int, default=None,
                       help="画面边长（48-512），训练与评测需一致")
        p.add_argument("--torch-threads", type=int, default=2, help="每个训练进程的 PyTorch CPU 线程数")
        if envs:
            p.add_argument("--num-envs", type=int, default=8)
            p.add_argument("--start-delay", type=float, default=3.0)
            p.add_argument("--tasks", default=",".join(TASK_NAMES))
            p.add_argument("--train-seeds", default=DEFAULTS["train_seeds"])

    p = sub.add_parser("tables")
    p.add_argument("--out", default=os.path.join(ROOT, "docs"))
    p.set_defaults(fn=cmd_tables)

    p = sub.add_parser("demo")
    common(p)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=500, help="每个环境的决策步")
    p.add_argument("--task-weights", help="任务采样权重 JSON")
    p.add_argument("--fixed-tasks", help="固定每个 worker 的任务（逗号分隔）；重置后仍保持该任务")
    p.add_argument("--chop-reach", type=float, default=None, help="老师砍原木的近身距离上限（如 2.4）")
    p.add_argument("--only-success", action="store_true", help="仅保留成功结束的完整局示范轨迹")
    p.add_argument("--min-score", type=float, default=None, help="配合 --only-success 过滤低分成功局（如 90）")
    p.add_argument("--target-episodes", type=int, default=None, help="采满指定有效局数后提前收尾")
    p.add_argument("--no-attack-chase", action="store_true", help="禁用老师的 attack_chase，仅用原地 attack")
    p.add_argument("--start-profile", default="none",
                   choices=("none", "auto", "hunt", "eat", "eat_hunt", "torch", "torch_mine", "shelter_torch"),
                   help="训练专用中段开局配置（反向课程，不影响官方评测环境）")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("bc")
    common(p, envs=False)
    p.add_argument("--run", required=True)
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--arch", default="cnn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--balance", type=float, default=0.5)
    p.add_argument("--sneak-cap", type=float, default=0.15, help="训练集 sneak 占比上限")
    p.add_argument("--stuck-dropout", type=float, default=0.0)
    p.add_argument("--trb-cap", type=float, default=None, help="训练集 turn_right_big 占比上限")
    p.add_argument("--chop-boost", type=float, default=1.0, help="chop 类别额外权重倍数")
    p.add_argument("--attack-boost", type=float, default=1.0, help="attack 类别额外权重倍数")
    p.add_argument("--trb-weight", type=float, default=1.0, help="turn_right_big 类别权重乘子（<1 抑制过度打转）")
    p.add_argument("--craft-planks-weight", type=float, default=1.0, help="craft_planks 类别权重乘子（<1 避免 log=1/2 提前合成木板）")
    p.add_argument("--drop-dry-stuck-fj", action="store_true", help="剔除干燥陆地卡墙（stuck>=4）下专家反复 forward_jump 的退化段")
    p.add_argument("--focus-vis-select", action="store_true", help="选模纳入视觉瞄准技能召回")
    p.add_argument("--align-survive-onehot", type=float, default=0.0,
                   help="训练时将符合条件的子任务样本按该概率映射为 survive_day one-hot")
    p.add_argument("--post-craft-trb-frac", type=float, default=None,
                   help="训练集工具完成后白天漫游段 turn_right_big 保留比例（如 0.2）")
    p.add_argument("--post-craft-wander-frac", type=float, default=None,
                   help="训练集工具完成后白天漫游段其余非技能帧保留比例（如 0.65）")
    p.add_argument("--transition-upsample", type=int, default=1,
                   help="训练集稀缺关键转场动作（dig_down/seal_above/eat/torch 等）上采样倍数")
    p.add_argument("--init", help="从已有检查点继续训练")
    p.add_argument("--drop-from", nargs="*", help="这些示范文件里去掉 --drop-tasks 的样本（也会被加载）")
    p.add_argument("--drop-tasks", help="逗号分隔的任务名")
    p.add_argument("--drop-day-from", nargs="*", help="这些示范文件里剔除干燥白天段（仅留低氧与入夜）")
    p.add_argument("--drop-post-craft-from", nargs="*", help="这些示范文件里剔除工具完成后的旧白天狩猎/漫游段")
    p.add_argument("--drop-val-from", nargs="*", help="这些示范文件里剔除验证桶样本（seed % 20 == 1）")
    p.add_argument("--aux-coef", type=float, default=0.0, help="训练期辅助视觉检测头损失权重（如 1.0）")
    p.add_argument("--hunt-engage-upsample", type=int, default=1, help="视野内出现动物/肉或出剑攻击帧的上采样倍数")
    p.add_argument("--coord-conv", action="store_true", help="在 PovEncoderV2 启用 CoordConv 坐标通道")
    p.add_argument("--frame-stack", type=int, default=1, help="多帧堆叠窗口长度（1=单帧，3=连续 3 决策帧）")
    p.add_argument("--no-frame-meta", action="store_true", help="仅堆叠 POV 像素帧，不拼接 Δtick/Δyaw/Δpitch 元数据，防止动作惯性泄露")
    p.add_argument("--gru-hidden", type=int, default=0, help="残差 GRU 隐藏维（0=关闭，推荐 128 提供跨步时序记忆）")
    p.add_argument("--seq-len", type=int, default=8, help="GRU 行为克隆序列窗口长度")
    p.add_argument("--ensure-rare-val", action="store_true", help="按世界种子兜底迁移稀缺技能（eat/torch/attack）到验证桶，消除选模盲区")
    p.add_argument("--disable-no-progress-aug", action="store_true", help="关闭白天 no_progress->turn_right_big 反事实增强，保持低白天转角率与高生存底盘")
    p.add_argument("--wood-tools", action="store_true", help="强化三木起手、先镐后剑和白天破僵，仅影响 BC 训练")
    p.set_defaults(fn=cmd_bc)

    p = sub.add_parser("dagger")
    common(p)
    p.add_argument("--run", required=True)
    p.add_argument("--init")
    p.add_argument("--demos", nargs="*")
    p.add_argument("--arch", default="cnn")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--balance", type=float, default=0.4)
    p.add_argument("--beta0", type=float, default=1.0)
    p.add_argument("--beta-decay", type=float, default=0.5)
    p.add_argument("--task-weights", help="任务采样权重 JSON")
    p.add_argument("--chop-reach", type=float, default=None)
    p.add_argument("--stuck-dropout", type=float, default=0.0)
    p.add_argument("--trb-cap", type=float, default=None)
    p.add_argument("--chop-boost", type=float, default=1.0)
    p.add_argument("--attack-boost", type=float, default=1.0)
    p.add_argument("--trb-weight", type=float, default=1.0)
    p.add_argument("--craft-planks-weight", type=float, default=1.0)
    p.add_argument("--drop-dry-stuck-fj", action="store_true")
    p.add_argument("--filter-student-trb", action="store_true", help="丢弃学生步中老师输出的 turn_right_big")
    p.add_argument("--only-success", action="store_true", help="DAgger 仅保留成功局轨迹")
    p.add_argument("--focus-vis-select", action="store_true")
    p.add_argument("--align-survive-onehot", type=float, default=0.0)
    p.add_argument("--post-craft-trb-frac", type=float, default=None)
    p.add_argument("--post-craft-wander-frac", type=float, default=None)
    p.add_argument("--transition-upsample", type=int, default=1)
    p.add_argument("--aux-coef", type=float, default=0.0)
    p.add_argument("--hunt-engage-upsample", type=int, default=1)
    p.add_argument("--coord-conv", action="store_true")
    p.add_argument("--frame-stack", type=int, default=1)
    p.add_argument("--no-frame-meta", action="store_true")
    p.add_argument("--gru-hidden", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--ensure-rare-val", action="store_true")
    p.add_argument("--start-profile", default="none",
                   choices=("none", "auto", "hunt", "eat", "eat_hunt", "torch", "torch_mine", "shelter_torch"))
    p.set_defaults(fn=cmd_dagger)

    p = sub.add_parser("ppo")
    common(p)
    p.add_argument("--run", required=True)
    p.add_argument("--init")
    p.add_argument("--task-weights", help='固定任务权重 JSON，例如 {"survive_day": 1}')
    for key in ("rollout_steps", "epochs", "minibatch", "total_ticks", "replay_every", "critic_warmup"):
        p.add_argument("--" + key.replace("_", "-"), type=int, default=DEFAULTS[key])
    for key in ("gamma", "lam", "clip", "lr", "ent_coef", "vf_coef", "bc_coef", "bc_decay", "bc_min",
                "curriculum_floor"):
        p.add_argument("--" + key.replace("_", "-"), type=float, default=DEFAULTS[key])
    p.add_argument("--arch", default=DEFAULTS["arch"], choices=("cnn", "cnn_v2", "mlp"))
    p.add_argument("--staged", type=int, default=1, help="1=按阶段解锁的课程，0=所有任务一起自适应采样")
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=DEFAULTS["total_steps"], help="策略决策步上限")
    p.add_argument("--max-episodes", type=int, default=DEFAULTS["max_episodes"], help="完整训练局数上限")
    p.add_argument("--coord-conv", action="store_true")
    p.add_argument("--frame-stack", type=int, default=1)
    p.add_argument("--no-frame-meta", action="store_true")
    p.add_argument("--gru-hidden", type=int, default=0)
    p.add_argument("--start-profile", default="none",
                   choices=("none", "auto", "hunt", "eat", "eat_hunt", "torch", "torch_mine", "shelter_torch"),
                   help="训练专用中段开局配置（如 auto 使 hunt/eat/torch 从技能链中段起步）")
    p.add_argument("--teacher-eat-below", type=int, choices=range(1, 21), metavar="N",
                   help="DAPG 生存教师在饱食度低于 N 时考虑进食，H4F 默认 18，旧版默认 15")
    p.set_defaults(fn=cmd_ppo)

    from mc_rl.macros import ATTACK_CHASE_STYLES

    p = sub.add_parser("eval")
    common(p, envs=False)
    p.add_argument("--agent", choices=("policy", "policy_safe", "random_macro", "random_safe", "daytime", "noop"), default="policy")
    p.add_argument("--checkpoint")
    p.add_argument("--task", default="survive_day")
    p.add_argument("--run", default=os.path.join(ROOT, "runs", "eval"))
    p.add_argument("--out")
    p.add_argument("--seeds")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--record", action="store_true")
    p.add_argument("--validation", action="store_true", help="使用独立验证种子，禁止包含正式评测种子")
    p.add_argument("--deterministic", action="store_true", help="推理取确定性 argmax（对齐 submission.py 口径）")
    p.add_argument("--move-temp", type=float, default=0.0, help="纯移动/转向动作低温采样温度（>0 打破贪心死锁，技能类保持确定性）")
    p.add_argument("--attack-prob-threshold", type=float, default=0.0, help="持剑时攻击总概率达到该阈值即优先出剑（减轻多数类压制）")
    p.add_argument("--attack-chase-style", choices=ATTACK_CHASE_STYLES,
                   help="追击时两拍都前进（默认 forward_both），或仅第二拍前进（forward_second）")
    p.add_argument("--hunt-locator", help="实验用动物定位权重，限 hunt/survive_day，64 像素，--action-repeat 1")
    p.add_argument("--hunt-tracking", action="store_true", help="结合 --hunt-locator 启用短时目标跟踪")
    p.add_argument("--torch-cooldown", type=int, default=0, help="放下火把后屏蔽 place_torch 的决策拍数（防止旧权重重复插火把）")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("render")
    p.add_argument("--run")
    p.add_argument("--npz")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("dashboard")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--evals", nargs="*")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_dashboard)

    args = parser.parse_args(argv)
    if getattr(args, "pov_size", None) is not None and not 48 <= args.pov_size <= 512:
        parser.error("--pov-size must be between 48 and 512")
    if hasattr(args, "torch_threads"):
        import torch
        if args.torch_threads < 1:
            parser.error("--torch-threads must be positive")
        os.environ["OMP_NUM_THREADS"] = str(args.torch_threads)
        os.environ["MKL_NUM_THREADS"] = str(args.torch_threads)
        torch.set_num_threads(args.torch_threads)
    args.fn(args)


if __name__ == "__main__":
    main()
