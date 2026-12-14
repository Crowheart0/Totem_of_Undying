"""模仿学习：专家示范采集、行为克隆（BC）和 DAgger。

示范只存学生能看到的东西（vec、pov、mask）和专家标签。DAgger 第 k 轮以概率 beta
让专家执行、否则让学生执行，但所有状态都用专家打标签，修正学生自己走偏后的分布。
"""

import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from mc_rl.macros import MACRO_INDEX, MACROS, NUM_MACROS
from mc_rl.models import ActorCritic, save_checkpoint, to_tensors
from mc_rl.ppo import Curriculum, parse_seeds
from mc_rl.render import save_replay
from mc_rl.task_env import as_batch
from mc_rl.tasks import TASKS

# 关键技能动作：选模时按宏平均召回率计分，避免被高频 forward / sneak 或单一稀有类绑架。
SKILL_MACROS = (
    "forward_jump", "turn_left", "turn_right", "turn_left_big", "turn_right_big",
    "look_up", "look_down", "attack", "attack_chase", "chop",
    "craft_planks", "craft_stick", "craft_table", "place_table",
    "craft_pickaxe", "craft_sword", "craft_torch", "equip_sword", "equip_pickaxe",
    "equip_meat", "eat", "dig_down", "seal_above", "place_torch",
)
SKILL_MACRO_IDS = frozenset(MACRO_INDEX[name] for name in SKILL_MACROS)
# 视觉瞄准/动作类技能（与高频移动直接竞争，容易被掩码合成类高召回掩盖）
VISUAL_SKILL_MACROS = (
    "chop", "attack", "attack_chase", "turn_left", "turn_right", "look_up", "look_down", "dig_down", "seal_above",
)
VISUAL_SKILL_IDS = frozenset(MACRO_INDEX[name] for name in VISUAL_SKILL_MACROS)
CRAFT_SKILL_MACROS = (
    "craft_planks", "craft_stick", "craft_table", "place_table",
    "craft_pickaxe", "craft_sword", "craft_torch", "equip_sword", "equip_pickaxe",
    "equip_meat", "eat", "place_torch",
)
CRAFT_SKILL_IDS = frozenset(MACRO_INDEX[name] for name in CRAFT_SKILL_MACROS)
TRANSITION_MACROS = (
    "dig_down", "seal_above", "equip_pickaxe", "equip_meat", "eat", "craft_torch",
)
TRANSITION_MACRO_IDS = frozenset(MACRO_INDEX[name] for name in TRANSITION_MACROS)


def survive_align_eligible(vec, labels, tasks=None):
    """返回 bool[N]：哪些子任务帧与 survive_day 行为同源，可安全对齐为 survive_day one-hot。

    - nightfall：全程与 survive_day 逻辑完全一致，100% 可对齐；
    - wood / craft / tools：仅限对应前置阶段（未齐木/工具且非 noop）；
    - hunt：仅限持木剑且 ticks < 9000 的白天狩猎阶段；
    - eat：仅限真实进食动作（equip_meat / eat），严禁把满饱食 sprint_jump 刷饿帧对齐到 survive_day；
    - torch：仅限 craft_torch 与地表采煤帧，严禁把白天 dig_down 或露天 place_torch 对齐到 survive_day；
    - shelter：永不对齐（防止 ticks=0 开局挖坑串味）。
    """
    from mc_rl.features import VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors
    from mc_rl.tasks import TASK_INDEX
    from survive_day.constants import MAX_EPISODE_STEPS

    vec = np.asarray(vec)
    labels = np.asarray(labels)
    if tasks is None:
        tasks = task_of_vectors(vec)
    n = len(labels)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return ok

    inv_base = len(VECTOR_NAMES) + 2
    col = {name: inv_base + i for i, name in enumerate(VECTOR_INVENTORY_ITEMS)}
    noop_id = MACRO_INDEX["noop"]
    not_noop = labels != noop_id

    ticks = vec[:, 11] * float(MAX_EPISODE_STEPS)
    dy = vec[:, 9] * 8.0
    log_cnt = np.expm1(np.maximum(vec[:, col["log"]], 0.0) * 3.0)
    has_planks = vec[:, col["planks"]] > 0.01
    has_table = vec[:, col["crafting_table"]] > 0.01
    has_pick = vec[:, col["wooden_pickaxe"]] > 0.01
    has_sword = vec[:, col["wooden_sword"]] > 0.01
    has_coal = vec[:, col["coal"]] > 0.01
    has_torch = vec[:, col["torch"]] > 0.01

    ok |= (tasks == TASK_INDEX["nightfall"])
    # craft 只需要 6 块板，双工具需要 11 块。不要把提前做台的决策对齐给全天。
    gathering = np.isin(tasks, [TASK_INDEX["wood"], TASK_INDEX["craft"]])
    ok |= gathering & (log_cnt < 2.5) & (~has_planks) & (~has_table) & (~has_pick) & (~has_sword) & not_noop
    ok |= (tasks == TASK_INDEX["tools"]) & ((~has_pick) | (~has_sword)) & not_noop
    ok |= (tasks == TASK_INDEX["hunt"]) & has_sword & (ticks < 9000.0) & not_noop
    eat_ids = (MACRO_INDEX["equip_meat"], MACRO_INDEX["eat"])
    ok |= (tasks == TASK_INDEX["eat"]) & np.isin(labels, eat_ids)
    torch_mine_ids = (MACRO_INDEX["equip_pickaxe"], MACRO_INDEX["chop"])
    dark_underground = (vec[:, 7] < 0.5) & (vec[:, 6] < 0.4)
    ok |= (tasks == TASK_INDEX["torch"]) & (
        (labels == MACRO_INDEX["craft_torch"])
        | ((labels == MACRO_INDEX["place_torch"]) & dark_underground)
        | (np.isin(labels, torch_mine_ids) & has_pick & (~has_coal) & (~has_torch) & (ticks < 10400.0) & (dy > -1.5))
    )
    return ok


def _augment_pov(pov):
    """轻度亮度/对比度抖动（不做水平翻转，以免破坏左右转标签）。

    5D/6D 多帧或序列输入（[B, F, H, W, 3] / [B, T, H, W, 3] / [B, T, F, H, W, 3]）时整段窗口共享同一组
    (scale, shift)，并保持零填充缺帧仍为 0。
    """
    b = pov.shape[0]
    if pov.ndim >= 5:
        shape = (b,) + (1,) * (pov.ndim - 1)
        scale = torch.empty(shape, device=pov.device, dtype=torch.float32).uniform_(0.88, 1.12)
        shift = torch.empty(shape, device=pov.device, dtype=torch.float32).uniform_(-10.0, 10.0)
        present = pov.amax(dim=(-3, -2, -1), keepdim=True) > 0
        aug = (pov.float() * scale + shift).clamp_(0.0, 255.0).to(torch.uint8)
        return torch.where(present, aug, torch.zeros_like(aug))
    scale = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(0.88, 1.12)
    shift = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(-10.0, 10.0)
    return (pov.float() * scale + shift).clamp_(0.0, 255.0).to(torch.uint8)


def _build_prev_links(data, frame_stack):
    """按 (episode_id, decision_index) 构建每条样本的连续历史帧索引链 [N, F]（从旧到新，缺失为 -1）。"""
    n = len(data["labels"])
    fs = max(1, int(frame_stack))
    if fs <= 1:
        return None
    chain = np.full((n, fs), -1, dtype=np.int64)
    chain[:, fs - 1] = np.arange(n, dtype=np.int64)
    if "episode_id" not in data or "decision_index" not in data:
        return chain
    ep = data["episode_id"]
    di = data["decision_index"]
    index_map = {}
    for idx in range(n):
        e = int(ep[idx])
        d = int(di[idx])
        if e >= 0 and d >= 0:
            index_map[(e, d)] = idx
    prev1 = np.full(n, -1, dtype=np.int64)
    for idx in range(n):
        e = int(ep[idx])
        d = int(di[idx])
        if e >= 0 and d > 0:
            p = index_map.get((e, d - 1), -1)
            if p >= 0:
                prev1[idx] = p
    for k in range(fs - 2, -1, -1):
        nxt = chain[:, k + 1]
        valid = nxt >= 0
        if valid.any():
            chain[valid, k] = prev1[nxt[valid]]
    return chain


def _gather_obs(data, mb, frame_stack, chain, device, include_meta=True):
    """按小批量索引动态拼装单帧或多帧观测（与 FrameStacker.push_and_pack 完全同口径）。"""
    from mc_rl.features import FRAME_META_PER_STEP

    fs = max(1, int(frame_stack))
    if fs <= 1 or chain is None:
        return to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device)
    idx_mat = chain[mb]
    valid = idx_mat >= 0
    safe = np.where(valid, idx_mat, 0)
    pov = data["pov"][safe]
    if not valid.all():
        pov[~valid] = 0
    if not include_meta:
        return to_tensors({"vec": data["vec"][mb], "pov": pov, "mask": data["mask"][mb]}, device)
    b = len(mb)
    meta = np.zeros((b, (fs - 1) * FRAME_META_PER_STEP), dtype=np.float32)
    if "tick" in data and "yaw" in data and "pitch" in data:
        ticks = data["tick"][safe].astype(np.float32)
        yaws = data["yaw"][safe].astype(np.float32)
        pitches = data["pitch"][safe].astype(np.float32)
        for pair in range(fs - 1):
            ok = valid[:, pair] & valid[:, pair + 1]
            if ok.any():
                base = pair * FRAME_META_PER_STEP
                meta[ok, base + 0] = np.clip(ticks[ok, pair + 1] - ticks[ok, pair], 0.0, 64.0) / 64.0
                meta[ok, base + 1] = (((yaws[ok, pair + 1] - yaws[ok, pair]) + 180.0) % 360.0 - 180.0) / 180.0
                meta[ok, base + 2] = np.clip(pitches[ok, pair + 1] - pitches[ok, pair], -180.0, 180.0) / 180.0
                meta[ok, base + 3] = 1.0
    vec = np.concatenate([data["vec"][mb], meta], axis=1).astype(np.float32)
    return to_tensors({"vec": vec, "pov": pov, "mask": data["mask"][mb]}, device)


def _gather_seq_obs(data, mb, seq_len, seq_chain, frame_stack, frame_chain, device, include_meta=True):
    """按序列历史链拼装 [B, T, ...] 序列观测（供残差 GRU 训练与评估），返回 (obs_seq, seq_valid)。"""
    idx_mat = seq_chain[mb]  # [B, T]
    b, t = idx_mat.shape
    valid = idx_mat >= 0
    safe_flat = np.where(valid, idx_mat, 0).reshape(-1)
    flat_obs = _gather_obs(data, safe_flat, frame_stack, frame_chain, device, include_meta=include_meta)
    valid_t = torch.as_tensor(valid, dtype=torch.bool, device=device)
    vec_seq = flat_obs["vec"].view(b, t, *flat_obs["vec"].shape[1:])
    pov_seq = flat_obs["pov"].view(b, t, *flat_obs["pov"].shape[1:])
    if not valid.all():
        v_mask = valid_t.view(b, t, *([1] * (vec_seq.ndim - 2)))
        p_mask = valid_t.view(b, t, *([1] * (pov_seq.ndim - 2)))
        vec_seq = torch.where(v_mask, vec_seq, torch.zeros_like(vec_seq))
        pov_seq = torch.where(p_mask, pov_seq, torch.zeros_like(pov_seq))
    mask_last = torch.as_tensor(data["mask"][mb], dtype=torch.bool, device=device)
    return {"vec": vec_seq, "pov": pov_seq, "mask": mask_last}, valid_t


def collect(vec, policy, steps, tasks, seeds, beta=1.0, device="cpu", seed=0, out_path=None,
            run_dir=None, log_fn=print, record_first=True, task_weights=None, save_every=600,
            per_env_tasks=None, only_success=False, filter_student_trb=False, target_episodes=None,
            min_score=None):
    """每个环境跑 steps 个决策步（异步：谁先回来先给谁发动作），返回数据字典和逐局汇总。

    以概率 beta 执行专家动作，否则执行学生动作；标签永远是专家动作。每 save_every 步落盘一次。
    only_success=True 时只保留成功结束的完整局轨迹，过滤中途死亡或失败的示范。
    target_episodes 非空时，达到对应有效局数（only_success 时按成功局计，否则按总完成局计）后提前收尾。
    filter_student_trb=True 时在学生主导步（DAgger 纠偏）中丢弃老师视野外扫描输出的 turn_right_big，
    防止分布外打转标签污染数据集。
    """
    rng = np.random.default_rng(seed)
    from survive_day.constants import EVAL_SEEDS
    if not seeds or set(seeds) & set(EVAL_SEEDS):
        raise ValueError("Demonstration seeds must be disjoint from official evaluation seeds")
    curriculum = Curriculum(tasks, seed=seed, fixed=task_weights or {t: 1.0 for t in tasks})
    n_env = vec.num_envs
    if per_env_tasks is not None and (len(per_env_tasks) != n_env or not set(per_env_tasks) <= set(tasks)):
        raise ValueError("per_env_tasks must assign one allowed task to each worker")
    cur_tasks = list(per_env_tasks) if per_env_tasks is not None else [curriculum.sample() for _ in range(n_env)]
    records = [record_first] * n_env if per_env_tasks is not None else [record_first] + [False] * (n_env - 1)
    # 按洗牌队列无放回抽取世界种子，避免重复采到同一个世界；同时保证验证桶（seed % 20 == 1）优先覆盖。
    held_out = [int(s) for s in seeds if s % 20 == 1]
    training = [int(s) for s in seeds if s % 20 != 1]
    seed_pool = [int(s) for s in dict.fromkeys(seeds)]
    rng.shuffle(seed_pool)
    pool_pos = 0

    def next_unique_seed(exclude=()):
        nonlocal pool_pos
        if not seed_pool:
            return int(rng.choice(seeds))
        for _ in range(len(seed_pool)):
            if pool_pos >= len(seed_pool):
                rng.shuffle(seed_pool)
                pool_pos = 0
            cand = seed_pool[pool_pos]
            pool_pos += 1
            if cand not in exclude or len(seed_pool) <= len(exclude):
                return cand
        return int(seed_pool[0])

    current_seeds = [next_unique_seed() for _ in range(n_env)]
    if n_env >= 2 and held_out and training:
        current_seeds[0], current_seeds[1] = int(rng.choice(training)), int(rng.choice(held_out))
    obs_list, labels = vec.reset(cur_tasks, current_seeds, records)
    obs_list = list(obs_list)
    labels = list(labels)
    raw_aux = getattr(vec, "last_aux", None)
    aux_list = list(raw_aux) if raw_aux is not None else [None] * n_env
    has_aux = any(a is not None for a in aux_list)
    ep_ids = list(range(n_env))
    next_ep_id = n_env
    data = defaultdict(list)
    ep_buf = [defaultdict(list) for _ in range(n_env)]
    episodes = []
    success_episodes = 0
    counts = np.zeros(n_env, dtype=np.int64)
    start = time.time()
    total = 0
    dropped_masked = 0
    next_seeds = {}
    use_gru = policy is not None and getattr(policy, "gru_hidden", 0) > 0
    policy_hx = policy.init_hidden(n_env, device) if use_gru else None

    def act(indices):
        nonlocal dropped_masked
        batch = as_batch([obs_list[i] for i in indices])
        lab = np.array([labels[i] for i in indices])
        use_expert = rng.random(len(indices)) < beta
        if policy is not None and (use_gru or not use_expert.all()):
            with torch.no_grad():
                if use_gru:
                    student, _, _, new_hx = policy.act_with_state(to_tensors(batch, device), hx=policy_hx[:, indices])
                    policy_hx[:, indices] = new_hx
                else:
                    student, _, _ = policy.act(to_tensors(batch, device))
            student = student.cpu().numpy()
        else:
            student = lab
        actions = np.where(use_expert & (lab >= 0), lab, student)
        exec_actions = np.where(actions >= 0, actions, MACRO_INDEX["noop"])
        trb_id = MACRO_INDEX["turn_right_big"]
        from mc_rl.features import vector_size
        base_vec_dim = vector_size()
        for j, i in enumerate(indices):
            if int(lab[j]) < 0:
                dropped_masked += 1
            drop_trb = filter_student_trb and (not bool(use_expert[j])) and int(lab[j]) == trb_id
            if not drop_trb and int(lab[j]) >= 0:
                sink = ep_buf[i] if only_success else data
                # 落盘始终只存最新单帧与基础向量，确保与 frame_stack=1/3 通用且不膨胀磁盘。
                pov_j = batch["pov"][j][-1] if batch["pov"][j].ndim == 4 else batch["pov"][j]
                vec_j = batch["vec"][j][:base_vec_dim] if batch["vec"][j].shape[-1] > base_vec_dim else batch["vec"][j]
                sink["vec"].append(vec_j)
                sink["pov"].append(pov_j)
                sink["mask"].append(batch["mask"][j])
                sink["labels"].append(lab[j])
                sink["groups"].append(current_seeds[i])
                if has_aux:
                    ax = aux_list[i]
                    meta = (ax or {}).get("meta") or {}
                    sink["episode_id"].append(np.int64(ep_ids[i]))
                    sink["decision_index"].append(np.int32(meta.get("decision_index", -1)))
                    sink["tick"].append(np.int32(meta.get("tick", 0)))
                    sink["yaw"].append(np.float32(meta.get("yaw", 0.0)))
                    sink["pitch"].append(np.float32(meta.get("pitch", 0.0)))
                    sink["executed_macro"].append(np.int16(exec_actions[j]))
                    if ax is not None:
                        sink["aux_target"].append(ax["aux_target"])
                        sink["aux_valid"].append(ax["aux_valid"])
                    else:
                        from mc_rl.privileged import AUX_NUM_CLASSES, AUX_NUM_FIELDS
                        sink["aux_target"].append(np.zeros((AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32))
                        sink["aux_valid"].append(np.zeros((AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32))
            if i not in next_seeds:
                next_seeds[i] = next_unique_seed(exclude=current_seeds)
            next_task = per_env_tasks[i] if per_env_tasks is not None else curriculum.sample()
            vec.step_one(i, exec_actions[j], next_task, next_seeds[i],
                         record_first and i < 2 and rng.random() < 0.15)

    def dump():
        if not out_path or not data["labels"]:
            return
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        np.savez_compressed(out_path, **{key: np.stack(value) for key, value in data.items()})
        with open(os.path.splitext(out_path)[0] + "_episodes.jsonl", "w") as handle:
            for ep in episodes:
                handle.write(json.dumps(ep, ensure_ascii=False) + "\n")

    waiting = set(range(n_env))
    act(list(range(n_env)))
    while waiting:
        ready = vec.poll(waiting)
        again = []
        for i, (obs, _reward, done, info, label) in ready:
            waiting.discard(i)
            counts[i] += 1
            total += 1
            obs_list[i], labels[i] = obs, label
            if "next_aux" in info:
                aux_list[i] = info["next_aux"]
            if done:
                if use_gru:
                    policy_hx[:, i] = 0.0
                current_seeds[i] = next_seeds.pop(i, current_seeds[i])
                ep = info.get("episode")
                passed = bool(
                    ep and ep.get("success") and not info.get("crash")
                    and (min_score is None or float(ep.get("score", 0.0)) >= float(min_score))
                )
                if passed:
                    success_episodes += 1
                    if only_success:
                        for key, values in ep_buf[i].items():
                            data[key].extend(values)
                if only_success:
                    ep_buf[i].clear()
                ep_ids[i] = next_ep_id
                next_ep_id += 1
            if done and info.get("episode"):
                ep = info["episode"]
                episodes.append(ep)
                if run_dir and "replay" in info:
                    save_replay(run_dir, f"demo_{len(episodes):04d}_{ep['task']}_{int(ep['score'])}", info["replay"])
                log_fn(f"  局 {len(episodes):4d} {ep['task']:12s} 分 {ep['score']:5.1f} 成功 {ep['success']} "
                       f"存活 {ep['survival_steps']} 死因 {ep['death_cause']}")
            reached_target = (
                target_episodes is not None
                and ((success_episodes if only_success else len(episodes)) >= target_episodes)
            )
            if counts[i] < steps and not reached_target:
                again.append(i)
            if total % 1000 == 0:
                log_fn(f"  采样 {total}/{steps * n_env} 步，{time.time() - start:.0f}s，"
                       f"{total / max(time.time() - start, 1e-6):.1f} 步/s")
            if save_every and total % (save_every * n_env) == 0:
                dump()
        if again:
            act(again)
            waiting.update(again)
    if dropped_masked:
        log_fn(f"  采集过滤掉 {dropped_masked} 条被动作掩码屏蔽的专家标签（不再改标为 noop）")
    out = {key: np.stack(value) for key, value in data.items()} if data["labels"] else {}
    dump()
    return out, episodes


def load_demos(paths, drop_tasks=(), drop_from=(), drop_day_from=(), drop_post_craft_from=(),
               drop_val_from=(), val_period=20, drop_dry_stuck_fj=False):
    """合并示范，支持按文件精准清洗旧策略高空转/旧狩猎段。

    - drop_from：从指定文件中剔除 drop_tasks 任务样本；
    - drop_day_from：从指定文件中剔除干燥白天段（ticks < 10800 且非低氧），保留缺氧脱困与入夜段；
    - drop_post_craft_from：从指定文件中剔除工具完成后的白天旧狩猎/漫游段（仅留采煤/火把/装备等非漫游技能）；
    - drop_val_from：从指定文件中剔除验证桶（groups % val_period == 1），防止旧老师验证集污染选模；
    - drop_dry_stuck_fj：剔除干燥陆地卡墙（low_air=0 且 stuck>=4）下专家反复原地起跳（forward_jump）的退化段。
    """
    from mc_rl.features import (
        LOW_AIR_COL, SHELTER_COL, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, core_vector_size, task_of_vectors, vector_size,
    )
    from mc_rl.macros import NUM_MACROS
    from mc_rl.privileged import AUX_NUM_CLASSES, AUX_NUM_FIELDS
    from mc_rl.tasks import TASK_INDEX
    from survive_day.constants import MAX_EPISODE_STEPS

    drop_idx = [TASK_INDEX[t] for t in drop_tasks]
    drop_from = {os.path.abspath(p) for p in drop_from}
    drop_day_from = {os.path.abspath(p) for p in drop_day_from}
    drop_post_craft_from = {os.path.abspath(p) for p in drop_post_craft_from}
    drop_val_from = {os.path.abspath(p) for p in drop_val_from}
    inv_base = len(VECTOR_NAMES) + 2
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
    surv_ids = (TASK_INDEX["survive_day"], TASK_INDEX["nightfall"])
    post_keep_special = frozenset(MACRO_INDEX[k] for k in (
        "eat", "equip_meat", "equip_sword", "equip_pickaxe",
        "craft_planks", "craft_stick", "craft_table", "place_table",
        "craft_pickaxe", "craft_sword", "craft_torch", "place_torch", "dig_down", "seal_above",
    ))

    parts = defaultdict(list)
    paths = list(dict.fromkeys(os.path.abspath(p) for p in paths))
    grouped = True
    any_aux = False
    any_seq = False
    ep_offset = 0
    for path in paths:
        with np.load(path) as data:
            n_cur = len(data["labels"])
            keep = np.ones(n_cur, dtype=bool)
            vec_raw = data["vec"]
            lbl_raw = data["labels"]
            if drop_idx and path in drop_from:
                keep &= ~np.isin(task_of_vectors(vec_raw), drop_idx)
            if path in drop_day_from and vec_raw.shape[1] > 11:
                ticks = vec_raw[:, 11].astype(np.float64) * float(MAX_EPISODE_STEPS)
                air = vec_raw[:, 3].astype(np.float64) * 300.0
                low_air = (vec_raw[:, LOW_AIR_COL] > 0.5) if vec_raw.shape[1] > LOW_AIR_COL else (air < 292.0 - 1e-2)
                keep &= ~((ticks < 10800.0) & (~low_air))
            if path in drop_post_craft_from and vec_raw.shape[1] > col_sword:
                ticks = vec_raw[:, 11].astype(np.float64) * float(MAX_EPISODE_STEPS)
                air = vec_raw[:, 3].astype(np.float64) * 300.0
                low_air = (vec_raw[:, LOW_AIR_COL] > 0.5) if vec_raw.shape[1] > LOW_AIR_COL else (air < 292.0 - 1e-2)
                tasks_cur = task_of_vectors(vec_raw)
                crafted = (vec_raw[:, col_pick] > 0.01) | (vec_raw[:, col_sword] > 0.01)
                is_sp = np.isin(lbl_raw, list(post_keep_special))
                post_old = np.isin(tasks_cur, surv_ids) & crafted & (ticks < 10800.0) & (~low_air) & (~is_sp)
                keep &= ~post_old
            if path in drop_val_from and "groups" in data:
                keep &= (data["groups"] % val_period) != 1
            if drop_dry_stuck_fj and vec_raw.shape[1] > 15:
                air = vec_raw[:, 3].astype(np.float64) * 300.0
                low_air = (vec_raw[:, LOW_AIR_COL] > 0.5) if vec_raw.shape[1] > LOW_AIR_COL else (air < 292.0 - 1e-2)
                stuck_n = vec_raw[:, 15].astype(np.float64) * 8.0
                keep &= ~((~low_air) & (stuck_n >= 3.5) & (lbl_raw == MACRO_INDEX["forward_jump"]))
            if not keep.any():
                continue
            k_n = int(keep.sum())
            for key in ("vec", "pov", "mask", "labels"):
                parts[key].append(data[key][keep])
            if "groups" in data:
                parts["groups"].append(data["groups"][keep])
            else:
                grouped = False
            if "aux_target" in data and "aux_valid" in data:
                any_aux = True
                parts["aux_target"].append(data["aux_target"][keep].astype(np.float32))
                parts["aux_valid"].append(data["aux_valid"][keep].astype(np.float32))
            else:
                parts["aux_target"].append(np.zeros((k_n, AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32))
                parts["aux_valid"].append(np.zeros((k_n, AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32))
            if "episode_id" in data and "decision_index" in data:
                any_seq = True
                ep_cur = data["episode_id"][keep].astype(np.int64)
                valid_ep = ep_cur >= 0
                shifted = np.where(valid_ep, ep_cur + ep_offset, -1)
                if valid_ep.any():
                    ep_offset = int(shifted[valid_ep].max()) + 1
                parts["episode_id"].append(shifted)
                parts["decision_index"].append(data["decision_index"][keep].astype(np.int32))
                parts["tick"].append(data["tick"][keep].astype(np.int32) if "tick" in data else np.zeros(k_n, np.int32))
                parts["yaw"].append(data["yaw"][keep].astype(np.float32) if "yaw" in data else np.zeros(k_n, np.float32))
                parts["pitch"].append(data["pitch"][keep].astype(np.float32) if "pitch" in data else np.zeros(k_n, np.float32))
                parts["executed_macro"].append(data["executed_macro"][keep].astype(np.int16) if "executed_macro" in data else np.full(k_n, -1, np.int16))
            else:
                # 旧示范未存 episode_id：在过滤前按“同 group + 同 task + 0 < Δtick <= 64”重建严格连续段，
                # 再施加 keep 过滤（被删帧会造成 decision_index 跳号，天然阻止跨断层拼接历史帧）。
                any_seq = True
                ticks_raw = (
                    np.round(vec_raw[:, 11].astype(np.float64) * float(MAX_EPISODE_STEPS)).astype(np.int32)
                    if vec_raw.shape[1] > 11 else np.zeros(n_cur, dtype=np.int32)
                )
                yaw_raw = (
                    np.degrees(np.arctan2(vec_raw[:, 16], vec_raw[:, 17])).astype(np.float32)
                    if vec_raw.shape[1] > 17 else np.zeros(n_cur, dtype=np.float32)
                )
                pitch_raw = (
                    (vec_raw[:, 8] * 90.0).astype(np.float32)
                    if vec_raw.shape[1] > 8 else np.zeros(n_cur, dtype=np.float32)
                )
                tasks_raw = (
                    task_of_vectors(vec_raw)
                    if vec_raw.shape[1] >= core_vector_size() else np.zeros(n_cur, dtype=np.int64)
                )
                groups_raw = data["groups"] if "groups" in data else np.zeros(n_cur, dtype=np.int64)
                dt = np.diff(ticks_raw)
                cont = (groups_raw[1:] == groups_raw[:-1]) & (tasks_raw[1:] == tasks_raw[:-1]) & (dt > 0) & (dt <= 64)
                breaks = np.concatenate([[True], ~cont])
                ep_local = np.cumsum(breaks) - 1
                ep_starts = np.flatnonzero(breaks)
                di_raw = (np.arange(n_cur, dtype=np.int32) - ep_starts[ep_local]).astype(np.int32)
                ep_raw = ep_local.astype(np.int64) + ep_offset
                ep_offset = int(ep_raw[-1]) + 1
                parts["episode_id"].append(ep_raw[keep])
                parts["decision_index"].append(di_raw[keep])
                parts["tick"].append(ticks_raw[keep])
                parts["yaw"].append(yaw_raw[keep])
                parts["pitch"].append(pitch_raw[keep])
                parts["executed_macro"].append(np.full(k_n, -1, dtype=np.int16))

    vec_target = vector_size()
    width = {"vec": max([vec_target] + [a.shape[1] for a in parts["vec"]]),
             "mask": max([NUM_MACROS] + [a.shape[1] for a in parts["mask"]])}
    upgraded_vecs = []
    for a in parts["vec"]:
        orig_w = a.shape[1]
        if orig_w < width["vec"]:
            pad = np.zeros((a.shape[0], width["vec"] - orig_w), dtype=a.dtype)
            out = np.concatenate([a, pad], axis=1)
            if orig_w <= LOW_AIR_COL and orig_w > 3:
                air = out[:, 3].astype(np.float64) * 300.0
                out[:, LOW_AIR_COL] = (air < 292.0 - 1e-2).astype(a.dtype)
            if orig_w <= SHELTER_COL and orig_w > 11:
                ticks = out[:, 11].astype(np.float64) * float(MAX_EPISODE_STEPS)
                sun = out[:, 4].astype(np.float64)
                out[:, SHELTER_COL] = ((ticks >= 10800.0 - 1e-2) | (sun < 0.5)).astype(a.dtype)
            upgraded_vecs.append(out)
        else:
            upgraded_vecs.append(a)
    parts["vec"] = upgraded_vecs
    parts["mask"] = [np.concatenate([a, np.full((a.shape[0], width["mask"] - a.shape[1]), False, dtype=a.dtype)], 1)
                     if a.shape[1] < width["mask"] else a for a in parts["mask"]]
    if not grouped:
        parts.pop("groups", None)
    if not any_aux:
        parts.pop("aux_target", None)
        parts.pop("aux_valid", None)
    if not any_seq:
        for k in ("episode_id", "decision_index", "tick", "yaw", "pitch", "executed_macro"):
            parts.pop(k, None)
    shapes = {a.shape[1:] for a in parts["pov"]}
    if len(shapes) > 1:
        raise ValueError("Demonstrations have different image sizes; train each resolution separately")
    return {key: np.concatenate(value) for key, value in parts.items()}


def _augment_night_inventory(obs, mb_vec, mb_lbl, rng, device):
    """夜间避难因果不变性增强（仅修改输入 vec/mask，不改专家标签）。

    在入夜（shelter_time=1）且真实动作为 dig_down / seal_above / sneak 的样本上，
    随机注入白天残留的未完成合成物（原木/木板/木棍/未放下的工作台/剩余火把等）并同步更新动作掩码，
    让纯贪心策略学会：入夜后避难优先级严格高于一切合成与放置，消除夜间 place_table / craft_planks 死锁。
    """
    from mc_rl.features import VECTOR_HAND_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES

    if obs["vec"].shape[-1] < 69:
        return
    inv_base = len(VECTOR_NAMES) + 2
    hand_base = inv_base + len(VECTOR_INVENTORY_ITEMS)
    col_log = inv_base + VECTOR_INVENTORY_ITEMS.index("log")
    col_planks = inv_base + VECTOR_INVENTORY_ITEMS.index("planks")
    col_stick = inv_base + VECTOR_INVENTORY_ITEMS.index("stick")
    col_table = inv_base + VECTOR_INVENTORY_ITEMS.index("crafting_table")
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
    col_coal = inv_base + VECTOR_INVENTORY_ITEMS.index("coal")
    col_torch = inv_base + VECTOR_INVENTORY_ITEMS.index("torch")
    col_beef = inv_base + VECTOR_INVENTORY_ITEMS.index("beef")
    hand_pick = hand_base + VECTOR_HAND_ITEMS.index("wooden_pickaxe")
    hand_sword = hand_base + VECTOR_HAND_ITEMS.index("wooden_sword")
    hand_meat_cols = [hand_base + VECTOR_HAND_ITEMS.index(k)
                      for k in ("beef", "porkchop", "cooked_beef", "cooked_porkchop")]

    dig_id = MACRO_INDEX["dig_down"]
    seal_id = MACRO_INDEX["seal_above"]
    sneak_id = MACRO_INDEX["sneak"]
    craft_planks_id = MACRO_INDEX["craft_planks"]
    craft_stick_id = MACRO_INDEX["craft_stick"]
    craft_table_id = MACRO_INDEX["craft_table"]
    craft_torch_id = MACRO_INDEX["craft_torch"]
    craft_pick_id = MACRO_INDEX["craft_pickaxe"]
    craft_sword_id = MACRO_INDEX["craft_sword"]
    place_table_id = MACRO_INDEX["place_table"]
    place_torch_id = MACRO_INDEX["place_torch"]
    equip_pick_id = MACRO_INDEX["equip_pickaxe"]
    equip_sword_id = MACRO_INDEX["equip_sword"]
    equip_meat_id = MACRO_INDEX["equip_meat"]

    dry_n = mb_vec[:, 67] < 0.5
    night_sh = dry_n & (mb_vec[:, 68] > 0.5) & ((mb_lbl == dig_id) | (mb_lbl == seal_id) | (mb_lbl == sneak_id))
    aug_craft = night_sh & (rng.random(len(mb_lbl)) < 0.35)
    # 树冠遮挡不变性（仅干燥陆地）：入夜站在树下（sky=0, sealed=0, low_air=0）仍必须 dig_down / seal_above
    aug_canopy = (
        dry_n & (mb_vec[:, 68] > 0.5) & (mb_vec[:, 12] < 0.01) & ((mb_lbl == dig_id) | (mb_lbl == seal_id))
        & (rng.random(len(mb_lbl)) < 0.35)
    )
    # 海拔高度不变性（仅干燥陆地）：无论在山丘（dy=+12）还是低谷（dy=-10），入夜挖井/封顶/潜行语义完全一致
    aug_dy = night_sh & (rng.random(len(mb_lbl)) < 0.35)
    # 夜间涉水优先不变性：即使已入夜（shelter_time=1）且在暗水下（sky=0, light=0, dy<0, 高 no_progress），
    # 缺氧（low_air=1）时仍必须 forward_jump 上浮，严禁在水中 dig_down 或 sneak 溺亡。
    fj_id = MACRO_INDEX["forward_jump"]
    aug_night_water = (mb_vec[:, 67] > 0.5) & (mb_lbl == fj_id) & (rng.random(len(mb_lbl)) < 0.45)
    sealed_sneak = dry_n & (mb_vec[:, 68] > 0.5) & (mb_vec[:, 7] < 0.5) & (mb_vec[:, 12] > 0.01) & (mb_lbl == sneak_id)
    aug_tch = sealed_sneak & (~aug_craft) & (mb_vec[:, col_torch] < 0.01) & (rng.random(len(mb_lbl)) < 0.25)
    # 饱腹满血入夜时即使包里带肉也保持潜行，避免强化 equip_meat 后在夜间误切肉打断潜行
    well_fed = (mb_vec[:, 0] >= 0.95) & (mb_vec[:, 1] >= 0.95)
    not_holding_meat = mb_vec[:, hand_meat_cols].max(axis=1) < 0.5
    aug_meat = (
        sealed_sneak & (~aug_craft) & (~aug_tch) & well_fed & not_holding_meat
        & (mb_vec[:, col_beef] < 0.01) & (rng.random(len(mb_lbl)) < 0.30)
    )
    # 入夜挖井视觉、俯仰角、卡滞与深夜时刻不变性：
    # 无论入夜或深夜（ticks 10800..22500, sun 0..1）正盯着树干/树叶/水岸/夜空，
    # 还是俯仰角在 [-45°, +55°] 或 stuck 满格，只要干燥未封顶（low_air=0, shelter_time=1, sealed=0），
    # dig_down 必须压过一切白天/转头/岸边视觉动作；深夜时刻同步覆盖 seal_above 以确保晚挖井也能封顶。
    aug_dig_scene = (
        dry_n & (mb_vec[:, 68] > 0.5) & (mb_vec[:, 12] < 0.01) & (mb_lbl == dig_id)
        & (rng.random(len(mb_lbl)) < 0.75)
    )
    aug_late_seal = (
        dry_n & (mb_vec[:, 68] > 0.5) & (mb_vec[:, 12] < 0.01) & (mb_lbl == seal_id)
        & (rng.random(len(mb_lbl)) < 0.45)
    )
    has_np_col = obs["vec"].shape[-1] > 70
    aug_night_np = (
        dry_n & (mb_vec[:, 68] > 0.5) & ((mb_lbl == dig_id) | (mb_lbl == sneak_id))
        & (rng.random(len(mb_lbl)) < 0.40)
    ) if has_np_col else np.zeros(len(mb_lbl), dtype=bool)
    aug_water_np = (mb_vec[:, 67] > 0.5) & (rng.random(len(mb_lbl)) < 0.40) if has_np_col else np.zeros(len(mb_lbl), dtype=bool)
    if not (aug_craft.any() or aug_canopy.any() or aug_dy.any() or aug_night_water.any()
            or aug_tch.any() or aug_meat.any() or aug_dig_scene.any() or aug_late_seal.any()
            or aug_night_np.any() or aug_water_np.any()):
        return

    vec_np = obs["vec"].detach().cpu().numpy().copy()
    mask_np = obs["mask"].detach().cpu().numpy().copy()

    def _sample_full_stuck(count):
        """覆盖 vectorize 中 stuck/8 裁剪后的完整 [0, 4] 域，修复白天长震荡后 stuck=4.0 压过入夜挖井的 OOD 死因。"""
        u = rng.random(count)
        vals = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
        mid = (u >= 0.35) & (u < 0.70)
        hi = u >= 0.70
        if mid.any():
            vals[mid] = rng.uniform(1.0, 4.0, size=int(mid.sum())).astype(np.float32)
        if hi.any():
            vals[hi] = 4.0
        return vals

    def _sample_invar_np(count):
        vals = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
        hi = rng.random(count) < 0.65
        if hi.any():
            vals[hi] = rng.uniform(0.58, 1.0, size=int(hi.sum())).astype(np.float32)
        return vals

    if aug_canopy.any():
        vec_np[aug_canopy, 7] = 0.0

    if aug_dy.any():
        d_idxs = np.flatnonzero(aug_dy)
        vec_np[d_idxs, 9] = rng.uniform(-1.5, 2.0, size=len(d_idxs)).astype(np.float32)

    if aug_dig_scene.any():
        ds_idxs = np.flatnonzero(aug_dig_scene)
        p_vals = rng.uniform(-70.0, 88.0, size=len(ds_idxs)).astype(np.float32) / 90.0
        p_vals[rng.random(len(ds_idxs)) < 0.15] = float(85.0 / 90.0)
        vec_np[ds_idxs, 8] = p_vals
        vec_np[ds_idxs, 15] = _sample_full_stuck(len(ds_idxs))
        canopy_ds = rng.random(len(ds_idxs)) < 0.25
        if canopy_ds.any():
            vec_np[ds_idxs[canopy_ds], 7] = 0.0
        if has_np_col:
            np_ds = rng.random(len(ds_idxs)) < 0.60
            if np_ds.any():
                vec_np[ds_idxs[np_ds], 70] = _sample_invar_np(int(np_ds.sum()))
        late_n = rng.random(len(ds_idxs)) < 0.55
        if late_n.any():
            ln_idxs = ds_idxs[late_n]
            vec_np[ln_idxs, 11] = rng.uniform(10800.0, 22500.0, size=len(ln_idxs)).astype(np.float32) / 24000.0
            vec_np[ln_idxs, 4] = rng.uniform(0.0, 1.0, size=len(ln_idxs)).astype(np.float32)
            vec_np[ln_idxs, 6] = rng.uniform(0.0, 1.0, size=len(ln_idxs)).astype(np.float32)
        if "pov" in obs and obs["pov"].shape[0] == len(mb_lbl) and len(mb_lbl) > 0:
            src = rng.integers(0, len(mb_lbl), size=len(ds_idxs))
            pov_clone = obs["pov"].clone()
            pov_clone[torch.as_tensor(ds_idxs, device=device)] = obs["pov"][torch.as_tensor(src, device=device)]
            obs["pov"] = pov_clone

    if aug_late_seal.any():
        ls_idxs = np.flatnonzero(aug_late_seal)
        vec_np[ls_idxs, 11] = rng.uniform(11000.0, 22500.0, size=len(ls_idxs)).astype(np.float32) / 24000.0
        vec_np[ls_idxs, 4] = rng.uniform(0.0, 0.5, size=len(ls_idxs)).astype(np.float32)
        vec_np[ls_idxs, 15] = _sample_full_stuck(len(ls_idxs))
        # 覆盖首次 seal_above 失败后 pitch=-70° 仍应继续重试封顶的情形
        retry_p = rng.random(len(ls_idxs)) < 0.35
        if retry_p.any():
            vec_np[ls_idxs[retry_p], 8] = float(-70.0 / 90.0)
        if has_np_col:
            np_ls = rng.random(len(ls_idxs)) < 0.45
            if np_ls.any():
                vec_np[ls_idxs[np_ls], 70] = _sample_invar_np(int(np_ls.sum()))
        if "pov" in obs and obs["pov"].shape[0] == len(mb_lbl) and len(mb_lbl) > 0:
            sw_s = rng.random(len(ls_idxs)) < 0.35
            if sw_s.any():
                s_idxs = ls_idxs[sw_s]
                src = rng.integers(0, len(mb_lbl), size=len(s_idxs))
                pov_clone = obs["pov"].clone()
                pov_clone[torch.as_tensor(s_idxs, device=device)] = obs["pov"][torch.as_tensor(src, device=device)]
                obs["pov"] = pov_clone

    if aug_night_np.any():
        nn_idxs = np.flatnonzero(aug_night_np)
        vec_np[nn_idxs, 70] = _sample_invar_np(len(nn_idxs))
        st_nn = rng.random(len(nn_idxs)) < 0.30
        if st_nn.any():
            vec_np[nn_idxs[st_nn], 15] = _sample_full_stuck(int(st_nn.sum()))

    if aug_water_np.any():
        wn_idxs = np.flatnonzero(aug_water_np)
        vec_np[wn_idxs, 70] = _sample_invar_np(len(wn_idxs))

    if aug_night_water.any():
        w_idxs = np.flatnonzero(aug_night_water)
        vec_np[w_idxs, 68] = 1.0
        vec_np[w_idxs, 11] = rng.uniform(11000.0, 22500.0, size=len(w_idxs)).astype(np.float32) / 24000.0
        vec_np[w_idxs, 4] = rng.uniform(0.0, 0.35, size=len(w_idxs)).astype(np.float32)
        nw_p = rng.uniform(-70.0, 88.0, size=len(w_idxs)).astype(np.float32) / 90.0
        nw_p[rng.random(len(w_idxs)) < 0.30] = float(85.0 / 90.0)
        vec_np[w_idxs, 8] = nw_p
        dark_w = rng.random(len(w_idxs)) < 0.50
        if dark_w.any():
            dw = w_idxs[dark_w]
            vec_np[dw, 7] = 0.0
            vec_np[dw, 6] = 0.0
            vec_np[dw, 9] = rng.uniform(-1.5, 0.0, size=len(dw)).astype(np.float32)
        if has_np_col:
            vec_np[w_idxs, 70] = _sample_invar_np(len(w_idxs))

    if aug_craft.any():
        idxs = np.flatnonzero(aug_craft)
        # 一半模拟“未合成完的木头/木板/木棍”，一半模拟“背包卡着工作台（含白天俯视 50° 放置失败后入夜）”
        is_tbl = rng.random(len(idxs)) < 0.5
        for k, i in enumerate(idxs):
            near = bool(vec_np[i, 13] > 0.5)
            has_coal = bool(vec_np[i, col_coal] > 0.01)
            if not is_tbl[k]:
                log_n = int(rng.integers(1, 7))
                plk_n = int(rng.integers(0, 13))
                stk_n = int(rng.integers(0, 5))
                vec_np[i, col_log] = float(np.log1p(log_n) / 3.0)
                vec_np[i, col_planks] = float(np.log1p(plk_n) / 3.0)
                vec_np[i, col_stick] = float(np.log1p(stk_n) / 3.0)
                mask_np[i, craft_planks_id] = True
                mask_np[i, craft_stick_id] = plk_n >= 2
                mask_np[i, craft_table_id] = plk_n >= 4
                mask_np[i, craft_pick_id] = near and plk_n >= 3 and stk_n >= 2
                mask_np[i, craft_sword_id] = near and plk_n >= 2 and stk_n >= 1
                mask_np[i, craft_torch_id] = has_coal and stk_n >= 1
            else:
                plk_n = int(rng.integers(0, 9))
                stk_n = int(rng.integers(0, 5))
                vec_np[i, col_table] = float(np.log1p(1.0) / 3.0)
                vec_np[i, col_planks] = float(np.log1p(plk_n) / 3.0)
                vec_np[i, col_stick] = float(np.log1p(stk_n) / 3.0)
                mask_np[i, place_table_id] = True
                mask_np[i, craft_stick_id] = plk_n >= 2
                mask_np[i, craft_table_id] = plk_n >= 4
                mask_np[i, craft_pick_id] = near and plk_n >= 3 and stk_n >= 2
                mask_np[i, craft_sword_id] = near and plk_n >= 2 and stk_n >= 1
                mask_np[i, craft_torch_id] = has_coal and stk_n >= 1
                # 白天原地放置工作台失败会把俯仰角停在 50°，入夜首铲 dig_down 也必须照常接管
                if mb_lbl[i] == dig_id and vec_np[i, 7] > 0.5 and rng.random() < 0.35:
                    vec_np[i, 8] = float(50.0 / 90.0)
            # 当手头未拿工具时，以 70% 概率将工具置 0，模拟白天尚未做出剑/镐就入夜的情形
            if vec_np[i, hand_sword] < 0.5 and vec_np[i, hand_pick] < 0.5 and rng.random() < 0.7:
                vec_np[i, col_sword] = 0.0
                vec_np[i, col_pick] = 0.0
                mask_np[i, equip_sword_id] = False
                mask_np[i, equip_pick_id] = False

    if aug_tch.any():
        # 模拟“已插过 1 根火把、place_torch 把俯仰角压到 +60° 且 torches_placed=1 后包里仍剩 3 根火把”：
        # MineRL 密闭井内 light_level 恒为 0，真实可观测自终止信号是 torches_placed(列71) 与 pitch(+60°)。
        t_idxs = np.flatnonzero(aug_tch)
        vec_np[t_idxs, 8] = float(60.0 / 90.0)
        vec_np[t_idxs, col_torch] = float(np.log1p(3.0) / 3.0)
        if vec_np.shape[1] > 71:
            vec_np[t_idxs, 71] = 0.5
        mask_np[t_idxs, place_torch_id] = True
        add_coal = rng.random(len(t_idxs)) < 0.5
        if add_coal.any():
            c_idxs = t_idxs[add_coal]
            vec_np[c_idxs, col_coal] = float(np.log1p(1.0) / 3.0)
            vec_np[c_idxs, col_stick] = float(np.log1p(2.0) / 3.0)
            mask_np[c_idxs, craft_torch_id] = True

    if aug_meat.any():
        m_idxs = np.flatnonzero(aug_meat)
        vec_np[m_idxs, col_beef] = float(np.log1p(2.0) / 3.0)
        mask_np[m_idxs, equip_meat_id] = True

    obs["vec"] = torch.as_tensor(vec_np, dtype=obs["vec"].dtype, device=device)
    obs["mask"] = torch.as_tensor(mask_np, dtype=obs["mask"].dtype, device=device)


def _augment_wood_tools(vec, mask, labels, rng):
    """只改训练批次。让两木继续采集，三木触发合成，在同一台旁补齐两把工具。"""
    from mc_rl.features import LOW_AIR_COL, SHELTER_COL, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors
    from mc_rl.tasks import TASK_INDEX

    inv = len(VECTOR_NAMES) + 2
    col = {name: inv + i for i, name in enumerate(VECTOR_INVENTORY_ITEMS)}
    log, planks, stick, table, pick, sword = (col[k] for k in (
        "log", "planks", "stick", "crafting_table", "wooden_pickaxe", "wooden_sword"))
    dual = np.isin(task_of_vectors(vec), [TASK_INDEX[t] for t in ("tools", "survive_day", "nightfall")])
    day = dual & (vec[:, LOW_AIR_COL] < .5) & (vec[:, SHELTER_COL] < .5)
    # 仍在搜树或砍树时，将部分空手帧改为库存已有两木，保留真实视觉动作。
    gather = day & (vec[:, 13] < .5) & (vec[:, [log, planks, stick, table, pick, sword]].max(1) < .01)
    gather &= np.isin(labels, [MACRO_INDEX[k] for k in (
        "forward", "forward_jump", "turn_left", "turn_right", "look_up", "look_down", "chop")])
    two = gather & (rng.random(len(labels)) < .18)
    vec[two, log] = np.log1p(2.) / 3
    mask[two, MACRO_INDEX["craft_planks"]] = True

    # 保留充足的“先镐后剑”第二步样本，否则把原有做剑标签全部改为做镐会漏掉做剑。
    cp, cs, eq = (MACRO_INDEX[k] for k in ("craft_pickaxe", "craft_sword", "equip_sword"))
    ready = day & (vec[:, 13] > .5) & (vec[:, pick] < .01) & mask[:, cp].astype(bool)
    first = ready & (labels == cs) & (vec[:, sword] < .01)
    p = np.rint(np.expm1(vec[:, planks] * 3))
    s = np.rint(np.expm1(vec[:, stick] * 3))
    after = first & (p >= 5) & (s >= 3) & (rng.random(len(labels)) < .5)
    vec[after, pick] = np.log1p(1.) / 3
    vec[after, planks] = np.log1p(p[after] - 3) / 3
    vec[after, stick] = np.log1p(s[after] - 2) / 3
    mask[after, MACRO_INDEX["equip_pickaxe"]] = True
    mask[after, MACRO_INDEX["craft_table"]] = p[after] >= 7
    mask[after, cp] = (p[after] >= 6) & (s[after] >= 4)
    labels[(first & ~after) | (ready & (labels == eq))] = cp


def _augment_scarce_skills(obs, labels_np, rng, device, aux_target=None, aux_valid=None,
                           return_modified=False, enable_no_progress_aug=True, wood_tools=False,
                           recovery_mask=None):
    """基于专家精确规则的稀缺技能反事实增强（仅用于训练小批次）。

    1. 饥饿进食链（equip_meat -> eat）：仅依赖 food/life/肉类背包与主手，与像素无关；
       在少量干燥白天与封顶夜间潜行帧上注入 food<=15 + 肉类，精确重标为 equip_meat / eat，
       同时在白天满饱腹（food>=19.5）帧上注入带肉负例，确保满饱腹绝不误切肉。
    2. 暗穴一次性插火把（place_torch）：在刚封顶（sky=0, sealed>=1, pitch<-27°, torches_placed=0）
       的潜行帧上注入火把并重标为 place_torch；配合 _augment_night_inventory 的已插火把
       （pitch=+60° 且 torches_placed=1）潜行反事实样本，形成可靠自终止闭环；
       同时注入 place_torch 连续失败重试（torch_fails=1/2/3）与白天露天火把负例，防止白天露天浪费火把。
    3. return_modified=True 时额外返回 bool[B] 标记哪些样本标签被反事实改写，供训练端中和预增强 class_w 过度放大。
    """
    from mc_rl.features import (
        TORCH_FAILS_COL, TORCH_PLACED_COL, VECTOR_HAND_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors,
    )
    from mc_rl.tasks import TASK_INDEX

    lbl_in = np.asarray(labels_np, dtype=np.int64)
    if obs["vec"].shape[-1] < 69:
        return (lbl_in, np.zeros(len(lbl_in), dtype=bool)) if return_modified else labels_np
    inv_base = len(VECTOR_NAMES) + 2
    hand_base = inv_base + len(VECTOR_INVENTORY_ITEMS)
    n_hand = len(VECTOR_HAND_ITEMS)
    col_planks = inv_base + VECTOR_INVENTORY_ITEMS.index("planks")
    col_stick = inv_base + VECTOR_INVENTORY_ITEMS.index("stick")
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
    col_table = inv_base + VECTOR_INVENTORY_ITEMS.index("crafting_table")
    col_torch = inv_base + VECTOR_INVENTORY_ITEMS.index("torch")
    meat_specs = tuple(
        (inv_base + VECTOR_INVENTORY_ITEMS.index(k), hand_base + VECTOR_HAND_ITEMS.index(k))
        for k in ("beef", "porkchop", "cooked_beef")
    )
    col_beef = meat_specs[0][0]
    hand_air = hand_base + VECTOR_HAND_ITEMS.index("air")
    hand_sword = hand_base + VECTOR_HAND_ITEMS.index("wooden_sword")
    hand_other = hand_base + VECTOR_HAND_ITEMS.index("other")
    hand_meat_cols = [hand_base + VECTOR_HAND_ITEMS.index(k)
                      for k in ("beef", "porkchop", "cooked_beef", "cooked_porkchop")]

    sneak_id = MACRO_INDEX["sneak"]
    equip_meat_id = MACRO_INDEX["equip_meat"]
    eat_id = MACRO_INDEX["eat"]
    place_torch_id = MACRO_INDEX["place_torch"]
    place_table_id = MACRO_INDEX["place_table"]
    craft_pick_id = MACRO_INDEX["craft_pickaxe"]
    craft_sword_id = MACRO_INDEX["craft_sword"]
    back_id = MACRO_INDEX["back"]
    trb_id = MACRO_INDEX["turn_right_big"]
    fj_id = MACRO_INDEX["forward_jump"]
    equip_sword_id = MACRO_INDEX["equip_sword"]
    equip_pick_id = MACRO_INDEX["equip_pickaxe"]
    protect_ids = (
        MACRO_INDEX["dig_down"], MACRO_INDEX["seal_above"],
        MACRO_INDEX["place_table"], MACRO_INDEX["craft_table"],
        craft_pick_id, craft_sword_id,
    )
    np_protect_ids = protect_ids + (
        MACRO_INDEX["craft_planks"], MACRO_INDEX["craft_stick"], MACRO_INDEX["craft_torch"],
        MACRO_INDEX["place_torch"], equip_sword_id, equip_pick_id, equip_meat_id, eat_id,
    )
    deadlock_prone_ids = (
        MACRO_INDEX["chop"], MACRO_INDEX["turn_left"], MACRO_INDEX["turn_right"],
        MACRO_INDEX["turn_left_big"], trb_id, MACRO_INDEX["look_up"], MACRO_INDEX["look_down"],
    )

    vec_np = obs["vec"].detach().cpu().numpy().copy()
    mask_np = obs["mask"].detach().cpu().numpy().copy()
    lbl_out = lbl_in.copy()
    n = len(lbl_out)
    modified = np.zeros(n, dtype=bool)
    if wood_tools:
        _augment_wood_tools(vec_np, mask_np, lbl_out, rng)

    dry = vec_np[:, 67] < 0.5
    day_ok = dry & (vec_np[:, 68] < 0.5) & (~np.isin(lbl_out, protect_ids))
    # 刚封顶完成（seal_above 后 pitch=-70° 且尚未放过火把 torches_placed=0）：触发暗穴一次性 place_torch；
    # place_torch 成功后 torches_placed>=1 且 pitch=+60°，由 _augment_night_inventory 锚定回 sneak，形成物理自终止闭环。
    not_lit_yet = (vec_np[:, TORCH_PLACED_COL] < 0.25) if vec_np.shape[1] > TORCH_PLACED_COL else np.ones(n, dtype=bool)
    sealed_just_roofed = (
        dry & (vec_np[:, 68] > 0.5) & (vec_np[:, 7] < 0.5) & (vec_np[:, 12] > 0.01)
        & (vec_np[:, 8] < -0.3) & not_lit_yet & (vec_np[:, col_torch] < 0.01) & (lbl_out == sneak_id)
    )
    aug_eat = (day_ok | sealed_just_roofed) & (rng.random(n) < 0.015)
    aug_dark_pt = sealed_just_roofed & (~aug_eat) & (rng.random(n) < 0.05)

    tasks = task_of_vectors(vec_np)
    not_holding_meat = vec_np[:, hand_meat_cols].max(axis=1) < 0.5
    neg_day_meat = (
        day_ok & (~aug_eat) & (tasks != TASK_INDEX["eat"]) & (vec_np[:, 1] >= 0.90) & not_holding_meat
        & (vec_np[:, col_beef] < 0.01) & (rng.random(n) < 0.12)
    )
    neg_day_torch = (
        day_ok & (~aug_eat) & (tasks == TASK_INDEX["survive_day"])
        & (vec_np[:, 7] > 0.5) & (vec_np[:, col_torch] < 0.01) & (rng.random(n) < 0.015)
    )
    aug_place_retry = np.zeros(n, dtype=bool)
    if vec_np.shape[1] > 69:
        aug_place_retry = (
            dry & (vec_np[:, 68] < 0.5) & (vec_np[:, col_table] > 0.01)
            & (lbl_out == place_table_id) & (rng.random(n) < 0.45)
        )
    aug_torch_retry = np.zeros(n, dtype=bool)
    if vec_np.shape[1] > TORCH_FAILS_COL:
        aug_torch_retry = (
            dry & (vec_np[:, col_torch] > 0.01) & (lbl_out == place_torch_id)
            & (~aug_dark_pt) & (rng.random(n) < 0.45)
        )
    aug_pick_priority = (
        dry & (vec_np[:, 68] < 0.5) & (lbl_in == craft_pick_id) & (rng.random(n) < 0.70)
    )
    aug_np_pos = np.zeros(n, dtype=bool)
    aug_np_low = np.zeros(n, dtype=bool)
    if enable_no_progress_aug and vec_np.shape[1] > 70:
        day_np_ok = (
            dry & (vec_np[:, 68] < 0.5) & (~np.isin(lbl_out, np_protect_ids))
            & (~aug_eat) & (~aug_place_retry) & (~aug_torch_retry) & (~aug_pick_priority)
        )
        if aux_target is not None and aux_valid is not None and len(aux_target) == n:
            # 准星正命中动物时保留正常出剑节奏，不打断近距连击
            ray_ani = (aux_valid[:, 1, 1] > 0.5) & (aux_target[:, 1, 1] > 0.5)
            day_np_ok &= ~ray_ani
        prone = np.isin(lbl_out, deadlock_prone_ids)
        u_np = rng.random(n)
        # 保持轻量比例（对死锁高发动作适度破僵，对正常前进更克制），并加强低无进展对比锚点以稳住正常白天 day_trb
        pos_p = np.where(prone, 0.030, 0.015)
        low_p = np.where(prone, 0.100, 0.060)
        aug_np_pos = day_np_ok & (u_np < pos_p)
        if wood_tools:
            stalled = (vec_np[:, 70] >= .82) & np.isin(lbl_out, [MACRO_INDEX["chop"], MACRO_INDEX["forward"]])
            aug_np_pos |= day_np_ok & stalled
        aug_np_low = day_np_ok & (u_np >= pos_p) & (u_np < pos_p + low_p)
        aug_np_low &= ~aug_np_pos
        if recovery_mask is not None:
            recovery_mask[:] = aug_np_pos
    if not (aug_eat.any() or aug_dark_pt.any() or neg_day_meat.any() or neg_day_torch.any()
            or wood_tools or aug_place_retry.any() or aug_torch_retry.any() or aug_pick_priority.any()
            or aug_np_pos.any() or aug_np_low.any()):
        return (lbl_out, modified) if return_modified else labels_np

    if aug_eat.any():
        idxs = np.flatnonzero(aug_eat)
        do_eat = rng.random(len(idxs)) < 0.5
        for k, i in enumerate(idxs):
            col_m, hand_m = meat_specs[int(rng.integers(0, len(meat_specs)))]
            cnt = int(rng.integers(1, 5))
            hi_food = 19.2 if tasks[i] == TASK_INDEX["eat"] else 15.0
            vec_np[i, 1] = float(rng.uniform(4.0, hi_food) / 20.0)
            vec_np[i, 2] = 0.0
            vec_np[i, col_m] = float(np.log1p(cnt) / 3.0)
            if do_eat[k]:
                vec_np[i, hand_base:hand_base + n_hand] = 0.0
                vec_np[i, hand_m] = 1.0
                mask_np[i, equip_meat_id] = False
                mask_np[i, eat_id] = True
                mask_np[i, equip_sword_id] = bool(vec_np[i, col_sword] > 0.01)
                mask_np[i, equip_pick_id] = bool(vec_np[i, col_pick] > 0.01)
                lbl_out[i] = eat_id
            else:
                if vec_np[i, hand_meat_cols].max() >= 0.5:
                    vec_np[i, hand_base:hand_base + n_hand] = 0.0
                    vec_np[i, hand_air] = 1.0
                    mask_np[i, equip_sword_id] = bool(vec_np[i, col_sword] > 0.01)
                    mask_np[i, equip_pick_id] = bool(vec_np[i, col_pick] > 0.01)
                mask_np[i, equip_meat_id] = True
                mask_np[i, eat_id] = False
                lbl_out[i] = equip_meat_id
            modified[i] = True

    if aug_dark_pt.any():
        p_idxs = np.flatnonzero(aug_dark_pt)
        counts_t = rng.integers(1, 5, size=len(p_idxs))
        vec_np[p_idxs, col_torch] = (np.log1p(counts_t) / 3.0).astype(np.float32)
        if vec_np.shape[1] > TORCH_PLACED_COL:
            vec_np[p_idxs, TORCH_PLACED_COL] = 0.0
        mask_np[p_idxs, place_torch_id] = True
        lbl_out[p_idxs] = place_torch_id
        modified[p_idxs] = True

    if neg_day_meat.any():
        nm_idxs = np.flatnonzero(neg_day_meat)
        for i in nm_idxs:
            col_m, _ = meat_specs[int(rng.integers(0, len(meat_specs)))]
            vec_np[i, col_m] = float(np.log1p(int(rng.integers(1, 5))) / 3.0)
            mask_np[i, equip_meat_id] = True

    if neg_day_torch.any():
        nt_idxs = np.flatnonzero(neg_day_torch)
        vec_np[nt_idxs, col_torch] = float(np.log1p(4.0) / 3.0)
        mask_np[nt_idxs, place_torch_id] = True

    if aug_place_retry.any():
        # 放工作台连续失败因果增强：place_fails=1 保持重放，=2 后退换位，=3 右大转换朝向（消除贪心原地死锁）
        pr_idxs = np.flatnonzero(aug_place_retry)
        modes = rng.integers(0, 3, size=len(pr_idxs))
        for m, i in zip(modes, pr_idxs):
            if m == 0:
                vec_np[i, 69] = 1.0 / 3.0
            elif m == 1:
                vec_np[i, 69] = 2.0 / 3.0
                blocked = vec_np[i, 15] >= 0.25 or (vec_np.shape[1] > 70 and vec_np[i, 70] > 0.5)
                retry_id = trb_id if blocked else back_id
                mask_np[i, retry_id] = True
                lbl_out[i] = retry_id
                modified[i] = True
            else:
                vec_np[i, 69] = 1.0
                mask_np[i, trb_id] = True
                lbl_out[i] = trb_id
                modified[i] = True

    if aug_torch_retry.any():
        # 放火把连续失败因果增强：torch_fails=1 保持重放，=2 后退换位，=3 右大转换朝向
        tr_idxs = np.flatnonzero(aug_torch_retry)
        modes = rng.integers(0, 3, size=len(tr_idxs))
        for m, i in zip(modes, tr_idxs):
            if m == 0:
                vec_np[i, TORCH_FAILS_COL] = 1.0 / 3.0
            elif m == 1:
                vec_np[i, TORCH_FAILS_COL] = 2.0 / 3.0
                mask_np[i, back_id] = True
                lbl_out[i] = back_id
                modified[i] = True
            else:
                vec_np[i, TORCH_FAILS_COL] = 1.0
                mask_np[i, trb_id] = True
                lbl_out[i] = trb_id
                modified[i] = True

    if aug_pick_priority.any():
        # 双工具顺序不变性增强：放完工作台（pitch=50°, hand=other）及“先合木剑后仍缺木镐”场景下，
        # 只要材料够（planks>=3, stick>=2, near_table=1, pickaxe=0），craft_pickaxe 必须压过重复 craft_sword 与 equip_sword。
        pp_idxs = np.flatnonzero(aug_pick_priority)
        modes = rng.integers(0, 3, size=len(pp_idxs))
        for m, i in zip(modes, pp_idxs):
            if rng.random() < 0.65:
                vec_np[i, 8] = float(50.0 / 90.0)
            else:
                vec_np[i, 8] = float(rng.uniform(-10.0, 55.0) / 90.0)
            vec_np[i, 13] = 1.0
            vec_np[i, col_pick] = 0.0
            vec_np[i, hand_base:hand_base + n_hand] = 0.0
            mask_np[i, craft_pick_id] = True
            mask_np[i, craft_sword_id] = True
            mask_np[i, equip_pick_id] = False
            if m == 0:
                vec_np[i, col_sword] = 0.0
                vec_np[i, col_planks] = float(np.log1p(int(rng.integers(5, 9))) / 3.0)
                vec_np[i, col_stick] = float(np.log1p(int(rng.integers(3, 5))) / 3.0)
                vec_np[i, hand_other if rng.random() < 0.7 else hand_air] = 1.0
                mask_np[i, equip_sword_id] = False
            elif m == 1:
                vec_np[i, col_sword] = float(np.log1p(1.0) / 3.0)
                vec_np[i, col_planks] = float(np.log1p(int(rng.integers(3, 7))) / 3.0)
                vec_np[i, col_stick] = float(np.log1p(int(rng.integers(2, 5))) / 3.0)
                vec_np[i, hand_other if rng.random() < 0.7 else hand_air] = 1.0
                mask_np[i, equip_sword_id] = True
            else:
                vec_np[i, col_sword] = float(np.log1p(1.0) / 3.0)
                vec_np[i, col_planks] = float(np.log1p(int(rng.integers(3, 6))) / 3.0)
                vec_np[i, col_stick] = float(np.log1p(int(rng.integers(2, 4))) / 3.0)
                vec_np[i, hand_sword] = 1.0
                mask_np[i, equip_sword_id] = False

    if aug_np_low.any():
        # 低无进展对比锚点（0..5 拍 -> [0.00, 0.40]）：保持原视觉动作不变，防止 2–4 拍正常砍树/攻击被提前打断
        lo_idxs = np.flatnonzero(aug_np_low)
        vec_np[lo_idxs, 70] = rng.uniform(0.0, 0.40, size=len(lo_idxs)).astype(np.float32)

    if aug_np_pos.any():
        # 白天无进展安全脱困增强（单调双区）：仅教 turn_right_big 顺时针换向 60°（绝不盲目 forward_jump 跳洞/跳崖）；
        # 同步混合 stuck=0（空挥 chop 死锁）与 stuck=0.5..4（左右摇头死锁）。
        np_idxs = np.flatnonzero(aug_np_pos)
        hi_st = rng.random(len(np_idxs)) < 0.5
        for k, i in enumerate(np_idxs):
            if hi_st[k]:
                vec_np[i, 15] = float(rng.uniform(0.5, 4.0))
            vec_np[i, 70] = float(rng.uniform(0.82, 0.98))
            mask_np[i, trb_id] = True
            lbl_out[i] = trb_id
            modified[i] = True

    obs["vec"] = torch.as_tensor(vec_np, dtype=obs["vec"].dtype, device=device)
    obs["mask"] = torch.as_tensor(mask_np, dtype=obs["mask"].dtype, device=device)
    return (lbl_out, modified) if return_modified else lbl_out


def _compute_aux_loss(aux_logits, aux_target, aux_valid):
    """计算训练期辅助视觉损失：visible BCE + ray_hit BCE + rel_yaw SmoothL1 + rel_pitch SmoothL1。"""
    pred = aux_logits.view(-1, aux_target.shape[1], aux_target.shape[2])
    total = torch.zeros((), device=pred.device, dtype=pred.dtype)
    weights = (0.10, 0.10, 0.05, 0.05)
    for col, w in enumerate(weights):
        m = aux_valid[:, :, col] > 0.5
        if not m.any():
            continue
        p = pred[:, :, col][m]
        t = aux_target[:, :, col][m]
        if col < 2:
            total = total + w * F.binary_cross_entropy_with_logits(p, t)
        else:
            total = total + w * F.smooth_l1_loss(p, t)
    return total


RARE_VAL_MACROS = ("attack", "attack_chase", "equip_meat", "eat", "craft_torch", "place_torch")


def train_bc(data, model=None, arch="cnn", epochs=20, batch_size=256, lr=3e-4, device="cuda",
             balance=0.5, log_fn=print, val_frac=0.05, seed=0, weight_decay=1e-4,
             augment=True, sneak_cap=0.15, stuck_dropout=0.0, trb_cap=None,
             chop_boost=1.0, attack_boost=1.0, trb_weight=1.0, craft_planks_weight=1.0,
             focus_vis_select=False, align_survive_onehot=0.0,
             post_craft_trb_frac=None, post_craft_wander_frac=None, transition_upsample=1,
             aux_coef=0.0, hunt_engage_upsample=1, coord_conv=False, frame_stack=1,
             frame_stack_meta=True, gru_hidden=0, seq_len=8, ensure_rare_val=False,
             no_progress_aug=True, wood_tools=False):
    """带类别重加权的交叉熵。balance=0 不加权，1 完全按类别频率倒数加权。

    训练侧加入 AdamW 权重衰减、余弦退火、轻度亮度/对比度增强、冗余 sneak/漫游降采样、
    稀缺关键转场与狩猎交战上采样、训练期辅助视觉检测头、多帧动态堆叠（可选关闭 Δyaw 元数据）、
    残差 GRU 序列训练、反事实增强样本权重中和、稀缺技能分层验证保障及条件化 survive_day one-hot 对齐。
    """
    from mc_rl.features import (
        EXTRA_NAMES, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, core_vector_size,
        stacked_vector_size, task_of_vectors, vector_size,
    )
    from mc_rl.privileged import AUX_NUM_CLASSES, AUX_NUM_FIELDS
    from mc_rl.tasks import EXTENSION_TASKS, TASK_INDEX
    from survive_day.constants import MAX_EPISODE_STEPS

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = data["labels"] >= 0
    keep &= data["labels"] < NUM_MACROS
    keep &= data["mask"][np.arange(len(keep)), data["labels"].clip(0, NUM_MACROS - 1)]
    if not keep.all():
        data = {key: value[keep] for key, value in data.items()}
    n = len(data["labels"])
    if n < 2 or epochs < 1 or not 0 < val_frac < 1:
        raise ValueError("BC needs at least two valid samples, positive epochs and 0 < val_frac < 1")
    eff_fs = max(1, int(getattr(model, "frame_stack", frame_stack) if model is not None else frame_stack))
    eff_meta = bool(getattr(model, "frame_stack_meta", frame_stack_meta) if model is not None else frame_stack_meta)
    eff_gru = max(0, int(getattr(model, "gru_hidden", gru_hidden) if model is not None else gru_hidden))
    eff_seq = max(2, int(seq_len)) if eff_gru > 0 else 1
    if model is None:
        model = ActorCritic(stacked_vector_size(eff_fs, len(TASKS), include_meta=eff_meta), NUM_MACROS, arch=arch,
                            frame_stack=eff_fs, coord_conv=coord_conv,
                            frame_stack_meta=eff_meta, gru_hidden=eff_gru)
    model = model.to(device)
    if data["pov"].shape[1] != data["pov"].shape[2]:
        raise ValueError("Expected square POV images")
    model.pov_size = int(data["pov"].shape[1])
    prev_chain = _build_prev_links(data, eff_fs)
    seq_chain = _build_prev_links(data, eff_seq) if eff_gru > 0 else None
    # 验证集按连续块划分：相邻帧几乎一样，逐帧随机划分会让验证准确率虚高、选不出真正最好的轮次。
    # 块按固定编号取（每 1/val_frac 块取 1 块）：DAgger 每轮把新数据接在后面，旧数据的验证块保持不变，
    # 热启动的模型不会在“上一轮训练过的验证集”上自我评估。
    block = 256 if n >= 256 * 20 else max(1, n // 20)
    starts = np.arange(0, n, block)
    period = max(2, int(round(1.0 / max(val_frac, 1e-3))))
    is_val = (np.arange(len(starts)) % period) == period // 2
    if not is_val.any():
        is_val[0] = True
    val_idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[is_val]])
    train_idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[~is_val]]) \
        if (~is_val).any() else val_idx.copy()
    split = "legacy_contiguous_blocks"
    if "groups" in data:
        # 同一世界种子的所有轨迹固定落在一侧；DAgger 追加数据也不改变旧种子的归属。
        is_val = (data["groups"] % period) == 1
        if not is_val.any() or is_val.all():
            raise ValueError(f"Need train and held-out seeds: use seeds with both seed % {period} == 1 and != 1")
        if ensure_rare_val:
            # 稀缺技能验证兜底：若某稀缺动作在验证桶里为 0，而在训练集里分布在 >=2 个独立世界种子中，
            # 将样本最少的一个世界种子整体划入验证桶，既保持严格世界种子隔离又消除选模盲区。
            groups_arr = data["groups"]
            labels_arr = data["labels"]
            promoted = []
            for m_name in RARE_VAL_MACROS:
                mid = MACRO_INDEX[m_name]
                if np.any(is_val & (labels_arr == mid)):
                    continue
                tr_skill = (~is_val) & (labels_arr == mid)
                cand_groups = np.unique(groups_arr[tr_skill])
                if len(cand_groups) >= 2:
                    # 选总样本数最少的种子迁入验证集，尽量少减少训练样本
                    sizes = [(int((groups_arr == g).sum()), int(g)) for g in cand_groups]
                    sizes.sort()
                    pick_g = sizes[0][1]
                    if int((~is_val & (groups_arr != pick_g)).sum()) > 0:
                        is_val = is_val | (groups_arr == pick_g)
                        promoted.append((m_name, pick_g))
            if promoted:
                log_fn(f"  稀缺技能验证兜底迁移世界种子：{promoted}")
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        split = "world_seed_stratified" if ensure_rare_val else "world_seed"

    # 仅在训练集上按阶段清洗工具完成后的白天冗余漫游/大转；验证集 100% 保持原样。
    if (post_craft_trb_frac is not None or post_craft_wander_frac is not None) and data["vec"].shape[1] >= 69:
        inv_base = len(VECTOR_NAMES) + 2
        col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
        col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
        tr_vec = data["vec"][train_idx]
        tr_lbl = data["labels"][train_idx]
        tr_tasks = task_of_vectors(tr_vec)
        surv_ids = (TASK_INDEX["survive_day"], TASK_INDEX["nightfall"])
        ticks = tr_vec[:, 11] * float(MAX_EPISODE_STEPS)
        crafted = (tr_vec[:, col_pick] > 0.01) | (tr_vec[:, col_sword] > 0.01)
        low_air = tr_vec[:, 67] > 0.5
        keep_special = frozenset(MACRO_INDEX[k] for k in (
            "attack", "attack_chase", "chop", "eat", "equip_meat", "equip_sword", "equip_pickaxe",
            "craft_planks", "craft_stick", "craft_table", "place_table",
            "craft_pickaxe", "craft_sword", "craft_torch", "place_torch", "dig_down", "seal_above",
        ))
        is_special = np.isin(tr_lbl, list(keep_special))
        post_day = np.isin(tr_tasks, surv_ids) & crafted & (ticks < 10800.0) & (~low_air) & (~is_special)
        is_trb = tr_lbl == MACRO_INDEX["turn_right_big"]
        keep_tr = np.ones(len(train_idx), dtype=bool)
        if post_craft_trb_frac is not None and 0.0 <= post_craft_trb_frac < 1.0:
            sub = np.flatnonzero(post_day & is_trb)
            if len(sub) > 0:
                keep_tr[sub] = False
                k_keep = int(round(len(sub) * post_craft_trb_frac))
                if k_keep > 0:
                    keep_tr[rng.choice(sub, size=k_keep, replace=False)] = True
        if post_craft_wander_frac is not None and 0.0 <= post_craft_wander_frac < 1.0:
            sub = np.flatnonzero(post_day & (~is_trb))
            if len(sub) > 0:
                keep_tr[sub] = False
                k_keep = int(round(len(sub) * post_craft_wander_frac))
                if k_keep > 0:
                    keep_tr[rng.choice(sub, size=k_keep, replace=False)] = True
        train_idx = train_idx[keep_tr]

    # 仅在训练集上限制封顶后大量重复的 sneak 与扫描 turn_right_big 占比；验证集保持原样。
    for macro_name, cap in (("sneak", sneak_cap), ("turn_right_big", trb_cap)):
        if cap is not None and 0.0 < cap < 1.0:
            is_target = data["labels"][train_idx] == MACRO_INDEX[macro_name]
            other_idx = train_idx[~is_target]
            target_idx = train_idx[is_target]
            if len(other_idx) >= 16:
                max_keep = max(1, int(round(len(other_idx) * cap / (1.0 - cap))))
                if len(target_idx) > max_keep:
                    target_idx = rng.choice(target_idx, size=max_keep, replace=False)
                    train_idx = np.concatenate([other_idx, target_idx])

    # 仅在训练集上对稀缺关键转场动作（挖井、封顶、进食、合成链及暗穴插火把等）适度上采样。
    if transition_upsample and int(transition_upsample) > 1:
        tr_lbl = data["labels"][train_idx]
        tr_vec = data["vec"][train_idx]
        is_trans = np.isin(tr_lbl, list(TRANSITION_MACRO_IDS))
        if tr_vec.shape[1] > 7:
            is_trans |= (tr_lbl == MACRO_INDEX["place_torch"]) & (tr_vec[:, 7] < 0.5) & (tr_vec[:, 6] < 0.4)
        # 强化 3 原木起手合成链（log>=3 或已有木板续合）而不放大 log=1/2 假阳性
        inv_b = len(VECTOR_NAMES) + 2
        if tr_vec.shape[1] > inv_b + VECTOR_INVENTORY_ITEMS.index("planks"):
            c_log = inv_b + VECTOR_INVENTORY_ITEMS.index("log")
            c_plk = inv_b + VECTOR_INVENTORY_ITEMS.index("planks")
            log_n = np.expm1(np.maximum(tr_vec[:, c_log], 0.0) * 3.0)
            plk_n = np.expm1(np.maximum(tr_vec[:, c_plk], 0.0) * 3.0)
            is_trans |= (tr_lbl == MACRO_INDEX["craft_planks"]) & ((log_n >= 2.5) | (plk_n >= 3.5))
            is_trans |= np.isin(tr_lbl, [MACRO_INDEX["craft_table"], MACRO_INDEX["place_table"],
                                         MACRO_INDEX["craft_pickaxe"], MACRO_INDEX["craft_sword"]])
        trans_idx = train_idx[is_trans]
        if len(trans_idx) > 0:
            extra = np.tile(trans_idx, int(transition_upsample) - 1)
            train_idx = np.concatenate([train_idx, extra])

    # 仅在训练集上对“视野内有可视动物/掉落肉”或实际出剑攻击的交战帧精准上采样（不放大无动物漫游帧）。
    if hunt_engage_upsample and int(hunt_engage_upsample) > 1:
        tr_lbl = data["labels"][train_idx]
        engage = (tr_lbl == MACRO_INDEX["attack"]) | (tr_lbl == MACRO_INDEX["attack_chase"])
        if "aux_target" in data and "aux_valid" in data:
            at = data["aux_target"][train_idx]
            av = data["aux_valid"][train_idx]
            engage |= ((av[:, 1, 0] > 0.5) & (at[:, 1, 0] > 0.5)) | ((av[:, 2, 0] > 0.5) & (at[:, 2, 0] > 0.5))
        eng_idx = train_idx[engage]
        if len(eng_idx) > 0:
            train_idx = np.concatenate([train_idx, np.tile(eng_idx, int(hunt_engage_upsample) - 1)])

    counts = np.bincount(data["labels"][train_idx], minlength=NUM_MACROS).astype(np.float64)
    freq = counts / max(counts.sum(), 1)
    weights = np.where(counts > 0, (1.0 / np.maximum(freq, 1e-6)) ** balance, 0.0)
    if chop_boost != 1.0 and counts[MACRO_INDEX["chop"]] > 0:
        weights[MACRO_INDEX["chop"]] *= float(chop_boost)
    if attack_boost != 1.0:
        for atk_name in ("attack", "attack_chase"):
            if counts[MACRO_INDEX[atk_name]] > 0:
                weights[MACRO_INDEX[atk_name]] *= float(attack_boost)
    if trb_weight != 1.0:
        for bt_name in ("turn_right_big", "turn_left_big"):
            if counts[MACRO_INDEX[bt_name]] > 0:
                weights[MACRO_INDEX[bt_name]] *= float(trb_weight)
    if craft_planks_weight != 1.0 and counts[MACRO_INDEX["craft_planks"]] > 0:
        weights[MACRO_INDEX["craft_planks"]] *= float(craft_planks_weight)
    weights = weights / max((weights * freq).sum(), 1e-8)
    class_w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    survive_id = TASK_INDEX["survive_day"]
    hunt_id = TASK_INDEX["hunt"]
    n_core, n_ext = len(TASKS), len(EXTENSION_TASKS)
    core_w = core_vector_size()
    ext_start = core_w + len(EXTRA_NAMES)
    inv_base = len(VECTOR_NAMES) + 2
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    equip_pick_id = MACRO_INDEX["equip_pickaxe"]
    data_tasks = task_of_vectors(data["vec"]) if align_survive_onehot > 0.0 else None
    align_eligible = survive_align_eligible(data["vec"], data["labels"], tasks=data_tasks) if align_survive_onehot > 0.0 else None

    use_aux = (
        float(aux_coef) > 0.0
        and model.pov is not None
        and "aux_target" in data
        and "aux_valid" in data
        and float(data["aux_valid"].sum()) > 0.0
    )
    aux_head = torch.nn.Linear(model.hidden, AUX_NUM_CLASSES * AUX_NUM_FIELDS).to(device) if use_aux else None
    params = list(model.parameters()) + (list(aux_head.parameters()) if aux_head is not None else [])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    history = []
    best_key, best_state = (-1.0, float("-inf")), None
    for epoch in range(epochs):
        model.train()
        if aux_head is not None:
            aux_head.train()
        rng.shuffle(train_idx)
        losses = []
        for start in range(0, len(train_idx), batch_size):
            mb = train_idx[start:start + batch_size]
            seq_valid = None
            if eff_gru > 0 and seq_chain is not None:
                obs, seq_valid = _gather_seq_obs(
                    data, mb, eff_seq, seq_chain, eff_fs, prev_chain, device, include_meta=eff_meta
                )
            else:
                obs = _gather_obs(data, mb, eff_fs, prev_chain, device, include_meta=eff_meta)
            is_seq = obs["vec"].ndim == 3
            if augment and model.pov is not None:
                obs["pov"] = _augment_pov(obs["pov"])
            # 序列模式下将向量/掩码增强作用于当前决策拍（最后一拍 t=-1）
            step_obs = (
                {"vec": obs["vec"][:, -1], "pov": obs["pov"][:, -1], "mask": obs["mask"]}
                if is_seq else obs
            )
            if align_survive_onehot > 0.0 and align_eligible is not None:
                eligible = align_eligible[mb]
                if eligible.any():
                    remap = eligible & (rng.random(len(mb)) < align_survive_onehot)
                    if remap.any():
                        step_obs["vec"] = step_obs["vec"].clone()
                        r_idx = torch.as_tensor(np.flatnonzero(remap), device=device)
                        step_obs["vec"][r_idx, core_w - n_core:core_w] = 0.0
                        if step_obs["vec"].shape[-1] >= ext_start + n_ext and n_ext:
                            step_obs["vec"][r_idx, ext_start:ext_start + n_ext] = 0.0
                        step_obs["vec"][r_idx, core_w - n_core + survive_id] = 1.0
                        # 因果一致性修正：hunt 子任务只做木剑不做木镐；重标为 survive_day 时
                        # 同步补齐 wooden_pickaxe=1，避免 survive_day 学会“有剑后跳过木镐”。
                        hunt_remap = remap & (data_tasks[mb] == hunt_id)
                        if hunt_remap.any():
                            h_idx = torch.as_tensor(np.flatnonzero(hunt_remap), device=device)
                            step_obs["vec"][h_idx, col_pick] = float(np.log1p(1.0) / 3.0)
                            step_obs["mask"] = step_obs["mask"].clone()
                            step_obs["mask"][h_idx, equip_pick_id] = True
            mb_labels = data["labels"][mb]
            modified_aug = np.zeros(len(mb), dtype=bool)
            recovery = np.zeros(len(mb), dtype=bool)
            if augment and step_obs["vec"].shape[-1] >= 69:
                _augment_night_inventory(step_obs, data["vec"][mb], mb_labels, rng, device)
                mb_labels, modified_aug = _augment_scarce_skills(
                    step_obs, mb_labels, rng, device,
                    aux_target=data["aux_target"][mb] if use_aux else None,
                    aux_valid=data["aux_valid"][mb] if use_aux else None,
                    return_modified=True,
                    enable_no_progress_aug=no_progress_aug,
                    wood_tools=wood_tools, recovery_mask=recovery,
                )
            if stuck_dropout > 0.0 and step_obs["vec"].shape[-1] > 15:
                drop = torch.rand(step_obs["vec"].shape[0], device=device) < stuck_dropout
                step_obs["vec"] = step_obs["vec"].clone()
                step_obs["vec"][drop, 15] = 0.0
            if is_seq:
                obs["vec"] = obs["vec"].clone()
                obs["vec"][:, -1] = step_obs["vec"]
                obs["pov"] = obs["pov"].clone()
                obs["pov"][:, -1] = step_obs["pov"]
                obs["mask"] = step_obs["mask"]
            labels = torch.as_tensor(mb_labels, device=device)
            # 一般反事实标签权重上限为 1。破僵样本独立于普通大转的降权。
            sample_w = None
            if modified_aug.any():
                sample_w = class_w[labels].clone()
                mod_t = torch.as_tensor(modified_aug, device=device)
                sample_w[mod_t] = torch.minimum(sample_w[mod_t], torch.ones_like(sample_w[mod_t]))
                if wood_tools:
                    sample_w[torch.as_tensor(recovery, device=device)] = 1.0
            mb_aux_t = torch.as_tensor(data["aux_target"][mb], dtype=torch.float32, device=device) if use_aux else None
            mb_aux_v = torch.as_tensor(data["aux_valid"][mb], dtype=torch.float32, device=device) if use_aux else None
            losses.append(bc_step(model, optimizer, obs, labels, class_w,
                                  aux_head=aux_head, aux_target=mb_aux_t, aux_valid=mb_aux_v, aux_coef=aux_coef,
                                  sample_w=sample_w, seq_valid=seq_valid))
        scheduler.step()
        acc = evaluate_bc(model, data, val_idx, device, aux_head=aux_head, frame_stack=eff_fs,
                          prev_chain=prev_chain, frame_stack_meta=eff_meta,
                          seq_len=eff_seq, seq_chain=seq_chain)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "split": split,
                        "train_samples": len(train_idx), "val_samples": len(val_idx), **acc})
        aux_str = ""
        if "val_aux_vis_acc" in acc:
            aux_str = (f" | aux_vis {acc['val_aux_vis_acc']:.3f} aux_ray {acc['val_aux_ray_acc']:.3f} "
                       f"yaw_mae {acc['val_aux_yaw_deg']:.1f}°")
        log_fn(f"  BC epoch {epoch + 1:3d} loss {np.mean(losses):.3f} val_loss {acc['val_loss']:.3f} "
               f"val_acc {acc['val_acc']:.3f} skill_acc {acc['val_skill_acc']:.3f} "
               f"vis_acc {acc['val_vis_skill_acc']:.3f} rare_acc {acc['val_rare_acc']:.3f}{aux_str}")
        # 总体准确率与关键技能宏平均召回率共同选模，并列时取更低的验证交叉熵
        if focus_vis_select:
            score = 0.35 * acc["val_acc"] + 0.35 * acc["val_skill_acc"] + 0.30 * acc["val_vis_skill_acc"]
        else:
            score = 0.4 * acc["val_acc"] + 0.6 * acc["val_skill_acc"]
        key = (round(score, 6), -acc["val_loss"])
        if key > best_key:
            best_key = key
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history[-1]["best"] = True
    if best_state is not None:
        model.load_state_dict(best_state)
        best = max((h for h in history if h.get("best")), key=lambda h: h["epoch"])
        diag = diagnose_bc_policy(model, data, val_idx, device, frame_stack=eff_fs, prev_chain=prev_chain,
                                  frame_stack_meta=eff_meta, seq_len=eff_seq, seq_chain=seq_chain)
        best["diag"] = diag
        probes = diag.get("skill_probes") or {}
        probe_str = (f" | probe eat {probes.get('eat_chain', 0.0)*100:.0f}% "
                     f"torch {probes.get('torch_chain', 0.0)*100:.0f}% "
                     f"fed_guard {probes.get('well_fed_guard', 0.0)*100:.0f}%") if probes else ""
        log_fn(f"  BC 选用第 {best['epoch']} 轮（val_acc {best['val_acc']:.3f} "
               f"skill_acc {best['val_skill_acc']:.3f} vis_acc {best['val_vis_skill_acc']:.3f} "
               f"rare_acc {best['val_rare_acc']:.3f} | day_ent {diag['day_ent']:.2f} "
               f"night_ent {diag['night_ent']:.2f} day_trb {diag['day_trb_pred']*100:.1f}% "
               f"surv_trb {diag.get('survive_day_trb_pred', 0.0)*100:.1f}%{probe_str}）")
    return model, history


def bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=1.0,
            aux_head=None, aux_target=None, aux_valid=None, aux_coef=0.0,
            sample_w=None, seq_valid=None):
    """行为克隆的一步：带类别/样本权重的交叉熵（可选叠加训练期辅助视觉损失与 GRU 序列前向），梯度裁剪，返回损失值。"""
    optimizer.zero_grad()
    is_seq = obs["vec"].ndim == 3
    need_aux = aux_head is not None and aux_target is not None and aux_valid is not None and float(aux_coef) > 0.0
    if is_seq:
        logits, _, pov_feat, _ = model.forward_seq(obs, seq_valid=seq_valid, return_pov=True)
    elif need_aux:
        logits, _, pov_feat = model.forward_with_pov(obs)
    else:
        logits, _ = model(obs)
        pov_feat = None
    if sample_w is not None:
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        loss = (per_sample * sample_w).sum() / sample_w.sum().clamp_min(1e-8)
    else:
        loss = F.cross_entropy(logits, labels, weight=class_w)
    if need_aux:
        if pov_feat is not None:
            loss = loss + float(aux_coef) * _compute_aux_loss(aux_head(pov_feat), aux_target, aux_valid)
        params = list(model.parameters()) + list(aux_head.parameters())
    else:
        params = list(model.parameters())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate_bc(model, data, idx, device, batch_size=1024, aux_head=None, frame_stack=None, prev_chain=None,
                frame_stack_meta=None, seq_len=8, seq_chain=None):
    model.eval()
    if aux_head is not None:
        aux_head.eval()
    fs = max(1, int(getattr(model, "frame_stack", 1) if frame_stack is None else frame_stack))
    include_meta = bool(getattr(model, "frame_stack_meta", True) if frame_stack_meta is None else frame_stack_meta)
    use_gru = getattr(model, "gru_hidden", 0) > 0
    if fs > 1 and prev_chain is None:
        prev_chain = _build_prev_links(data, fs)
    if use_gru and seq_chain is None:
        seq_chain = _build_prev_links(data, max(2, int(seq_len)))
    preds = []
    aux_preds = []
    loss_sum = 0.0
    eval_aux = aux_head is not None and "aux_target" in data and "aux_valid" in data
    for start in range(0, len(idx), batch_size):
        mb = idx[start:start + batch_size]
        target = torch.as_tensor(data["labels"][mb], device=device)
        if use_gru and seq_chain is not None:
            obs, seq_valid = _gather_seq_obs(data, mb, max(2, int(seq_len)), seq_chain, fs, prev_chain, device,
                                             include_meta=include_meta)
            logits, _, pov_feat, _ = model.forward_seq(obs, seq_valid=seq_valid, return_pov=True)
            if eval_aux and pov_feat is not None:
                aux_preds.append(aux_head(pov_feat).view(-1, data["aux_target"].shape[1], data["aux_target"].shape[2]).cpu().numpy())
        else:
            obs = _gather_obs(data, mb, fs, prev_chain, device, include_meta=include_meta)
            if eval_aux:
                logits, _, pov_feat = model.forward_with_pov(obs)
                if pov_feat is not None:
                    aux_preds.append(aux_head(pov_feat).view(-1, data["aux_target"].shape[1], data["aux_target"].shape[2]).cpu().numpy())
            else:
                logits, _ = model(obs)
        loss_sum += float(F.cross_entropy(logits, target, reduction="sum").item())
        preds.append(logits.argmax(-1).cpu().numpy())
    model.train()
    if aux_head is not None:
        aux_head.train()
    pred = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
    labels = data["labels"][idx]
    counts = np.bincount(data["labels"], minlength=NUM_MACROS)
    rare = counts[labels] < 0.02 * len(data["labels"])
    per_class = {}
    skill_recalls = []
    vis_skill_recalls = []
    craft_skill_recalls = []
    for cls in np.unique(labels):
        sel = labels == cls
        recall = float((pred[sel] == cls).mean())
        per_class[MACROS[cls]] = recall
        if int(cls) in SKILL_MACRO_IDS:
            skill_recalls.append(recall)
        if int(cls) in VISUAL_SKILL_IDS:
            vis_skill_recalls.append(recall)
        if int(cls) in CRAFT_SKILL_IDS:
            craft_skill_recalls.append(recall)
    macro_acc = float(np.mean(list(per_class.values()))) if per_class else 0.0
    skill_acc = float(np.mean(skill_recalls)) if skill_recalls else macro_acc
    vis_skill_acc = float(np.mean(vis_skill_recalls)) if vis_skill_recalls else skill_acc
    craft_skill_acc = float(np.mean(craft_skill_recalls)) if craft_skill_recalls else skill_acc
    out = {
        "val_acc": float((pred == labels).mean()) if len(labels) else 0.0,
        "val_rare_acc": float((pred[rare] == labels[rare]).mean()) if rare.any() else 1.0,
        "val_macro_acc": macro_acc,
        "val_skill_acc": skill_acc,
        "val_vis_skill_acc": vis_skill_acc,
        "val_craft_skill_acc": craft_skill_acc,
        "val_loss": float(loss_sum / max(len(labels), 1)),
        "per_class": per_class,
    }
    if eval_aux and aux_preds:
        ap = np.concatenate(aux_preds, axis=0)
        at = data["aux_target"][idx]
        av = data["aux_valid"][idx]
        vm = av[:, :, 0] > 0.5
        rm = av[:, :, 1] > 0.5
        ym = av[:, :, 2] > 0.5
        pm = av[:, :, 3] > 0.5
        if vm.any():
            out["val_aux_vis_acc"] = float(((ap[:, :, 0][vm] > 0.0) == (at[:, :, 0][vm] > 0.5)).mean())
        if rm.any():
            out["val_aux_ray_acc"] = float(((ap[:, :, 1][rm] > 0.0) == (at[:, :, 1][rm] > 0.5)).mean())
        if ym.any():
            out["val_aux_yaw_deg"] = float(np.abs(ap[:, :, 2][ym] - at[:, :, 2][ym]).mean() * 180.0)
        if pm.any():
            out["val_aux_pitch_deg"] = float(np.abs(ap[:, :, 3][pm] - at[:, :, 3][pm]).mean() * 90.0)
    return out


@torch.no_grad()
def probe_bc_skills(model, device):
    """确定性反事实技能探针：即使真实世界验证桶缺少进食/火把样本，也能量化检验模型是否掌握关键触发与自终止规则。"""
    from mc_rl.features import EpisodeMemory, frame_meta_size, snapshot, vectorize
    from mc_rl.macros import action_mask
    from mc_rl.tasks import TASK_INDEX
    from survive_day.constants import INVENTORY_ITEMS

    was_training = model.training
    model.eval()
    base = {
        "alive": 1.0, "life": 20.0, "food": 20.0, "saturation": 0.0, "air": 300.0, "xp": 0.0,
        "sun": 1.0, "sky_light": 1.0, "light": 15.0, "sky": 1.0,
        "x": 0.5, "y": 64.0, "z": 0.5, "pitch": 0.0, "yaw": 0.0, "rain": 0.0,
        "hand": "wooden_sword", "dy": 0.0, "dist": 4.0, "ticks": 4000.0, "sealed": 0.0,
        "table_near": 0.0, "damage_recent": 0.0, "stuck": 0.0, "place_fails": 0.0, "no_progress": 0.0,
        "torches_placed": 0.0, "torch_fails": 0.0, "table_offset": None, "furnace_offset": None,
        "furnace_near": 0.0, "home_rel": 0.0,
    }
    for item in INVENTORY_ITEMS:
        base[item] = 0.0
    base.update(meat=0.0, raw_meat=0.0, cooked=0.0, wooden_sword=1.0, wooden_pickaxe=1.0, dirt=4.0)

    cases = [
        # (group, state_override, task_name, predicate(pred_name))
        ("eat_chain", dict(base, food=10.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="wooden_sword"),
         "survive_day", lambda a: a == "equip_meat"),
        ("eat_chain", dict(base, food=10.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="beef"),
         "survive_day", lambda a: a == "eat"),
        ("eat_chain", dict(base, ticks=13000.0, sun=0.0, sky=0.0, light=0.0, sealed=1.0, pitch=-70.0,
                           food=10.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="wooden_sword"),
         "survive_day", lambda a: a == "equip_meat"),
        ("eat_chain", dict(base, ticks=13000.0, sun=0.0, sky=0.0, light=0.0, sealed=1.0, pitch=-70.0,
                           food=10.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="beef"),
         "survive_day", lambda a: a == "eat"),
        ("well_fed_guard", dict(base, food=20.0, life=20.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="wooden_sword"),
         "survive_day", lambda a: a not in ("equip_meat", "eat")),
        ("well_fed_guard", dict(base, ticks=13000.0, sun=0.0, sky=0.0, light=0.0, sealed=1.0, pitch=60.0,
                                food=20.0, life=20.0, beef=2.0, meat=2.0, raw_meat=2.0, hand="wooden_sword"),
         "survive_day", lambda a: a not in ("equip_meat", "eat")),
        ("torch_chain", dict(base, ticks=6000.0, coal=1.0, stick=2.0, torch=0.0),
         "survive_day", lambda a: a == "craft_torch"),
        ("torch_chain", dict(base, ticks=12500.0, sun=0.0, sky=0.0, light=0.0, sealed=1.0, pitch=-70.0,
                             torch=4.0, torches_placed=0.0),
         "survive_day", lambda a: a == "place_torch"),
        ("torch_stop", dict(base, ticks=12500.0, sun=0.0, sky=0.0, light=0.0, sealed=1.0, pitch=60.0,
                            torch=3.0, torches_placed=1.0),
         "survive_day", lambda a: a == "sneak"),
    ]
    fs = max(1, int(getattr(model, "frame_stack", 1)))
    include_meta = bool(getattr(model, "frame_stack_meta", True))
    extra_meta = frame_meta_size(fs, include_meta=include_meta)
    pov_sz = int(getattr(model, "pov_size", 64))
    vecs, masks = [], []
    for _, st, tname, _ in cases:
        v = vectorize(st, TASK_INDEX[tname])
        if extra_meta > 0:
            v = np.concatenate([v, np.zeros(extra_meta, dtype=np.float32)])
        vecs.append(v)
        masks.append(action_mask(st))
    vec_arr = np.stack(vecs).astype(np.float32)
    mask_arr = np.stack(masks).astype(bool)
    if fs > 1:
        pov_arr = np.full((len(cases), fs, pov_sz, pov_sz, 3), 90, dtype=np.uint8)
    else:
        pov_arr = np.full((len(cases), pov_sz, pov_sz, 3), 90, dtype=np.uint8)
    logits, _ = model(to_tensors({"vec": vec_arr, "pov": pov_arr, "mask": mask_arr}, device))
    preds = [MACROS[int(i)] for i in logits.argmax(-1).cpu().numpy()]
    by_group = defaultdict(list)
    for (grp, _, _, check), p in zip(cases, preds):
        by_group[grp].append(float(check(p)))
    if was_training:
        model.train()
    out = {k: round(float(np.mean(v)), 4) for k, v in by_group.items()}
    out["overall"] = round(float(np.mean([x for vs in by_group.values() for x in vs])), 4)
    return out


@torch.no_grad()
def diagnose_bc_policy(model, data, idx, device, batch_size=1024, frame_stack=None, prev_chain=None,
                       frame_stack_meta=None, seq_len=8, seq_chain=None):
    """输出验证集白天/夜晚熵、白天 argmax 动作占比与反事实技能探针，监控 turn_right_big 坍缩与稀缺技能触发。"""
    from mc_rl.features import core_vector_size, task_of_vectors
    from mc_rl.tasks import TASK_INDEX
    from survive_day.constants import MAX_EPISODE_STEPS

    model.eval()
    fs = max(1, int(getattr(model, "frame_stack", 1) if frame_stack is None else frame_stack))
    include_meta = bool(getattr(model, "frame_stack_meta", True) if frame_stack_meta is None else frame_stack_meta)
    use_gru = getattr(model, "gru_hidden", 0) > 0
    if fs > 1 and prev_chain is None:
        prev_chain = _build_prev_links(data, fs)
    if use_gru and seq_chain is None:
        seq_chain = _build_prev_links(data, max(2, int(seq_len)))
    preds, ents = [], []
    for start in range(0, len(idx), batch_size):
        mb = idx[start:start + batch_size]
        if use_gru and seq_chain is not None:
            obs, seq_valid = _gather_seq_obs(data, mb, max(2, int(seq_len)), seq_chain, fs, prev_chain, device,
                                             include_meta=include_meta)
            logits, _, _ = model.forward_seq(obs, seq_valid=seq_valid, return_pov=False)
        else:
            obs = _gather_obs(data, mb, fs, prev_chain, device, include_meta=include_meta)
            logits, _ = model(obs)
        probs = torch.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)
        preds.append(logits.argmax(-1).cpu().numpy())
        ents.append(ent.cpu().numpy())
    probes = probe_bc_skills(model, device)
    model.train()
    pred = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
    ent = np.concatenate(ents) if ents else np.zeros(0, dtype=np.float32)
    vec = data["vec"][idx]
    ticks = vec[:, 11] * float(MAX_EPISODE_STEPS) if vec.shape[1] > 11 else np.zeros(len(idx))
    low_air = (vec[:, 67] > 0.5) if vec.shape[1] > 67 else np.zeros(len(idx), dtype=bool)
    day = (ticks < 10800.0) & (~low_air)
    night = ticks >= 10800.0
    day_ent = float(ent[day].mean()) if day.any() else 0.0
    night_ent = float(ent[night].mean()) if night.any() else 0.0
    trb_id = MACRO_INDEX["turn_right_big"]
    day_trb = float((pred[day] == trb_id).mean()) if day.any() else 0.0
    surv_trb = 0.0
    if day.any() and vec.shape[1] >= core_vector_size():
        t_val = task_of_vectors(vec)
        s_day = day & (t_val == TASK_INDEX["survive_day"])
        if s_day.any():
            surv_trb = float((pred[s_day] == trb_id).mean())
    top5 = []
    if day.any():
        cnt = np.bincount(pred[day], minlength=NUM_MACROS)
        total = max(int(day.sum()), 1)
        top5 = [[MACROS[i], round(float(cnt[i] / total), 4)] for i in np.argsort(-cnt)[:5] if cnt[i] > 0]
    return {
        "day_ent": round(day_ent, 4),
        "night_ent": round(night_ent, 4),
        "day_trb_pred": round(day_trb, 4),
        "survive_day_trb_pred": round(surv_trb, 4),
        "day_top5": top5,
        "skill_probes": probes,
    }


def run_dagger(vec, model, rounds, steps, tasks, seeds, run_dir, device="cuda", epochs=10,
               beta0=1.0, beta_decay=0.5, demo_paths=(), log_fn=print, task_weights=None, lr=3e-4,
               balance=0.4, stuck_dropout=0.0, trb_cap=None, chop_boost=1.0, attack_boost=1.0,
               trb_weight=1.0, craft_planks_weight=1.0, filter_student_trb=False, focus_vis_select=False,
               align_survive_onehot=0.0, only_success=False, post_craft_trb_frac=None,
               post_craft_wander_frac=None, transition_upsample=1, aux_coef=0.0,
               hunt_engage_upsample=1, drop_dry_stuck_fj=False, seq_len=8, ensure_rare_val=False):
    """第 0 轮按 beta0 执行专家混合采样，之后 beta 每轮乘 beta_decay。数据集累积。"""
    os.makedirs(run_dir, exist_ok=True)
    paths = list(demo_paths)
    beta = beta0
    history = []
    for k in range(rounds):
        path = os.path.join(run_dir, f"dagger_{k:02d}.npz")
        log_fn(f"DAgger 第 {k} 轮：beta={beta:.2f}，每环境 {steps} 步")
        _, episodes = collect(vec, model, steps, tasks, seeds, beta=beta,
                              device=device, seed=k, out_path=path, run_dir=run_dir, log_fn=log_fn,
                              task_weights=task_weights, only_success=only_success,
                              filter_student_trb=filter_student_trb)
        if os.path.exists(path):
            paths.append(path)
        data = load_demos(paths, drop_dry_stuck_fj=drop_dry_stuck_fj)
        model, bc_hist = train_bc(data, model=model, epochs=epochs, device=device, log_fn=log_fn,
                                  lr=lr, balance=balance, stuck_dropout=stuck_dropout,
                                  trb_cap=trb_cap, chop_boost=chop_boost, attack_boost=attack_boost,
                                  trb_weight=trb_weight, craft_planks_weight=craft_planks_weight,
                                  focus_vis_select=focus_vis_select,
                                  align_survive_onehot=align_survive_onehot,
                                  post_craft_trb_frac=post_craft_trb_frac,
                                  post_craft_wander_frac=post_craft_wander_frac,
                                  transition_upsample=transition_upsample,
                                  aux_coef=aux_coef, hunt_engage_upsample=hunt_engage_upsample,
                                  seq_len=seq_len, ensure_rare_val=ensure_rare_val)
        summary = summarize_episodes(episodes)
        history.append({"round": k, "beta": beta, "samples": int(len(data["labels"])), "episodes": summary,
                        "bc": next((h for h in reversed(bc_hist) if h.get("best")), bc_hist[-1])})
        with open(os.path.join(run_dir, "dagger_history.json"), "w") as handle:
            json.dump(history, handle, indent=2, ensure_ascii=False)
        save_checkpoint(os.path.join(run_dir, "bc.pt"), model,
                        {"dagger_round": k, "bc": history[-1]["bc"],
                         "cfg": {"pov_size": model.pov_size}})
        beta *= beta_decay
    return model, history


def summarize_episodes(episodes):
    out = defaultdict(lambda: {"n": 0, "score": 0.0, "success": 0.0, "survival": 0.0})
    for ep in episodes:
        row = out[ep["task"]]
        row["n"] += 1
        row["score"] += ep["score"]
        row["success"] += float(ep["success"])
        row["survival"] += ep["survival_steps"]
    for row in out.values():
        for key in ("score", "success", "survival"):
            row[key] /= max(row["n"], 1)
    return dict(out)
