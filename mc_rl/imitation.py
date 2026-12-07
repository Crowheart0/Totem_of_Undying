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
    "look_up", "look_down", "attack", "chop",
    "craft_planks", "craft_stick", "craft_table", "place_table",
    "craft_pickaxe", "craft_sword", "craft_torch", "equip_sword", "equip_pickaxe",
    "equip_meat", "eat", "dig_down", "seal_above", "place_torch",
)
SKILL_MACRO_IDS = frozenset(MACRO_INDEX[name] for name in SKILL_MACROS)
# 视觉瞄准/动作类技能（与高频移动直接竞争，容易被掩码合成类高召回掩盖）
VISUAL_SKILL_MACROS = (
    "chop", "attack", "turn_left", "turn_right", "look_up", "look_down", "dig_down", "seal_above",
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
    ok |= (tasks == TASK_INDEX["wood"]) & (log_cnt < 2.5) & (~has_planks) & (~has_table) & (~has_pick) & (~has_sword) & not_noop
    ok |= (tasks == TASK_INDEX["craft"]) & (~has_pick) & (~has_sword) & not_noop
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
    """轻度亮度/对比度抖动（不做水平翻转，以免破坏左右转标签）。"""
    b = pov.shape[0]
    scale = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(0.88, 1.12)
    shift = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(-10.0, 10.0)
    return (pov.float() * scale + shift).clamp_(0.0, 255.0).to(torch.uint8)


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
    data = defaultdict(list)
    ep_buf = [defaultdict(list) for _ in range(n_env)]
    episodes = []
    success_episodes = 0
    counts = np.zeros(n_env, dtype=np.int64)
    start = time.time()
    total = 0
    next_seeds = {}

    def act(indices):
        batch = as_batch([obs_list[i] for i in indices])
        lab = np.array([labels[i] for i in indices])
        use_expert = rng.random(len(indices)) < beta
        if policy is not None and not use_expert.all():
            with torch.no_grad():
                student, _, _ = policy.act(to_tensors(batch, device))
            student = student.cpu().numpy()
        else:
            student = lab
        actions = np.where(use_expert & (lab >= 0), lab, student)
        trb_id = MACRO_INDEX["turn_right_big"]
        for j, i in enumerate(indices):
            drop_trb = filter_student_trb and (not bool(use_expert[j])) and int(lab[j]) == trb_id
            if not drop_trb:
                sink = ep_buf[i] if only_success else data
                sink["vec"].append(batch["vec"][j])
                sink["pov"].append(batch["pov"][j])
                sink["mask"].append(batch["mask"][j])
                sink["labels"].append(lab[j])
                sink["groups"].append(current_seeds[i])
            if i not in next_seeds:
                next_seeds[i] = next_unique_seed(exclude=current_seeds)
            next_task = per_env_tasks[i] if per_env_tasks is not None else curriculum.sample()
            vec.step_one(i, actions[j], next_task, next_seeds[i],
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
            if done:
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
    out = {key: np.stack(value) for key, value in data.items()} if data["labels"] else {}
    dump()
    return out, episodes


def load_demos(paths, drop_tasks=(), drop_from=()):
    """合并示范。drop_from 里的文件去掉 drop_tasks 这些任务的样本（例如旧专家在生存任务上的冒险策略）。
    任务由向量里的任务 one-hot 识别（features.task_of_vectors，兼容新旧两种向量长度）。"""
    from mc_rl.features import task_of_vectors
    from mc_rl.tasks import TASK_INDEX

    drop_idx = [TASK_INDEX[t] for t in drop_tasks]
    drop_from = {os.path.abspath(p) for p in drop_from}
    parts = defaultdict(list)
    paths = list(dict.fromkeys(os.path.abspath(p) for p in paths))
    grouped = True
    for path in paths:
        with np.load(path) as data:
            keep = np.ones(len(data["labels"]), dtype=bool)
            if drop_idx and os.path.abspath(path) in drop_from:
                keep = ~np.isin(task_of_vectors(data["vec"]), drop_idx)
            for key in ("vec", "pov", "mask", "labels"):
                parts[key].append(data[key][keep])
            if "groups" in data:
                parts["groups"].append(data["groups"][keep])
            else:
                grouped = False
    # 旧版本的示范向量更短、动作更少：在末尾补 0 / False（新增特征和动作都追加在末尾）；
    # 若缺失末尾 2 维显式阈值标志（low_air, shelter_time），则由 air / sun / ticks 自动无损补算。
    from mc_rl.features import vector_size
    from mc_rl.macros import NUM_MACROS
    from survive_day.constants import MAX_EPISODE_STEPS

    vec_target = vector_size()
    width = {"vec": max([vec_target] + [a.shape[1] for a in parts["vec"]]),
             "mask": max([NUM_MACROS] + [a.shape[1] for a in parts["mask"]])}
    upgraded_vecs = []
    for a in parts["vec"]:
        orig_w = a.shape[1]
        if orig_w < width["vec"]:
            pad = np.zeros((a.shape[0], width["vec"] - orig_w), dtype=a.dtype)
            out = np.concatenate([a, pad], axis=1)
            low_air_col, shelter_col = vec_target - 2, vec_target - 1
            if orig_w <= low_air_col and orig_w > 3:
                air = out[:, 3].astype(np.float64) * 300.0
                out[:, low_air_col] = (air < 292.0 - 1e-2).astype(a.dtype)
            if orig_w <= shelter_col and orig_w > 11:
                ticks = out[:, 11].astype(np.float64) * float(MAX_EPISODE_STEPS)
                sun = out[:, 4].astype(np.float64)
                out[:, shelter_col] = ((ticks >= 10800.0 - 1e-2) | (sun < 0.5)).astype(a.dtype)
            upgraded_vecs.append(out)
        else:
            upgraded_vecs.append(a)
    parts["vec"] = upgraded_vecs
    parts["mask"] = [np.concatenate([a, np.full((a.shape[0], width["mask"] - a.shape[1]), False, dtype=a.dtype)], 1)
                     if a.shape[1] < width["mask"] else a for a in parts["mask"]]
    if not grouped:
        parts.pop("groups", None)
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

    night_sh = (mb_vec[:, 68] > 0.5) & ((mb_lbl == dig_id) | (mb_lbl == seal_id) | (mb_lbl == sneak_id))
    aug_craft = night_sh & (rng.random(len(mb_lbl)) < 0.35)
    sealed_sneak = (mb_vec[:, 68] > 0.5) & (mb_vec[:, 7] < 0.5) & (mb_vec[:, 12] > 0.01) & (mb_lbl == sneak_id)
    aug_tch = sealed_sneak & (~aug_craft) & (mb_vec[:, col_torch] < 0.01) & (rng.random(len(mb_lbl)) < 0.25)
    # 饱腹满血入夜时即使包里带肉也保持潜行，避免强化 equip_meat 后在夜间误切肉打断潜行
    well_fed = (mb_vec[:, 0] >= 0.95) & (mb_vec[:, 1] >= 0.95)
    not_holding_meat = mb_vec[:, hand_meat_cols].max(axis=1) < 0.5
    aug_meat = (
        sealed_sneak & (~aug_craft) & (~aug_tch) & well_fed & not_holding_meat
        & (mb_vec[:, col_beef] < 0.01) & (rng.random(len(mb_lbl)) < 0.20)
    )
    if not aug_craft.any() and not aug_tch.any() and not aug_meat.any():
        return

    vec_np = obs["vec"].detach().cpu().numpy().copy()
    mask_np = obs["mask"].detach().cpu().numpy().copy()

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
        # 模拟“已插过 1 根火把、place_torch 把俯仰角压到 +60° 后包里仍剩 3 根火把”：
        # MineRL 密闭井内 light_level 恒为 0，真实可观测自终止信号是 pitch（seal_above 后为 -70°，place_torch 后为 +60°）。
        t_idxs = np.flatnonzero(aug_tch)
        vec_np[t_idxs, 8] = float(60.0 / 90.0)
        vec_np[t_idxs, col_torch] = float(np.log1p(3.0) / 3.0)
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


def _augment_scarce_skills(obs, labels_np, rng, device):
    """基于专家精确规则的稀缺技能反事实增强（仅用于训练小批次）。

    1. 饥饿进食链（equip_meat -> eat）：仅依赖 food/life/肉类背包与主手，与像素无关；
       在少量干燥白天与封顶夜间潜行帧上注入 food<=15 + 肉类，精确重标为 equip_meat / eat，
       同时在白天满饱腹（food>=18）帧上注入带肉负例，确保满饱腹绝不误切肉。
    2. 暗穴一次性插火把（place_torch）：在密闭暗穴（sky=0, sealed>=1, light<0.25）的潜行帧上
       少量注入火把并重标为 place_torch；配合 _augment_night_inventory 的已点亮（light=14/15）
       潜行反事实样本，形成“暗穴插 1 根→点亮后立即恢复 sneak”的自终止闭环；
       同时在白天露天 survive_day 帧上注入火把负例，防止白天露天浪费火把。
    """
    from mc_rl.features import VECTOR_HAND_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors
    from mc_rl.tasks import TASK_INDEX

    if obs["vec"].shape[-1] < 69:
        return labels_np
    inv_base = len(VECTOR_NAMES) + 2
    hand_base = inv_base + len(VECTOR_INVENTORY_ITEMS)
    n_hand = len(VECTOR_HAND_ITEMS)
    col_pick = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_pickaxe")
    col_sword = inv_base + VECTOR_INVENTORY_ITEMS.index("wooden_sword")
    col_torch = inv_base + VECTOR_INVENTORY_ITEMS.index("torch")
    meat_specs = tuple(
        (inv_base + VECTOR_INVENTORY_ITEMS.index(k), hand_base + VECTOR_HAND_ITEMS.index(k))
        for k in ("beef", "porkchop", "cooked_beef")
    )
    col_beef = meat_specs[0][0]
    hand_air = hand_base + VECTOR_HAND_ITEMS.index("air")
    hand_meat_cols = [hand_base + VECTOR_HAND_ITEMS.index(k)
                      for k in ("beef", "porkchop", "cooked_beef", "cooked_porkchop")]

    sneak_id = MACRO_INDEX["sneak"]
    equip_meat_id = MACRO_INDEX["equip_meat"]
    eat_id = MACRO_INDEX["eat"]
    place_torch_id = MACRO_INDEX["place_torch"]
    equip_sword_id = MACRO_INDEX["equip_sword"]
    equip_pick_id = MACRO_INDEX["equip_pickaxe"]
    protect_ids = (
        MACRO_INDEX["dig_down"], MACRO_INDEX["seal_above"],
        MACRO_INDEX["place_table"], MACRO_INDEX["craft_table"],
    )

    vec_np = obs["vec"].detach().cpu().numpy().copy()
    mask_np = obs["mask"].detach().cpu().numpy().copy()
    lbl_out = np.asarray(labels_np, dtype=np.int64).copy()
    n = len(lbl_out)

    dry = vec_np[:, 67] < 0.5
    day_ok = dry & (vec_np[:, 68] < 0.5) & (~np.isin(lbl_out, protect_ids))
    # 刚封顶完成（seal_above 后 pitch=-70°，抬头看井顶）且未插过火把：唯一触发暗穴一次性 place_torch 的时机；
    # place_torch 执行后 pitch 变为 +60°，由 _augment_night_inventory 负责锚定回 sneak，形成物理自终止闭环。
    sealed_just_roofed = (
        dry & (vec_np[:, 68] > 0.5) & (vec_np[:, 7] < 0.5) & (vec_np[:, 12] > 0.01)
        & (vec_np[:, 8] < -0.3) & (vec_np[:, col_torch] < 0.01) & (lbl_out == sneak_id)
    )
    aug_eat = (day_ok | sealed_just_roofed) & (rng.random(n) < 0.015)
    aug_dark_pt = sealed_just_roofed & (~aug_eat) & (rng.random(n) < 0.05)

    tasks = task_of_vectors(vec_np)
    not_holding_meat = vec_np[:, hand_meat_cols].max(axis=1) < 0.5
    neg_day_meat = (
        day_ok & (~aug_eat) & (tasks != TASK_INDEX["eat"]) & (vec_np[:, 1] >= 0.975) & not_holding_meat
        & (vec_np[:, col_beef] < 0.01) & (rng.random(n) < 0.02)
    )
    neg_day_torch = (
        day_ok & (~aug_eat) & (tasks == TASK_INDEX["survive_day"])
        & (vec_np[:, 7] > 0.5) & (vec_np[:, col_torch] < 0.01) & (rng.random(n) < 0.015)
    )
    if not (aug_eat.any() or aug_dark_pt.any() or neg_day_meat.any() or neg_day_torch.any()):
        return labels_np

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

    if aug_dark_pt.any():
        p_idxs = np.flatnonzero(aug_dark_pt)
        counts_t = rng.integers(1, 5, size=len(p_idxs))
        vec_np[p_idxs, col_torch] = (np.log1p(counts_t) / 3.0).astype(np.float32)
        mask_np[p_idxs, place_torch_id] = True
        lbl_out[p_idxs] = place_torch_id

    if neg_day_meat.any():
        nm_idxs = np.flatnonzero(neg_day_meat)
        vec_np[nm_idxs, col_beef] = float(np.log1p(2.0) / 3.0)
        mask_np[nm_idxs, equip_meat_id] = True

    if neg_day_torch.any():
        nt_idxs = np.flatnonzero(neg_day_torch)
        vec_np[nt_idxs, col_torch] = float(np.log1p(4.0) / 3.0)
        mask_np[nt_idxs, place_torch_id] = True

    obs["vec"] = torch.as_tensor(vec_np, dtype=obs["vec"].dtype, device=device)
    obs["mask"] = torch.as_tensor(mask_np, dtype=obs["mask"].dtype, device=device)
    return lbl_out


def train_bc(data, model=None, arch="cnn", epochs=20, batch_size=256, lr=3e-4, device="cuda",
             balance=0.5, log_fn=print, val_frac=0.05, seed=0, weight_decay=1e-4,
             augment=True, sneak_cap=0.15, stuck_dropout=0.0, trb_cap=None,
             chop_boost=1.0, attack_boost=1.0, focus_vis_select=False, align_survive_onehot=0.0,
             post_craft_trb_frac=None, post_craft_wander_frac=None, transition_upsample=1):
    """带类别重加权的交叉熵。balance=0 不加权，1 完全按类别频率倒数加权。

    训练侧加入 AdamW 权重衰减、余弦退火、轻度亮度/对比度增强、冗余 sneak/漫游降采样、
    稀缺关键转场上采样与条件化 survive_day one-hot 对齐，并按总体准确率与关键技能宏平均召回率共同选模。
    """
    from mc_rl.features import EXTRA_NAMES, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, core_vector_size, task_of_vectors, vector_size
    from mc_rl.tasks import EXTENSION_TASKS, TASK_INDEX
    from survive_day.constants import MAX_EPISODE_STEPS

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = data["labels"] >= 0
    keep &= data["labels"] < NUM_MACROS
    keep &= data["mask"][np.arange(len(keep)), data["labels"].clip(0, NUM_MACROS - 1)]
    data = {key: value[keep] for key, value in data.items()}
    n = len(data["labels"])
    if n < 2 or epochs < 1 or not 0 < val_frac < 1:
        raise ValueError("BC needs at least two valid samples, positive epochs and 0 < val_frac < 1")
    if model is None:
        model = ActorCritic(vector_size(len(TASKS)), NUM_MACROS, arch=arch)
    model = model.to(device)
    if data["pov"].shape[1] != data["pov"].shape[2]:
        raise ValueError("Expected square POV images")
    model.pov_size = int(data["pov"].shape[1])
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
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        split = "world_seed"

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
            "attack", "chop", "eat", "equip_meat", "equip_sword", "equip_pickaxe",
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

    # 仅在训练集上对稀缺关键转场动作（挖井、封顶、进食、合成火把及暗穴插火把等）适度上采样。
    if transition_upsample and int(transition_upsample) > 1:
        tr_lbl = data["labels"][train_idx]
        tr_vec = data["vec"][train_idx]
        is_trans = np.isin(tr_lbl, list(TRANSITION_MACRO_IDS))
        if tr_vec.shape[1] > 7:
            is_trans |= (tr_lbl == MACRO_INDEX["place_torch"]) & (tr_vec[:, 7] < 0.5) & (tr_vec[:, 6] < 0.4)
        trans_idx = train_idx[is_trans]
        if len(trans_idx) > 0:
            extra = np.tile(trans_idx, int(transition_upsample) - 1)
            train_idx = np.concatenate([train_idx, extra])

    counts = np.bincount(data["labels"][train_idx], minlength=NUM_MACROS).astype(np.float64)
    freq = counts / max(counts.sum(), 1)
    weights = np.where(counts > 0, (1.0 / np.maximum(freq, 1e-6)) ** balance, 0.0)
    if chop_boost != 1.0 and counts[MACRO_INDEX["chop"]] > 0:
        weights[MACRO_INDEX["chop"]] *= float(chop_boost)
    if attack_boost != 1.0 and counts[MACRO_INDEX["attack"]] > 0:
        weights[MACRO_INDEX["attack"]] *= float(attack_boost)
    weights = weights / max((weights * freq).sum(), 1e-8)
    class_w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    survive_id = TASK_INDEX["survive_day"]
    n_core, n_ext = len(TASKS), len(EXTENSION_TASKS)
    core_w = core_vector_size()
    ext_start = core_w + len(EXTRA_NAMES)
    align_eligible = survive_align_eligible(data["vec"], data["labels"]) if align_survive_onehot > 0.0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    history = []
    best_key, best_state = (-1.0, float("-inf")), None
    for epoch in range(epochs):
        model.train()
        rng.shuffle(train_idx)
        losses = []
        for start in range(0, len(train_idx), batch_size):
            mb = train_idx[start:start + batch_size]
            obs = to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device)
            if augment and model.pov is not None:
                obs["pov"] = _augment_pov(obs["pov"])
            if align_survive_onehot > 0.0 and align_eligible is not None:
                eligible = align_eligible[mb]
                if eligible.any():
                    remap = eligible & (rng.random(len(mb)) < align_survive_onehot)
                    if remap.any():
                        obs["vec"] = obs["vec"].clone()
                        r_idx = torch.as_tensor(np.flatnonzero(remap), device=device)
                        obs["vec"][r_idx, core_w - n_core:core_w] = 0.0
                        if obs["vec"].shape[-1] >= ext_start + n_ext and n_ext:
                            obs["vec"][r_idx, ext_start:ext_start + n_ext] = 0.0
                        obs["vec"][r_idx, core_w - n_core + survive_id] = 1.0
            mb_labels = data["labels"][mb]
            if augment and obs["vec"].shape[-1] >= 69:
                _augment_night_inventory(obs, data["vec"][mb], mb_labels, rng, device)
                mb_labels = _augment_scarce_skills(obs, mb_labels, rng, device)
            if stuck_dropout > 0.0 and obs["vec"].shape[-1] > 15:
                drop = torch.rand(obs["vec"].shape[0], device=device) < stuck_dropout
                obs["vec"] = obs["vec"].clone()
                obs["vec"][drop, 15] = 0.0
            labels = torch.as_tensor(mb_labels, device=device)
            losses.append(bc_step(model, optimizer, obs, labels, class_w))
        scheduler.step()
        acc = evaluate_bc(model, data, val_idx, device)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "split": split,
                        "train_samples": len(train_idx), "val_samples": len(val_idx), **acc})
        log_fn(f"  BC epoch {epoch + 1:3d} loss {np.mean(losses):.3f} val_loss {acc['val_loss']:.3f} "
               f"val_acc {acc['val_acc']:.3f} skill_acc {acc['val_skill_acc']:.3f} "
               f"vis_acc {acc['val_vis_skill_acc']:.3f} rare_acc {acc['val_rare_acc']:.3f}")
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
        diag = diagnose_bc_policy(model, data, val_idx, device)
        best["diag"] = diag
        log_fn(f"  BC 选用第 {best['epoch']} 轮（val_acc {best['val_acc']:.3f} "
               f"skill_acc {best['val_skill_acc']:.3f} vis_acc {best['val_vis_skill_acc']:.3f} "
               f"rare_acc {best['val_rare_acc']:.3f} | day_ent {diag['day_ent']:.2f} "
               f"night_ent {diag['night_ent']:.2f} day_trb {diag['day_trb_pred']*100:.1f}%）")
    return model, history


def bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=1.0):
    """行为克隆的一步：带类别权重的交叉熵（logits 已按动作掩码处理），梯度裁剪，返回损失值。"""
    optimizer.zero_grad()
    logits, _ = model(obs)
    loss = F.cross_entropy(logits, labels, weight=class_w)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate_bc(model, data, idx, device, batch_size=1024):
    model.eval()
    preds = []
    loss_sum = 0.0
    for start in range(0, len(idx), batch_size):
        mb = idx[start:start + batch_size]
        obs = to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device)
        target = torch.as_tensor(data["labels"][mb], device=device)
        logits, _ = model(obs)
        loss_sum += float(F.cross_entropy(logits, target, reduction="sum").item())
        preds.append(logits.argmax(-1).cpu().numpy())
    model.train()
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
    return {
        "val_acc": float((pred == labels).mean()) if len(labels) else 0.0,
        "val_rare_acc": float((pred[rare] == labels[rare]).mean()) if rare.any() else 1.0,
        "val_macro_acc": macro_acc,
        "val_skill_acc": skill_acc,
        "val_vis_skill_acc": vis_skill_acc,
        "val_craft_skill_acc": craft_skill_acc,
        "val_loss": float(loss_sum / max(len(labels), 1)),
        "per_class": per_class,
    }


@torch.no_grad()
def diagnose_bc_policy(model, data, idx, device, batch_size=1024):
    """输出验证集白天/夜晚熵与白天 argmax 动作占比，监控 turn_right_big 坍缩。"""
    from survive_day.constants import MAX_EPISODE_STEPS

    model.eval()
    preds, ents = [], []
    for start in range(0, len(idx), batch_size):
        mb = idx[start:start + batch_size]
        obs = to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device)
        logits, _ = model(obs)
        probs = torch.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)
        preds.append(logits.argmax(-1).cpu().numpy())
        ents.append(ent.cpu().numpy())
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
    top5 = []
    if day.any():
        cnt = np.bincount(pred[day], minlength=NUM_MACROS)
        total = max(int(day.sum()), 1)
        top5 = [[MACROS[i], round(float(cnt[i] / total), 4)] for i in np.argsort(-cnt)[:5] if cnt[i] > 0]
    return {
        "day_ent": round(day_ent, 4),
        "night_ent": round(night_ent, 4),
        "day_trb_pred": round(day_trb, 4),
        "day_top5": top5,
    }


def run_dagger(vec, model, rounds, steps, tasks, seeds, run_dir, device="cuda", epochs=10,
               beta0=1.0, beta_decay=0.5, demo_paths=(), log_fn=print, task_weights=None, lr=3e-4,
               balance=0.4, stuck_dropout=0.0, trb_cap=None, chop_boost=1.0, attack_boost=1.0,
               filter_student_trb=False, focus_vis_select=False, align_survive_onehot=0.0,
               only_success=False, post_craft_trb_frac=None, post_craft_wander_frac=None,
               transition_upsample=1):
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
        data = load_demos(paths)
        model, bc_hist = train_bc(data, model=model, epochs=epochs, device=device, log_fn=log_fn,
                                  lr=lr, balance=balance, stuck_dropout=stuck_dropout,
                                  trb_cap=trb_cap, chop_boost=chop_boost, attack_boost=attack_boost,
                                  focus_vis_select=focus_vis_select,
                                  align_survive_onehot=align_survive_onehot,
                                  post_craft_trb_frac=post_craft_trb_frac,
                                  post_craft_wander_frac=post_craft_wander_frac,
                                  transition_upsample=transition_upsample)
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
