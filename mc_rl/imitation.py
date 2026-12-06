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
    "craft_pickaxe", "craft_sword", "equip_sword", "equip_pickaxe",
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
    "craft_pickaxe", "craft_sword", "equip_sword", "equip_pickaxe",
    "equip_meat", "eat", "place_torch",
)
CRAFT_SKILL_IDS = frozenset(MACRO_INDEX[name] for name in CRAFT_SKILL_MACROS)


def _augment_pov(pov):
    """轻度亮度/对比度抖动（不做水平翻转，以免破坏左右转标签）。"""
    b = pov.shape[0]
    scale = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(0.88, 1.12)
    shift = torch.empty((b, 1, 1, 1), device=pov.device, dtype=torch.float32).uniform_(-10.0, 10.0)
    return (pov.float() * scale + shift).clamp_(0.0, 255.0).to(torch.uint8)


def collect(vec, policy, steps, tasks, seeds, beta=1.0, device="cpu", seed=0, out_path=None,
            run_dir=None, log_fn=print, record_first=True, task_weights=None, save_every=600,
            per_env_tasks=None, only_success=False, filter_student_trb=False):
    """每个环境跑 steps 个决策步（异步：谁先回来先给谁发动作），返回数据字典和逐局汇总。

    以概率 beta 执行专家动作，否则执行学生动作；标签永远是专家动作。每 save_every 步落盘一次。
    only_success=True 时只保留成功结束的完整局轨迹，过滤中途死亡或失败的示范。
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
    current_seeds = [int(rng.choice(seeds)) for _ in range(n_env)]
    # 小规模采集也要覆盖固定验证桶，否则长生存轨迹可能直到采集结束都没有验证种子。
    held_out = [s for s in seeds if s % 20 == 1]
    training = [s for s in seeds if s % 20 != 1]
    if n_env >= 2 and held_out and training:
        current_seeds[0], current_seeds[1] = int(rng.choice(training)), int(rng.choice(held_out))
    obs_list, labels = vec.reset(cur_tasks, current_seeds, records)
    obs_list = list(obs_list)
    labels = list(labels)
    data = defaultdict(list)
    ep_buf = [defaultdict(list) for _ in range(n_env)]
    episodes = []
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
            next_seeds[i] = int(rng.choice(seeds))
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
                current_seeds[i] = next_seeds[i]
                if only_success:
                    ep = info.get("episode")
                    if ep and ep.get("success") and not info.get("crash"):
                        for key, values in ep_buf[i].items():
                            data[key].extend(values)
                    ep_buf[i].clear()
            if done and info.get("episode"):
                ep = info["episode"]
                episodes.append(ep)
                if run_dir and "replay" in info:
                    save_replay(run_dir, f"demo_{len(episodes):04d}_{ep['task']}_{int(ep['score'])}", info["replay"])
                log_fn(f"  局 {len(episodes):4d} {ep['task']:12s} 分 {ep['score']:5.1f} 成功 {ep['success']} "
                       f"存活 {ep['survival_steps']} 死因 {ep['death_cause']}")
            if counts[i] < steps:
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


def train_bc(data, model=None, arch="cnn", epochs=20, batch_size=256, lr=3e-4, device="cuda",
             balance=0.5, log_fn=print, val_frac=0.05, seed=0, weight_decay=1e-4,
             augment=True, sneak_cap=0.15, stuck_dropout=0.0, trb_cap=None,
             chop_boost=1.0, focus_vis_select=False, align_survive_onehot=0.0):
    """带类别重加权的交叉熵。balance=0 不加权，1 完全按类别频率倒数加权。

    训练侧加入 AdamW 权重衰减、余弦退火、轻度亮度/对比度增强和冗余 sneak / turn_right_big 降采样，
    并按总体准确率与关键技能宏平均召回率共同选模，避免选中关键技能召回为 0 的轮次。
    """
    from mc_rl.features import EXTRA_NAMES, core_vector_size, task_of_vectors, vector_size
    from mc_rl.tasks import EXTENSION_TASKS, TASK_INDEX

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
    counts = np.bincount(data["labels"][train_idx], minlength=NUM_MACROS).astype(np.float64)
    freq = counts / max(counts.sum(), 1)
    weights = np.where(counts > 0, (1.0 / np.maximum(freq, 1e-6)) ** balance, 0.0)
    if chop_boost != 1.0 and counts[MACRO_INDEX["chop"]] > 0:
        weights[MACRO_INDEX["chop"]] *= float(chop_boost)
    weights = weights / max((weights * freq).sum(), 1e-8)
    class_w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    align_ids = frozenset(TASK_INDEX[t] for t in ("wood", "craft", "tools"))
    survive_id = TASK_INDEX["survive_day"]
    n_core, n_ext = len(TASKS), len(EXTENSION_TASKS)
    core_w = core_vector_size()
    ext_start = core_w + len(EXTRA_NAMES)
    train_tasks = task_of_vectors(data["vec"]) if align_survive_onehot > 0.0 else None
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
            if align_survive_onehot > 0.0 and train_tasks is not None:
                mb_tasks = train_tasks[mb]
                eligible = np.isin(mb_tasks, list(align_ids))
                if eligible.any():
                    remap = eligible & (rng.random(len(mb)) < align_survive_onehot)
                    if remap.any():
                        obs["vec"] = obs["vec"].clone()
                        r_idx = torch.as_tensor(np.flatnonzero(remap), device=device)
                        obs["vec"][r_idx, core_w - n_core:core_w] = 0.0
                        if obs["vec"].shape[-1] >= ext_start + n_ext and n_ext:
                            obs["vec"][r_idx, ext_start:ext_start + n_ext] = 0.0
                        obs["vec"][r_idx, core_w - n_core + survive_id] = 1.0
            if stuck_dropout > 0.0 and obs["vec"].shape[-1] > 15:
                drop = torch.rand(obs["vec"].shape[0], device=device) < stuck_dropout
                obs["vec"] = obs["vec"].clone()
                obs["vec"][drop, 15] = 0.0
            labels = torch.as_tensor(data["labels"][mb], device=device)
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
        log_fn(f"  BC 选用第 {best['epoch']} 轮（val_acc {best['val_acc']:.3f} "
               f"skill_acc {best['val_skill_acc']:.3f} rare_acc {best['val_rare_acc']:.3f}）")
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


def run_dagger(vec, model, rounds, steps, tasks, seeds, run_dir, device="cuda", epochs=10,
               beta0=1.0, beta_decay=0.5, demo_paths=(), log_fn=print, task_weights=None, lr=3e-4,
               balance=0.4, stuck_dropout=0.0, trb_cap=None, chop_boost=1.0,
               filter_student_trb=False, focus_vis_select=False, align_survive_onehot=0.0):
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
                              task_weights=task_weights, filter_student_trb=filter_student_trb)
        paths.append(path)
        data = load_demos(paths)
        model, bc_hist = train_bc(data, model=model, epochs=epochs, device=device, log_fn=log_fn,
                                  lr=lr, balance=balance, stuck_dropout=stuck_dropout,
                                  trb_cap=trb_cap, chop_boost=chop_boost,
                                  focus_vis_select=focus_vis_select,
                                  align_survive_onehot=align_survive_onehot)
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
