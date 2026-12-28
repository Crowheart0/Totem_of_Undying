"""评测接口 agent(observation, env) -> action 的几种实现。

- PolicyAgent：学到的网络（只用标准观测），内部自己维护 EpisodeMemory 和宏动作展开。
- DaytimeScript：作业要求的白天脚本基线（太阳亮时转向挥击到有原木，合成到工作台后蹲下）。
- RandomMacroAgent：在合法宏动作里均匀随机，作为“去掉学习模块”的消融对照。
宏动作会展开成多个底层动作；评测接口每次只要一个，所以这里排队逐个发出。
"""

import numpy as np

from mc_rl.features import EpisodeMemory, FrameStacker, pov_array, snapshot, vectorize
from mc_rl.macros import ATTACK_CHASE_STYLES, MACRO_INDEX, MACROS, action_mask, emit_steps, expand
from mc_rl.task_env import merge_action
from mc_rl.tasks import TASK_INDEX, TASKS


TRAIN_REPEAT = 8  # 训练时的动作重复；评测环境的 action_repeat 不同时在这里补齐
MOVEMENT_MACRO_IDS = frozenset(MACRO_INDEX[name] for name in (
    "forward", "forward_jump", "back", "turn_left", "turn_right",
    "turn_left_big", "turn_right_big", "look_up", "look_down", "look_level",
))
CRITICAL_SKILL_IDS = frozenset(MACRO_INDEX[name] for name in (
    "dig_down", "seal_above", "craft_planks", "craft_stick", "craft_table",
    "place_table", "craft_pickaxe", "craft_sword", "equip_sword", "equip_pickaxe",
))


class MacroAgent:
    """把“选宏动作”的策略包装成评测接口 agent(observation, env) -> action。

    - 每个新环境（survive_day.evaluate 每个种子新建一个环境）自动重置记忆，避免上一局的时钟、出生点、工作台位置串进来。
    - 宏动作按训练时的 8 刻/拍展开；评测环境 action_repeat=1 时把每拍拆成 8 个底层动作发出
      （合成/装备/放置只在第一刻发），所以 action_repeat=1 和 8 下行为一致。
    """

    def __init__(self, task="survive_day", action_repeat=TRAIN_REPEAT, pov_size=64, attack_chase_style=None):
        if attack_chase_style is not None and attack_chase_style not in ATTACK_CHASE_STYLES:
            raise ValueError(f"Unknown attack_chase style {attack_chase_style!r}")
        self.aim = None
        self.contact_branch = None
        self.copl_hunt = None
        self.skill_gate = None
        self.attack_chase_style = attack_chase_style
        self.task_index = TASK_INDEX[task]
        self.action_repeat = action_repeat
        # 评测脚本读这个属性决定给多大的画面；老提交没有时用默认 64。
        self.pov_size = pov_size
        self._env = None
        self.reset()

    def reset(self):
        if self.aim is not None:
            self.aim.reset()
        self.pursuit = None
        if hasattr(self.contact_branch, "matches"):
            from mc_rl.hunt_vision import PursuitMemory
            self.pursuit = PursuitMemory(self.contact_branch)
        self.mem = EpisodeMemory()
        self.queue = []
        self.prev_state = None
        self.pending = None
        self.macros = []
        self._last_place = None
        self.safety_actions = 0
        self._copl_hx = None
        self._copl_steps_since_attack = 5
        self._copl_active = False
        self._copl_miss = 0
        self._copl_burst = 0
        self._copl_cooldown_until = 0
        self.copl_steps = 0
        self.gate_enter_count = 0
        self.gate_stop_count = 0
        self._last_gate_life = None
        self._last_hurt_tick = -99999

    def _can_copl_hunt(self, state, repeat):
        return (
            self.copl_hunt is not None
            and int(repeat) == 1
            and state["wooden_pickaxe"] >= 1
            and state["wooden_sword"] >= 1
            and state["meat"] < 1
            and state["air"] >= 292
            and state["sun"] > 0.35
            and int(self.mem.ticks) < 10200
            and state["sealed"] == 0
            and self.mem.dig_anchor is None
            and state["food"] > 6
            and state["life"] >= 10
        )

    def _reset_copl_burst(self, cooldown_ticks=0):
        self._copl_active = False
        self._copl_hx = None
        self._copl_steps_since_attack = 5
        self._copl_miss = 0
        self._copl_burst = 0
        if cooldown_ticks > 0:
            self._copl_cooldown_until = int(self.mem.ticks) + int(cooldown_ticks)

    def _action(self, override, observation, env):
        if callable(override):
            override = override(observation)
        item = override.get("place")
        if item and item != "none":
            self._last_place = (item, snapshot(observation, self.mem))
        return merge_action(env.action_space.no_op(), override)

    def choose(self, observation, state):
        raise NotImplementedError

    def _commit_copl_action(self, cam, bins, next_hx, state, observation, env):
        from mc_rl.copl_hunt import build_stride_overrides
        self._copl_hx = next_hx
        actions = build_stride_overrides(
            float(cam[0]), float(cam[1]),
            int(bins[0]), int(bins[1]), int(bins[2]), int(bins[3]), int(bins[4]),
            stride=2,
        )
        self._copl_steps_since_attack = 0 if int(bins[3]) else min(self._copl_steps_since_attack + 1, 20)
        self._copl_active = True
        self.copl_steps += 1
        self.macros.append("copl_hunt")
        self.pending = None
        self.prev_state = state
        self.mem.ticks += len(actions)
        self.mem.decisions += 1
        self.queue = actions[1:]
        return self._action(actions[0], observation, env)

    def _try_copl_hunt(self, observation, state, repeat, env):
        """Clean 2-module neural hunting dispatch (main ActorCritic <-> COPLHuntPolicy + SkillGateNet)."""
        if self.copl_hunt is None or int(repeat) != 1:
            return None
        from mc_rl.copl_hunt import extract_hunt_state_vec
        dev = getattr(self, "device", "cpu")
        pov = pov_array(observation, 64)

        if self.skill_gate is not None:
            from mc_rl.skill_gate import extract_gate_ctx
            hm_denoised_t, summary_t, summary_np = self.copl_hunt.ground_step(pov, device=dev)
            if self._copl_active:
                self._copl_burst += 1
                self._copl_miss = 0 if max(float(summary_np[0]), float(summary_np[4])) >= 0.20 else self._copl_miss + 1

            cur_life = float(state.get("life", 20.0))
            if self._last_gate_life is not None and cur_life < self._last_gate_life - 1e-3:
                self._last_hurt_tick = int(self.mem.ticks)
            self._last_gate_life = cur_life
            recent_hurt = max(0.0, 1.0 - float(int(self.mem.ticks) - self._last_hurt_tick) / 240.0) if self._last_hurt_tick >= 0 else 0.0

            gate_ctx_dim = int(getattr(self.skill_gate, "ctx_dim", 6))
            ctx_np = extract_gate_ctx(
                self._copl_active, self._copl_burst, self._copl_miss,
                int(self.mem.ticks) < self._copl_cooldown_until,
                cum_steps=self.copl_steps, recent_hurt=recent_hurt,
                ctx_dim=gate_ctx_dim,
            )
            p_enter, p_stop = self.skill_gate.decide(vectorize(state, self.task_index, len(TASKS)), summary_np, ctx_np, device=dev)

            run_copl = self._copl_active
            if not run_copl and p_enter >= 0.50:
                run_copl, self._copl_miss, self._copl_burst = True, 0, 0
                self.gate_enter_count += 1
            elif run_copl and p_stop >= 0.50:
                run_copl = False
                self._reset_copl_burst(cooldown_ticks=50)
                self.gate_stop_count += 1

            if not run_copl:
                return None
            cam, bins, next_hx = self.copl_hunt.policy_step_from_ground(
                pov, extract_hunt_state_vec(state, self._copl_steps_since_attack),
                hm_denoised_t, summary_t, hx=self._copl_hx if self._copl_active else None, device=dev,
            )
            return self._commit_copl_action(cam, bins, next_hx, state, observation, env)

        # Fallback for legacy checkpoints without SkillGateNet
        if not self._can_copl_hunt(state, repeat):
            if self._copl_active:
                self._reset_copl_burst(cooldown_ticks=0)
            return None
        if not self._copl_active and int(self.mem.ticks) < self._copl_cooldown_until:
            return None
        cam, bins, next_hx, hm_max = self.copl_hunt.act_step(
            pov, extract_hunt_state_vec(state, self._copl_steps_since_attack),
            hx=self._copl_hx if self._copl_active else None, device=dev,
        )
        det = max(float(hm_max[0]), float(hm_max[1]))
        if not self._copl_active:
            if det < 0.45:
                return None
            self._copl_miss = self._copl_burst = 0
        else:
            self._copl_burst += 1
            self._copl_miss = 0 if det >= 0.20 else self._copl_miss + 1
            if self._copl_miss >= 18 or self._copl_burst >= 180:
                self._reset_copl_burst(cooldown_ticks=24)
                return None
        return self._commit_copl_action(cam, bins, next_hx, state, observation, env)

    def _emit(self, steps, repeat):
        factor = max(1, TRAIN_REPEAT // max(1, int(repeat)))
        return emit_steps(steps, factor)

    def __call__(self, observation, env):
        if env is not self._env:
            self.reset()
            self._env = env
        repeat = getattr(env, "action_repeat", 1)
        if self.mem.spawn is None:
            self.mem.observe(snapshot(observation))
        if self._last_place is not None:
            item, before = self._last_place
            after = snapshot(observation, self.mem)
            consumed = after.get(item, 0) < before.get(item, 0)
            if consumed:
                if item == "crafting_table":
                    self.mem.place_table(before)
                elif item == "furnace":
                    self.mem.place_furnace(before)
                elif item == "torch":
                    self.mem.record_place_torch()
                elif item in ("dirt", "cobblestone") and self.pending == "seal_above":
                    self.mem.sealed += 1
            # repeat=1 时服务端背包确认可能迟一两刻；保留到这一拍的排队动作结束。
            if consumed or not self.queue:
                if not consumed:
                    if item == "crafting_table":
                        self.mem.record_place_table_fail()
                    elif item == "torch":
                        self.mem.record_place_torch_fail()
                self._last_place = None
        if self.queue:
            return self._action(self.queue.pop(0), observation, env)
        state = snapshot(observation, self.mem)
        if self.pending is not None and self.prev_state is not None:
            macro = self.pending
            self.mem.observe(state, macro=macro)
            state = snapshot(observation, self.mem)
        elif self._copl_active:
            self.mem.observe(state)
            state = snapshot(observation, self.mem)

        copl_act = self._try_copl_hunt(observation, state, repeat, env)
        if copl_act is not None:
            return copl_act

        name = self.choose(observation, state)
        correction = None
        if self.contact_branch is not None:
            from mc_rl.hunt_vision import ContactSequence
            sequence = ContactSequence.plan(self.contact_branch, name, state, repeat, self.pursuit)
            if sequence is not None:
                correction = name, sequence
        elif self.aim is not None:
            self.aim.info = None
            if self.task_index == TASK_INDEX["hunt"] or state["wooden_pickaxe"] >= 1:
                correction = self.aim.plan(pov_array(observation, 64), state, name, repeat)
        if correction is not None:
            name, actions = correction
            duration = len(actions)
        else:
            steps = expand(name, state, TRAIN_REPEAT, attack_chase_style=self.attack_chase_style)
            actions = self._emit(steps, repeat)
            duration = TRAIN_REPEAT * len(steps)
        self.macros.append(name)
        self.pending = name
        self.prev_state = state
        self.mem.ticks += duration
        self.mem.decisions += 1
        self.queue = actions[1:]
        return self._action(actions[0], observation, env)


class PolicyAgent(MacroAgent):
    def __init__(self, model, task="survive_day", device="cpu", deterministic=False, seed=0,
                 pov_size=64, water_guard=False, move_temp=0.0, attack_prob_threshold=0.0,
                 skill_prob_thresholds=None, torch_cooldown=0, attack_chase_style=None, hunt_locator=None,
                 hunt_tracking=False):
        self.model = model.to(device).eval()
        self.device = device
        self.deterministic = deterministic
        self.water_guard = water_guard
        self.move_temp = float(move_temp or 0.0)
        self.attack_prob_threshold = float(attack_prob_threshold or 0.0)
        self.skill_prob_thresholds = dict(skill_prob_thresholds) if skill_prob_thresholds else {}
        self.torch_cooldown = max(0, int(torch_cooldown or 0))
        self.frame_stack = max(1, int(getattr(model, "frame_stack", 1)))
        self.frame_stack_meta = bool(getattr(model, "frame_stack_meta", True))
        self.gru_hidden = max(0, int(getattr(model, "gru_hidden", 0)))
        self.stacker = FrameStacker(self.frame_stack, pov_size, include_meta=self.frame_stack_meta)
        self._hx = None
        self._torch_cooldown_left = 0
        self._seen_torches_placed = 0
        self.rng = np.random.default_rng(seed)
        import torch

        torch.manual_seed(seed)  # 采样可复现
        super().__init__(task, pov_size=pov_size, attack_chase_style=attack_chase_style)
        copl = getattr(self.model, "copl_hunt", None)
        if copl is not None and hunt_locator is None:
            self.copl_hunt = copl
        else:
            branch = getattr(self.model, "hunt_branch", None)
            if hasattr(branch, "locate") and hunt_locator is None:
                self.contact_branch = branch
        sg = getattr(self.model, "skill_gate", None)
        if sg is not None:
            self.skill_gate = sg
        if hunt_tracking and hunt_locator is None:
            raise ValueError("hunt_tracking requires hunt_locator")
        if hunt_locator is not None:
            if task not in ("hunt", "survive_day") or pov_size != 64:
                raise ValueError("Visual hunt requires hunt or survive_day and 64px observations")
            if hunt_tracking:
                from mc_rl.hunt_tracker import HuntTracker
                self.aim = HuntTracker(hunt_locator, device)
            else:
                from mc_rl.hunt_vision import HuntAim
                self.aim = HuntAim(hunt_locator, device)

    def reset(self):
        super().reset()
        if hasattr(self, "stacker"):
            self.stacker.reset()
        self._hx = None
        self._torch_cooldown_left = 0
        self._seen_torches_placed = 0

    def _select_action_from_logits(self, logits_1d, mask_1d, state):
        import torch

        probs = torch.softmax(logits_1d, dim=-1)
        argmax_idx = int(torch.argmax(logits_1d).item())

        # 1) 稀有技能概率阈值优先：当 argmax 落在普通移动类而非关键避难/合成动作时，
        #    若攻击/进食/火把等稀缺技能已达显著概率阈值则优先触发，减轻多数类 argmax 压制。
        if argmax_idx not in CRITICAL_SKILL_IDS and state.get("air", 300.0) >= 290.0:
            if self.attack_prob_threshold > 0.0 and state.get("hand") == "wooden_sword":
                atk_id = MACRO_INDEX["attack"]
                ach_id = MACRO_INDEX["attack_chase"]
                p_atk = float(probs[atk_id].item()) if mask_1d[atk_id] else 0.0
                p_ach = float(probs[ach_id].item()) if mask_1d[ach_id] else 0.0
                if p_atk + p_ach >= self.attack_prob_threshold:
                    return ach_id if (mask_1d[ach_id] and p_ach >= p_atk) else atk_id
            if self.skill_prob_thresholds:
                best_skill = None
                for name, thresh in self.skill_prob_thresholds.items():
                    if name not in MACRO_INDEX:
                        continue
                    idx = MACRO_INDEX[name]
                    if mask_1d[idx]:
                        p_val = float(probs[idx].item())
                        if p_val >= float(thresh) and (best_skill is None or p_val > best_skill[0]):
                            best_skill = (p_val, idx)
                if best_skill is not None:
                    return best_skill[1]

        # 2) 混合解码：若配置了 move_temp > 0，且胜出动作属于纯移动/转向类，则在移动类内低温采样打破死锁，
        #    而所有技能动作保持确定性 argmax。
        if self.move_temp > 0.0 and argmax_idx in MOVEMENT_MACRO_IDS:
            move_ids = [idx for idx in MOVEMENT_MACRO_IDS if mask_1d[idx]]
            if move_ids:
                m_logits = logits_1d[move_ids] / self.move_temp
                m_probs = torch.softmax(m_logits, dim=-1).detach().cpu().numpy()
                m_probs = m_probs / max(float(m_probs.sum()), 1e-8)
                return int(self.rng.choice(move_ids, p=m_probs))

        if self.deterministic:
            return argmax_idx
        dist = torch.distributions.Categorical(logits=logits_1d)
        return int(dist.sample().item())

    def choose(self, observation, state):
        import torch

        # 基于学生可观测的火把消耗记录维护冷却看门狗，防止旧权重在密闭庇护所里反复插火把
        if self.torch_cooldown > 0:
            if self.mem.torches_placed > self._seen_torches_placed:
                self._seen_torches_placed = self.mem.torches_placed
                self._torch_cooldown_left = self.torch_cooldown
            elif self._torch_cooldown_left > 0:
                self._torch_cooldown_left -= 1

        if self.water_guard and state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"

        from mc_rl.models import to_tensors

        vec = vectorize(state, self.task_index, len(TASKS))
        pov = pov_array(observation, self.pov_size)
        pov, vec = self.stacker.push_and_pack(
            pov, vec, self.mem.ticks, state.get("yaw", 0.0), state.get("pitch", 0.0)
        )
        if self.pursuit is not None:
            track = self.pursuit.features(pov, state)
            state["pursuit"] = track.tolist()
            vec = np.concatenate((vec, track))
        mask = action_mask(state)
        if self._torch_cooldown_left > 0:
            mask[MACRO_INDEX["place_torch"]] = False
        batch = {
            "vec": vec[None],
            "pov": pov[None],
            "mask": mask[None],
        }
        use_custom_decode = (
            self.move_temp > 0.0 or self.attack_prob_threshold > 0.0 or bool(self.skill_prob_thresholds)
        )
        with torch.no_grad():
            tensors = to_tensors(batch, self.device)
            if self.gru_hidden > 0:
                logits, _, new_hx = self.model.forward_with_state(tensors, hx=self._hx)
                self._hx = new_hx
                if use_custom_decode:
                    idx = self._select_action_from_logits(logits[0], mask, state)
                elif self.deterministic:
                    idx = int(torch.argmax(logits, dim=-1)[0].item())
                else:
                    idx = int(torch.distributions.Categorical(logits=logits).sample()[0].item())
                return MACROS[idx]
            if use_custom_decode:
                logits, _ = self.model(tensors)
                return MACROS[self._select_action_from_logits(logits[0], mask, state)]
            action, _, _ = self.model.act(tensors, deterministic=self.deterministic)
        return MACROS[int(action[0])]


class RandomMacroAgent(MacroAgent):
    def __init__(self, task="survive_day", seed=0, water_guard=False):
        self.rng = np.random.default_rng(seed)
        self.water_guard = water_guard
        super().__init__(task)

    def choose(self, observation, state):
        if self.water_guard and state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"
        valid = np.nonzero(action_mask(state))[0]
        return MACROS[int(self.rng.choice(valid))]


class DaytimeScript(MacroAgent):
    """作业基线 2：sun > 0.5 时转向+挥击直到有原木；合成木板、木棍、工作台；然后蹲下。

    循环动作：3 拍集中挥击（144 攻击刻 > 徒手砍断原木所需约 60 刻）→ 右转 15°；
    扫约 90° 没砍到新原木就跳走 8 拍（约 13 格，可上一格台阶）换位置再扫。
    拿到 2 根原木后依次合成木板、木棍、工作台，之后一直蹲下。不进食、不打怪、不挖洞。
    """

    def __init__(self, task="survive_day"):
        super().__init__(task)
        self.turns = 0
        self.last_log = 0
        self.steps_since_log = 0
        self.walk_left = 0
        self.safety_actions = 0

    def reset(self):
        super().reset()
        self.turns = 0
        self.last_log = 0
        self.steps_since_log = 0
        self.walk_left = 0
        self.safety_actions = 0

    def choose(self, observation, state):
        # 防溺水守卫：氧气不足说明在往下沉，跳走离开水面（与框架 policy_safe 同款守卫）。
        if state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"
        # 工作台要 4 木板、木棍要 2 木板，共 6 木板 = 2 根原木，所以凑 2 根再开始合成。
        if state["sun"] > 0.5 and state["log"] < 2:
            if state["log"] > self.last_log:
                self.last_log = state["log"]
                self.steps_since_log = 0
                self.walk_left = 0
            if self.walk_left > 0:
                self.walk_left -= 1
                if state["stuck"] >= 3:
                    return "turn_right_big"   # 被地形挡住：转 60° 绕行
                return "forward_jump"         # 边走边跳，能上一格台阶
            self.steps_since_log += 1
            step = self.turns % 4
            self.turns += 1
            if step == 3:
                return "turn_right"   # 每 4 拍转 15°（3 拍集中挥击 = 144 攻击刻）
            if self.steps_since_log >= 24:
                # 扫约 90°（6 次爆点 ≈ 1000 刻）没砍到：跳走 8 拍（约 13 格）换位置再扫
                self.steps_since_log = 0
                self.walk_left = 8
                return "forward_jump"
            return "chop"             # 集中挥击：144 攻击刻 > 徒手砍断原木的约 60 刻
        if state["log"] >= 1 and state["planks"] < 6:
            return "craft_planks"     # 每次把 1 根原木合成 4 块木板
        if state["planks"] >= 2 and state["stick"] < 4:
            return "craft_stick"
        if state["planks"] >= 4 and state["crafting_table"] < 1:
            return "craft_table"
        return "sneak"                # 合成完工作台后蹲下；夜里也只蹲下（不进食、不打怪、不挖洞）
