"""评测接口 agent(observation, env) -> action 的几种实现。

- PolicyAgent：学到的网络（只用标准观测），内部自己维护 EpisodeMemory 和宏动作展开。
- DaytimeScript：作业要求的白天脚本基线（太阳亮时转向挥击到有原木，合成到工作台后蹲下）。
- RandomMacroAgent：在合法宏动作里均匀随机，作为“去掉学习模块”的消融对照。
宏动作会展开成多个底层动作；评测接口每次只要一个，所以这里排队逐个发出。
"""

import numpy as np

from mc_rl.features import EpisodeMemory, pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, action_mask, expand
from mc_rl.task_env import merge_action
from mc_rl.tasks import TASK_INDEX, TASKS


TRAIN_REPEAT = 8  # 训练时的动作重复；评测环境的 action_repeat 不同时在这里补齐
HIGH_LEVEL = ("craft", "equip", "place", "nearbyCraft", "nearbySmelt")


class MacroAgent:
    """把“选宏动作”的策略包装成评测接口 agent(observation, env) -> action。

    - 每个新环境（survive_day.evaluate 每个种子新建一个环境）自动重置记忆，避免上一局的时钟、出生点、工作台位置串进来。
    - 宏动作按训练时的 8 刻/拍展开；评测环境 action_repeat=1 时把每拍拆成 8 个底层动作发出
      （合成/装备/放置只在第一刻发），所以 action_repeat=1 和 8 下行为一致。
    """

    def __init__(self, task="survive_day", action_repeat=TRAIN_REPEAT, pov_size=64):
        self.task_index = TASK_INDEX[task]
        self.action_repeat = action_repeat
        # 评测脚本读这个属性决定给多大的画面；老提交没有时用默认 64。
        self.pov_size = pov_size
        self._env = None
        self.reset()

    def reset(self):
        self.mem = EpisodeMemory()
        self.queue = []
        self.prev_state = None
        self.pending = None
        self.macros = []
        self._last_place = None
        self.safety_actions = 0

    def _action(self, override, observation, env):
        item = override.get("place")
        if item and item != "none":
            self._last_place = (item, snapshot(observation, self.mem))
        return merge_action(env.action_space.no_op(), override)

    def choose(self, observation, state):
        raise NotImplementedError

    def _emit(self, steps, repeat):
        factor = max(1, TRAIN_REPEAT // max(1, int(repeat)))
        out = []
        for override in steps:
            for copy in range(factor):
                if copy == 0:
                    out.append(override)
                else:
                    out.append({k: v for k, v in override.items() if k not in HIGH_LEVEL})
        return out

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
                elif item in ("dirt", "cobblestone") and self.pending == "seal_above":
                    self.mem.sealed += 1
            # repeat=1 时服务端背包确认可能迟一两刻；保留到这一拍的排队动作结束。
            if consumed or not self.queue:
                self._last_place = None
        if self.queue:
            return self._action(self.queue.pop(0), observation, env)
        state = snapshot(observation, self.mem)
        if self.pending is not None and self.prev_state is not None:
            macro = self.pending
            self.mem.observe(state, macro=macro)
            state = snapshot(observation, self.mem)
        name = self.choose(observation, state)
        self.macros.append(name)
        self.pending = name
        self.prev_state = state
        steps = expand(name, state, TRAIN_REPEAT)
        self.mem.ticks += TRAIN_REPEAT * len(steps)
        self.mem.decisions += 1
        actions = self._emit(steps, repeat)
        self.queue = actions[1:]
        return self._action(actions[0], observation, env)


class PolicyAgent(MacroAgent):
    def __init__(self, model, task="survive_day", device="cpu", deterministic=False, seed=0,
                 pov_size=64, water_guard=False):
        self.model = model.to(device).eval()
        self.device = device
        self.deterministic = deterministic
        self.water_guard = water_guard
        self.rng = np.random.default_rng(seed)
        import torch

        torch.manual_seed(seed)  # 采样可复现
        super().__init__(task, pov_size=pov_size)

    def choose(self, observation, state):
        import torch

        if self.water_guard and state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"

        from mc_rl.models import to_tensors

        batch = {
            "vec": vectorize(state, self.task_index, len(TASKS))[None],
            "pov": pov_array(observation, self.pov_size)[None],
            "mask": action_mask(state)[None],
        }
        with torch.no_grad():
            action, _, _ = self.model.act(to_tensors(batch, self.device), deterministic=self.deterministic)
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
