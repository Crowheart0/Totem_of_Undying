"""把 MineRL 观测收成标量状态和策略输入。

只读标准观测（survive_day 规格挂的 handler）。特权观测由 mc_rl.privileged 单独解析，
不进入学生策略的输入。
"""

import math

import numpy as np

from survive_day.constants import INVENTORY_ITEMS, MAX_EPISODE_STEPS

# 向量布局冻结的第一版背包/主手列表：新增物品只追加到完整向量末尾，
# 老 checkpoint 的每一列语义都不变。INVENTORY_ITEMS 本身随观测规格扩展，
# 由 snapshot 读观测用；这里两份列表刻意分开。
VECTOR_INVENTORY_ITEMS = (
    "log", "planks", "stick", "crafting_table", "wooden_pickaxe",
    "wooden_sword", "dirt", "cobblestone", "coal", "torch", "furnace",
    "beef", "porkchop", "cooked_beef", "cooked_porkchop",
)
VECTOR_HAND_ITEMS = (
    "air", "wooden_pickaxe", "wooden_sword", "torch",
    "beef", "porkchop", "cooked_beef", "cooked_porkchop", "other",
)

# 新肉类始终追加，保持旧 checkpoint 的输入列语义不变。
APPENDED_MEAT_ITEMS = ("mutton", "chicken", "cooked_mutton", "cooked_chicken",
                       "rabbit", "cooked_rabbit")

# 判定用列表（手持识别、mask、聚合）：包含所有肉。
HAND_ITEMS = VECTOR_HAND_ITEMS[:-1] + APPENDED_MEAT_ITEMS + ("other",)
MEAT_ITEMS = ("cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
              "cooked_rabbit", "beef", "porkchop", "mutton", "chicken", "rabbit")


def _scalar(value, default=0.0):
    if value is None:
        return float(default)
    array = np.asarray(value)
    if array.size == 0:
        return float(default)
    try:
        return float(array.reshape(-1)[0])
    except (TypeError, ValueError):
        return float(default)


def sky_flag(value):
    """can_see_sky 可能是长度 2 的 one-hot，也可能是布尔标量。"""
    array = np.asarray(value).reshape(-1)
    if array.size >= 2:
        return float(array[1] > array[0])
    if array.size == 1:
        return float(bool(array[0]))
    return 0.0


def hand_type(observation):
    hand = ((observation.get("equipped_items") or {}).get("mainhand") or {}).get(
        "type", "air"
    )
    if not isinstance(hand, str):
        array = np.asarray(hand).reshape(-1)
        hand = str(array[0]) if array.size else "air"
    return hand if hand in HAND_ITEMS else ("air" if hand in ("none", "") else "other")


# 主动原地执行的技能宏动作：执行期间水平位移为 0 属正常行为，不应计入卡滞 stuck。
STATIONARY_MACROS = frozenset({
    "noop", "chop", "attack", "use", "sneak",
    "look_up", "look_down", "look_level",
    "craft_planks", "craft_stick", "craft_table", "craft_torch", "craft_furnace",
    "place_table", "place_torch", "place_furnace",
    "craft_pickaxe", "craft_sword", "smelt_meat",
    "equip_sword", "equip_pickaxe", "equip_meat", "eat",
    "dig_down", "seal_above",
})


class EpisodeMemory:
    """一局里由智能体自己记下的量：出生点、步数、工作台位置、封顶次数、伤害历史。

    都来自过去的标准观测和自己发出的动作，评测时同样可以维护。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.ticks = 0
        self.decisions = 0
        self.spawn = None
        self.table_pos = None
        self.furnace_pos = None
        self.sealed = 0
        self.last_life = 20.0
        self.damage_recent = 0.0
        self.last_pos = None
        self.last_yaw = None
        self.stuck = 0
        self.dig_anchor = None
        self.meals = 0
        self.place_table_fails = 0
        self.no_progress = 0
        self._last_progress_sig = None
        self.torches_placed = 0
        self.torch_place_fails = 0

    def observe(self, state, macro=None):
        pos = (state["x"], state["y"], state["z"])
        if self.spawn is None:
            self.spawn = pos
        drop = max(0.0, self.last_life - state["life"])
        self.damage_recent = 0.8 * self.damage_recent + drop
        self.last_life = state["life"]
        moved = 0.0
        dy_moved = 0.0
        cur_yaw = float(state.get("yaw", 0.0))
        yaw_delta = 0.0
        if self.last_yaw is not None:
            yaw_delta = abs((cur_yaw - self.last_yaw + 180.0) % 360.0 - 180.0)
        if self.last_pos is not None:
            moved = math.hypot(pos[0] - self.last_pos[0], pos[2] - self.last_pos[2])
            dy_moved = abs(pos[1] - self.last_pos[1])
            # 主动原地技能或已完成 >=45° 大转换向（脱离原卡滞朝向）均清零 stuck，切断 turn_right_big -> stuck -> turn_right_big 正反馈自锁
            if macro in STATIONARY_MACROS or yaw_delta >= 45.0:
                self.stuck = 0
            else:
                self.stuck = self.stuck + 1 if moved < 0.15 else 0
        if moved >= 0.35 or yaw_delta >= 25.0:
            self.place_table_fails = 0
            self.torch_place_fails = 0
        sig = (
            state.get("log", 0.0), state.get("planks", 0.0), state.get("crafting_table", 0.0),
            state.get("wooden_sword", 0.0), state.get("wooden_pickaxe", 0.0),
            state.get("meat", 0.0), state.get("coal", 0.0), state.get("torch", 0.0),
        )
        if (self._last_progress_sig is not None and sig == self._last_progress_sig
                and moved < 0.15 and dy_moved < 0.4
                and not (yaw_delta >= 45.0 and self.no_progress >= 6)):
            self.no_progress += 1
        else:
            self.no_progress = 0
        self._last_progress_sig = sig
        self.last_pos = pos
        self.last_yaw = cur_yaw

    @staticmethod
    def _front_block(state):
        """place_* 宏动作先把视线压到 50 度再放：方块落在身前约 1.4 格、和脚同高。返回方块中心。"""
        yaw = math.radians(state["yaw"])
        return (state["x"] - math.sin(yaw) * 1.4, state["y"] + 0.5, state["z"] + math.cos(yaw) * 1.4)

    def place_furnace(self, state):
        self.furnace_pos = self._front_block(state)

    @staticmethod
    def _offset(pos, state):
        if pos is None:
            return None
        return (pos[0] - state["x"], pos[1] - state["y"], pos[2] - state["z"])

    @staticmethod
    def _near(offset, radius=4.3):
        if offset is None:
            return False
        dx, dy, dz = offset
        dy -= 1.62
        return math.sqrt(dx * dx + dy * dy + dz * dz) <= radius

    def place_table(self, state):
        """place_table 先把视线压到 50 度再放：方块落在身前约 1.4 格、和脚同高。记下方块中心。"""
        yaw = math.radians(state["yaw"])
        self.table_pos = (state["x"] - math.sin(yaw) * 1.4, state["y"] + 0.5, state["z"] + math.cos(yaw) * 1.4)
        self.place_table_fails = 0

    def record_place_table_fail(self):
        self.place_table_fails = min(self.place_table_fails + 1, 8)

    def record_place_torch(self):
        self.torches_placed += 1
        self.torch_place_fails = 0

    def record_place_torch_fail(self):
        self.torch_place_fails = min(self.torch_place_fails + 1, 8)

    def table_offset(self, state):
        if self.table_pos is None:
            return None
        return (self.table_pos[0] - state["x"], self.table_pos[1] - state["y"], self.table_pos[2] - state["z"])

    def table_near(self, state, radius=4.3):
        """Malmo 的 nearbyCraft 要求工作台离头部 5 格以内并且在视野里；视野由宏动作先对准。"""
        offset = self.table_offset(state)
        if offset is None:
            return False
        dx, dy, dz = offset
        dy -= 1.62
        return math.sqrt(dx * dx + dy * dy + dz * dz) <= radius


def snapshot(observation, memory=None):
    """标准观测 -> 平铺字典。memory 提供出生点和时钟。"""
    life = observation.get("life_stats") or {}
    loc = observation.get("location_stats") or {}
    inventory = observation.get("inventory") or {}
    state = {
        "alive": float(bool(_scalar(life.get("is_alive"), 1.0))),
        "life": _scalar(life.get("life"), 20.0),
        "food": _scalar(life.get("food"), 20.0),
        "saturation": _scalar(life.get("saturation"), 5.0),
        "air": _scalar(life.get("air"), 300.0),
        "xp": _scalar(life.get("xp"), 0.0),
        "sun": _scalar(loc.get("sun_brightness"), 1.0),
        "sky_light": _scalar(loc.get("sky_light_level"), 1.0),
        "light": _scalar(loc.get("light_level"), 15.0),
        "sky": sky_flag(loc.get("can_see_sky", 1)),
        "x": _scalar(loc.get("xpos"), 0.0),
        "y": _scalar(loc.get("ypos"), 64.0),
        "z": _scalar(loc.get("zpos"), 0.0),
        "pitch": _scalar(loc.get("pitch"), 0.0),
        "yaw": _scalar(loc.get("yaw"), 0.0),
        "rain": float(bool(_scalar(loc.get("is_raining"), 0.0))),
        "hand": hand_type(observation),
    }
    for item in INVENTORY_ITEMS:
        state[item] = _scalar(inventory.get(item), 0.0)
    state["meat"] = sum(state[item] for item in MEAT_ITEMS)
    state["raw_meat"] = sum(state[item] for item in
                            ("beef", "porkchop", "mutton", "chicken", "rabbit"))
    state["cooked"] = sum(state[item] for item in
                          ("cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
                           "cooked_rabbit"))
    if memory is not None and memory.spawn is not None:
        state["dy"] = state["y"] - memory.spawn[1]
        state["dist"] = math.hypot(state["x"] - memory.spawn[0], state["z"] - memory.spawn[2])
        state["ticks"] = float(memory.ticks)
        state["sealed"] = float(memory.sealed)
        state["table_near"] = float(memory.table_near(state))
        offset = memory.table_offset(state)
        state["table_offset"] = offset
        state["damage_recent"] = memory.damage_recent
        state["stuck"] = float(memory.stuck)
        state["place_fails"] = float(memory.place_table_fails)
        state["no_progress"] = float(memory.no_progress)
        state["torches_placed"] = float(memory.torches_placed)
        state["torch_fails"] = float(memory.torch_place_fails)
        furnace = memory._offset(memory.furnace_pos, state)
        state["furnace_offset"] = furnace
        state["furnace_near"] = float(memory._near(furnace))
        # 出生点相对朝向的方位角（0 = 正前方），给“回家”用
        dx, dz = memory.spawn[0] - state["x"], memory.spawn[2] - state["z"]
        home_yaw = math.degrees(math.atan2(-dx, dz))
        state["home_rel"] = (home_yaw - state["yaw"] + 180.0) % 360.0 - 180.0
    else:
        state.update(dy=0.0, dist=0.0, ticks=0.0, sealed=0.0, table_near=0.0,
                     damage_recent=0.0, stuck=0.0, place_fails=0.0, no_progress=0.0,
                     torches_placed=0.0, torch_fails=0.0,
                     table_offset=None, furnace_offset=None,
                     furnace_near=0.0, home_rel=0.0)
    return state


VECTOR_NAMES = (
    ("life", 20.0),
    ("food", 20.0),
    ("saturation", 20.0),
    ("air", 300.0),
    ("sun", 1.0),
    ("sky_light", 1.0),
    ("light", 15.0),
    ("sky", 1.0),
    ("pitch", 90.0),
    ("dy", 8.0),
    ("dist", 32.0),
    ("ticks", float(MAX_EPISODE_STEPS)),
    ("sealed", 4.0),
    ("table_near", 1.0),
    ("damage_recent", 10.0),
    ("stuck", 8.0),
)


def _task_counts():
    from mc_rl.tasks import EXTENSION_TASKS, TASKS

    return len(TASKS), len(EXTENSION_TASKS)


# 第一版向量（核心 10 个任务）的长度。之后加的特征和扩展任务 one-hot 都接在它后面，
# 旧检查点只读前 CORE 维（models.ActorCritic 会自动截取），所以向后兼容。
EXTRA_NAMES = ("home_sin", "home_cos", "home_dist", "xp", "night", "furnace_near")


def core_vector_size():
    # 用冻结的第一版列表，保证老 checkpoint 的列语义不变。
    return (len(VECTOR_NAMES) + 2 + len(VECTOR_INVENTORY_ITEMS) +
            len(VECTOR_HAND_ITEMS) + _task_counts()[0])


LOW_AIR_COL = 67
SHELTER_COL = 68
PLACE_FAILS_COL = 69
NO_PROGRESS_COL = 70
TORCH_PLACED_COL = 71
TORCH_FAILS_COL = 72


def encode_no_progress(no_progress):
    """将客观只读的无进展步数编码为单调双区特征，安全打破白天原地空挥/摇头死锁（绝不盲目 forward_jump 跳崖/跳洞）：
    - 0..5 -> [0.00, 0.40]（正常视觉策略区，不打断 2–4 拍正常砍树/攻击）；
    - >=6  -> 0.90（安全顺时针大转 60° 换向脱困；完成后 yaw_delta>=45° 自动重置 no_progress=0）。
    """
    n = max(0, int(round(float(no_progress))))
    if n <= 5:
        return 0.08 * n
    return 0.90


def vector_size(num_tasks=None):
    """完整向量长度（num_tasks 参数只为兼容旧调用，忽略）。

    布局：核心 | 扩展特征 | 扩展任务 one-hot | 追加的肉类维度（v1.1.0）|
          显式阈值标志（low_air, shelter_time）| 放台失败计数（place_fails）|
          无进展相位（no_progress）| 火把已放计数（torches_placed）| 放火把失败计数（torch_fails）。
    新增维度放在最后，老模型只读前 vec_dim 维，天然兼容。
    """
    return (core_vector_size() + len(EXTRA_NAMES) + _task_counts()[1] +
            len(APPENDED_MEAT_ITEMS) + 6)


def task_of_vectors(vec):
    """从一批向量里读出任务编号（TASK_INDEX），兼容旧的核心长度向量和完整长度向量。
    核心任务 one-hot 在 [core-n_core, core)，扩展任务 one-hot 在完整向量的最后 n_ext 维。"""
    vec = np.asarray(vec)
    n_core, n_ext = _task_counts()
    core = core_vector_size()
    task = np.argmax(vec[:, core - n_core:core], axis=1)
    if vec.shape[1] >= core + len(EXTRA_NAMES) + n_ext and n_ext:
        ext = vec[:, core + len(EXTRA_NAMES):core + len(EXTRA_NAMES) + n_ext]
        is_ext = ext.max(axis=1) > 0.5
        task = np.where(is_ext, n_core + np.argmax(ext, axis=1), task)
    return task


def vectorize(state, task_index, num_tasks=None):
    """标量观测 -> 约 [-1, 1] 的向量。背包计数用 log1p，避免 64 块泥土压过一根木棍。

    布局：[核心标量][朝向][背包][主手][核心任务 one-hot] | [扩展特征][扩展任务 one-hot] | [追加肉类]
    """
    n_core, n_ext = _task_counts()
    values = [np.clip(state[name] / scale, -4.0, 4.0) for name, scale in VECTOR_NAMES]
    yaw = math.radians(state["yaw"])
    values += [math.sin(yaw), math.cos(yaw)]
    values += [math.log1p(max(state[item], 0.0)) / 3.0 for item in VECTOR_INVENTORY_ITEMS]
    # 冻结的主手前缀里，后加的羊/鸡肉仍映射到旧的 other 槽位。
    frozen_hand = state["hand"] if state["hand"] in VECTOR_HAND_ITEMS else "other"
    values += [1.0 if frozen_hand == item else 0.0 for item in VECTOR_HAND_ITEMS]
    core = [0.0] * n_core
    if task_index < n_core:
        core[task_index] = 1.0
    values += core
    rel = math.radians(state.get("home_rel", 0.0))
    ticks = state.get("ticks", 0.0)
    values += [
        math.sin(rel), math.cos(rel),
        min(state.get("dist", 0.0), 64.0) / 32.0,
        math.log1p(max(state.get("xp", 0.0), 0.0)) / 4.0,
        1.0 if 12500 <= ticks <= 23000 else 0.0,
        float(state.get("furnace_near", 0.0)),
    ]
    ext = [0.0] * n_ext
    if task_index >= n_core:
        ext[task_index - n_core] = 1.0
    values += ext
    # v1.1.0 追加：羊/鸡肉计数。放最后，老 checkpoint 的列语义不变。
    values += [math.log1p(max(state[item], 0.0)) / 3.0 for item in APPENDED_MEAT_ITEMS]
    # exp 追加：显式低空气与入夜避难阈值、放台失败计数、客观无进展相位与火把放置/失败计数
    # （全部来自标准观测与真实环境结果，不加 last_macro，避免 BC 因果混淆自锁）
    values += [
        1.0 if state.get("air", 300.0) < 292.0 else 0.0,
        1.0 if (ticks >= 10800.0 or state.get("sun", 1.0) < 0.5) else 0.0,
        min(float(state.get("place_fails", 0.0)), 3.0) / 3.0,
        encode_no_progress(state.get("no_progress", 0.0)),
        min(float(state.get("torches_placed", 0.0)), 2.0) / 2.0,
        min(float(state.get("torch_fails", 0.0)), 3.0) / 3.0,
    ]
    return np.asarray(values, dtype=np.float32)


def pov_array(observation, size=64):
    pov = observation.get("pov")
    if pov is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    pov = np.asarray(pov, dtype=np.uint8)
    if pov.shape[0] != size or pov.shape[1] != size:
        rows = np.linspace(0, pov.shape[0] - 1, size).astype(np.int64)
        cols = np.linspace(0, pov.shape[1] - 1, size).astype(np.int64)
        pov = pov[rows][:, cols]
    # MineRL 的 pov 可能是负步长视图（上下翻转），torch.as_tensor 不接受。
    return np.ascontiguousarray(pov)


FRAME_META_PER_STEP = 4


def frame_meta_size(frame_stack=1, include_meta=True):
    """多帧堆叠附加的帧间元数据维度：每对相邻帧 4 维 [Δtick/64, wrap(Δyaw)/180, Δpitch/180, valid]。

    include_meta=False 时只堆叠像素帧不附带 Δtick/Δyaw 元数据，避免 BC 动作惯性泄露。
    """
    fs = max(1, int(frame_stack))
    if not include_meta or fs <= 1:
        return 0
    return (fs - 1) * FRAME_META_PER_STEP


def stacked_vector_size(frame_stack=1, num_tasks=None, include_meta=True):
    return vector_size(num_tasks) + frame_meta_size(frame_stack, include_meta=include_meta)


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


class FrameStacker:
    """跨宏决策点的多帧图像与可选帧间元数据缓存（训练 TaskEnv 与推理 PolicyAgent 共用）。

    窗口按从旧到新排列 [t-(F-1), ..., t]；缺失的历史帧用零图像与零元数据填充。
    frame_stack=1 时直接透传，零额外开销。
    include_meta=False 时仅堆叠 POV 图像而不拼接 Δtick/Δyaw/Δpitch，防止上一步动作泄露造成闭环惯性。
    """

    def __init__(self, frame_stack=1, pov_size=64, include_meta=True):
        self.frame_stack = max(1, int(frame_stack))
        self.pov_size = int(pov_size)
        self.include_meta = bool(include_meta)
        self.buf = []

    def reset(self):
        self.buf.clear()

    def push_and_pack(self, pov, vec, tick, yaw, pitch):
        if self.frame_stack <= 1:
            return pov, vec
        self.buf.append((np.ascontiguousarray(pov, dtype=np.uint8), float(tick), float(yaw), float(pitch)))
        if len(self.buf) > self.frame_stack:
            self.buf.pop(0)
        f = self.frame_stack
        h, w, c = pov.shape
        pov_stack = np.zeros((f, h, w, c), dtype=np.uint8)
        pad = f - len(self.buf)
        for idx, item in enumerate(self.buf):
            pov_stack[pad + idx] = item[0]
        if not self.include_meta:
            return pov_stack, vec
        meta = np.zeros((f - 1) * FRAME_META_PER_STEP, dtype=np.float32)
        for pair in range(f - 1):
            i0 = pair - pad
            i1 = pair + 1 - pad
            if i0 >= 0 and i1 >= 0:
                _, t0, y0, p0 = self.buf[i0]
                _, t1, y1, p1 = self.buf[i1]
                base = pair * FRAME_META_PER_STEP
                meta[base + 0] = float(np.clip(t1 - t0, 0.0, 64.0)) / 64.0
                meta[base + 1] = float(_wrap_deg(y1 - y0)) / 180.0
                meta[base + 2] = float(np.clip(p1 - p0, -180.0, 180.0)) / 180.0
                meta[base + 3] = 1.0
        return pov_stack, np.concatenate([vec, meta]).astype(np.float32)
