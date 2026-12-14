"""训练专用的特权观测。

在 SurviveDayEnvSpec 的子类上多挂三个 Malmo 观测：
- ObservationFromGrid：身边 21×9×21 的方块类型，编码成小整数；
- ObservationFromNearbyEntities：附近的动物、怪物和掉落物，转成相对坐标表；
- ObservationFromRay：准星指着的方块或实体。

只有专家（模仿学习的老师）和训练奖励会读这些量。学生策略的输入只来自标准观测，
评测仍然调用未改动的 survive_day.make_env。不修改 survive_specs.py 和 wrappers.py。
"""

import math

import numpy as np

GRID_MIN = (-10, -3, -10)
GRID_MAX = (10, 5, 10)
GRID_SHAPE = tuple(hi - lo + 1 for lo, hi in zip(GRID_MIN, GRID_MAX))  # x, y, z
GRID_CELLS = GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]

BLOCK_CODES = {
    "air": 1,
    "log": 2,
    "log2": 2,
    "leaves": 3,
    "leaves2": 3,
    "dirt": 4,
    "grass": 4,
    "stone": 5,
    "coal_ore": 6,
    "water": 7,
    "flowing_water": 7,
    "lava": 8,
    "flowing_lava": 8,
    "sand": 9,
    "gravel": 9,
    "tallgrass": 1,
    "double_plant": 1,
    "red_flower": 1,
    "yellow_flower": 1,
}
CODE_NAMES = {0: "other", 1: "air", 2: "log", 3: "leaves", 4: "dirt", 5: "stone",
              6: "coal_ore", 7: "water", 8: "lava", 9: "sand"}

ENTITY_CODES = {
    "Cow": 1, "Pig": 2, "Sheep": 3, "Chicken": 4, "Rabbit": 15,
    "Zombie": 5, "Skeleton": 6, "Creeper": 7, "Spider": 8,
    "beef": 9, "porkchop": 10,
    "mutton": 13, "chicken": 14, "rabbit": 16,
    "log": 17, "log2": 17,
}
ENTITY_NAMES = {v: k for k, v in ENTITY_CODES.items()}
ENTITY_NAMES.update({11: "item", 12: "mob", 17: "log"})
ANIMALS = ("Cow", "Pig", "Sheep", "Chicken", "Rabbit")
MEAT_DROPS = ("beef", "porkchop", "mutton", "chicken", "rabbit")
HOSTILES = ("Zombie", "Skeleton", "Creeper", "Spider", "mob")
MAX_ENTITIES = 24
ENTITY_RANGE = (32, 8, 32)

RAY_HIT = {"none": 0, "block": 1, "entity": 2}


def observed_entity_name(entity):
    """Malmo names dropped entities ``item`` and stores the actual item in ``type``."""
    if "quantity" in entity and entity.get("type"):
        return str(entity["type"])
    return str(entity.get("name", ""))


def grid_index(dx, dy, dz):
    """Malmo 的网格顺序：x 最快，其次 z，最后 y。"""
    x = dx - GRID_MIN[0]
    y = dy - GRID_MIN[1]
    z = dz - GRID_MIN[2]
    return (y * GRID_SHAPE[2] + z) * GRID_SHAPE[0] + x


def encode_block(name):
    return BLOCK_CODES.get(str(name), 0)


def summarize_privileged(raw):
    """raw = {"logs": [(dx, dy, dz)], "entities": [{name, dx, dy, dz}], "ray": dict|None, ...}"""
    out = dict(raw)

    def nearest(points):
        best = None
        for point in points:
            dist = math.sqrt(point[0] ** 2 + point[2] ** 2 + 0.25 * point[1] ** 2)
            if best is None or dist < best:
                best = dist
        return best

    entities = raw.get("entities") or []
    animals = [(e["dx"], e["dy"], e["dz"]) for e in entities if e["name"] in ANIMALS]
    drops = [(e["dx"], e["dy"], e["dz"]) for e in entities if e["name"] in MEAT_DROPS]
    hostiles = [(e["dx"], e["dy"], e["dz"]) for e in entities if e["name"] in HOSTILES]
    out["nearest_log"] = nearest(raw.get("logs") or [])
    out["nearest_animal"] = nearest(animals + drops)
    out["nearest_drop"] = nearest(drops)
    out["nearest_hostile"] = nearest(hostiles)
    return out


def extract(observation):
    """真实环境观测里的编码数组 -> 和 mock_env 相同格式的特权字典。没有特权观测时返回 None。"""
    if "privileged" in observation:
        return observation["privileged"]
    grid = observation.get("priv_grid")
    if grid is None:
        return None
    grid = np.asarray(grid).reshape(-1)
    loc = observation.get("location_stats") or {}
    # 网格偏移是相对脚下方块的；换算到相对玩家精确位置要加上方块原点和玩家位置的差。
    offset = []
    for key in ("xpos", "ypos", "zpos"):
        value = float(np.asarray(loc.get(key, 0.0)).reshape(-1)[0])
        offset.append(math.floor(value) - value)
    logs = []
    if grid.size == GRID_CELLS:
        for flat in np.nonzero(grid == 2)[0]:
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            # 网格坐标是相对脚下方块的；方块中心再加 0.5。
            logs.append((x + GRID_MIN[0] + 0.5 + offset[0], y + GRID_MIN[1] + 0.5 + offset[1],
                         z + GRID_MIN[2] + 0.5 + offset[2]))
    entities = []
    table = np.asarray(observation.get("priv_entities", np.zeros((0, 5)))).reshape(-1, 5)
    for code, dx, dy, dz, valid in table:
        if valid > 0.5:
            entities.append({"name": ENTITY_NAMES.get(int(code), "mob"), "dx": float(dx),
                             "dy": float(dy), "dz": float(dz)})
    ray = None
    ray_arr = np.asarray(observation.get("priv_ray", np.zeros(3))).reshape(-1)
    if ray_arr.size >= 3 and int(ray_arr[0]) != 0:
        hit = "block" if int(ray_arr[0]) == 1 else "entity"
        name = CODE_NAMES.get(int(ray_arr[1]), "other") if hit == "block" else ENTITY_NAMES.get(int(ray_arr[1]), "mob")
        ray = {"hit": hit, "type": name, "distance": float(ray_arr[2])}
    return summarize_privileged({"logs": logs, "entities": entities, "ray": ray, "grid": grid,
                                 "grid_offset": tuple(offset)})


# ---------------------------------------------------------------- 训练期辅助视觉标签

AUX_CLASSES = ("log", "animal", "meat_drop")
AUX_FIELDS = ("visible", "ray_hit", "rel_yaw", "rel_pitch")
AUX_NUM_CLASSES = len(AUX_CLASSES)
AUX_NUM_FIELDS = len(AUX_FIELDS)
_AUX_AIM_HEIGHT = {"Cow": 0.8, "Pig": 0.45, "Sheep": 0.6, "Chicken": 0.3, "Rabbit": 0.25}
_LARGE_ANIMALS = frozenset({"Cow", "Pig", "Sheep"})
# 实体物理包络 (宽, 高)（米）及 64×64 视野下最低可分辨像素阈值（供专家过滤与辅助视觉标签共用）
ENTITY_VISUAL_SIZE = {
    "Cow": (0.9, 1.4),
    "Pig": (0.9, 0.9),
    "Sheep": (0.9, 1.3),
    "Chicken": (0.4, 0.7),
    "Rabbit": (0.4, 0.5),
}
DROP_VISUAL_SIZE = (0.30, 0.30)
MIN_ANIMAL_PX = 3.5
MIN_DROP_PX = 2.6


def estimated_pixel_size(name, distance, pov_size=64, fov_deg=70.0):
    """按针孔透视估算目标在 pov_size×pov_size 画面中的几何平均像素尺寸。"""
    dist = max(float(distance), 0.25)
    w, h = ENTITY_VISUAL_SIZE.get(name, DROP_VISUAL_SIZE if name in MEAT_DROPS else (0.7, 0.9))
    span = math.sqrt(w * h)
    denom = 2.0 * dist * math.tan(math.radians(float(fov_deg) * 0.5))
    return float(pov_size) * span / max(denom, 1e-6)


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _point_angles(dx, dy, dz, eye=1.62):
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(eye - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


def line_of_sight_clear(state, priv, point, eye=1.62):
    """检查从眼睛到目标点之间是否没有实心方块遮挡（返回 (clear, leaf_blocked)）。"""
    grid = (priv or {}).get("grid")
    if grid is None or len(grid) != GRID_CELLS:
        return True, False
    dx, dy, dz = point
    vx, vy, vz = dx, dy - eye, dz
    dist = math.sqrt(vx * vx + vy * vy + vz * vz)
    if dist <= 0.9:
        return True, False
    sx, sy, sz = state.get("x", 0.0) % 1.0, state.get("y", 0.0) % 1.0, state.get("z", 0.0) % 1.0
    target_cell = (math.floor(sx + dx), math.floor(sy + dy), math.floor(sz + dz))
    leaf_blocked = False
    d = 0.45
    while d < dist - 0.55:
        frac = d / dist
        gx = math.floor(sx + vx * frac)
        gy = math.floor(sy + eye + vy * frac)
        gz = math.floor(sz + vz * frac)
        if (gx, gy, gz) == target_cell:
            break
        if not (GRID_MIN[0] <= gx <= GRID_MAX[0] and GRID_MIN[1] <= gy <= GRID_MAX[1]
                and GRID_MIN[2] <= gz <= GRID_MAX[2]):
            break
        code = int(grid[grid_index(gx, gy, gz)])
        if code == 3:
            leaf_blocked = True
        elif code != 1:
            return False, leaf_blocked
        d += 0.45
    return True, leaf_blocked


def compute_aux_targets(state, priv, log_max_dist=10.0, animal_max_dist=10.0, drop_max_dist=5.0,
                        fov_h_half=38.0, fov_v_half=38.0, pov_size=64):
    """基于训练期特权观测构造视觉辅助监督标签。

    返回 (target, valid)，均为 float32[3, 4]：
    - 3 类：0=log, 1=animal, 2=meat_drop
    - 4 列：0=visible, 1=ray_hit, 2=rel_yaw(÷180), 3=rel_pitch(÷90)
    仅用于训练期辅助损失和诊断，绝不进入推理输入。
    """
    target = np.zeros((AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32)
    valid = np.zeros((AUX_NUM_CLASSES, AUX_NUM_FIELDS), dtype=np.float32)
    if priv is None:
        return target, valid

    yaw0 = float(state.get("yaw", 0.0))
    pitch0 = float(state.get("pitch", 0.0))
    ray = priv.get("ray")
    has_ray = "ray" in priv

    # ---- Class 0: log
    if priv.get("logs") is not None:
        valid[0, 0] = 1.0
        if has_ray:
            valid[0, 1] = 1.0
        ray_hit_log = bool(ray and ray.get("hit") == "block" and ray.get("type") == "log"
                           and float(ray.get("distance", 99.0)) <= 4.0)
        if ray_hit_log:
            target[0, 1] = 1.0
        best_log = None
        for pt in priv.get("logs") or ():
            if not (-0.5 <= pt[1] <= 3.6):
                continue
            tyaw, tpitch, horiz = _point_angles(*pt)
            if horiz > log_max_dist:
                continue
            dyaw = _wrap_deg(tyaw - yaw0)
            dpitch = float(np.clip(tpitch - pitch0, -90.0, 90.0))
            if abs(dyaw) > fov_h_half or abs(dpitch) > fov_v_half:
                continue
            clear, leaf_blocked = line_of_sight_clear(state, priv, pt)
            if not clear:
                continue
            # 准星命中优先，其次最近无树叶遮挡原木
            score = horiz + (1.5 if leaf_blocked else 0.0)
            if ray_hit_log:
                score = abs(dyaw) * 0.1 + abs(dpitch) * 0.1 + horiz * 0.3
            if best_log is None or score < best_log[0]:
                best_log = (score, dyaw, dpitch)
        if best_log is not None:
            target[0, 0] = 1.0
            target[0, 2] = best_log[1] / 180.0
            target[0, 3] = best_log[2] / 90.0
            valid[0, 2] = 1.0
            valid[0, 3] = 1.0
        elif ray_hit_log:
            target[0, 0] = 1.0
            valid[0, 2] = 1.0
            valid[0, 3] = 1.0

    # ---- Class 1: animal & Class 2: meat_drop
    entities = priv.get("entities")
    if entities is not None:
        valid[1, 0] = 1.0
        valid[2, 0] = 1.0
        if has_ray:
            valid[1, 1] = 1.0
        ray_hit_animal = bool(ray and ray.get("hit") == "entity" and ray.get("type") in ANIMALS
                              and float(ray.get("distance", 99.0)) <= 3.2)
        if ray_hit_animal:
            target[1, 1] = 1.0
        best_animal = None
        best_drop = None
        for ent in entities:
            name = ent.get("name", "")
            dy = float(ent.get("dy", 0.0))
            if not (-1.5 <= dy <= 1.5):
                continue
            dx, dz = float(ent.get("dx", 0.0)), float(ent.get("dz", 0.0))
            if name in ANIMALS:
                aim_y = dy + _AUX_AIM_HEIGHT.get(name, 0.5)
                tyaw, tpitch, horiz = _point_angles(dx, aim_y, dz)
                if horiz > animal_max_dist or estimated_pixel_size(name, horiz, pov_size=pov_size) < MIN_ANIMAL_PX:
                    continue
                dyaw = _wrap_deg(tyaw - yaw0)
                dpitch = float(np.clip(tpitch - pitch0, -90.0, 90.0))
                if abs(dyaw) > fov_h_half or abs(dpitch) > fov_v_half:
                    continue
                clear, _ = line_of_sight_clear(state, priv, (dx, aim_y, dz))
                if not clear:
                    continue
                score = horiz + (0.0 if name in _LARGE_ANIMALS else 3.0)
                if ray_hit_animal and ray.get("type") == name:
                    score = abs(dyaw) * 0.1 + horiz * 0.2 - 5.0
                if best_animal is None or score < best_animal[0]:
                    best_animal = (score, dyaw, dpitch)
            elif name in MEAT_DROPS:
                tyaw, tpitch, horiz = _point_angles(dx, dy + 0.15, dz)
                if horiz > drop_max_dist or estimated_pixel_size(name, horiz, pov_size=pov_size) < MIN_DROP_PX:
                    continue
                dyaw = _wrap_deg(tyaw - yaw0)
                dpitch = float(np.clip(tpitch - pitch0, -90.0, 90.0))
                if abs(dyaw) > fov_h_half or abs(dpitch) > fov_v_half:
                    continue
                clear, _ = line_of_sight_clear(state, priv, (dx, dy + 0.25, dz))
                if not clear:
                    continue
                if best_drop is None or horiz < best_drop[0]:
                    best_drop = (horiz, dyaw, dpitch)
        if best_animal is not None:
            target[1, 0] = 1.0
            target[1, 2] = best_animal[1] / 180.0
            target[1, 3] = best_animal[2] / 90.0
            valid[1, 2] = 1.0
            valid[1, 3] = 1.0
        elif ray_hit_animal:
            target[1, 0] = 1.0
            valid[1, 2] = 1.0
            valid[1, 3] = 1.0
        if best_drop is not None:
            target[2, 0] = 1.0
            target[2, 2] = best_drop[1] / 180.0
            target[2, 3] = best_drop[2] / 90.0
            valid[2, 2] = 1.0
            valid[2, 3] = 1.0

    return target, valid


# ---------------------------------------------------------------- MineRL handler（需要 minerl）


def _build_handlers():
    from minerl.herobraine.hero import spaces
    from minerl.herobraine.hero.handlers.translation import TranslationHandler

    class _CodedObservation(TranslationHandler):
        name = ""

        def to_string(self):
            return self.name

        def from_universal(self, x):
            return self.space.no_op()

    class GridCodes(_CodedObservation):
        name = "priv_grid"

        def __init__(self):
            super().__init__(spaces.Box(low=0, high=16, shape=(GRID_CELLS,), dtype=np.int8))

        def xml_template(self):
            lo, hi = GRID_MIN, GRID_MAX
            return (
                "<ObservationFromGrid><Grid name=\"priv_grid\">"
                f"<min x=\"{lo[0]}\" y=\"{lo[1]}\" z=\"{lo[2]}\"/>"
                f"<max x=\"{hi[0]}\" y=\"{hi[1]}\" z=\"{hi[2]}\"/>"
                "</Grid></ObservationFromGrid>"
            )

        def from_hero(self, info):
            cells = info.get("priv_grid")
            out = np.zeros(GRID_CELLS, dtype=np.int8)
            if cells:
                out[: len(cells)] = [encode_block(c) for c in cells[:GRID_CELLS]]
            return out

    class EntityTable(_CodedObservation):
        name = "priv_entities"

        def __init__(self):
            super().__init__(spaces.Box(low=-100, high=100, shape=(MAX_ENTITIES, 5), dtype=np.float32))

        def xml_template(self):
            rx, ry, rz = ENTITY_RANGE
            return (
                "<ObservationFromNearbyEntities>"
                f"<Range name=\"priv_entities\" xrange=\"{rx}\" yrange=\"{ry}\" zrange=\"{rz}\"/>"
                "</ObservationFromNearbyEntities>"
            )

        def from_hero(self, info):
            out = np.zeros((MAX_ENTITIES, 5), dtype=np.float32)
            # MineRL 0.4.4 的 FullStats 用小写 xpos/ypos/zpos；原版 Malmo 是 XPos。
            px = info.get("XPos", info.get("xpos"))
            py = info.get("YPos", info.get("ypos"))
            pz = info.get("ZPos", info.get("zpos"))
            rows = []
            for entity in info.get("priv_entities") or []:
                name = observed_entity_name(entity)
                if px is None or name in ("",) or name.startswith("MineRLAgent"):
                    continue
                dx = float(entity.get("x", 0)) - px
                dy = float(entity.get("y", 0)) - py
                dz = float(entity.get("z", 0)) - pz
                if abs(dx) < 0.3 and abs(dz) < 0.3 and abs(dy) < 0.3:
                    continue  # 自己
                code = ENTITY_CODES.get(name)
                if code is None:
                    code = 11 if "quantity" in entity else 12
                rows.append((dx * dx + dz * dz, code, dx, dy, dz))
            rows.sort()
            for index, (_d, code, dx, dy, dz) in enumerate(rows[:MAX_ENTITIES]):
                out[index] = (code, dx, dy, dz, 1.0)
            return out

    class RayObservation(_CodedObservation):
        name = "priv_ray"

        def __init__(self):
            super().__init__(spaces.Box(low=0, high=100, shape=(3,), dtype=np.float32))

        def xml_template(self):
            return "<ObservationFromRay/>"

        def from_hero(self, info):
            sight = info.get("LineOfSight") or {}
            if not sight or not sight.get("inRange", True):
                return np.zeros(3, dtype=np.float32)
            hit = RAY_HIT.get(str(sight.get("hitType", "none")), 0)
            kind = str(sight.get("type", ""))
            code = encode_block(kind) if hit == 1 else ENTITY_CODES.get(kind, 12)
            return np.array([hit, code, float(sight.get("distance", 0.0))], dtype=np.float32)

    return GridCodes, EntityTable, RayObservation


# ---------------------------------------------------------------- 训练期中段开局配置（反向课程，仅用于特权训练环境）

MID_CHAIN_PROFILES = {
    "hunt": {
        "inventory": [
            {"type": "wooden_sword", "quantity": 1},
            {"type": "wooden_pickaxe", "quantity": 1},
            {"type": "planks", "quantity": 2},
            {"type": "stick", "quantity": 2},
        ],
        "mock_near_animals": True,
    },
    "eat": {
        "inventory": [
            {"type": "wooden_sword", "quantity": 1},
            {"type": "beef", "quantity": 3},
        ],
        "food": 12,
        "food_saturation": 0.0,
    },
    "eat_hunt": {
        "inventory": [
            {"type": "wooden_sword", "quantity": 1},
            {"type": "wooden_pickaxe", "quantity": 1},
        ],
        "food": 14,
        "food_saturation": 0.0,
        "mock_near_animals": True,
    },
    "torch": {
        "inventory": [
            {"type": "wooden_pickaxe", "quantity": 1},
            {"type": "stick", "quantity": 4},
            {"type": "coal", "quantity": 2},
            {"type": "cobblestone", "quantity": 1},
            {"type": "dirt", "quantity": 4},
        ],
    },
    "torch_mine": {
        "inventory": [
            {"type": "wooden_pickaxe", "quantity": 1},
            {"type": "stick", "quantity": 4},
            {"type": "planks", "quantity": 4},
        ],
    },
    "shelter_torch": {
        "inventory": [
            {"type": "wooden_pickaxe", "quantity": 1},
            {"type": "wooden_sword", "quantity": 1},
            {"type": "dirt", "quantity": 8},
            {"type": "torch", "quantity": 4},
            {"type": "beef", "quantity": 2},
        ],
        "food": 13,
        "food_saturation": 0.0,
        "start_time": 10800,
    },
}

_AUTO_TASK_PROFILE = {
    "hunt": "hunt",
    "eat": "eat",
    "torch": "torch",
    "shelter": "shelter_torch",
}


def resolve_start_profile(profile_spec, task_name=None):
    """解析训练期中段开局配置：支持 None/'none'、'auto'（按任务匹配）、预置名或自定义 dict。"""
    if profile_spec is None:
        return None
    if isinstance(profile_spec, dict):
        return dict(profile_spec)
    key = str(profile_spec).strip()
    if not key or key.lower() == "none":
        return None
    if key.lower() == "auto":
        mapped = _AUTO_TASK_PROFILE.get(str(task_name or ""))
        return dict(MID_CHAIN_PROFILES[mapped]) if mapped else None
    if key not in MID_CHAIN_PROFILES:
        raise ValueError(f"Unknown start_profile {key!r}; expected 'none', 'auto', or one of {sorted(MID_CHAIN_PROFILES)}")
    return dict(MID_CHAIN_PROFILES[key])


def _build_start_handlers(profile):
    """将 start_profile 转成 Malmo AgentStart handlers（修补 MineRL 0.4.4 StartingFood XML 拼写 bug）。"""
    if not profile:
        return []
    from minerl.herobraine.hero import handlers

    class _FixedStartingFoodAgentStart(handlers.StartingFoodAgentStart):
        def xml_template(self) -> str:
            if self.food_saturation is None:
                return '<StartingFood food="{{ food }}"/>'
            return '<StartingFood food="{{ food }}" foodSaturation="{{ food_saturation }}"/>'

    out = []
    inv = profile.get("inventory")
    if inv:
        out.append(handlers.SimpleInventoryAgentStart(list(inv)))
    if "food" in profile and profile["food"] is not None:
        sat = profile.get("food_saturation")
        out.append(_FixedStartingFoodAgentStart(
            food=int(profile["food"]),
            food_saturation=None if sat is None else float(sat),
        ))
    return out


def build_privileged_spec(world_seed, resolution=(64, 64), start_profile=None):
    """构造训练专用特权 EnvSpec（不启动 Minecraft，便于校验 XML 与按局动态切换 start_profile）。"""
    from minerl.herobraine.hero import handlers
    from survive_day.survive_specs import SurviveDayEnvSpec

    grid_cls, entity_cls, ray_cls = _build_handlers()

    class PrivilegedSurviveDaySpec(SurviveDayEnvSpec):
        def __init__(self, world_seed, resolution=(64, 64), start_profile=None):
            self.start_profile = resolve_start_profile(start_profile)
            super().__init__(world_seed=world_seed, resolution=resolution)

        def create_observables(self):
            return super().create_observables() + [grid_cls(), entity_cls(), ray_cls()]

        def create_agent_start(self):
            return super().create_agent_start() + _build_start_handlers(self.start_profile)

        def create_server_initial_conditions(self):
            start_time = int((self.start_profile or {}).get("start_time", 0))
            if start_time <= 0:
                return super().create_server_initial_conditions()
            return [
                handlers.TimeInitialCondition(allow_passage_of_time=True, start_time=start_time),
                handlers.WeatherInitialCondition("clear"),
                handlers.SpawningInitialCondition(allow_spawning=True),
            ]

    return PrivilegedSurviveDaySpec(world_seed=world_seed, resolution=resolution, start_profile=start_profile)


def make_privileged_env(world_seed, action_repeat=8, strip_reward=False,
                        resolution=(64, 64), start_profile=None):
    """训练环境：标准 SurviveDay 规格 + 三个特权观测 + 可选中段开局。包装器原样复用。"""
    from survive_day.constants import MAX_EPISODE_STEPS
    from survive_day.survive_specs import require_java8
    from survive_day.wrappers import SurviveDayWrapper

    require_java8()
    spec = build_privileged_spec(world_seed=world_seed, resolution=resolution, start_profile=start_profile)
    return SurviveDayWrapper(
        spec.make(),
        action_repeat=action_repeat,
        strip_reward=strip_reward,
        max_episode_steps=MAX_EPISODE_STEPS,
    )


def set_start_profile(env, profile):
    """不重启 Minecraft 切换下一局的训练中段开局配置（仅对 PrivilegedSurviveDaySpec 生效）。"""
    resolved = resolve_start_profile(profile)
    base = env
    for _ in range(10):
        spec = getattr(base, "task", None)
        if spec is not None and hasattr(spec, "start_profile"):
            spec.start_profile = resolved
            return True
        base = getattr(base, "env", None)
        if base is None:
            break
    return False


def set_world_seed(env, seed):
    """不重启 Minecraft 换种子。MineRL 每次 reset 都调用 task.reset()，按规格重建全部 handler，
    SeededWorldGenerator 读的是 spec.world_seed，所以改这个属性即可，下次 reset 生效。"""
    base = env
    for _ in range(10):
        spec = getattr(base, "task", None)
        if spec is not None and hasattr(spec, "world_seed"):
            spec.world_seed = str(seed)
            return True
        base = getattr(base, "env", None)
        if base is None:
            break
    return False
