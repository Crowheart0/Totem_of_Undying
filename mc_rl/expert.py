"""模仿学习的老师：看特权观测（方块网格、实体、准星）的脚本专家。

输出宏动作名字。学生策略只拿标准观测去模仿它，所以评测时不需要特权信息。
没有特权观测时退化成盲走 + 时钟循环。
"""

import math
from collections import defaultdict, deque

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import ANIMALS, MEAT_DROPS, MIN_ANIMAL_PX, MIN_DROP_PX, estimated_pixel_size

EYE = 1.62
REACH = 4.0
NIGHT_START = 13000
WATER = 7
LAVA = 8
ANIMAL_AIM_HEIGHT = {"Cow": 0.8, "Pig": 0.45, "Sheep": 0.6, "Chicken": 0.3, "Rabbit": 0.25}
LARGE_ANIMALS = frozenset({"Cow", "Pig", "Sheep"})
HUNT_MAX_DIST = 10.0
DROP_MAX_DIST = 5.0
HUNT_FOV_H_HALF = 45.0
HUNT_FOV_H_CLOSE = 65.0
HUNT_FOV_V_HALF = 42.0


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def target_angles(dx, dy, dz):
    """MC 约定：yaw 0 朝 +z，yaw 90 朝 -x；pitch 正值向下看。"""
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


class Expert:
    def __init__(self, seed=0, eat_below=15, shelter_tick=10800, hunt_until=9000, safe_shelter_tick=2400,
                 chop_reach=2.4, use_attack_chase=True, pov_size=64):
        self.rng = np.random.default_rng(seed)
        self.safe_shelter_tick = safe_shelter_tick
        self.eat_below = eat_below
        self.shelter_tick = shelter_tick
        self.hunt_until = hunt_until
        self.chop_reach = float(chop_reach)
        self.use_attack_chase = bool(use_attack_chase)
        self.pov_size = int(pov_size)
        self.reset(None)

    def reset(self, task):
        self.task = task
        self.scan_turns = 0
        self.home_detour_at = None
        self.walk_history = deque(maxlen=36)
        self.seal_tries = 0
        self.dig_stalls = 0
        self._last_dig_check = None
        self.torch_place_tries = 0
        self.target = None
        self.best_dist = 0.0
        self.no_progress = 0
        self.chops = 0
        self.blacklist = set()
        self.attempts = defaultdict(int)
        self.last_gain = 0.0
        self.turn_dir = 1
        self.avoid_turns = 0
        self.avoid_cooldown = 0
        self.swim_escape_steps = 0
        self.swim_progress_origin = None
        self.swim_stall_steps = 0
        self.place_tries = 0
        self.hunt_target = None
        self.hunt_best_dist = 0.0
        self.hunt_tries = 0
        self.hunt_blacklist = []
        self.last_raw_meat = 0.0
        self.mem = None
        self.shaft_anchor = None
        self.committed = False
        self.ground_search = 0

    # ------------------------------------------------------------ 基础动作
    def _turn_towards(self, state, yaw_target):
        diff = wrap(yaw_target - state["yaw"])
        if abs(diff) >= 40:
            return "turn_right_big" if diff > 0 else "turn_left_big"
        if abs(diff) >= 9:
            return "turn_right" if diff > 0 else "turn_left"
        return None

    def _scan_towards(self, state, yaw_target, fov_half=55.0):
        """学生友好转向：目标在视野外时固定顺时针扫描，进入前视野后再按左右精调。

        单帧学生看不到视野外的树/动物，若视野外同时出现左右转标签会导致转向坍缩。
        """
        diff = wrap(yaw_target - state["yaw"])
        if abs(diff) > fov_half:
            return "turn_right_big"
        if abs(diff) >= 40:
            return "turn_right_big" if diff > 0 else "turn_left_big"
        if abs(diff) >= 9:
            return "turn_right" if diff > 0 else "turn_left"
        return None

    def _pitch_towards(self, state, pitch_target, tolerance=10.0):
        diff = pitch_target - state["pitch"]
        if diff > tolerance:
            return "look_down"
        if diff < -tolerance:
            return "look_up"
        return None

    def _go(self, state, priv=None):
        if state["stuck"] >= 2:
            ray = (priv or {}).get("ray")
            # 被树叶、泥土、沙子挡住：直接挖开（徒手挖这些很快），石头挖不动就绕。
            if ray and ray["hit"] == "block" and ray["type"] in ("leaves", "dirt", "sand") and ray["distance"] <= 2.0:
                return "chop"
            # 每 4 拍固定右大转绕行（不翻转方向、不穿插抬头，避免学生卡住时陷入 look_up 死循环）。
            if state["stuck"] % 4 == 0:
                return "turn_right_big"
            return "forward_jump"
        return "forward"

    @staticmethod
    def _grid_cell(state, rx, ry, rz):
        gx = math.floor((state["x"] % 1.0) + rx)
        gy = math.floor((state["y"] % 1.0) + ry)
        gz = math.floor((state["z"] % 1.0) + rz)
        return gx, gy, gz

    def _line_of_sight(self, state, priv, point):
        """检查从眼睛到目标点的视线是否被实心方块或树叶遮挡。返回 (clear, leaf_blocked)。"""
        from mc_rl.privileged import GRID_CELLS, GRID_MAX, GRID_MIN, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return True, False
        dx, dy, dz = point
        vx, vy, vz = dx, dy - EYE, dz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist <= 0.9:
            return True, False
        target_cell = self._grid_cell(state, dx, dy, dz)
        leaf_blocked = False
        step = 0.45
        d = step
        while d < dist - 0.55:
            frac = d / dist
            gx, gy, gz = self._grid_cell(state, vx * frac, EYE + vy * frac, vz * frac)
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
            d += step
        return True, leaf_blocked

    def _wall_ahead(self, state, priv):
        """紧邻身前（0.85 格）且在 64×64 视野正中明显可见的双层地形石墙/土壁（不含树干与树叶）。"""
        from mc_rl.privileged import GRID_CELLS, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        yaw = math.radians(state["yaw"])
        gx, _, gz = self._grid_cell(state, -math.sin(yaw) * 0.85, 0.0, math.cos(yaw) * 0.85)
        feet = int(grid[grid_index(gx, 0, gz)])
        head = int(grid[grid_index(gx, 1, gz)])
        above = int(grid[grid_index(gx, 2, gz)])
        solid = (0, 4, 5, 6, 9)
        return head in solid or (feet in solid and above in solid)

    def _should_avoid_ahead(self, state, priv, sprint=False):
        """统一避障与反原地打转冷却：避免在狭小沙洲/坑洞里连续无限 turn_right_big。"""
        # 冷却只作用于普通墙壁，不能放行水、岩浆或深坑。
        if self._hazard_ahead(state, priv, sprint=sprint):
            return True
        if self.avoid_turns >= 4:
            self.avoid_cooldown = 8
            self.avoid_turns = 0
        if self.avoid_cooldown > 0:
            self.avoid_cooldown -= 1
            return False
        blocked = self._wall_ahead(state, priv)
        self.avoid_turns = self.avoid_turns + 1 if blocked else 0
        return blocked

    def _hazard_ahead(self, state, priv, sprint=False):
        """正前方贴近的水、岩浆，或紧挨脚下的 4 格深坑；疾跑时扩大前瞻以防跳崖摔死。"""
        from mc_rl.privileged import GRID_CELLS, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        yaw = math.radians(state["yaw"])
        hazard = False
        dists = (0.9, 1.8, 2.8) if sprint else (0.9, 1.6, 2.1)
        for dist in dists:
            gx, _, gz = self._grid_cell(state, -math.sin(yaw) * dist, 0.0, math.cos(yaw) * dist)
            column = [int(grid[grid_index(gx, gy, gz)]) for gy in (-3, -2, -1, 0)]
            if column[2] in (WATER, LAVA) or column[3] in (WATER, LAVA):
                hazard = True
            if all(code == 1 for code in column):
                hazard = True
        return hazard

    @staticmethod
    def _unsafe_excavation(priv):
        """开挖前检查周围两格内有无水或岩浆，避免挖进暗渠/河岸。"""
        from mc_rl.privileged import GRID_CELLS, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        return any(int(grid[grid_index(x, y, z)]) in (WATER, LAVA)
                   for x in range(-2, 3) for z in range(-2, 3) if abs(x) + abs(z) <= 2
                   for y in (-3, -2, -1, 0, 1))

    def _climb_out(self, state, priv):
        """深洞内水平出生点可能位于头顶。优先爬一格高的台阶，避开继续下坡。"""
        from mc_rl.privileged import GRID_CELLS, grid_index

        if state.get("stuck", 0) >= 3 or state.get("no_progress", 0) >= 6:
            return "turn_right_big"
        if abs(state["pitch"]) > 20:
            return "look_level"
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return "forward_jump"
        # 先检查正前方、一拍能转到的左右方向。双层墙、液体和下坡都不作为落脚点。
        level = None
        for delta, action in ((0, "forward_jump"), (60, "turn_right_big"), (-60, "turn_left_big")):
            angle = math.radians(state["yaw"] + delta)
            x, _, z = self._grid_cell(state, -math.sin(angle) * 1.1, 0, math.cos(angle) * 1.1)
            ground, feet, head, above = (int(grid[grid_index(x, y, z)]) for y in (-1, 0, 1, 2))
            if head != 1:
                continue
            if feet in (4, 5, 6, 9) and above == 1:
                return action
            if feet == 1 and ground not in (1, WATER, LAVA) and level is None:
                level = action
        return level or "turn_right_big"

    def go_home(self, state, mem, priv=None):
        """朝出生点方向边跳边走（跳可以游泳、爬坡）。"""
        if state.get("air", 300) >= 290:
            if state.get("dy", 0) < -8 and state.get("sky", 1) < 0.5:
                return self._climb_out(state, priv)
            # 上下跳会重置 no_progress，水平 stuck 仍可识别贴墙。换向后先尝试绕行一步。
            decision = getattr(mem, "decisions", 0)
            if state.get("stuck", 0) >= 3:
                self.home_detour_at = decision + 1
                return "turn_right_big"
            if decision == self.home_detour_at and getattr(mem, "last_macro", None) == "turn_right_big":
                return self._climb_out(state, priv)
        if mem is None or mem.spawn is None:
            return "forward_jump"
        dx, dz = mem.spawn[0] - state["x"], mem.spawn[2] - state["z"]
        turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
        if turn and math.hypot(dx, dz) > 2:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "forward_jump"

    def swim_ashore(self, state, priv):
        """水中朝能站立的最近岸边游，找不到岸时继续浮升并向前游。"""
        from mc_rl.privileged import GRID_CELLS, GRID_MIN, GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        low_air = state["air"] < 290
        if grid is None or len(grid) != GRID_CELLS:
            return "forward_jump" if low_air else None
        if not low_air and all(int(grid[grid_index(0, dy, 0)]) != WATER for dy in (-1, 0)):
            self.swim_escape_steps = 0
            self.swim_progress_origin = None
            self.swim_stall_steps = 0
            return None
        x, z = state["x"], state["z"]
        origin = self.swim_progress_origin
        if origin is None or math.hypot(x - origin[0], z - origin[1]) >= 1.5:
            self.swim_progress_origin = (x, z)
            self.swim_stall_steps = 0
        else:
            self.swim_stall_steps += 1
        if self.swim_escape_steps:
            self.swim_escape_steps -= 1
            return "forward_jump"
        if state["stuck"] >= 8 or self.swim_stall_steps >= 12:
            self.swim_stall_steps = 0
            self.swim_escape_steps = 10
            return "turn_right_big"

        nx, ny, nz = GRID_SHAPE
        blocks = np.asarray(grid).reshape(ny, nz, nx)
        # 岸边需要能站的地面和上方两格空气。
        shore = np.isin(blocks[:-2], (4, 5, 9)) & (blocks[1:-1] == 1) & (blocks[2:] == 1)
        if not low_air:
            # 已能换气时先找能一步跨上的岸边，避免一直跳向两格高的岸壁。
            shore[1 - GRID_MIN[1]:] = False
        shore[:, -GRID_MIN[2], -GRID_MIN[0]] = False
        if shore.any():
            y, z, x = np.nonzero(shore)
            dx = x + GRID_MIN[0] + 0.5 - state["x"] % 1
            dz = z + GRID_MIN[2] + 0.5 - state["z"] % 1
            dy = y + GRID_MIN[1] + 1
            best = np.argmin(np.hypot(dx, dz) + np.abs(dy))
            turn = self._turn_towards(state, math.degrees(math.atan2(-dx[best], dz[best])))
            if turn:
                return turn
        return "forward_jump"

    def sprint_jump(self, state, priv):
        if self.in_danger(state):
            return self.go_home(state, self.mem, priv)
        if state["stuck"] >= 2 and int(state["stuck"]) % 2 == 0:
            return "turn_right_big"
        if self._hazard_ahead(state, priv, sprint=True):
            return "turn_right_big"
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "sprint_jump"

    def in_danger(self, state):
        # 仅缺氧或掉入无天空深洞才算危险；晴天走下海拔较低的山谷不应锁死在 go_home。
        return state["air"] < 290 or (state["dy"] < -8 and state.get("sky", 1.0) < 0.5)

    def wander(self, state, priv=None):
        """没有目标时的探索：沿固定顺时针方向避障、躲水和悬崖（去除隐藏取模与随机转向，保证学生可模仿）。"""
        if self.in_danger(state):
            return self.go_home(state, self.mem, priv)
        if abs(state["pitch"]) > 20:
            return "look_level"
        if self._should_avoid_ahead(state, priv):
            return "turn_right_big"
        if state.get("no_progress", 0) >= 6:
            return "turn_right_big"
        return self._go(state, priv)

    # ------------------------------------------------------------ 技能
    def _key(self, state, point):
        return (math.floor(state["x"] + point[0]), math.floor(state["y"] + point[1]), math.floor(state["z"] + point[2]))

    def _block_priority(self, state, priv, point):
        """学生友好目标打分：优先选择前视野内、视线未被实心方块/树叶遮挡的目标。"""
        yaw, _, horiz = target_angles(*point)
        ang = abs(wrap(yaw - state["yaw"]))
        clear, leaf_blocked = self._line_of_sight(state, priv, point)
        score = horiz + 0.6 * abs(point[1] - 1.0)
        if ang > 50.0:
            score += 3.5 + 0.02 * ang
        if not clear:
            score += 8.0
        elif leaf_blocked:
            score += 2.0
        return score

    def _reachable_blocks(self, state, priv, kinds, max_horiz=None, require_clear=False):
        points = (priv or {}).get("logs") if kinds == ("log",) else self._blocks(priv, kinds)
        reachable = []
        for point in points or ():
            if not (-0.5 <= point[1] <= 3.6):
                continue
            if max_horiz is not None and math.hypot(point[0], point[2]) > max_horiz:
                continue
            key = self._key(state, point)
            if key not in self.blacklist and self.attempts.get(key, 0) <= 30:
                if require_clear and not self._line_of_sight(state, priv, point)[0]:
                    continue
                reachable.append(point)
        return reachable

    def _pick_up_log(self, state, priv):
        if state["stuck"] >= 8 or self.in_danger(state):
            return None
        drops = [e for e in ((priv or {}).get("entities") or [])
                 if e["name"] == "log" and -1.2 <= e["dy"] <= 2.5
                 and math.hypot(e["dx"], e["dz"]) <= REACH + 1.0]
        reachable = []
        for drop in drops:
            point = (drop["dx"], drop["dy"], drop["dz"])
            key = ("log_drop", *self._key(state, point))
            if self.attempts[key] < 12:
                reachable.append((math.hypot(point[0], point[2]), key, point))
        if not reachable:
            return None
        distance, key, point = min(reachable)
        self.attempts[key] += 1
        yaw, _, _ = target_angles(*point)
        turn = self._scan_towards(state, yaw)
        if turn:
            return turn
        if self._hazard_ahead(state, priv):
            return None
        return "look_level" if abs(state["pitch"]) > 20 else self._go(state, priv)

    def chop_toward(self, state, priv, kinds=("log",)):
        """走到最近的前视野无遮挡目标方块前，贴近对准并砍。没有进展的目标拉黑。"""
        if kinds == ("log",):
            pickup = self._pick_up_log(state, priv)
            if pickup:
                return pickup
        ray = (priv or {}).get("ray")
        # 有网格原木列表时执行近身 chop_reach 限制（默认 2.4 格，64×64 画面树干清晰）；纯射线回退测试保留 REACH。
        chop_limit = self.chop_reach if kinds == ("log",) else REACH
        effective_limit = REACH if (kinds == ("log",) and (priv or {}).get("logs") is None) else chop_limit
        gained = state["log"] + state["cobblestone"] + state["coal"]
        if gained > self.last_gain:
            self.attempts.clear()
            self.chops = 0
        self.last_gain = gained
        # 射线直接命中时可能尚无网格目标。不要把上一次导航的树误拉黑。
        if ray and ray["hit"] == "block" and ray["type"] in kinds and ray["distance"] <= effective_limit:
            self.chops += 1
            if self.chops > 6:
                self.target = None
                self.chops = 0
                return "turn_right_big"
            return "chop"
        self.chops = 0
        reachable = self._reachable_blocks(state, priv, kinds)
        if not reachable:
            return self.wander(state, priv)
        best = min(reachable, key=lambda p: self._block_priority(state, priv, p))
        key = self._key(state, best)
        # 每个目标累计尝试次数（跨目标切换也不清零），太多次还没拿到就拉黑——防止在两根原木之间来回切换卡死
        self.attempts[key] += 1
        if self.attempts[key] > 30:
            self.blacklist.add(key)
            self.target = None
            return "turn_right_big"
        yaw, pitch, horiz = target_angles(*best)
        if key != self.target:
            self.target, self.best_dist, self.no_progress, self.chops = key, horiz, 0, 0
        elif horiz < self.best_dist - 0.25:
            self.best_dist, self.no_progress = horiz, 0
        else:
            self.no_progress += 1
        if self.no_progress > 24:
            self.blacklist.add(key)
            self.target = None
            return "turn_right_big"
        turn = self._scan_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.0:
            if abs(state["pitch"]) > 25:
                return "look_level"
            if self._hazard_ahead(state, priv):
                self.blacklist.add(key)
                self.target = None
                return "turn_right_big"
            return self._go(state, priv)
        if state.get("no_progress", 0) >= 6:
            return "turn_right_big"
        look = self._pitch_towards(state, pitch)
        if look:
            return look
        if ray and ray["hit"] == "block" and ray["type"] == "leaves":
            return "chop"
        if kinds == ("log",):
            return "turn_right_big" if self._hazard_ahead(state, priv) else self._go(state, priv)
        return "forward" if state.get("no_progress", 0) >= 3 else "chop"

    def _blocks(self, priv, kinds):
        from mc_rl.privileged import CODE_NAMES, GRID_MIN, GRID_SHAPE

        grid = (priv or {}).get("grid")
        if grid is None:
            return []
        codes = [code for code, name in CODE_NAMES.items() if name in kinds]
        out = []
        for flat in np.nonzero(np.isin(grid, codes))[0]:
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            off = (priv or {}).get("grid_offset", (0.0, 0.0, 0.0))
            out.append((x + GRID_MIN[0] + 0.5 + off[0], y + GRID_MIN[1] + 0.5 + off[1], z + GRID_MIN[2] + 0.5 + off[2]))
        return out

    def get_sword(self, state, priv, tracker):
        """打猎前先做木剑：徒手一下只掉 1 点血，被打的动物还会被击退、逃跑；木剑约 4 点，3 下就够。"""
        if state["wooden_sword"] >= 1:
            return None
        if tracker.collected["log"] < 3 and state["planks"] < 6:
            return self.chop_toward(state, priv)
        return self.craft_chain(state, want_tools=True, tracker=tracker, sword_first=True, only_tool="sword") \
            or self.chop_toward(state, priv)

    @staticmethod
    def _same_hunt_target(first, second):
        return first[0] == second[0] and math.dist(first[1], second[1]) < 3.0

    def _choose_attack_macro(self, state, priv, distance, has_grid):
        """中近距（1.5–3.2 格）且前方安全时持木剑使用 attack_chase 顺势贴脸追击；贴脸或有障碍时原地 attack。"""
        if (
            has_grid
            and self.use_attack_chase
            and state.get("hand") == "wooden_sword"
            and 1.5 <= distance <= 3.2
            and not self._hazard_ahead(state, priv)
            and not self._wall_ahead(state, priv)
        ):
            return "attack_chase"
        return "attack"

    def hunt(self, state, priv):
        if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
            return "equip_sword"
        raw_meat = state.get("raw_meat", state.get("meat", 0.0))
        if raw_meat > self.last_raw_meat:
            self.hunt_tries = 0
        self.last_raw_meat = raw_meat

        ticks = state.get("ticks", 0.0)
        self.hunt_blacklist = [(target, until) for target, until in self.hunt_blacklist if until > ticks]

        entities = (priv or {}).get("entities") or []
        has_grid = (priv or {}).get("grid") is not None
        candidates = []
        for entity in entities:
            name = entity["name"]
            if name not in (*MEAT_DROPS, *ANIMALS):
                continue
            if not (-1.25 <= entity["dy"] <= 1.25):
                continue
            horiz = math.hypot(entity["dx"], entity["dz"])
            is_drop = name in MEAT_DROPS
            # 真实世界严格遵守 pov_size×pov_size 可视边界：收紧距离 + 投影像素尺寸 + 视野角 + 视线无遮挡，
            # 消除 1–2 像素远距鸡/兔与穿墙/背身转向噪声。
            if has_grid:
                if horiz > (DROP_MAX_DIST if is_drop else HUNT_MAX_DIST):
                    continue
                min_px = MIN_DROP_PX if is_drop else MIN_ANIMAL_PX
                if estimated_pixel_size(name, horiz, pov_size=self.pov_size) < min_px:
                    continue
                aim_y = entity["dy"] + (0.2 if is_drop else ANIMAL_AIM_HEIGHT.get(name, 0.5))
                eyaw, epitch, _ = target_angles(entity["dx"], aim_y, entity["dz"])
                ang_h = abs(wrap(eyaw - state["yaw"]))
                ang_v = abs(epitch - state["pitch"])
                fov_h_limit = HUNT_FOV_H_CLOSE if horiz <= 3.5 else HUNT_FOV_H_HALF
                if ang_h > fov_h_limit or ang_v > HUNT_FOV_V_HALF:
                    continue
                clear, _ = self._line_of_sight(state, priv, (entity["dx"], aim_y, entity["dz"]))
                if not clear:
                    continue
            pos = (state["x"] + entity["dx"], state["y"] + entity["dy"], state["z"] + entity["dz"])
            goal = (name, pos)
            if any(self._same_hunt_target(goal, failed) for failed, _ in self.hunt_blacklist):
                continue
            candidates.append((entity, goal, is_drop, horiz))

        ray = (priv or {}).get("ray")
        if not candidates:
            self.hunt_target, self.hunt_tries = None, 0
            if not self.hunt_blacklist and ray and ray["hit"] == "entity" and ray["type"] in ANIMALS and ray["distance"] <= 3.2:
                return self._choose_attack_macro(state, priv, float(ray["distance"]), has_grid)
            # 持剑找动物时绕过受阻的树叶，避免反复清障却没有离开林下。
            if state.get("stuck", 0) >= 2 and not self.in_danger(state):
                ray_block = ray and ray["hit"] == "block" and ray["distance"] <= 2.0
                if ray_block and ray["type"] in ("leaves", "dirt", "sand"):
                    return "turn_right_big"
            return self.wander(state, priv)

        if ray and ray["hit"] == "entity" and ray["type"] in ANIMALS and ray["distance"] <= 3.2:
            if not any(is_drop for _, _, is_drop, _ in candidates):
                return self._choose_attack_macro(state, priv, float(ray["distance"]), has_grid)

        def _hunt_score(row):
            entity, _, is_drop, horiz = row
            aim_y = entity["dy"] + (0.2 if is_drop else ANIMAL_AIM_HEIGHT.get(entity["name"], 0.5))
            yaw, _, _ = target_angles(entity["dx"], aim_y, entity["dz"])
            ang = abs(wrap(yaw - state["yaw"]))
            score = horiz - (6.0 if is_drop else 0.0)
            if not is_drop and entity["name"] not in LARGE_ANIMALS:
                score += 3.5  # 优先体积更大、64×64 更清晰的牛/猪/羊
            if ang > 40.0:
                score += 2.0 + 0.02 * ang
            return score

        target, goal, is_drop, horiz = min(candidates, key=_hunt_score)
        if self.hunt_target is None or not self._same_hunt_target(goal, self.hunt_target):
            self.hunt_target, self.hunt_best_dist, self.hunt_tries = goal, horiz, 0
        elif horiz < self.hunt_best_dist - 0.25:
            self.hunt_best_dist, self.hunt_tries = horiz, 0
        else:
            self.hunt_tries += 1
        if self.hunt_tries >= 18:
            self.hunt_blacklist.append((goal, ticks + 600.0))
            self.hunt_target, self.hunt_tries = None, 0
            return self.wander(state, priv)

        aim_height = 0.0 if is_drop else ANIMAL_AIM_HEIGHT.get(target["name"], 0.5)
        target_y = target["dy"] + aim_height
        yaw, pitch, horiz = target_angles(target["dx"], target_y, target["dz"])
        turn = self._scan_towards(state, yaw)
        if turn:
            return turn
        distance = math.hypot(horiz, EYE - target_y)
        if is_drop or distance > 3.2:
            if abs(state["pitch"]) > 30 and not (is_drop and horiz <= 2.5):
                return "look_level"
            avoid = self._hazard_ahead if horiz <= 2.5 else self._should_avoid_ahead
            if avoid(state, priv):
                return "turn_right_big"
            return self._go(state, priv)
        look = self._pitch_towards(state, pitch, tolerance=9)
        if look:
            return look
        if ray and ray["hit"] == "block" and ray["distance"] < distance:
            if ray["type"] == "leaves":
                return "chop"
            # 被石头/泥土挡住时不再徒劳挥剑，改为基于学生可观测 stuck / no_progress 绕行靠近
            if state.get("stuck", 0) >= 2 or state.get("no_progress", 0) >= 3:
                return "turn_right_big"
            return self._go(state, priv)
        return self._choose_attack_macro(state, priv, distance, has_grid)

    def eat(self, state):
        if state["hand"] not in MEAT_ITEMS or state.get(state["hand"], 0) < 1:
            return "equip_meat"
        return "eat"

    def craft_chain(self, state, want_tools=False, want_table_placed=True, tracker=None, sword_first=False,
                    only_tool=None):
        """原地完成原木→工作台→工具合成链，减少依赖隐藏 table_placed/table_offset 的异标签冲突。"""
        placed = tracker is not None and tracker.events.get("table_placed", 0) > 0
        need_pickaxe = want_tools and only_tool != "sword" and state["wooden_pickaxe"] < 1
        need_sword = want_tools and only_tool != "pickaxe" and state["wooden_sword"] < 1
        need_any_tool = need_pickaxe or need_sword
        table_near = state.get("table_near", 0.0) > 0.5
        need_table = (want_table_placed and not placed and not table_near) or (need_any_tool and not table_near)

        need_sticks = (2 * int(need_pickaxe) + int(need_sword)) if want_tools else 1
        # 若要同时做两把工具且准备留 1 根备做火把，3 根原木(12木板)天然产出 4 根木棍（4+2+2+3=11木板），剩 1 木板 1 棍。
        need_planks = (4 if need_table and state["crafting_table"] < 1 else 0) + 3 * int(need_pickaxe) + 2 * int(need_sword)
        if state["stick"] < need_sticks:
            need_planks += 2

        if state["log"] >= 1 and state["planks"] < need_planks:
            return "craft_planks"
        if need_table and state["crafting_table"] < 1 and state["planks"] >= 4:
            return "craft_table"
        if state["stick"] < need_sticks and state["planks"] >= 2:
            return "craft_stick"
        if need_table and state["crafting_table"] >= 1:
            fails = int(state.get("place_fails", 0))
            # 完全基于学生可观测的 place_fails 驱动换位重试，消除隐藏 place_tries 取模冲突
            if fails >= 2:
                blocked = state.get("stuck", 0) >= 2 or state.get("no_progress", 0) >= 6
                return "turn_right_big" if fails >= 3 or blocked else "back"
            return "place_table"
        if want_tools and table_near:
            # nearbyCraft 每次都会自动面向估计台位。连续失败时换位，单纯转头会被下一次合成抵消。
            if need_any_tool and state.get("no_progress", 0) >= 6:
                if state.get("stuck", 0) >= 2:
                    return "turn_right_big"
                offset = state.get("table_offset")
                if offset and math.hypot(offset[0], offset[2]) > 2.5:
                    return "forward"
                return "back"
            if sword_first:
                if need_sword and state["planks"] >= 2 and state["stick"] >= 1:
                    return "craft_sword"
                if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
                    return "equip_sword"
            if need_pickaxe and state["planks"] >= 3 and state["stick"] >= 2:
                return "craft_pickaxe"
            if need_sword and state["planks"] >= 2 and state["stick"] >= 1:
                return "craft_sword"
        return None

    def shaft_depth(self, state, tracker=None, use_tracker=False):
        """当前所在竖井的深度：兼容专家自挖点与学生在 DAPG/DAgger 中自挖点（tracker.dig_anchor），防止夜间标签失配。"""
        best = None
        anchors = []
        if self.shaft_anchor is not None:
            anchors.append((self.shaft_anchor, 1.2))
        if use_tracker:
            for src in (tracker, self.mem):
                a = getattr(src, "dig_anchor", None) if src is not None else None
                if a is not None:
                    anchors.append((a, 1.5))
        for a, tol in anchors:
            if math.hypot(state["x"] - a[0], state["z"] - a[2]) <= tol:
                d = a[1] - state["y"]
                if best is None or d > best:
                    best = d
        return best

    def _ground(self, priv):
        """脚下方块的编码（特权网格），没有网格时返回 None。"""
        from mc_rl.privileged import GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return None
        return int(grid[grid_index(0, -1, 0)])

    def _update_dig_stalls(self, state):
        sig = (round(state["y"], 2), state["dirt"] + state["cobblestone"] + state["coal"])
        if self._last_dig_check is not None:
            prev_y, prev_mat = self._last_dig_check
            if prev_y - sig[0] >= 0.5 or sig[1] > prev_mat:
                self.dig_stalls = 0
            else:
                self.dig_stalls += 1
        self._last_dig_check = sig

    def shelter(self, state, tracker, priv=None):
        """在干燥且可挖的地面原地挖 3 格竖井并封顶，有火把时封顶后插火把照明。"""
        depth = self.shaft_depth(state, tracker=tracker, use_tracker=True)
        already_sealed = state["sky"] < 0.5 and state["sealed"] >= 1
        if depth is None and already_sealed:
            t_depth = float(getattr(tracker, "shaft_depth", 0.0)) if tracker is not None else 0.0
            depth = max(2.0, t_depth)
        seal_blocks = state["dirt"] + state["cobblestone"]
        ground = self._ground(priv)
        can_mine = (4, 5, 6) if state["wooden_pickaxe"] >= 1 else (4,)
        completed = already_sealed and (depth is not None and depth >= 2)

        if state["meat"] >= 1 and (state["food"] <= 6 or (completed and state["food"] < self.eat_below)):
            return self.eat(state)
        if depth is not None and depth >= 2:
            self.committed = True
            if completed:
                if state["torch"] >= 1 and state.get("torches_placed", 0) < 1 and state.get("torch_fails", 0) < 2:
                    return "place_torch"
                return "sneak"

        wet = self._unsafe_excavation(priv)
        if depth is None:
            self._last_dig_check = None
            self.dig_stalls = 0
            grid = (priv or {}).get("grid")
            from mc_rl.privileged import GRID_CELLS, grid_index
            if grid is not None and len(grid) == GRID_CELLS:
                three_deep = all(int(grid[grid_index(0, -i, 0)]) in can_mine for i in (1, 2, 3))
            else:
                three_deep = True
            diggable = ground is None or ground in can_mine
            urgent = state.get("ticks", 0.0) >= 11800.0
            # 狭小沙洲/河岸找不到远离水 2 格的干地时，在搜索超限或临近入夜后放宽为“脚下非水/岩浆即可开挖”
            strict_wet = wet and (not urgent) and self.ground_search < 40
            feet_wet = ground in (WATER, LAVA)
            want_better_spot = (
                feet_wet
                or strict_wet
                or (not urgent and self.ground_search < 25 and not three_deep)
                or (not urgent and self.ground_search < 50 and not diggable and seal_blocks < 2)
            )
            if want_better_spot:
                self.ground_search += 1
                return self.wander(state, priv)
            self.shaft_anchor = (state["x"], state["y"], state["z"])
            self.seal_tries = 0
            self.torch_place_tries = 0
            if state["wooden_pickaxe"] >= 1 and state["hand"] != "wooden_pickaxe" and ground not in (None, 4):
                return "equip_pickaxe"
            self._update_dig_stalls(state)
            return "dig_down"

        stone_blocked = ground == 5 and state["wooden_pickaxe"] < 1
        needs_depth = (depth < 3 and not (depth >= 2 and stone_blocked)) or seal_blocks < 1
        if not wet and needs_depth and self.dig_stalls < 4:
            if state["wooden_pickaxe"] >= 1 and state["hand"] != "wooden_pickaxe" and ground not in (None, 4):
                return "equip_pickaxe"
            self._update_dig_stalls(state)
            return "dig_down"
        if depth >= 2 and seal_blocks >= 1 and self.seal_tries < 6:
            self.seal_tries += 1
            return "seal_above"
        if depth >= 2:
            # 井深足够但封顶受阻或停滞：保持低姿态蹲守，避免盲挖进水/洞穴
            return "sneak"
        # 挖不动且深度不足（例如 1 格下遇基岩/水）：放弃旧点换干地
        self.shaft_anchor = None
        self.dig_stalls = 0
        self.ground_search += 1
        return self.wander(state, priv)

    def _craft_torch_step(self, state, priv, allow_chop=True):
        """已有煤炭时补木棍并合成火把；避免缺木棍死循环。"""
        if state["stick"] >= 1:
            return "craft_torch"
        if state["planks"] >= 2:
            return "craft_stick"
        if state["log"] >= 1:
            return "craft_planks"
        return self.chop_toward(state, priv) if allow_chop else None

    # ------------------------------------------------------------ 扩展任务的技能
    def homing(self, state, priv, tracker):
        """先背对出生点走出 24 格，再按“出生点方位”走回去。"""
        home_yaw = state["yaw"] + state.get("home_rel", 0.0)
        if tracker.max_dist < 25:
            if state["dist"] > 3:
                turn = self._turn_towards(state, home_yaw + 180.0)
                if turn:
                    return turn
            return self.wander(state, priv) if state["dist"] <= 3 else self._go(state, priv)
        turn = self._turn_towards(state, home_yaw)
        if turn:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return self._go(state, priv)

    def fight(self, state, priv):
        """夜里对付怪物：躲开苦力怕，其余靠近后挥剑。"""
        entities = (priv or {}).get("entities") or []
        creepers = [e for e in entities if e["name"] == "Creeper" and math.hypot(e["dx"], e["dz"]) < 5]
        if creepers:
            c = creepers[0]
            turn = self._turn_towards(state, math.degrees(math.atan2(c["dx"], -c["dz"])))
            return turn or self._go(state, priv)
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "entity" and ray["type"] in ("Zombie", "Skeleton", "Spider") and ray["distance"] <= 3.2:
            return "attack"
        targets = [e for e in entities if e["name"] in ("Zombie", "Skeleton", "Spider")]
        if not targets:
            return "sneak"
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 1.0, target["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.5:
            return self._go(state, priv)
        return self._pitch_towards(state, pitch, tolerance=15) or "attack"

    def combat(self, state, priv, mem, tracker):
        if state["wooden_sword"] < 1:
            if tracker.collected["log"] < 3:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["hand"] != "wooden_sword":
            return "equip_sword"
        if self.committed or state["life"] < 8:
            return self.shelter(state, tracker, priv)
        if mem.ticks < NIGHT_START - 500:
            if state["dist"] > 12:
                return self.go_home(state, mem, priv)
            return "sneak"
        return self.fight(state, priv)

    def cook(self, state, priv, tracker):
        """木头 -> 木镐 -> 生肉 -> 8 块圆石 -> 工作台旁合成熔炉 -> 放下 -> 烤肉。木板留一块当燃料。"""
        if state["wooden_pickaxe"] < 1:
            if tracker.collected["log"] < 4:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["planks"] + state["log"] + state["coal"] < 1 and state["cooked"] < 1:
            return self.chop_toward(state, priv)  # 留燃料
        if state["raw_meat"] < 1 and state["cooked"] < 1 and self.mem is not None and self.mem.ticks < 4000:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace"] < 1 and not tracker.events.get("furnace_placed"):
            if state["cobblestone"] < 8:
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                reachable = self._reachable_blocks(state, priv, ("stone",), max_horiz=4.0)
                if reachable:
                    return self.chop_toward(state, priv, kinds=("stone",))
                return "dig_down"
            if state["table_near"] < 0.5:
                if state["crafting_table"] >= 1:
                    return "place_table"
                if state["planks"] >= 5:
                    return "craft_table"
                return "craft_planks" if state["log"] >= 1 else self.chop_toward(state, priv)
            return "craft_furnace"
        if state["furnace"] >= 1:
            return "place_furnace"
        if state["raw_meat"] < 1 and state["cooked"] < 1:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace_near"] < 0.5:
            return self.go_to_furnace(state, priv)
        if state["planks"] < 1 and state["log"] >= 1:
            return "craft_planks"
        return "smelt_meat"

    def go_to_furnace(self, state, priv):
        """打猎跑远了：按记下的熔炉位置走回去。"""
        offset = state.get("furnace_offset")
        if not offset:
            return self.wander(state, priv)
        yaw = math.degrees(math.atan2(-offset[0], offset[2]))
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        return self._go(state, priv)

    # ------------------------------------------------------------ 任务入口
    def act(self, state, priv, mem, tracker):
        # 只数实际执行的连续转向。小角度对准也可能形成 360° 循环。
        last = getattr(mem, "last_macro", None)
        turning = last and last.startswith("turn_")
        self.scan_turns = self.scan_turns + 1 if turning else 0
        action = self._decide(state, priv, mem, tracker)
        grid = (priv or {}).get("grid")
        if grid is None or self.committed or state["air"] < 290:
            self.walk_history.clear()
            return action
        # 只在陆地导航中打断反复折返。连续三次回到同一格、同一方向才改变搜索角度。
        if action == "forward" and state.get("sky", 1.0) > 0.5:
            pose = (math.floor(state["x"]), math.floor(state["y"]), math.floor(state["z"]),
                    round(state["yaw"] / 15) % 24)
            if self.walk_history.count(pose) >= 2:
                self.walk_history.clear()
                return "turn_right"
            self.walk_history.append(pose)
        elif not action.startswith("turn_") and action != "forward_jump":
            self.walk_history.clear()
        if self.scan_turns >= 6 and action.startswith("turn_"):
            # 放弃本轮对准，从当前方向开始按 15° 扫描可走的出口。
            if self._hazard_ahead(state, priv) or self._wall_ahead(state, priv):
                return "turn_right"
            return "forward"
        return action

    def _decide(self, state, priv, mem, tracker):
        name = self.task.name
        self.mem = mem
        swim = self.swim_ashore(state, priv)
        if swim:
            return swim
        if state["air"] < 290 and name not in ("shelter", "nightfall", "survive_day"):
            return self.go_home(state, mem, priv)
        if name == "explore":
            return self.wander(state, priv)
        if name == "wood":
            return self.chop_toward(state, priv)
        if name == "craft":
            if tracker.collected["log"] < 3 and state["planks"] < 6 and state["crafting_table"] < 1 \
                    and not tracker.events.get("table_placed"):
                return self.chop_toward(state, priv)
            return self.craft_chain(state, tracker=tracker) or self.chop_toward(state, priv)
        if name == "tools":
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain(state, want_tools=True, tracker=tracker, sword_first=True)
            if step:
                return step
            if state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1:
                return "equip_sword" if state["hand"] != "wooden_sword" else "noop"
            return self.chop_toward(state, priv)
        if name == "hunt":
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "eat":
            if state["meat"] >= 1 and state["food"] < 20:
                return self.eat(state)
            if state["meat"] >= 1:
                return self.sprint_jump(state, priv)  # 满饥饿值吃不下：疾跑跳跃消耗饥饿值
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "shelter":
            return self.shelter(state, tracker, priv)
        if name == "homing":
            return self.homing(state, priv, tracker)
        if name == "combat":
            return self.combat(state, priv, mem, tracker)
        if name == "cook":
            return self.cook(state, priv, tracker)
        if name == "torch":
            if state["wooden_pickaxe"] < 1:
                if tracker.collected["log"] < 3 and state["planks"] < 9 and state["crafting_table"] < 1:
                    return self.chop_toward(state, priv)
                return self.craft_chain(state, want_tools=True, tracker=tracker, only_tool="pickaxe") \
                    or self.chop_toward(state, priv)
            torch_placed = tracker.events.get("torch_placed", 0)
            # 若已放好火把但还没拿到圆石（地表挖煤跳过石层），顺手补挖 1 块石头完成 100 分里程碑并收尾
            if torch_placed >= 1 and tracker.collected["cobblestone"] < 1:
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                if self._reachable_blocks(state, priv, ("stone",)):
                    return self.chop_toward(state, priv, kinds=("stone",))
                depth = self.shaft_depth(state) or 0.0
                if self.dig_stalls < 4 and depth < 6.0 and self._ground(priv) in (None, 4, 5, 6) \
                        and not self._unsafe_excavation(priv):
                    if self.shaft_anchor is None:
                        self.shaft_anchor = (state["x"], state["y"], state["z"])
                    self._update_dig_stalls(state)
                    return "dig_down"
                return self.wander(state, priv)
            placed_cnt = max(int(torch_placed), int(state.get("torches_placed", 0)))
            if state["torch"] >= 1 and placed_cnt < 2:
                tf = int(state.get("torch_fails", 0))
                if tf >= 2:
                    return "turn_right_big" if tf % 2 == 1 else "back"
                return "place_torch"
            if state["coal"] >= 1 and state["torch"] < 1 and placed_cnt < 2:
                return self._craft_torch_step(state, priv, allow_chop=True)
            if state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            if self._reachable_blocks(state, priv, ("coal_ore",)):
                return self.chop_toward(state, priv, kinds=("coal_ore",))
            depth = self.shaft_depth(state) or 0.0
            if self.dig_stalls < 4 and depth < 6.0 and self._ground(priv) in (None, 4, 5, 6) \
                    and not self._unsafe_excavation(priv):
                if self.shaft_anchor is None:
                    self.shaft_anchor = (state["x"], state["y"], state["z"])
                self._update_dig_stalls(state)
                return "dig_down"
            self.shaft_anchor = None
            self.dig_stalls = 0
            return self.wander(state, priv)
        # nightfall / survive_day
        hungry = state["food"] < self.eat_below and state["meat"] >= 1
        return self.survival_strategy(state, priv, mem, tracker, hungry)

    def survival_strategy(self, state, priv, mem, tracker, hungry):
        """白天采木做工具、持剑狩猎并机会主义采地表煤做火把，入夜前挖井封顶并插火把照明。

        尽量基于学生可观测的背包/光照/时钟状态切换阶段，减少隐藏计数器冲突；
        低海拔开阔地形（dy < -8）不阻断入夜庇护。
        """
        depth = self.shaft_depth(state)
        if state["air"] < 290 and depth is None:
            return self.go_home(state, mem, priv)
        # 挖井后保持庇护流程，直到封顶并留在井里；入夜判断优先级高于低海拔回撤。
        if (depth is not None and depth > 0.5) or self.committed or mem.ticks >= self.shelter_tick or state["sun"] < 0.5:
            return self.shelter(state, tracker, priv)
        if self.in_danger(state) and depth is None:
            return self.go_home(state, mem, priv)
        if hungry:
            return self.eat(state)

        hunting_time = mem.ticks < self.hunt_until
        need_sword = hunting_time and state["wooden_sword"] < 1
        need_tools = state["wooden_pickaxe"] < 1 or need_sword
        # 用学生可见的背包与工作台状态推算原木等效进度，减少对隐藏 tracker.collected 的依赖。
        wood_equiv = (
            state["log"]
            + state["planks"] / 4.0
            + state["stick"] / 8.0
            + state["crafting_table"]
            + (1.0 if state.get("table_near", 0.0) > 0.5 else 0.0)
            + state["wooden_sword"]
            + state["wooden_pickaxe"]
        )
        if need_tools and wood_equiv < 3.0 and tracker.collected["log"] < 3:
            return self.chop_toward(state, priv)
        only_tool = None if (need_sword and state["wooden_pickaxe"] < 1) else ("sword" if need_sword else "pickaxe")
        craft = self.craft_chain(state, want_tools=need_tools, tracker=tracker, sword_first=need_sword,
                                 only_tool=only_tool)
        if craft:
            return craft
        if need_tools:
            return self.chop_toward(state, priv)
        if hunting_time and state["wooden_sword"] >= 1 and state["meat"] < 4:
            return self.hunt(state, priv)
        # 机会主义地表采煤与合成火把（绝不深挖，且距入夜留足 400 刻缓冲，不耽误封顶）。
        if state["wooden_pickaxe"] >= 1 and state["torch"] < 1 and mem.ticks < self.shelter_tick - 400:
            if state["coal"] >= 1:
                step = self._craft_torch_step(state, priv, allow_chop=False)
                if step:
                    return step
            elif self._reachable_blocks(state, priv, ("coal_ore",), max_horiz=8.0, require_clear=True):
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                return self.chop_toward(state, priv, kinds=("coal_ore",))
        if state["dist"] > 24:
            return self.go_home(state, mem, priv)
        return self.wander(state, priv)
