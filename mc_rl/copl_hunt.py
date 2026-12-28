"""COPL / Plan4MC-inspired pure-neural 2-tick parallel continuous hunting module.

Design grounded in published Minecraft hunting SOTA:
  - PKU-RL/COPL (ECCV 2024): denoised 2D spatial target confidence map + centered
    Gaussian focal features fed explicitly into the policy network.
  - PKU-RL/Plan4MC (NeurIPS 2023) & MineDojo: parallel factorized action heads
    (camera + movement + attack emitted simultaneously at high frequency, stride=2 ticks).

Strict compliance:
  - At test/inference time, COPLHuntPolicy takes ONLY standard MineRL observations
    (64x64 RGB pov + standard proprioceptive state + own action-cooldown counter).
  - ZERO hand-coded hunting rules (no SustainedContact, no PursuitMemory, no scan timers,
    no color heuristics, no privileged coordinates at inference).
  - Privileged info is used strictly inside COPLHuntTeacher & build_target_heatmaps
    during offline demonstration collection / DAgger on disjoint training worlds.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from mc_rl.expert import ANIMAL_AIM_HEIGHT, EYE, LARGE_ANIMALS, Expert, target_angles, wrap
from mc_rl.features import EpisodeMemory, pov_array, snapshot
from mc_rl.hunt_vision import AnimalLocator
from mc_rl.privileged import ANIMALS, GRID_CELLS, MEAT_DROPS, estimated_pixel_size, extract, grid_index
from mc_rl.task_env import merge_action
from survive_day.constants import EVAL_SEEDS

# Strictly isolated holdout & training pools
V8_HOLDOUT_SEEDS = (1822, 1817, 1914, 1824)
# Extra clean val worlds for offline model selection (never trained on, never V8 holdout, never EVAL)
COPL_VAL_SEEDS = (1830, 1833, 1837, 1841, 1845, 1850)

COPL_TRAIN_SEEDS = tuple(
    s
    for s in (
        1816, 1814, 1812, 1723, 1442, 1810,
        *range(1831, 1914),
        *range(1915, 2020),
        *range(1600, 1720),
    )
    if s not in EVAL_SEEDS and s not in V8_HOLDOUT_SEEDS and s not in COPL_VAL_SEEDS
)

assert not (set(COPL_TRAIN_SEEDS) & set(EVAL_SEEDS)), "Leak into EVAL_SEEDS!"
assert not (set(COPL_TRAIN_SEEDS) & set(V8_HOLDOUT_SEEDS)), "Leak into V8_HOLDOUT_SEEDS!"
assert not (set(COPL_TRAIN_SEEDS) & set(COPL_VAL_SEEDS)), "Leak into COPL_VAL_SEEDS!"
assert not (set(COPL_VAL_SEEDS) & set(EVAL_SEEDS)), "Val leak into EVAL_SEEDS!"
assert not (set(COPL_VAL_SEEDS) & set(V8_HOLDOUT_SEEDS)), "Val leak into V8_HOLDOUT_SEEDS!"

STRIDE_TICKS = 2
MAX_DPITCH = 18.0
MAX_DYAW = 24.0
SWORD_COOLDOWN_STEPS = 5  # 5 * 2 = 10 ticks (~0.5s, near full 1.11.2 wooden sword recharge)
STATE_DIM = 14
BIN_NAMES = ("forward", "sprint", "jump", "attack", "equip_sword")


# ---------------------------------------------------------------------------
# 1. Exact 3D -> 2D Camera Projection & 32x32 COPL Target Heatmap (Train-only)
# ---------------------------------------------------------------------------

def project_entity_to_uv(
    dx: float,
    dy: float,
    dz: float,
    aim_h: float,
    yaw_deg: float,
    pitch_deg: float,
    pov_size: int = 64,
    fov_deg: float = 70.0,
) -> Optional[Tuple[float, float, float, float]]:
    """Project world-relative entity point (dx, dy+aim_h, dz) to 64x64 pixel (u, v).

    Minecraft convention:
      yaw=0 -> +Z, yaw=+90 -> -X; pitch>0 looks down.
      Screen +u is right (+yaw), screen +v is down (+pitch).
    Returns (u, v, z_cam, dist_3d) or None if behind camera / outside frame margin.
    """
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    sy, cy = math.sin(yr), math.cos(yr)
    sp, cp = math.sin(pr), math.cos(pr)

    # Orthonormal camera basis in world coordinates
    fx, fy, fz = -sy * cp, -sp, cy * cp           # forward (+z_cam)
    rx, ry, rz = -cy, 0.0, -sy                    # right   (+x_cam -> +u)
    ux, uy, uz = sy * sp, -cp, -cy * sp           # down    (+y_cam -> +v)

    px = float(dx)
    py = float(dy) + float(aim_h) - EYE
    pz = float(dz)

    zc = px * fx + py * fy + pz * fz
    if zc <= 0.15:
        return None
    xc = px * rx + py * ry + pz * rz
    yc = px * ux + py * uy + pz * uz

    half = 0.5 * pov_size
    fl = half / math.tan(math.radians(0.5 * fov_deg))
    u = (half - 0.5) + fl * (xc / zc)
    v = (half - 0.5) + fl * (yc / zc)
    if u < -4.0 or u > pov_size + 3.0 or v < -4.0 or v > pov_size + 3.0:
        return None
    dist = math.sqrt(px * px + py * py + pz * pz)
    return float(u), float(v), float(zc), float(dist)


def build_target_heatmaps(
    state: Dict,
    priv: Optional[Dict],
    los_fn=None,
    pov_size: int = 64,
    map_size: int = 32,
    max_animal_dist: float = 13.5,
    max_drop_dist: float = 7.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build training-only 32x32x3 COPL target heatmaps: [animal, drop, closeness]."""
    hm = np.zeros((3, map_size, map_size), dtype=np.float32)
    meta = {
        "has_animal": 0.0,
        "has_drop": 0.0,
        "nearest_vis_dist": 99.0,
        "best_u": -1.0,
        "best_v": -1.0,
    }
    if not priv:
        return hm, meta

    entities = priv.get("entities") or []
    has_grid = priv.get("grid") is not None
    yaw = float(state.get("yaw", 0.0))
    pitch = float(state.get("pitch", 0.0))
    scale = map_size / float(pov_size)

    yy, xx = np.mgrid[0:map_size, 0:map_size].astype(np.float32)
    best_dist = math.inf

    for ent in entities:
        kind = ent["name"]
        is_animal = kind in ANIMALS
        is_drop = kind in MEAT_DROPS
        if not (is_animal or is_drop):
            continue
        dx, dy, dz = float(ent["dx"]), float(ent["dy"]), float(ent["dz"])
        if abs(dy) > 4.5:
            continue
        horiz = math.hypot(dx, dz)
        if is_animal and horiz > max_animal_dist:
            continue
        if is_drop and horiz > max_drop_dist:
            continue

        aim_h = 0.18 if is_drop else ANIMAL_AIM_HEIGHT.get(kind, 0.5)
        proj = project_entity_to_uv(dx, dy, dz, aim_h, yaw, pitch, pov_size=pov_size)
        if proj is None:
            continue
        u, v, zc, dist = proj
        if u < 0.0 or u >= pov_size or v < 0.0 or v >= pov_size:
            continue

        # Line-of-sight check beyond immediate touch range
        if has_grid and los_fn is not None and horiz > 2.6:
            clear, _ = los_fn(state, priv, (dx, dy + aim_h, dz))
            if not clear:
                continue

        est_px = estimated_pixel_size(kind, max(dist, 0.5), pov_size=pov_size)
        if is_animal and est_px < 2.2:
            continue
        sigma = float(np.clip(0.35 * est_px * scale, 1.0, 3.0)) if is_animal else 1.2
        cx = u * scale
        cy = v * scale
        gauss = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma)).astype(np.float32)
        closeness = float(1.0 / (1.0 + dist / 3.5))

        if is_animal:
            hm[0] = np.maximum(hm[0], gauss)
            meta["has_animal"] = 1.0
        else:
            hm[1] = np.maximum(hm[1], gauss)
            meta["has_drop"] = 1.0
        hm[2] = np.maximum(hm[2], gauss * closeness)

        if dist < best_dist:
            best_dist = dist
            meta["nearest_vis_dist"] = float(dist)
            meta["best_u"] = float(u)
            meta["best_v"] = float(v)

    return hm, meta


# ---------------------------------------------------------------------------
# 2. Pure-Observation State Vector & 2-Tick Parallel Action Execution
# ---------------------------------------------------------------------------

def extract_hunt_state_vec(state: Dict, steps_since_attack: int) -> np.ndarray:
    """14-dim proprioceptive vector strictly from standard MineRL obs + own attack counter."""
    yaw_rad = math.radians(float(state.get("yaw", 0.0)))
    pitch = float(state.get("pitch", 0.0))
    air = float(state.get("air", 300.0))
    dy = float(np.clip(state.get("dy", 0.0), -1.0, 1.0))
    stuck = min(float(state.get("stuck", 0.0)), 6.0) / 6.0
    no_prog = min(float(state.get("no_progress", 0.0)), 10.0) / 10.0
    has_sword = 1.0 if state.get("wooden_sword", 0) >= 1 else 0.0
    hand_sword = 1.0 if state.get("hand") == "wooden_sword" else 0.0
    atk_cd = min(float(steps_since_attack), 8.0) / 8.0
    atk_ready = 1.0 if steps_since_attack >= SWORD_COOLDOWN_STEPS else 0.0
    food = float(state.get("food", 20.0)) / 20.0
    life = float(state.get("life", 20.0)) / 20.0
    return np.array(
        [
            float(np.clip(pitch / 90.0, -1.0, 1.0)),
            math.sin(yaw_rad),
            math.cos(yaw_rad),
            dy,
            float(np.clip(air / 300.0, 0.0, 1.0)),
            1.0 if air < 295.0 else 0.0,
            stuck,
            no_prog,
            has_sword,
            hand_sword,
            atk_cd,
            atk_ready,
            float(np.clip(food, 0.0, 1.0)),
            float(np.clip(life, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def build_stride_overrides(
    dpitch: float,
    dyaw: float,
    forward: int,
    sprint: int,
    jump: int,
    attack: int,
    equip_sword: int,
    stride: int = STRIDE_TICKS,
) -> List[Dict]:
    """Convert parallel continuous+binary action into `stride` raw 1-tick MineRL overrides."""
    dp = float(np.clip(dpitch, -MAX_DPITCH, MAX_DPITCH))
    dy = float(np.clip(dyaw, -MAX_DYAW, MAX_DYAW))
    fwd = 1 if int(forward) else 0
    spr = 1 if (fwd and int(sprint)) else 0
    jmp = 1 if int(jump) else 0
    atk = 1 if int(attack) else 0
    eqp = 1 if int(equip_sword) else 0

    per_p = dp / float(stride)
    per_y = dy / float(stride)
    steps: List[Dict] = []
    for i in range(stride):
        ov: Dict = {}
        if abs(per_p) > 1e-4 or abs(per_y) > 1e-4:
            ov["camera"] = np.array([per_p, per_y], dtype=np.float32)
        if fwd:
            ov["forward"] = 1
        if spr:
            ov["sprint"] = 1
        if jmp:
            ov["jump"] = 1
        if atk and i == 0:
            ov["attack"] = 1
        if eqp and i == 0:
            ov["equip"] = "wooden_sword"
        steps.append(ov)
    return steps


class ParallelHuntEnv:
    """Thin 2-tick parallel-action runner around SurviveDayWrapper(action_repeat=1)."""

    def __init__(self, base_factory, stride: int = STRIDE_TICKS, pov_size: int = 64, start_profile="eat_hunt"):
        self.base_factory = base_factory
        self.stride = int(stride)
        self.pov_size = int(pov_size)
        self.start_profile = start_profile
        self.base = None
        self.seed = None
        self.no_op = None
        self.mem = EpisodeMemory()
        self.state = {}
        self.priv = None
        self.last_raw = None
        self.steps_since_attack = SWORD_COOLDOWN_STEPS

    def _ensure_base(self, seed: int):
        if self.base is not None and seed != self.seed:
            setter = getattr(self.base, "set_seed", None)
            if setter is not None and setter(seed) is not False:
                self.seed = seed
                return
            self.close()
        if self.base is None:
            self.base = self.base_factory(seed)
            self.seed = seed

    def reset(self, seed: int) -> Dict:
        from mc_rl.privileged import resolve_start_profile

        profile = resolve_start_profile(self.start_profile, "survive_day")
        self._ensure_base(seed)
        ps = getattr(self.base, "set_start_profile", None)
        if ps is not None:
            ps(profile)
        raw = self.base.reset()
        self.no_op = self.base.action_space.no_op()
        self.mem = EpisodeMemory()
        self.mem.observe(snapshot(raw))
        self.state = snapshot(raw, self.mem)
        self.priv = extract(raw)
        self.last_raw = raw
        self.steps_since_attack = SWORD_COOLDOWN_STEPS
        return self.get_obs()

    def get_obs(self) -> Dict:
        return {
            "pov": pov_array(self.last_raw, self.pov_size),
            "vec": extract_hunt_state_vec(self.state, self.steps_since_attack),
        }

    def step_parallel(
        self,
        dpitch: float,
        dyaw: float,
        forward: int,
        sprint: int,
        jump: int,
        attack: int,
        equip_sword: int,
    ) -> Tuple[Dict, bool, Dict]:
        overrides = build_stride_overrides(
            dpitch, dyaw, forward, sprint, jump, attack, equip_sword, stride=self.stride
        )
        done = False
        info = {}
        raw = self.last_raw
        executed = 0
        for ov in overrides:
            raw, _, done, info = self.base.step(merge_action(self.no_op, ov))
            executed += 1
            if done:
                break
        self.mem.ticks = int(info.get("survival_steps", self.mem.ticks + executed))
        self.mem.decisions += 1
        cur = snapshot(raw, self.mem)
        self.mem.observe(cur)
        self.state = snapshot(raw, self.mem)
        self.priv = extract(raw)
        self.last_raw = raw
        if int(attack):
            self.steps_since_attack = 0
        else:
            self.steps_since_attack = min(self.steps_since_attack + 1, 20)
        died = self.state["alive"] < 0.5 or not info.get("alive", True)
        return self.get_obs(), bool(done or died), info

    def close(self):
        if self.base is not None:
            try:
                self.base.close()
            finally:
                self.base = None


# ---------------------------------------------------------------------------
# 3. 2-Tick Parallel Continuous Teacher (Training-Only, Student-Imitable!)
# ---------------------------------------------------------------------------

class COPLHuntTeacher(Expert):
    """Smooth 10 Hz continuous-camera + parallel movement/attack teacher.

    Locks onto animals/meat drops ONLY when inside the front 64x64 FOV (or immediate
    short post-hit recoil), so a recurrent visual student can faithfully imitate it.
    """

    def __init__(self, pov_size: int = 64):
        super().__init__(pov_size=pov_size)
        self.reset()

    def reset(self, task=None):
        super().reset(task)
        self.roam_steps = 0
        self.sweep_rem = 0  # Start roaming immediately (avoid standing still -> no_progress deadlock!)
        self.sweep_dir = 1.0
        self.post_hit_steps = 0
        self.avoid_steps = 0
        self.avoid_dir = 1.0
        self.search_pitch = 6.0

    def _in_water(self, state: Dict, priv: Optional[Dict]) -> bool:
        if state.get("air", 300.0) < 292.0:
            return True
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        return any(int(grid[grid_index(0, dy, 0)]) == 7 for dy in (-1, 0))

    def _step_ahead(self, state: Dict, priv: Optional[Dict]) -> bool:
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        yaw = math.radians(float(state["yaw"]))
        gx, _, gz = self._grid_cell(state, -math.sin(yaw) * 1.1, 0.0, math.cos(yaw) * 1.1)
        feet = int(grid[grid_index(gx, 0, gz)])
        head = int(grid[grid_index(gx, 1, gz)])
        return feet not in (1, 7, 8) and head == 1

    def _best_dry_dyaw(self, state: Dict, priv: Optional[Dict]) -> float:
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return 14.0
        best_dyaw = 0.0
        best_score = -1e9
        for cand_dyaw in (-90, -60, -30, 0, 30, 60, 90, 135, -135, 180):
            ang = math.radians(float(state["yaw"]) + cand_dyaw)
            dry_score = 0.0
            for dist in (1.5, 3.0, 5.0):
                gx, _, gz = self._grid_cell(state, -math.sin(ang) * dist, 0.0, math.cos(ang) * dist)
                b0 = int(grid[grid_index(gx, 0, gz)])
                b_1 = int(grid[grid_index(gx, -1, gz)])
                if b0 != 7 and b_1 not in (1, 7, 8):
                    dry_score += 2.0 / dist
                elif b0 == 7:
                    dry_score -= 1.0 / dist
            dry_score -= 0.002 * abs(cand_dyaw)
            if dry_score > best_score:
                best_score = dry_score
                best_dyaw = float(cand_dyaw)
        return float(np.clip(best_dyaw * 0.45, -MAX_DYAW, MAX_DYAW))

    def visible_target(self, state: Dict, priv: Optional[Dict]) -> Optional[Dict]:
        entities = (priv or {}).get("entities") or []
        has_grid = (priv or {}).get("grid") is not None
        yaw_s = float(state.get("yaw", 0.0))
        pitch_s = float(state.get("pitch", 0.0))
        best = None
        best_score = math.inf

        for ent in entities:
            kind = ent["name"]
            if kind not in ANIMALS + MEAT_DROPS:
                continue
            dx, dy, dz = float(ent["dx"]), float(ent["dy"]), float(ent["dz"])
            if abs(dy) > 4.5:
                continue
            horiz = math.hypot(dx, dz)
            is_drop = kind in MEAT_DROPS
            max_d = 7.5 if is_drop else 13.5
            if horiz > max_d:
                continue
            aim_h = 0.18 if is_drop else ANIMAL_AIM_HEIGHT.get(kind, 0.5)
            ty = dy + aim_h
            yaw_t, pitch_t, _ = target_angles(dx, ty, dz)
            # True 3D aim bounded to a sane pitch range (avoid diving to 89 deg underfoot).
            pitch_t = float(np.clip(pitch_t, -38.0, 56.0))
            dyaw = wrap(yaw_t - yaw_s)
            dpitch = pitch_t - pitch_s

            proj = project_entity_to_uv(dx, dy, dz, aim_h, yaw_s, pitch_s, pov_size=self.pov_size)
            in_fov = proj is not None and (0.0 <= proj[0] < self.pov_size and 0.0 <= proj[1] < self.pov_size)
            # Also allow very close melee target just at bottom edge of FOV or immediate post-hit recoil
            close_fov = horiz <= 3.2 and abs(dyaw) <= 50.0 and abs(dpitch) <= 55.0
            post_hit_ok = self.post_hit_steps > 0 and horiz <= 6.5 and abs(dyaw) <= 85.0 and abs(dpitch) <= 60.0
            # Walking onto an animal makes yaw ill-conditioned; keep the lock and turn back.
            underfoot = (not is_drop) and horiz <= 2.0
            if not (in_fov or close_fov or post_hit_ok or underfoot):
                continue
            if has_grid and horiz > 2.6:
                clear, _ = self._line_of_sight(state, priv, (dx, ty, dz))
                if not clear:
                    continue
            dist = math.hypot(horiz, EYE - ty)
            est_px = estimated_pixel_size(kind, max(dist, 0.5), pov_size=self.pov_size)
            if not is_drop and est_px < 2.2 and not post_hit_ok:
                continue
            score = (
                dist
                + 0.45 * abs(dy)
                + (0.0 if (is_drop or kind in LARGE_ANIMALS) else 2.2)
                - (25.0 if is_drop else 0.0)
            )
            if score < best_score:
                best_score = score
                best = {
                    "kind": kind,
                    "is_drop": is_drop,
                    "dyaw": float(dyaw),
                    "dpitch": float(dpitch),
                    "horiz": float(horiz),
                    "dist": float(dist),
                    "in_fov": bool(in_fov),
                }
        return best

    def act_parallel(self, state: Dict, priv: Optional[Dict], steps_since_attack: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (cam=[dpitch, dyaw], bins=[forward, sprint, jump, attack, equip_sword])."""
        cam = np.zeros(2, dtype=np.float32)
        bins = np.zeros(5, dtype=np.float32)

        # 0. Equip sword if needed
        if state.get("wooden_sword", 0) >= 1 and state.get("hand") != "wooden_sword":
            bins[4] = 1.0
            return cam, bins

        # 1. Water escape (smooth swim toward shore)
        if self._in_water(state, priv):
            self.roam_steps = 0
            cam[0] = float(np.clip((-6.0 - state.get("pitch", 0.0)) * 0.35, -10.0, 10.0))
            cam[1] = self._best_dry_dyaw(state, priv)
            bins[0] = 1.0  # forward
            bins[2] = 1.0  # jump (swim up / onto shore)
            return cam, bins

        if self.post_hit_steps > 0:
            self.post_hit_steps -= 1

        ray = (priv or {}).get("ray") or {}
        ray_animal = ray.get("type") in ANIMALS and float(ray.get("distance", 99.0)) <= 3.3
        tgt = self.visible_target(state, priv)

        # 2. Target pursuit & simultaneous melee kill!
        if tgt is not None:
            self.roam_steps = 0
            self.sweep_rem = 0
            self.avoid_steps = 0
            dyaw = tgt["dyaw"]
            dpitch = tgt["dpitch"]

            # Smooth proportional camera servoing (fast convergence without overshoot)
            cam[0] = float(np.clip(dpitch * 0.78, -MAX_DPITCH, MAX_DPITCH))
            cam[1] = float(np.clip(dyaw * 0.80, -MAX_DYAW, MAX_DYAW))

            # Parallel movement. Stop walking only when directly colliding (<0.95m) so yaw
            # does not flip 180 deg while keeping the torso squarely inside sword reach.
            hold_contact = (not tgt["is_drop"]) and tgt["horiz"] <= 0.95
            if hold_contact:
                bins[0] = 0.0
                bins[1] = 0.0
            elif abs(dyaw) <= 55.0:
                if not (tgt["horiz"] > 3.0 and self._hazard_ahead(state, priv)):
                    bins[0] = 1.0  # forward
                    close_melee = (not tgt["is_drop"]) and tgt["horiz"] <= 1.8
                    if (not close_melee) and abs(dyaw) <= 32.0 and (tgt["is_drop"] or tgt["dist"] > 2.2):
                        bins[1] = 1.0  # sprint
                    if state.get("stuck", 0) >= 1 or self._step_ahead(state, priv):
                        bins[2] = 1.0  # jump
                else:
                    # Hazard right in front during chase: sidestep/turn around it
                    cam[1] = 18.0 if dyaw >= 0 else -18.0

            # Parallel attack (true 3D alignment + 1.11.2 sword recharge cadence!)
            in_melee = (
                not tgt["is_drop"]
                and (
                    ray_animal
                    or (
                        tgt["dist"] <= 3.15
                        and abs(dyaw) <= 16.0
                        and abs(dpitch) <= 18.0
                    )
                )
            )
            if in_melee and steps_since_attack >= SWORD_COOLDOWN_STEPS:
                bins[3] = 1.0
                self.post_hit_steps = 14  # 1.4s pursuit memory after landing a hit
            elif ray_animal and steps_since_attack >= SWORD_COOLDOWN_STEPS:
                bins[3] = 1.0
                self.post_hit_steps = 14

            return cam, bins

        # Ray-hit fallback (animal right on crosshair)
        if ray_animal and steps_since_attack >= SWORD_COOLDOWN_STEPS:
            bins[0] = 1.0
            bins[3] = 1.0
            self.post_hit_steps = 12
            return cam, bins

        # 3. No visible target: active forward exploration (never deadlock spinning in place!)
        pitch = float(state.get("pitch", 0.0))
        cam[0] = float(np.clip((4.0 - pitch) * 0.35, -10.0, 10.0))  # gentle 4-deg downward horizon gaze

        if self.avoid_steps > 0:
            self.avoid_steps -= 1
            cam[1] = 20.0 * self.avoid_dir
            # Keep moving/jumping if stuck on a block; only halt briefly for water/cliff hazard
            if not self._hazard_ahead(state, priv):
                bins[0] = 1.0
                if state.get("stuck", 0) >= 1 or self._step_ahead(state, priv):
                    bins[2] = 1.0
            return cam, bins

        if self._should_avoid_ahead(state, priv) or state.get("stuck", 0) >= 2:
            self.avoid_steps = 4
            self.roam_steps = 0
            cam[1] = 20.0 * self.avoid_dir
            if not self._hazard_ahead(state, priv):
                bins[0] = 1.0
                bins[2] = 1.0
            return cam, bins

        self.roam_steps += 1
        # Every 32 steps (~3.2s of sprinting), gently arc 45 deg over 3 steps while keeping momentum
        if 32 <= self.roam_steps <= 34:
            cam[1] = 15.0
        elif self.roam_steps > 34:
            self.roam_steps = 0
        bins[0] = 1.0  # forward
        bins[1] = 1.0  # sprint
        if state.get("stuck", 0) >= 1 or self._step_ahead(state, priv):
            bins[2] = 1.0  # jump
        return cam, bins


# ---------------------------------------------------------------------------
# 4. COPL Pure-Neural Visual Grounding + Recurrent Parallel Policy
# ---------------------------------------------------------------------------

def _make_gaussian_kernel(size: int = 32, sigma: float = 5.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    k = torch.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    return k / k.sum()


def _make_coord_grid(size: int = 32) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([xx, yy], dim=0)  # (2, 32, 32)


class COPLHeatmapNet(nn.Module):
    """32x32 3-channel spatial grounding CNN ([animal, drop, closeness]).

    Shares the exact 7-layer encoder architecture with `AnimalLocator` so we can
    warm-start directly from `weights/best.pt`'s pretrained Minecraft visual encoder.
    """

    def __init__(self):
        super().__init__()
        self.backbone = AnimalLocator()
        # Dilated context blocks widen the receptive field across the 32x32 map
        # so the grounder distinguishes mobs from trees/clouds/grass at close & far range.
        self.ctx1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.ctx2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.map_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 3, 1),
        )

    def load_from_best_pt(self, ckpt_path: str) -> int:
        data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = data.get("state_dict", data)
        prefix = "hunt_branch.vision."
        matched = {}
        own = self.backbone.state_dict()
        for k, v in sd.items():
            if k.startswith(prefix):
                sub = k[len(prefix):]
                if sub in own and own[sub].shape == v.shape:
                    matched[sub] = v
        self.backbone.load_state_dict(matched, strict=False)
        return len(matched)

    def forward(self, pov_uint8_or_float: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Input: (N, 64, 64, 3) uint8/float in [0, 255].
        Returns: (map_logits [N, 3, 32, 32], encoder_feat [N, 32, 32, 32]).
        """
        x = pov_uint8_or_float.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        feat = self.backbone.encoder(x)
        feat = feat + self.ctx1(feat)
        feat = feat + self.ctx2(feat)
        logits = self.map_head(feat)
        return logits, feat


class COPLHuntPolicy(nn.Module):
    """100% pure-neural COPL-style recurrent parallel hunting policy.

    Input (standard MineRL obs only):
      - pov: (B, T, 64, 64, 3) or (B, 64, 64, 3)
      - vec: (B, T, STATE_DIM) or (B, STATE_DIM)
    Output:
      - cam: (..., 2) continuous (dpitch, dyaw) in degrees
      - bin_logits: (..., 5) logits for [forward, sprint, jump, attack, equip_sword]
      - map_logits: (..., 3, 32, 32) spatial target heatmap logits (for auxiliary supervision)
      - hx: GRU hidden state (1, B, hidden)
    """

    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 192):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden = int(hidden)

        self.grounder = COPLHeatmapNet()
        self.register_buffer("focal_kernel", _make_gaussian_kernel(32, sigma=5.5))  # (32, 32)
        self.register_buffer("coord_grid", _make_coord_grid(32))                    # (2, 32, 32)

        # Policy CNN over denoised 32x32x3 COPL confidence map + 2 CoordConv channels
        self.map_cnn = nn.Sequential(
            nn.Conv2d(5, 16, 3, 2, 1),   # 16x16
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),  # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(48 * 4 * 4, 96),
            nn.SiLU(),
        )

        # Compact raw-RGB terrain/obstacle encoder (sees walls, water, cliffs, trees)
        self.terrain_cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2),   # 32x32
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),  # 8x8
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(32 * 4, 48),
            nn.SiLU(),
        )

        # Spatial summary dim = 12:
        # [a_max, a_focal, a_cx, a_cy, d_max, d_focal, d_cx, d_cy, c_max, c_focal, c_cx, c_cy]
        self.summary_dim = 12
        in_dim = 96 + 48 + self.summary_dim + self.state_dim

        self.in_norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(in_dim, self.hidden, batch_first=True)

        head_in = self.hidden + self.summary_dim + self.state_dim
        self.cam_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        self.bin_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.SiLU(),
            nn.Linear(128, len(BIN_NAMES)),
        )

    def config(self) -> Dict:
        return {"state_dim": self.state_dim, "hidden": self.hidden}

    def _spatial_summary(self, map_logits: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        """Differentiable COPL spatial summary (max, Gaussian focal score, soft-argmax cx/cy)."""
        N = hm.shape[0]
        coord_x = self.coord_grid[0].view(1, 1, -1)  # (1, 1, 1024)
        coord_y = self.coord_grid[1].view(1, 1, -1)
        fk = self.focal_kernel.view(1, 1, -1)

        hm_flat = hm.view(N, 3, -1)

        max_conf = hm_flat.max(dim=-1).values                 # (N, 3)
        focal = (hm_flat * fk).sum(dim=-1) * 8.0              # (N, 3), ~[0, 1] when centered
        # Sharp spatial-softmax over denoised probabilities so background pixels never drag (cx, cy) to 0
        weights = torch.softmax(hm_flat * 16.0, dim=-1)
        cx = (weights * coord_x).sum(dim=-1) * max_conf       # (N, 3), weighted by confidence
        cy = (weights * coord_y).sum(dim=-1) * max_conf       # (N, 3)

        parts = []
        for c in range(3):
            parts.extend([max_conf[:, c:c + 1], focal[:, c:c + 1], cx[:, c:c + 1], cy[:, c:c + 1]])
        return torch.cat(parts, dim=-1)  # (N, 12)

    def forward(
        self,
        pov: torch.Tensor,
        vec: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        detach_grounder: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        single = pov.ndim == 4
        if single:
            pov = pov.unsqueeze(1)
            vec = vec.unsqueeze(1)
        B, T = pov.shape[:2]
        pov_flat = pov.reshape(B * T, *pov.shape[2:])
        vec_flat = vec.reshape(B * T, -1)

        map_logits, _ = self.grounder(pov_flat)
        if detach_grounder:
            hm_in_logits = map_logits.detach()
        else:
            hm_in_logits = map_logits
        hm = torch.sigmoid(hm_in_logits)

        # COPL denoised map input: lightly suppress low background haze while staying smooth
        hm_denoised = hm * torch.sigmoid((hm - 0.12) * 12.0)
        coords = self.coord_grid.unsqueeze(0).expand(B * T, -1, -1, -1)
        map_feat = self.map_cnn(torch.cat([hm_denoised, coords], dim=1))
        summary = self._spatial_summary(hm_in_logits, hm_denoised)

        rgb_norm = pov_flat.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        terrain_feat = self.terrain_cnn(rgb_norm)

        fused = self.in_norm(torch.cat([map_feat, terrain_feat, summary, vec_flat], dim=-1))
        fused_seq = fused.view(B, T, -1)
        gru_out, new_hx = self.gru(fused_seq, hx)

        skip = torch.cat([summary, vec_flat], dim=-1).view(B, T, -1)
        head_feat = torch.cat([gru_out, skip], dim=-1)

        cam_raw = torch.tanh(self.cam_head(head_feat))
        scale = torch.tensor([MAX_DPITCH, MAX_DYAW], device=cam_raw.device, dtype=cam_raw.dtype)
        cam = cam_raw * scale
        bin_logits = self.bin_head(head_feat)
        map_logits_seq = map_logits.view(B, T, 3, 32, 32)

        if single:
            return cam[:, 0], bin_logits[:, 0], map_logits_seq[:, 0], new_hx
        return cam, bin_logits, map_logits_seq, new_hx

    @torch.no_grad()
    def ground_step(
        self,
        pov_np: np.ndarray,
        device: str = "cpu",
    ) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Single-frame COPL visual grounding only; returns (hm_denoised, summary_t, summary_np)."""
        pov_t = torch.as_tensor(pov_np[None], dtype=torch.uint8, device=device)
        map_logits, _ = self.grounder(pov_t)
        hm = torch.sigmoid(map_logits)
        hm_denoised = hm * torch.sigmoid((hm - 0.12) * 12.0)
        summary = self._spatial_summary(map_logits, hm_denoised)
        return hm_denoised, summary, summary[0].detach().cpu().numpy()

    @torch.no_grad()
    def policy_step_from_ground(
        self,
        pov_np: np.ndarray,
        vec_np: np.ndarray,
        hm_denoised: torch.Tensor,
        summary: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        device: str = "cpu",
        thresholds: Tuple[float, float, float, float, float] = (0.5, 0.5, 0.5, 0.55, 0.5),
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Run COPL policy heads reusing precomputed (hm_denoised, summary) to avoid duplicate CNN pass."""
        pov_t = torch.as_tensor(pov_np[None], dtype=torch.uint8, device=device)
        vec_t = torch.as_tensor(vec_np[None], dtype=torch.float32, device=device)
        coords = self.coord_grid.unsqueeze(0).expand(1, -1, -1, -1)
        map_feat = self.map_cnn(torch.cat([hm_denoised, coords], dim=1))
        rgb_norm = pov_t.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        terrain_feat = self.terrain_cnn(rgb_norm)
        fused = self.in_norm(torch.cat([map_feat, terrain_feat, summary, vec_t], dim=-1)).unsqueeze(1)
        gru_out, new_hx = self.gru(fused, hx)
        skip = torch.cat([summary, vec_t], dim=-1).unsqueeze(1)
        head_feat = torch.cat([gru_out, skip], dim=-1)
        cam_raw = torch.tanh(self.cam_head(head_feat))
        scale = torch.tensor([MAX_DPITCH, MAX_DYAW], device=cam_raw.device, dtype=cam_raw.dtype)
        cam_np = (cam_raw * scale)[0, 0].cpu().numpy()
        probs = torch.sigmoid(self.bin_head(head_feat)[0, 0]).cpu().numpy()
        bins = (probs >= np.asarray(thresholds, dtype=np.float32)).astype(np.int64)
        return cam_np, bins, new_hx

    @torch.no_grad()
    def act_step(
        self,
        pov_np: np.ndarray,
        vec_np: np.ndarray,
        hx: Optional[torch.Tensor] = None,
        device: str = "cpu",
        thresholds: Tuple[float, float, float, float, float] = (0.5, 0.5, 0.5, 0.55, 0.5),
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray]:
        """Single-step deterministic inference for real-time MineRL control."""
        pov_t = torch.as_tensor(pov_np[None], dtype=torch.uint8, device=device)
        vec_t = torch.as_tensor(vec_np[None], dtype=torch.float32, device=device)
        cam, bin_logits, map_logits, new_hx = self.forward(pov_t, vec_t, hx=hx)
        cam_np = cam[0].cpu().numpy()
        probs = torch.sigmoid(bin_logits[0]).cpu().numpy()
        bins = (probs >= np.asarray(thresholds, dtype=np.float32)).astype(np.int64)
        hm_max = torch.sigmoid(map_logits[0]).amax(dim=(1, 2)).cpu().numpy()
        return cam_np, bins, new_hx, hm_max


def save_copl_checkpoint(path: str, model: COPLHuntPolicy, extra: Optional[Dict] = None):
    import os
    import tempfile

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="copl_", suffix=".pt", dir=os.path.dirname(path) or ".")
    os.close(fd)
    try:
        torch.save(
            {"config": model.config(), "state_dict": model.state_dict(), "extra": extra or {}},
            tmp,
        )
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_copl_checkpoint(path: str, device: str = "cpu") -> Tuple[COPLHuntPolicy, Dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    model = COPLHuntPolicy(**data["config"]).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, data.get("extra", {})


# ---------------------------------------------------------------------------
# 5. COPL / Plan4MC Training-Only Close-Range Animal Arena (NEVER used in eval!)
# ---------------------------------------------------------------------------

# Verified natural animal-bearing training seeds (strictly disjoint from EVAL / HOLDOUT / VAL)
NATURAL_ANIMAL_TRAIN_SEEDS = tuple(
    s
    for s in (
        1816, 1840, 1844, 1836, 1814, 1442, 1842, 1849, 1853, 1856,
        1857, 1859, 1861, 1867, 1868, 1872, 1873, 1875, 1877, 1879,
        1886, 1887, 1890, 1894, 1896,
    )
    if s not in EVAL_SEEDS and s not in V8_HOLDOUT_SEEDS and s not in COPL_VAL_SEEDS
)
assert not (set(NATURAL_ANIMAL_TRAIN_SEEDS) & set(EVAL_SEEDS))
assert not (set(NATURAL_ANIMAL_TRAIN_SEEDS) & set(V8_HOLDOUT_SEEDS))
assert not (set(NATURAL_ANIMAL_TRAIN_SEEDS) & set(COPL_VAL_SEEDS))


def build_arena_drawing(seed: int) -> Tuple[str, float, int]:
    """Generate Malmo DrawingDecorator XML with real Minecraft animals, trees, and terrain bumps.

    Training-only COPL-style curriculum arena:
      - Flat grass ground at y=4 (3;7,2*3,2;<biome>;decoration)
      - 3 real edible animals (Cow / Sheep / Pig) spawned at 3.8..9.0m around origin
      - Randomized trees, small 1-block grass bumps, and a distant puddle for visual realism
    Returns (xml_str, player_start_yaw, start_time).
    """
    rng = np.random.default_rng(int(seed) * 10007 + 31)
    parts: List[str] = []

    # 1. Realistic Minecraft oak/birch trees at 8..19m so CNN never mistakes trunks/shadows for animals
    n_trees = int(rng.integers(7, 13))
    for _ in range(n_trees):
        ang = float(rng.uniform(-math.pi, math.pi))
        rad = float(rng.uniform(8.0, 19.0))
        tx = int(round(math.cos(ang) * rad))
        tz = int(round(math.sin(ang) * rad))
        h = int(rng.integers(3, 6))
        parts.append(f'<DrawCuboid x1="{tx}" y1="4" z1="{tz}" x2="{tx}" y2="{4 + h - 1}" z2="{tz}" type="log"/>')
        parts.append(
            f'<DrawCuboid x1="{tx - 1}" y1="{4 + h - 1}" z1="{tz - 1}" '
            f'x2="{tx + 1}" y2="{4 + h}" z2="{tz + 1}" type="leaves"/>'
        )
        parts.append(f'<DrawBlock x="{tx}" y="{4 + h + 1}" z="{tz}" type="leaves"/>')

    # 2. Small 1-block natural grass bumps (forces real jump-over-block chasing!)
    n_bumps = int(rng.integers(5, 10))
    for _ in range(n_bumps):
        ang = float(rng.uniform(-math.pi, math.pi))
        rad = float(rng.uniform(5.0, 15.0))
        bx = int(round(math.cos(ang) * rad))
        bz = int(round(math.sin(ang) * rad))
        if abs(bx) <= 2 and abs(bz) <= 2:
            continue
        bw = int(rng.integers(0, 2))
        parts.append(f'<DrawCuboid x1="{bx}" y1="4" z1="{bz}" x2="{bx + bw}" y2="4" z2="{bz + bw}" type="grass"/>')

    # 3. 1 distant small puddle at 10..16m (visual distractor)
    pang = float(rng.uniform(-math.pi, math.pi))
    prad = float(rng.uniform(10.0, 16.0))
    px = int(round(math.cos(pang) * prad))
    pz = int(round(math.sin(pang) * prad))
    parts.append(f'<DrawCuboid x1="{px}" y1="3" z1="{pz}" x2="{px + 1}" y2="3" z2="{pz + 1}" type="water"/>')

    # 4. 3 real animals around player (1 front-ish within 4..7.5m, 2 around 5..9.8m)
    start_yaw = float(rng.uniform(-180.0, 180.0))
    mobs = ("Sheep", "Cow", "Pig", "Sheep", "Cow", "Pig", "Chicken")
    # Put animal 0 either in front (50% eps) or off-angle (50% eps) so student learns both lock & search
    if float(rng.random()) < 0.50:
        rel0 = float(rng.uniform(-32.0, 32.0))
    else:
        rel0 = float(rng.uniform(-170.0, 170.0))
    angles_deg = [
        start_yaw + rel0,
        start_yaw + rel0 + float(rng.uniform(85.0, 155.0)),
        start_yaw + rel0 - float(rng.uniform(85.0, 155.0)),
    ]
    dists = [
        float(rng.uniform(3.8, 7.2)),
        float(rng.uniform(5.0, 9.2)),
        float(rng.uniform(5.5, 9.8)),
    ]
    chosen = rng.choice(mobs, size=3, replace=True)
    for mob, ang_d, dist in zip(chosen, angles_deg, dists):
        rad_a = math.radians(ang_d)
        # Minecraft yaw convention: forward is (-sin(yaw), +cos(yaw))
        ex = 0.5 - math.sin(rad_a) * dist
        ez = 0.5 + math.cos(rad_a) * dist
        parts.append(f'<DrawEntity x="{ex:.2f}" y="4.1" z="{ez:.2f}" type="{mob}"/>')

    start_time = int(rng.integers(500, 9500))
    return "\n".join(parts), start_yaw, start_time


def make_arena_factory(action_repeat: int = 1, resolution=(64, 64)):
    """Training-only COPL animal-hunting arena factory (NEVER used for evaluation)."""
    def factory(seed: int):
        from minerl.herobraine.hero import handlers
        from mc_rl.privileged import _build_handlers, _build_start_handlers, resolve_start_profile
        from survive_day.constants import MAX_EPISODE_STEPS
        from survive_day.survive_specs import SurviveDayEnvSpec, require_java8
        from survive_day.wrappers import SurviveDayWrappe

        require_java8()
        grid_cls, entity_cls, ray_cls = _build_handlers()

        class COPLHuntArenaSpec(SurviveDayEnvSpec):
            def __init__(self, world_seed, resolution=(64, 64)):
                self.start_profile = resolve_start_profile("eat_hunt")
                self._arena_xml = ""
                self._arena_yaw = 0.0
                self._arena_time = 1000
                super().__init__(world_seed=world_seed, resolution=resolution)

            def _refresh_arena(self):
                self._arena_xml, self._arena_yaw, self._arena_time = build_arena_drawing(int(self.world_seed))

            def create_observables(self):
                return super().create_observables() + [grid_cls(), entity_cls(), ray_cls()]

            def create_server_world_generators(self):
                self._refresh_arena()
                biomes = (1, 1, 4, 27, 35)
                biome = biomes[abs(int(self.world_seed)) % len(biomes)]
                gen = f"3;7,2*3,2;{biome};decoration"
                return [handlers.FlatWorldGenerator(force_reset=True, generatorString=gen)]

            def create_server_decorators(self):
                return [handlers.DrawingDecorator(self._arena_xml)]

            def create_agent_start(self):
                return [
                    handlers.AgentStartPlacement(x=0.5, y=4.0, z=0.5, yaw=self._arena_yaw, pitch=0.0),
                    *_build_start_handlers(self.start_profile),
                ]

            def create_server_initial_conditions(self):
                return [
                    handlers.TimeInitialCondition(allow_passage_of_time=True, start_time=self._arena_time),
                    handlers.WeatherInitialCondition("clear"),
                    handlers.SpawningInitialCondition(allow_spawning=False),
                ]

        spec = COPLHuntArenaSpec(world_seed=seed, resolution=resolution)
        env = SurviveDayWrapper(
            spec.make(),
            action_repeat=action_repeat,
            strip_reward=False,
            max_episode_steps=MAX_EPISODE_STEPS,
        )

        def set_seed(new_seed):
            spec.world_seed = str(new_seed)
            return True

        env.set_seed = set_seed
        return env

    return factory
