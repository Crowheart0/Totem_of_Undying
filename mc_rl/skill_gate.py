"""JueWu-MC (IJCAI 2022) + Option-Critic (AAAI 2017) learned neural skill gate.

Replaces hand-coded `_can_copl_hunt` / threshold `if`-statements with a compact
end-to-end neural meta-controller (`SkillGateNet`) packed inside `best.pt`.

Input (100% standard MineRL observations, ZERO privileged info):
  - `vec` (`GATE_VEC_DIM = 73`): standard `vectorize(state, task_index)` vector
    (health, food, air, sun, sky, ticks, sealed, inventory tools & meats, shelter flag, etc.).
  - `hm_summary` (`GATE_SUMMARY_DIM = 12`): differentiable spatial summary from
    `COPLHuntPolicy.grounder` (`[a_max, a_focal, a_cx, a_cy, d_max, d_focal, d_cx, d_cy, ...]`).
  - `opt_ctx` (`GATE_CTX_DIM = 6`): option execution recurrence context
    `[is_active, burst_frac, miss_frac, in_cooldown, cum_budget_frac, recent_hurt]`.

Outputs (Option-Critic factorization):
  - `enter_logit` -> `p_enter = sigmoid(enter_logit)`: policy-over-options initiation prob
  - `stop_logit`  -> `p_stop  = sigmoid(stop_logit)`:  intra-option termination prob beta(s)
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from mc_rl.features import LOW_AIR_COL, SHELTER_COL

GATE_VEC_DIM = 73
GATE_SUMMARY_DIM = 12
GATE_CTX_DIM = 6
GATE_IN_DIM = GATE_VEC_DIM + GATE_SUMMARY_DIM + GATE_CTX_DIM  # 91

# Exact column indices in the 73-dim standard `vectorize()` vector
COL_LIFE = 0        # life / 20.0
COL_FOOD = 1        # food / 20.0
COL_AIR = 3         # air / 300.0
COL_SUN = 4         # sun_brightness
COL_TICKS = 11      # ticks / 24000.0
COL_SEALED = 12     # sealed / 4.0
COL_PICKAXE = 22    # log1p(wooden_pickaxe) / 3.0  (>=1 -> ~0.2310)
COL_SWORD = 23      # log1p(wooden_sword) / 3.0    (>=1 -> ~0.2310)
MEAT_COLS = (29, 30, 31, 32, 61, 62, 63, 64, 65, 66)  # all 10 raw+cooked meat slots

MAX_BURST_STEPS = 150.0
MAX_MISS_STEPS = 16.0
MAX_BURST_STEPS_V2 = 180.0
MAX_MISS_STEPS_V2 = 18.0
MAX_BURST_STEPS_V6 = 160.0
MAX_MISS_STEPS_V6 = 14.0
MAX_CUM_COPL_STEPS = 340.0
MAX_CUM_COPL_STEPS_V6 = 1200.0
HURT_DECAY_TICKS = 240.0


def extract_gate_ctx(
    active: bool,
    burst: int,
    miss: int,
    in_cooldown: bool,
    cum_steps: int = 0,
    recent_hurt: float = 0.0,
    ctx_dim: int = GATE_CTX_DIM,
) -> np.ndarray:
    """Option-Critic execution context vector (4-d, 6-d, or 10-d zero-padded)."""
    cd = int(ctx_dim)
    if cd <= 4:
        max_burst, max_miss, max_cum = MAX_BURST_STEPS_V2, MAX_MISS_STEPS_V2, MAX_CUM_COPL_STEPS
    elif cd < 10:
        max_burst, max_miss, max_cum = MAX_BURST_STEPS, MAX_MISS_STEPS, MAX_CUM_COPL_STEPS
    else:
        max_burst, max_miss, max_cum = MAX_BURST_STEPS_V6, MAX_MISS_STEPS_V6, MAX_CUM_COPL_STEPS_V6
    vals = [
        1.0 if active else 0.0,
        min(float(burst) / max_burst, 1.5),
        min(float(miss) / max_miss, 1.5),
        1.0 if in_cooldown else 0.0,
        min(float(cum_steps) / max_cum, 1.5),
        float(np.clip(recent_hurt, 0.0, 1.0)),
    ]
    n = max(4, cd)
    if len(vals) < n:
        vals.extend([0.0] * (n - len(vals)))
    return np.array(vals[:n], dtype=np.float32)


def pack_gate_input(
    vec_73: np.ndarray,
    summary_12: np.ndarray,
    ctx: np.ndarray,
    ctx_dim: int = GATE_CTX_DIM,
) -> np.ndarray:
    """Concatenate standard 73-d vec, 12-d COPL heatmap summary, and option context."""
    v = np.asarray(vec_73, dtype=np.float32).reshape(-1)[:GATE_VEC_DIM]
    if v.shape[0] < GATE_VEC_DIM:
        v = np.pad(v, (0, GATE_VEC_DIM - v.shape[0]))
    s = np.asarray(summary_12, dtype=np.float32).reshape(-1)[:GATE_SUMMARY_DIM]
    c = np.asarray(ctx, dtype=np.float32).reshape(-1)[:ctx_dim]
    if c.shape[0] < ctx_dim:
        c = np.pad(c, (0, ctx_dim - c.shape[0]))
    return np.concatenate([v, s, c], axis=0)


class SkillGateNet(nn.Module):
    """Lightweight JueWu-MC + Option-Critic neural meta-controller (~25K params)."""

    def __init__(
        self,
        vec_dim: int = GATE_VEC_DIM,
        summary_dim: int = GATE_SUMMARY_DIM,
        ctx_dim: int = GATE_CTX_DIM,
        hidden: int = 128,
    ):
        super().__init__()
        self.vec_dim = int(vec_dim)
        self.summary_dim = int(summary_dim)
        self.ctx_dim = int(ctx_dim)
        self.hidden = int(hidden)
        in_dim = self.vec_dim + self.summary_dim + self.ctx_dim

        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 96),
            nn.SiLU(),
        )
        self.enter_head = nn.Linear(96, 1)
        self.stop_head = nn.Linear(96, 1)

    def config(self) -> Dict:
        return {
            "vec_dim": self.vec_dim,
            "summary_dim": self.summary_dim,
            "ctx_dim": self.ctx_dim,
            "hidden": self.hidden,
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Input: x [..., vec_dim+summary_dim+ctx_dim]. Returns: (enter_logit, stop_logit)."""
        h = self.encoder(x)
        return self.enter_head(h).squeeze(-1), self.stop_head(h).squeeze(-1)

    @torch.no_grad()
    def decide(
        self,
        vec_73: np.ndarray,
        summary_12: np.ndarray,
        ctx: np.ndarray,
        device: str = "cpu",
    ) -> Tuple[float, float]:
        """Single-step deterministic neural decision -> (p_enter, p_stop) in [0, 1]."""
        x_np = pack_gate_input(vec_73, summary_12, ctx, ctx_dim=self.ctx_dim)
        x_t = torch.as_tensor(x_np[None], dtype=torch.float32, device=device)
        enter_l, stop_l = self.forward(x_t)
        return float(torch.sigmoid(enter_l[0]).item()), float(torch.sigmoid(stop_l[0]).item())


def is_safe_hunt_vec(vec_73: np.ndarray) -> np.ndarray:
    """Vectorized safety & readiness predicate on standard 73-dim `vec` (TRAIN/AUDIT ONLY).

    Checks:
      - wooden_pickaxe >= 1 and wooden_sword >= 1
      - total meat == 0 across all 10 meat slots
      - air >= 292 (and low_air flag == 0)
      - sun > 0.35 and ticks < 10200 (and shelter_time == 0)
      - sealed == 0
      - food > 6 and life >= 12
    """
    v = np.asarray(vec_73, dtype=np.float32)
    single = v.ndim == 1
    if single:
        v = v[None, :]
    has_pick = v[:, COL_PICKAXE] > 0.15   # log1p(1)/3 = 0.2310
    has_sword = v[:, COL_SWORD] > 0.15
    meat_sum = sum(v[:, c] for c in MEAT_COLS)
    no_meat = meat_sum < 0.05
    safe_air = (v[:, COL_AIR] >= (292.0 / 300.0 - 1e-4)) & (v[:, LOW_AIR_COL] < 0.5)
    safe_day = (v[:, COL_SUN] > 0.35) & (v[:, COL_TICKS] < (10200.0 / 24000.0)) & (v[:, SHELTER_COL] < 0.5)
    not_sealed = v[:, COL_SEALED] < 0.05
    healthy = (v[:, COL_FOOD] > (6.0 / 20.0)) & (v[:, COL_LIFE] >= (12.0 / 20.0 - 1e-4))
    ok = has_pick & has_sword & no_meat & safe_air & safe_day & not_sealed & healthy
    return bool(ok[0]) if single else ok


def oracle_gate_targets(
    vec_73: np.ndarray,
    summary_12: np.ndarray,
    ctx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training-only Option-Critic oracle supervision for `SkillGateNet`.

    Returns `(y_enter, y_stop, safe_mask)` as float32 arrays of shape `(N,)`.
    """
    v = np.asarray(vec_73, dtype=np.float32)
    s = np.asarray(summary_12, dtype=np.float32)
    c = np.asarray(ctx, dtype=np.float32)
    safe = is_safe_hunt_vec(v)

    a_max, a_focal = s[:, 0], s[:, 1]
    d_max, d_focal = s[:, 4], s[:, 5]
    det_max = np.maximum(a_max, d_max)
    det_focal = np.maximum(a_focal, d_focal)
    strong_visual = (det_max >= 0.45) | ((det_max >= 0.38) & (det_focal >= 0.25))

    active = c[:, 0] > 0.5
    burst_over = c[:, 1] >= (1.0 - 1e-4)
    miss_over = c[:, 2] >= (1.0 - 1e-4)
    in_cd = c[:, 3] > 0.5
    budget_over = (c[:, 4] >= (1.0 - 1e-4)) if c.shape[1] >= 5 else np.zeros(len(v), dtype=bool)
    hurt_recent = (c[:, 5] >= 0.15) if c.shape[1] >= 6 else np.zeros(len(v), dtype=bool)
    if c.shape[1] >= 10:
        dark_cave = (v[:, 7] < 0.5) & (v[:, 6] < (8.0 / 15.0))
        dmg_recent = v[:, 14] >= 0.08
        wolf_seen = (c[:, 6] >= 0.44) | (c[:, 7] >= 0.34) | (c[:, 9] >= 0.15)
        safe_eff = safe & (~budget_over) & (~hurt_recent) & (~dark_cave) & (~dmg_recent) & (~wolf_seen)
    else:
        safe_eff = safe & (~budget_over) & (~hurt_recent)
    y_enter = (safe_eff & (~active) & (~in_cd) & strong_visual).astype(np.float32)
    y_stop = ((~safe_eff) | burst_over | miss_over).astype(np.float32)
    return y_enter, y_stop, safe_eff.astype(np.float32)


def save_skill_gate_checkpoint(path: str, model: SkillGateNet, extra: Optional[Dict] = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="gate_", suffix=".pt", dir=os.path.dirname(path) or ".")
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


def load_skill_gate_checkpoint(path: str, device: str = "cpu") -> Tuple[SkillGateNet, Dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    model = SkillGateNet(**data["config"]).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, data.get("extra", {})
