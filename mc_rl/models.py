"""策略网络。

- arch="mlp"：作业规定的向量 PPO（两层 128，只看向量），不看 pov。
- arch="cnn"：向量 MLP + 64×64 pov 小卷积，用来自己找树、找动物。
两种都输出被掩码处理过的宏动作 logits 和状态价值。
"""

import torch
from torch import nn
from torch.distributions import Categorical

# PovEncoder 卷积后统一池化到 4×4，再进固定大小的 Linear。
# 这样任意分辨率（含默认 64）都能用同一套权重；64 输入下 4×4 恒等，老 checkpoint 兼容。
POV_POOL = (4, 4)

NEG_INF = -1e8


def _init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class PovEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            _init(nn.Conv2d(3, 32, 8, stride=4), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(32, 64, 4, stride=2), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=1), 2 ** 0.5), nn.ReLU(),
            nn.AdaptiveAvgPool2d(POV_POOL),  # 任意尺寸 -> 固定 4×4；无参数，老权重兼容
            nn.Flatten(),
            _init(nn.Linear(64 * POV_POOL[0] * POV_POOL[1], out_dim), 2 ** 0.5), nn.ReLU(),
        )

    def forward(self, pov):
        # uint8 NHWC -> float NCHW
        x = pov.permute(0, 3, 1, 2).float() / 255.0
        return self.net(x)


class PovEncoderV2(nn.Module):
    """细粒度视角编码器：stride=2 保留空间细节 + 中心准星 1/4 区域专享高分辨分支 + LayerNorm。

    支持可选的多帧堆叠（frame_stack >= 1）和 CoordConv（拼接归一化 y/x 坐标两通道）。
    默认 dropout=0.0，避免 PPO/DAPG 处于 train 模式时 rollout 与 update 掩码不一致导致 approx_kl 假尖峰。
    """

    def __init__(self, out_dim=256, dropout=0.0, frame_stack=1, coord_conv=False):
        super().__init__()
        self.frame_stack = max(1, int(frame_stack))
        self.coord_conv = bool(coord_conv)
        in_ch = 3 * self.frame_stack + (2 if self.coord_conv else 0)
        self.full = nn.Sequential(
            _init(nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(32, 64, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            nn.AdaptiveAvgPool2d(POV_POOL),
            nn.Flatten(),
        )
        self.center = nn.Sequential(
            _init(nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(32, 64, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        in_dim = 64 * POV_POOL[0] * POV_POOL[1] + 64 * 4
        self.proj = nn.Sequential(
            _init(nn.Linear(in_dim, out_dim), 2 ** 0.5),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _append_coords(x):
        b, _, h, w = x.shape
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([x, ys, xs], dim=1)

    def forward(self, pov):
        if pov.ndim == 5:
            # [B, F, H, W, 3] -> [B, 3*F, H, W]
            b, f, h, w, c = pov.shape
            x = pov.permute(0, 1, 4, 2, 3).reshape(b, f * c, h, w).float() / 255.0
        else:
            x = pov.permute(0, 3, 1, 2).float() / 255.0
        if self.coord_conv:
            x = self._append_coords(x)
        _, _, h, w = x.shape
        y0, y1 = (3 * h) // 8, max((5 * h) // 8, (3 * h) // 8 + 4)
        x0, x1 = (3 * w) // 8, max((5 * w) // 8, (3 * w) // 8 + 4)
        crop = x[:, :, y0:y1, x0:x1]
        return self.proj(torch.cat([self.full(x), self.center(crop)], dim=-1))


class HuntBranch(nn.Module):
    """Single-frame RGB features and a learned policy residual, saved with the actor."""

    def __init__(self, num_actions):
        super().__init__()
        from mc_rl.features import VECTOR_NAMES, VECTOR_INVENTORY_ITEMS, VECTOR_HAND_ITEMS
        from mc_rl.hunt_vision import AnimalLocator

        self.hand = len(VECTOR_NAMES) + 2 + len(VECTOR_INVENTORY_ITEMS) + VECTOR_HAND_ITEMS.index("wooden_sword")
        self.vision = AnimalLocator().requires_grad_(False).eval()
        self.gate = nn.Linear(1, 1)
        self.background = nn.Parameter(torch.zeros(num_actions))
        self.policy = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 48),
                                    nn.SiLU(), nn.Linear(48, num_actions))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        # PPO rollouts and minibatches must use exactly the same BN statistics.
        self.vision.eval()
        return self

    def encode(self, pov, vec):
        if pov.ndim == 5:
            pov = pov[:, -1]
        score, x, y, size = self.vision.predict(pov).unbind(1)
        dx, dy = (x - 31.5) / 10, (y - 31.5) / 10
        features = torch.stack((dx, dy, dx.abs(), dy.abs(), (size / 10).log(), vec[:, 8]), 1)
        return features, score[:, None]

    def residual(self, features, score, vec):
        weight = self.gate(score).sigmoid()
        delta = torch.lerp(self.background, self.policy(features), weight)
        return vec[:, self.hand:self.hand+1] * delta

    def forward(self, pov, vec):
        return self.residual(*self.encode(pov, vec), vec)


class RefinedHuntBranch(HuntBranch):
    """H4D. Reuse the frozen locator and learn confidence and movement corrections."""

    def __init__(self, num_actions):
        super().__init__(num_actions)
        self.appearance = nn.Sequential(nn.LayerNorm(102), nn.Linear(102, 48), nn.SiLU(),
                                        nn.Linear(48, 1))
        self.recovery = nn.Embedding(7, num_actions, padding_idx=0)
        nn.init.zeros_(self.appearance[-1].weight)
        nn.init.zeros_(self.appearance[-1].bias)
        nn.init.zeros_(self.recovery.weight)

    def encode(self, pov, vec):
        if pov.ndim == 5:
            pov = pov[:, -1]
        peak, local = self.vision.describe(pov)
        score, x, y, size = peak.unbind(1)
        dx, dy = (x - 31.5) / 10, (y - 31.5) / 10
        features = torch.stack((dx, dy, dx.abs(), dy.abs(), (size / 10).log(), vec[:, 8]), 1)
        return features, torch.cat((score[:, None], local), 1)

    @staticmethod
    def stuck_index(vec):
        return (vec[:, 15] * 8).round().long().clamp(0, 6)

    def residual(self, features, score, vec):
        from mc_rl.features import LOW_AIR_COL, SHELTER_COL
        confidence = self.gate(score[:, :1]) + self.appearance(score[:, 1:])
        weight = confidence.sigmoid()
        delta = torch.lerp(self.background, self.policy(features), weight)
        day = (1 - vec[:, LOW_AIR_COL]) * (1 - vec[:, SHELTER_COL])
        motion = self.recovery(self.stuck_index(vec)) * day[:, None] * (1 - weight)
        return vec[:, self.hand:self.hand+1] * (delta + motion)


class CenteredHuntBranch(RefinedHuntBranch):
    """H4E. Estimate an RGB aim point and imitate the decision to start a contact macro."""

    def __init__(self, num_actions):
        super().__init__(num_actions)
        self.refine = nn.Sequential(nn.LayerNorm(102), nn.Linear(102, 48), nn.SiLU(),
                                    nn.Linear(48, 3))
        self.contact = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 1))
        self.register_buffer("contact_scale", torch.zeros(num_actions))
        self.register_buffer("contact_bias", torch.zeros(num_actions))
        # The actor and the short feedback loop use the same fixed visual calibration.
        self.gate.requires_grad_(False)
        self.appearance.requires_grad_(False)
        self.refine.requires_grad_(False)
        self.contact.requires_grad_(False)

    def geometry(self, features, score):
        adjust = self.refine(score[:, 1:]).tanh()
        log_size = features[:, 4:5]
        size = log_size.exp()
        xy = features[:, :2] + .4 * size * adjust[:, :2]
        span = log_size + .6 * adjust[:, 2:]
        confidence = (self.gate(score[:, :1]) + self.appearance(score[:, 1:])).sigmoid()
        return xy, span, confidence

    def contact_logit(self, features, score):
        xy, span, confidence = self.geometry(features, score)
        f = torch.cat((xy.abs(), xy.abs() / span.exp(), span, confidence, score[:, :1]), 1)
        return self.contact(f)

    def residual(self, features, score, vec):
        from mc_rl.features import LOW_AIR_COL, SHELTER_COL
        old = super().residual(features, score, vec)
        daylight = (1 - vec[:, LOW_AIR_COL]) * (1 - vec[:, SHELTER_COL])
        update = self.contact_logit(features, score) * self.contact_scale + self.contact_bias
        return old + (daylight * vec[:, self.hand])[:, None] * update

    @torch.no_grad()
    def locate(self, rgb):
        peak, local = self.vision.describe(rgb)
        features = peak.new_zeros((len(peak), 5))
        features[:, :2] = (peak[:, 1:3] - 31.5) / 10
        features[:, 4] = (peak[:, 3] / 10).log()
        xy, span, confidence = self.geometry(features, torch.cat((peak[:, :1], local), 1))
        return torch.cat((confidence, xy * 10, span.exp() * 10), 1)


class ChaseRecovery(nn.Module):
    """Conditional categorical BC for a blocked approach. Preserve total probability."""

    def __init__(self):
        super().__init__()
        from mc_rl.macros import MACRO_INDEX
        self.ids = tuple(MACRO_INDEX[k] for k in ("attack_chase", "forward_jump", "forward",
                                                 "turn_left", "turn_right", "turn_left_big", "turn_right_big"))
        self.register_buffer("log_probs", torch.zeros(3, len(self.ids)).log_softmax(1))

    def forward(self, logits, vec):
        if vec.shape[1] == 73:
            return logits
        # Redistribute just the chase probability. Other skills and plain attack are untouched.
        index = ((vec[:, 15]*8).round().long() - 2).clamp(0, 2)
        share = self.log_probs[index] + logits[:, self.ids[:1]]
        mixed = torch.cat((share[:, :1], torch.logaddexp(share[:, 1:], logits[:, self.ids[1:]])), 1)
        result = logits.clone()
        result[:, self.ids] = torch.where(vec[:, 77:78] > .5, mixed, logits[:, self.ids])
        return result


class PursuitHuntBranch(CenteredHuntBranch):
    """H4G. Conditional BC on an associated RGB detection after a recent press."""

    def __init__(self, num_actions):
        super().__init__(num_actions)
        from mc_rl.macros import MACRO_INDEX
        self.follow_ids = tuple(MACRO_INDEX[n] for n in (
            "forward", "forward_jump", "turn_left", "turn_right", "look_up", "look_down",
            "turn_left_big", "turn_right_big", "attack", "attack_chase"))
        self.follow = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32),
                                    nn.SiLU(), nn.Linear(32, len(self.follow_ids)))
        nn.init.zeros_(self.follow[-1].weight)
        nn.init.zeros_(self.follow[-1].bias)
        self.register_buffer("follow_scale", torch.ones(()))
        self.escape = None

    def pursuit_delta(self, track, vec):
        from mc_rl.features import LOW_AIR_COL, SHELTER_COL
        conf = track[:, :1]
        xy = track[:, 1:3] / 10
        span = track[:, 3:4].clamp(2, 48)/10
        inputs = torch.cat((xy, xy.abs(), xy.abs()/span, span.log(), vec[:, 8:9]), 1)
        # Only fresh visual associations can affect BC. Never touch food, crafting or utility scores.
        empty = (vec[:, 29:33].sum(1) + vec[:, 61:67].sum(1)) == 0
        active = vec[:, self.hand] * (1 - vec[:, LOW_AIR_COL]) * (1 - vec[:, SHELTER_COL]) * empty
        out = vec.new_zeros(len(vec), self.background.numel())
        change = self.follow(inputs).clamp(-4, 4) * self.follow_scale
        out[:, self.follow_ids] = active[:, None] * conf * change
        return out

    def residual(self, features, score, vec):
        old = super().residual(features, score, vec)
        # Standalone v9 frames have no prior contact. The backbone always reads the first 73.
        if vec.shape[1] == 73:
            return old
        if vec.shape[1] != 77 + int(self.escape is not None):
            raise ValueError("Incorrect H4G pursuit feature count")
        return old + self.pursuit_delta(vec[:, 73:77], vec)

    @torch.no_grad()
    def matches(self, rgb):
        peaks, local = self.vision.describe(rgb, multiple=True)
        x = peaks.new_zeros((len(peaks), 5))
        x[:, :2] = (peaks[:, 1:3] - 31.5)/10
        x[:, 4] = (peaks[:, 3]/10).log()
        xy, log_span, confidence = self.geometry(x, torch.cat((peaks[:, :1], local), 1))
        return torch.cat((confidence, xy*10, log_span.exp()*10, peaks[:, :1]), 1)


class MealBranch(nn.Module):
    """H4F. Learn changes to only the two food logits, leaving all other scores intact."""

    def __init__(self, num_actions):
        super().__init__()
        from mc_rl.features import core_vector_size
        from mc_rl.macros import MACRO_INDEX
        from mc_rl.tasks import TASK_INDEX, TASKS

        self.actions = (MACRO_INDEX["equip_meat"], MACRO_INDEX["eat"])
        self.start = core_vector_size() - len(TASKS)
        self.eat = self.start + TASK_INDEX["eat"]
        self.day = self.start + TASK_INDEX["survive_day"]
        self.num_actions = num_actions
        self.net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vec):
        from mc_rl.features import LOW_AIR_COL, SHELTER_COL
        # The v9 inventory has four original and six appended meat counts.
        has_meat = (vec[:, 29:33].sum(1) + vec[:, 61:67].sum(1)) > 0
        sealed = (vec[:, 12] > 0) & (vec[:, 7] < .5)
        ready = (vec[:, SHELTER_COL] < .5) | sealed
        active = has_meat & (vec[:, 1] < 1) & (vec[:, LOW_AIR_COL] < .5)
        active &= (vec[:, self.eat] > .5) | ((vec[:, self.day] > .5) & ready)
        x = torch.stack(((1 - vec[:, 1])*5, vec[:, self.eat], sealed.float()), dim=1)
        delta = self.net(x) * active[:, None]
        out = delta.new_zeros(len(vec), self.num_actions)
        out[:, self.actions] = delta
        return out


class ActorCritic(nn.Module):
    def __init__(self, vec_dim, num_actions, arch="cnn", hidden=256, vec_hidden=128, pov_size=64,
                 frame_stack=1, coord_conv=False, frame_stack_meta=True, gru_hidden=0, hunt_branch=False,
                 hunt_refined=False, hunt_centered=False, meal_branch=False, hunt_follow=False,
                 hunt_recovery=False, copl_hunt=False, skill_gate=False, skill_gate_ctx_dim=None):
        super().__init__()
        self.arch = arch
        self.vec_dim = vec_dim
        self.num_actions = num_actions
        self.hidden, self.vec_hidden, self.pov_size = hidden, vec_hidden, pov_size
        self.frame_stack = max(1, int(frame_stack))
        self.coord_conv = bool(coord_conv)
        self.frame_stack_meta = bool(frame_stack_meta)
        self.gru_hidden = max(0, int(gru_hidden))
        self.vec = nn.Sequential(
            _init(nn.Linear(vec_dim, vec_hidden), 2 ** 0.5), nn.Tanh(),
            _init(nn.Linear(vec_hidden, vec_hidden), 2 ** 0.5), nn.Tanh(),
        )
        if arch == "cnn":
            self.pov = PovEncoder(hidden)
            self.vec_norm = nn.Identity()
            trunk_in = hidden + vec_hidden
            self.trunk = nn.Sequential(_init(nn.Linear(trunk_in, hidden), 2 ** 0.5), nn.ReLU())
            feat = hidden
        elif arch == "cnn_v2":
            self.pov = PovEncoderV2(hidden, frame_stack=self.frame_stack, coord_conv=self.coord_conv)
            self.vec_norm = nn.LayerNorm(vec_hidden)
            trunk_in = hidden + vec_hidden
            self.trunk = nn.Sequential(
                _init(nn.Linear(trunk_in, hidden), 2 ** 0.5),
                nn.LayerNorm(hidden),
                nn.ReLU(),
            )
            feat = hidden
        elif arch == "mlp":
            self.pov = None
            self.vec_norm = nn.Identity()
            self.trunk = nn.Identity()
            feat = vec_hidden
        else:
            raise ValueError(arch)
        self.feat_dim = feat
        if self.gru_hidden > 0:
            self.gru = nn.GRU(feat, self.gru_hidden, batch_first=True)
            for pname, param in self.gru.named_parameters():
                if "weight" in pname:
                    nn.init.orthogonal_(param)
                elif "bias" in pname:
                    nn.init.zeros_(param)
            self.gru_norm = nn.LayerNorm(self.gru_hidden)
            self.gru_proj = _init(nn.Linear(self.gru_hidden, feat), 0.1)
        else:
            self.gru = None
            self.gru_norm = None
            self.gru_proj = None
        self.pi = _init(nn.Linear(feat, num_actions), 0.01)
        self.v = _init(nn.Linear(feat, 1), 1.0)
        if hunt_branch and (arch != "cnn_v2" or pov_size != 64 or vec_dim < 73):
            raise ValueError("hunt_branch expects v9 cnn_v2 with 64px RGB and standard hand features")
        if hunt_refined and not hunt_branch:
            raise ValueError("hunt_refined requires hunt_branch")
        branch = RefinedHuntBranch if hunt_refined else HuntBranch
        if hunt_centered:
            if not hunt_refined:
                raise ValueError("hunt_centered requires hunt_refined")
            branch = CenteredHuntBranch
        if hunt_follow:
            if not meal_branch or not hunt_centered or self.frame_stack != 1 or vec_dim != 73:
                raise ValueError("hunt_follow requires the single-frame H4F base")
            branch = PursuitHuntBranch
        self.hunt_branch = branch(num_actions) if hunt_branch else None
        if hunt_recovery:
            if not hunt_follow:
                raise ValueError("hunt_recovery requires hunt_follow")
            self.hunt_branch.escape = ChaseRecovery()
        if meal_branch and not hunt_centered:
            raise ValueError("meal_branch requires the H4E base")
        self.meal_branch = MealBranch(num_actions) if meal_branch else None
        if copl_hunt:
            from mc_rl.copl_hunt import COPLHuntPolicy
            self.copl_hunt = COPLHuntPolicy()
        else:
            self.copl_hunt = None
        if skill_gate:
            from mc_rl.skill_gate import GATE_CTX_DIM, SkillGateNet
            self.skill_gate = SkillGateNet(ctx_dim=GATE_CTX_DIM if skill_gate_ctx_dim is None else int(skill_gate_ctx_dim))
        else:
            self.skill_gate = None


    def init_hidden(self, batch_size, device=None):
        if self.gru_hidden <= 0:
            return None
        dev = device if device is not None else next(self.parameters()).device
        return torch.zeros(1, int(batch_size), self.gru_hidden, device=dev, dtype=torch.float32)

    def _apply_mask(self, logits, mask):
        if mask is not None and mask.shape[-1] > logits.shape[-1]:
            pad = torch.full(logits.shape[:-1] + (mask.shape[-1] - logits.shape[-1],), NEG_INF,
                             dtype=logits.dtype, device=logits.device)
            logits = torch.cat([logits, pad], dim=-1)
        if mask is not None:
            logits = torch.where(mask, logits, torch.full_like(logits, NEG_INF))
        return logits

    def features(self, obs):
        # 向量特征向后兼容：新增特征接在末尾，旧模型只读前 vec_dim 维
        h = self.vec_norm(self.vec(obs["vec"][..., :self.vec_dim]))
        if self.pov is not None:
            pov_feat = self.pov(obs["pov"])
            h = self.trunk(torch.cat([pov_feat, h], dim=-1))
        return h

    def _step_gru(self, h, hx=None):
        if self.gru is None:
            return h, None
        gru_out, new_hx = self.gru(h.unsqueeze(1), hx)
        h = h + self.gru_proj(self.gru_norm(gru_out.squeeze(1)))
        return h, new_hx

    def forward_with_state(self, obs, hx=None):
        h = self.features(obs)
        h, new_hx = self._step_gru(h, hx)
        logits = self.pi(h)
        if self.hunt_branch is not None:
            logits = logits + self.hunt_branch(obs["pov"], obs["vec"])
            if getattr(self.hunt_branch, "escape", None) is not None:
                logits = self.hunt_branch.escape(logits, obs["vec"])
        if self.meal_branch is not None:
            logits = logits + self.meal_branch(obs["vec"])
        logits = self._apply_mask(logits, obs.get("mask"))
        value = self.v(h).squeeze(-1)
        return logits, value, new_hx

    def forward_seq(self, obs_seq, seq_valid=None, hx=None):
        """序列前向（[B, T, ...]）：用于 GRU 行为克隆训练与评估，返回最后一拍的 (logits, value, new_hx)。"""
        vec_seq = obs_seq["vec"]
        b, t = vec_seq.shape[0], vec_seq.shape[1]
        flat = {"vec": vec_seq.reshape(b * t, *vec_seq.shape[2:])}
        if "pov" in obs_seq and self.pov is not None:
            pov_seq = obs_seq["pov"]
            flat["pov"] = pov_seq.reshape(b * t, *pov_seq.shape[2:])
        h_flat = self.features(flat)
        h_seq = h_flat.view(b, t, self.feat_dim)
        if self.gru is not None:
            cur_hx = hx if hx is not None else self.init_hidden(b, device=h_seq.device)
            if seq_valid is None or bool(seq_valid.all()):
                gru_out, new_hx = self.gru(h_seq, cur_hx)
                last_gru = gru_out[:, -1]
            else:
                valid_f = seq_valid.to(dtype=h_seq.dtype, device=h_seq.device)
                last_gru = None
                for step_t in range(t):
                    cur_hx = cur_hx * valid_f[:, step_t].view(1, b, 1)
                    step_out, cur_hx = self.gru(h_seq[:, step_t:step_t + 1], cur_hx)
                    last_gru = step_out[:, 0]
                new_hx = cur_hx
            h_last = h_seq[:, -1] + self.gru_proj(self.gru_norm(last_gru))
        else:
            h_last = h_seq[:, -1]
            new_hx = None
        mask = obs_seq.get("mask")
        if mask is not None and mask.ndim == 3:
            mask = mask[:, -1]
        logits = self.pi(h_last)
        if self.hunt_branch is not None:
            logits = logits + self.hunt_branch(obs_seq["pov"][:, -1], vec_seq[:, -1])
            if getattr(self.hunt_branch, "escape", None) is not None:
                logits = self.hunt_branch.escape(logits, vec_seq[:, -1])
        if self.meal_branch is not None:
            logits = logits + self.meal_branch(vec_seq[:, -1])
        logits = self._apply_mask(logits, mask)
        value = self.v(h_last).squeeze(-1)
        return logits, value, new_hx

    def forward(self, obs):
        logits, value, _ = self.forward_with_state(obs, hx=None)
        return logits, value

    def act_with_state(self, obs, hx=None, deterministic=False):
        logits, value, new_hx = self.forward_with_state(obs, hx=hx)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, new_hx

    def act(self, obs, deterministic=False):
        action, logp, value, _ = self.act_with_state(obs, hx=None, deterministic=deterministic)
        return action, logp, value

    def config(self):
        cfg = {"vec_dim": self.vec_dim, "num_actions": self.num_actions, "arch": self.arch,
               "hidden": self.hidden, "vec_hidden": self.vec_hidden, "pov_size": self.pov_size}
        if self.frame_stack != 1:
            cfg["frame_stack"] = self.frame_stack
        if self.coord_conv:
            cfg["coord_conv"] = True
        if not self.frame_stack_meta:
            cfg["frame_stack_meta"] = False
        if self.gru_hidden > 0:
            cfg["gru_hidden"] = self.gru_hidden
        if self.hunt_branch is not None:
            cfg["hunt_branch"] = True
            if isinstance(self.hunt_branch, RefinedHuntBranch):
                cfg["hunt_refined"] = True
            if isinstance(self.hunt_branch, CenteredHuntBranch):
                cfg["hunt_centered"] = True
        if self.meal_branch is not None:
            cfg["meal_branch"] = True
        if isinstance(self.hunt_branch, PursuitHuntBranch):
            cfg["hunt_follow"] = True
            if self.hunt_branch.escape is not None:
                cfg["hunt_recovery"] = True
        if self.copl_hunt is not None:
            cfg["copl_hunt"] = True
        if self.skill_gate is not None:
            from mc_rl.skill_gate import GATE_CTX_DIM
            cfg["skill_gate"] = True
            if self.skill_gate.ctx_dim != GATE_CTX_DIM:
                cfg["skill_gate_ctx_dim"] = self.skill_gate.ctx_dim
        return cfg


def to_tensors(batch, device):
    return {
        "vec": torch.as_tensor(batch["vec"], dtype=torch.float32, device=device),
        "pov": torch.as_tensor(batch["pov"], dtype=torch.uint8, device=device),
        "mask": torch.as_tensor(batch["mask"], dtype=torch.bool, device=device),
    }


def save_checkpoint(path, model, extra=None, state_dict=None):
    """state_dict 不给就存模型当前权重（例如 best.pt 要存产生这批成绩的、更新前的权重）。"""
    import os
    import tempfile

    handle, temporary = tempfile.mkstemp(prefix="checkpoint_", suffix=".pt", dir=os.path.dirname(path) or ".")
    os.close(handle)
    try:
        torch.save({"config": model.config(), "state_dict": state_dict if state_dict is not None else model.state_dict(),
                    "extra": extra or {}}, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, device="cpu", upgrade=False, target_frame_stack=None, target_coord_conv=None,
                    target_vec_dim=None, target_frame_stack_meta=None, target_gru_hidden=None):
    """upgrade=True：把旧检查点扩展到当前的完整向量长度、动作数及可选的帧堆叠/CoordConv/残差GRU，用于继续训练。
    新增的输入列/历史帧/坐标通道/残差GRU输出投影权重为 0、新增动作的 logit 偏置为 -8：原有动作的概率分布几乎不变，
    新能力仍然可以在继续训练中平滑学会。"""
    # PyTorch <=2.5.1 的 weights_only 仍会走不安全的旧 tar 路径（CVE-2025-32434）。
    # 本项目只接受 torch.save 默认的现代权重 ZIP，且禁止转入 TorchScript 加载器。
    from zipfile import ZipFile

    with open(path, "rb") as handle:
        if handle.read(4) != b"PK\x03\x04":
            raise ValueError("Only modern torch.save ZIP checkpoints are accepted; legacy pickle/tar is disabled")
    with ZipFile(path) as archive:
        names = archive.namelist()
        if any(n.endswith("/constants.pkl") for n in names) or not any(n.endswith("/data.pkl") for n in names):
            raise ValueError("Expected a state-dict checkpoint, not a TorchScript archive")
    data = torch.load(path, map_location=device, weights_only=True)
    config = dict(data["config"])
    if config.get("skill_gate") and "skill_gate_ctx_dim" not in config:
        sg_w = data["state_dict"].get("skill_gate.encoder.0.weight")
        if sg_w is not None:
            from mc_rl.skill_gate import GATE_SUMMARY_DIM, GATE_VEC_DIM
            inferred_ctx = int(sg_w.shape[0]) - GATE_VEC_DIM - GATE_SUMMARY_DIM
            if inferred_ctx > 0:
                config["skill_gate_ctx_dim"] = inferred_ctx
    model = ActorCritic(**config).to(device)
    model.load_state_dict(data["state_dict"])
    if not upgrade:
        return model, data.get("extra", {})
    from mc_rl.features import stacked_vector_size
    from mc_rl.macros import NUM_MACROS

    old_fs = int(config.get("frame_stack", 1))
    old_cc = bool(config.get("coord_conv", False))
    old_meta = bool(config.get("frame_stack_meta", True))
    old_gru = int(config.get("gru_hidden", 0))
    new_fs = max(old_fs, int(target_frame_stack)) if target_frame_stack is not None else old_fs
    new_cc = bool(old_cc or target_coord_conv) if target_coord_conv is not None else old_cc
    new_meta = bool(target_frame_stack_meta) if target_frame_stack_meta is not None else old_meta
    new_gru = int(target_gru_hidden) if target_gru_hidden is not None else old_gru
    new_vec = max(config["vec_dim"], stacked_vector_size(new_fs, include_meta=new_meta), int(target_vec_dim or 0))
    new_act = max(config["num_actions"], NUM_MACROS)

    if (config["vec_dim"] >= new_vec and config["num_actions"] >= new_act
            and old_fs == new_fs and old_cc == new_cc and old_meta == new_meta and old_gru == new_gru):
        return model, data.get("extra", {})
    new_cfg = {**config, "vec_dim": new_vec, "num_actions": new_act,
               "frame_stack": new_fs, "coord_conv": new_cc,
               "frame_stack_meta": new_meta, "gru_hidden": new_gru}
    new = ActorCritic(**new_cfg).to(device)
    state = new.state_dict()
    for key, value in model.state_dict().items():
        target = state[key]
        if target.shape == value.shape:
            state[key] = value.clone()
        elif key == "vec.0.weight":
            target.zero_()
            target[:, :value.shape[1]] = value
        elif key == "pi.weight":
            target.zero_()
            target[:value.shape[0]] = value
        elif key == "pi.bias":
            target.fill_(-8.0)
            target[:value.shape[0]] = value
        elif key in ("pov.full.0.weight", "pov.center.0.weight") and value.ndim == 4:
            target.zero_()
            old_rgb = 3 * old_fs
            new_rgb = 3 * new_fs
            # 旧 RGB 权重对齐到最新帧通道（[:, new_rgb-old_rgb : new_rgb]），历史帧与新增坐标通道置 0
            target[:, new_rgb - old_rgb:new_rgb] = value[:, :old_rgb]
            if old_cc and new_cc:
                target[:, new_rgb:new_rgb + 2] = value[:, old_rgb:old_rgb + 2]
        else:
            raise ValueError(f"无法扩展参数 {key}: {tuple(value.shape)} -> {tuple(target.shape)}")
    # 从无 GRU 升级到残差 GRU 时将输出投影置零，保证升级瞬间策略分布完全不变
    if old_gru == 0 and new_gru > 0 and "gru_proj.weight" in state:
        state["gru_proj.weight"].zero_()
        state["gru_proj.bias"].zero_()
    new.load_state_dict(state)
    return new, data.get("extra", {})


def attach_copl_hunt(base_ckpt_path, copl_ckpt_path, out_path):
    """Merge an ActorCritic survival checkpoint with a COPLHuntPolicy into one unified best.pt."""
    base_model, base_extra = load_checkpoint(base_ckpt_path, device="cpu")
    copl_data = torch.load(copl_ckpt_path, map_location="cpu", weights_only=True)
    cfg = dict(base_model.config())
    cfg["copl_hunt"] = True
    unified = ActorCritic(**cfg).to("cpu")
    sd = unified.state_dict()
    for k, v in base_model.state_dict().items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
    for k, v in copl_data["state_dict"].items():
        full_k = f"copl_hunt.{k}"
        if full_k not in sd:
            raise ValueError(f"Unexpected COPL key {full_k}")
        sd[full_k] = v.clone()
    unified.load_state_dict(sd)
    extra = dict(base_extra or {})
    extra["copl_hunt_source"] = str(copl_ckpt_path)
    extra["copl_hunt_extra"] = copl_data.get("extra", {})
    save_checkpoint(out_path, unified, extra=extra)
    return unified, extra


def attach_skill_gate(base_ckpt_path, gate_ckpt_path, out_path):
    """Merge an ActorCritic(+COPLHunt) checkpoint with a SkillGateNet into one unified .pt."""
    base_model, base_extra = load_checkpoint(base_ckpt_path, device="cpu")
    gate_data = torch.load(gate_ckpt_path, map_location="cpu", weights_only=True)
    cfg = dict(base_model.config())
    cfg["skill_gate"] = True
    gate_cfg = gate_data.get("config") or {}
    if "ctx_dim" in gate_cfg:
        cfg["skill_gate_ctx_dim"] = int(gate_cfg["ctx_dim"])
    unified = ActorCritic(**cfg).to("cpu")
    sd = unified.state_dict()
    for k, v in base_model.state_dict().items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
    for k, v in gate_data["state_dict"].items():
        full_k = f"skill_gate.{k}"
        if full_k not in sd:
            raise ValueError(f"Unexpected SkillGateNet key {full_k}")
        sd[full_k] = v.clone()
    unified.load_state_dict(sd)
    extra = dict(base_extra or {})
    extra["skill_gate_source"] = str(gate_ckpt_path)
    extra["skill_gate_extra"] = gate_data.get("extra", {})
    save_checkpoint(out_path, unified, extra=extra)
    return unified, extra

