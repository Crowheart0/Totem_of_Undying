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


class ActorCritic(nn.Module):
    def __init__(self, vec_dim, num_actions, arch="cnn", hidden=256, vec_hidden=128, pov_size=64,
                 frame_stack=1, coord_conv=False, frame_stack_meta=True, gru_hidden=0):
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

    def features(self, obs, return_pov=False):
        # 向量特征向后兼容：新增特征接在末尾，旧模型只读前 vec_dim 维
        h = self.vec_norm(self.vec(obs["vec"][..., :self.vec_dim]))
        pov_feat = None
        if self.pov is not None:
            pov_feat = self.pov(obs["pov"])
            h = self.trunk(torch.cat([pov_feat, h], dim=-1))
        return (h, pov_feat) if return_pov else h

    def _step_gru(self, h, hx=None):
        if self.gru is None:
            return h, None
        gru_out, new_hx = self.gru(h.unsqueeze(1), hx)
        h = h + self.gru_proj(self.gru_norm(gru_out.squeeze(1)))
        return h, new_hx

    def forward_with_state(self, obs, hx=None, return_pov=False):
        h, pov_feat = self.features(obs, return_pov=True)
        h, new_hx = self._step_gru(h, hx)
        logits = self._apply_mask(self.pi(h), obs.get("mask"))
        value = self.v(h).squeeze(-1)
        if return_pov:
            return logits, value, pov_feat, new_hx
        return logits, value, new_hx

    def forward_seq(self, obs_seq, seq_valid=None, hx=None, return_pov=False):
        """序列前向（[B, T, ...]）：用于 GRU 行为克隆训练与评估，返回最后一拍的 (logits, value[, pov_feat], new_hx)。"""
        vec_seq = obs_seq["vec"]
        b, t = vec_seq.shape[0], vec_seq.shape[1]
        flat = {"vec": vec_seq.reshape(b * t, *vec_seq.shape[2:])}
        if "pov" in obs_seq and self.pov is not None:
            pov_seq = obs_seq["pov"]
            flat["pov"] = pov_seq.reshape(b * t, *pov_seq.shape[2:])
        h_flat, pov_flat = self.features(flat, return_pov=True)
        h_seq = h_flat.view(b, t, self.feat_dim)
        last_pov = pov_flat.view(b, t, -1)[:, -1] if pov_flat is not None else None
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
        logits = self._apply_mask(self.pi(h_last), mask)
        value = self.v(h_last).squeeze(-1)
        if return_pov:
            return logits, value, last_pov, new_hx
        return logits, value, new_hx

    def forward_with_pov(self, obs):
        logits, value, pov_feat, _ = self.forward_with_state(obs, hx=None, return_pov=True)
        return logits, value, pov_feat

    def forward(self, obs):
        logits, value, _ = self.forward_with_state(obs, hx=None, return_pov=False)
        return logits, value

    def act_with_state(self, obs, hx=None, deterministic=False):
        logits, value, new_hx = self.forward_with_state(obs, hx=hx, return_pov=False)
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
