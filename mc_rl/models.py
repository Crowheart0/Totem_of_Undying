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

    默认 dropout=0.0，避免 PPO/DAPG 处于 train 模式时 rollout 与 update 掩码不一致导致 approx_kl 假尖峰。
    """

    def __init__(self, out_dim=256, dropout=0.0):
        super().__init__()
        self.full = nn.Sequential(
            _init(nn.Conv2d(3, 32, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(32, 64, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
            nn.AdaptiveAvgPool2d(POV_POOL),
            nn.Flatten(),
        )
        self.center = nn.Sequential(
            _init(nn.Conv2d(3, 32, 3, stride=2, padding=1), 2 ** 0.5), nn.ReLU(),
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

    def forward(self, pov):
        x = pov.permute(0, 3, 1, 2).float() / 255.0
        _, _, h, w = x.shape
        y0, y1 = (3 * h) // 8, max((5 * h) // 8, (3 * h) // 8 + 4)
        x0, x1 = (3 * w) // 8, max((5 * w) // 8, (3 * w) // 8 + 4)
        crop = x[:, :, y0:y1, x0:x1]
        return self.proj(torch.cat([self.full(x), self.center(crop)], dim=-1))


class ActorCritic(nn.Module):
    def __init__(self, vec_dim, num_actions, arch="cnn", hidden=256, vec_hidden=128, pov_size=64):
        super().__init__()
        self.arch = arch
        self.vec_dim = vec_dim
        self.num_actions = num_actions
        self.hidden, self.vec_hidden, self.pov_size = hidden, vec_hidden, pov_size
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
            self.pov = PovEncoderV2(hidden)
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
        self.pi = _init(nn.Linear(feat, num_actions), 0.01)
        self.v = _init(nn.Linear(feat, 1), 1.0)

    def features(self, obs):
        # 向量特征向后兼容：新增特征接在末尾，旧模型只读前 vec_dim 维
        h = self.vec_norm(self.vec(obs["vec"][..., :self.vec_dim]))
        if self.pov is not None:
            h = self.trunk(torch.cat([self.pov(obs["pov"]), h], dim=-1))
        return h

    def forward(self, obs):
        h = self.features(obs)
        logits = self.pi(h)
        mask = obs.get("mask")
        if mask is not None and mask.shape[-1] > logits.shape[-1]:
            # 旧模型没有后来追加的宏动作：这些动作的 logit 视为负无穷
            pad = torch.full(logits.shape[:-1] + (mask.shape[-1] - logits.shape[-1],), NEG_INF,
                             dtype=logits.dtype, device=logits.device)
            logits = torch.cat([logits, pad], dim=-1)
        if mask is not None:
            logits = torch.where(mask, logits, torch.full_like(logits, NEG_INF))
        return logits, self.v(h).squeeze(-1)

    def act(self, obs, deterministic=False):
        logits, value = self(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    def config(self):
        return {"vec_dim": self.vec_dim, "num_actions": self.num_actions, "arch": self.arch,
                "hidden": self.hidden, "vec_hidden": self.vec_hidden, "pov_size": self.pov_size}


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


def load_checkpoint(path, device="cpu", upgrade=False):
    """upgrade=True：把旧检查点扩展到当前的完整向量长度和动作数，用于继续训练。
    新增的输入列权重为 0、新增动作的 logit 偏置为 -8：原有动作的概率分布几乎不变（新动作初始概率 < 0.1%），
    新动作仍然可以在继续训练中学会。"""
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
    from mc_rl.features import vector_size
    from mc_rl.macros import NUM_MACROS

    if config["vec_dim"] >= vector_size() and config["num_actions"] >= NUM_MACROS:
        return model, data.get("extra", {})
    new = ActorCritic(**{**config, "vec_dim": max(config["vec_dim"], vector_size()),
                         "num_actions": max(config["num_actions"], NUM_MACROS)}).to(device)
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
        else:
            raise ValueError(f"无法扩展参数 {key}: {tuple(value.shape)} -> {tuple(target.shape)}")
    new.load_state_dict(state)
    return new, data.get("extra", {})
