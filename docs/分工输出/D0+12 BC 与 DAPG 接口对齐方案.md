# D0+12 BC 与 DAPG 接口对齐方案

路线 3 用 C 训练的 BC 权重初始化策略，再用 B 的 PPO 在在线轨迹上加入老师动作的模仿损失，由 D 串起训练。本文给出 12 月 6 日的冻结提案。本地已验证示范读取、BC 训练和 PPO 初始化。B、D 确认数值约定并跑通联合更新后，可记录为已冻结。

## 入口与数据约定

| 接口 | 冻结提案 |
| --- | --- |
| C 的离线更新 | `bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=1.0) -> float`。对已掩码的 logits 做带权交叉熵，在一次调用内清梯度、反传、裁剪和更新。调用方 `train_bc` 先过滤非法标签，再仅用训练集的类别频率计算权重，默认 `balance=0.5`。 |
| B 的联合损失 | `ppo_loss(logits, value, mask, actions, old_logp, adv, ret, labels, clip, vf_coef, ent_coef, bc_coef) -> (loss, stats)`。总损失保留梯度，由 `ppo_update` 完成一次反传、裁剪和更新。`ppo_loss` 内按 `mask` 幂等屏蔽非法 logits（如 `logits.masked_fill(~mask, -1e8)`），统一用于策略分布、熵、BC 交叉熵和准确率。`stats` 的值均为有限的 Python `float`，必含 `pg_loss`、`vf_loss`、`entropy`、`approx_kl`、`clip_frac`。启用模仿时另含 `bc_loss`、`bc_acc` 和 `bc_valid_frac`，系数为零时省略这三项。 |
| 老师动作 | `TaskEnv.expert_action()` 返回 `MACROS` 下标。关闭老师时返回 `-1`，老师提议被当前动作掩码屏蔽时，环境返回合法的 `noop` 下标。`labels` 与同一时刻的观测及掩码对齐，分别于 `demo` 和在线 PPO rollout 中采集。 |
| 示范文件 | `demo_0.npz` 含 `vec`（float32）、`pov`（uint8，NHWC）、`mask`（bool）、`labels`（int64）和 `groups`（int64，世界 seed）。用 `load_demos` 读取，同一批数据的图像分辨率须一致。默认 `val_frac=0.05` 时，`seed % 20 == 1` 进入验证集，其余进入训练集。过滤非法标签后两组都须有样本，所有示范种子须与官方评测种子不相交。 |
| 初始化权重 | `bc.pt` 包含模型配置、权重和训练元数据。D 用 `ppo --init` 加载，沿用检查点架构和图像分辨率。持续模仿项用在线老师标签，`demo_0.npz` 由离线 BC 入口读取。 |

## 联合损失的数值约定

1. `bc_coef > 0` 时，先筛选满足 `0 <= label < A` 的行，再检验该行的 `mask[label]`，其中 `A` 是动作数。有效行上用 **不加类别权重的平均交叉熵**，总损失增加 `bc_coef * bc_loss`。`bc_acc` 是这些行上掩码后 argmax 与老师标签一致的比例。
2. `bc_coef > 0` 且没有有效标签时，跳过交叉熵，模仿项为零，并记录 `bc_loss=0.0`、`bc_acc=0.0`、`bc_valid_frac=0.0`。有有效样本时，`bc_loss` 记录乘系数前的均值，`bc_valid_frac` 为该小批量有效行数除以总行数。更新级日志按现有代码对各小批量的统计值取等权均值。
3. `bc_coef=0` 时跳过模仿分支。纯 PPO 和仅做 BC 初始化的消融同时设 `--bc-min 0`。联合试跑从 `--bc-coef 0.5 --bc-decay 0.98 --bc-min 0` 起步，按现有训练循环在非价值预热的更新后衰减。

## 对拍与冻结条件

- **C 已验证**。本地 mock 示范 6,200 条，观测为 `[6200, 67]`，图像为 `[6200, 64, 64, 3]`，动作掩码为 `[6200, 33]`。所有标签均在范围内且通过掩码。CPU 上两轮 BC 的训练损失为 2.801、2.325。训练集 1,938 条，验证集 4,262 条（68.7%），两轮的稀有动作验证准确率均为 0。按现有验证指标的并列处理选中第 1 轮，导出的 `bc.pt` 重新加载并通过前向检查。这批数据用于接口冒烟。
- **B 待确认及对拍**。使用五行小批量，每行掩码为 `[True, True, False]`，传入未掩码的 logits `[0, ln(3), 10]`，标签依次为 `[1, 0, -1, 2, 3]`。前两行有效，预期 `bc_loss = (ln(4/3) + ln(4)) / 2 ≈ 0.836988`、`bc_acc = 0.5`、`bc_valid_frac = 0.4`。保持其他输入相同，`bc_coef=0.5` 相对 `0` 的总损失应增加约 `0.418494`。比较两次反传对输入 logits 的梯度，前两行的两个合法动作列均应有非零梯度差，后 3 行及所有被掩码列的梯度差均为零。再覆盖全无效标签和单样本两个小批量。
- **D 已验收（2026-11-30）**。已接入 B 的 `mc_rl/ppo.py`（PR #2）与 C 的 `checkpoints/bc_v4_dagger.pt`（PR #3）完成端到端联调并封装为 `scripts/train_dapg.sh`：① **Mock 联合验收**（`--tasks wood,craft --num-envs 2 --rollout-steps 16 --minibatch 32 --epochs 1 --critic-warmup 0 --total-steps 64 --bc-coef 0.5 --bc-decay 0.98 --bc-min 0`）：两次联合更新日志 `bc_coef` 分别为 `0.49`、`0.4802`（与预期完全一致），`bc_loss` 由 `6.1746` 降至 `3.6747`，`bc_acc=0.0`、`bc_valid_frac=1.0`，`last.pt` 重新加载通过（`ActorCritic`, `pov_size=64`）；② **真实环境短程冒烟**（`--tasks wood,craft,survive_day --staged 0 --num-envs 1 --total-steps 1024 --critic-warmup 1 --bc-coef 0.5 --bc-decay 0.96 --bc-min 0.02 --lr 1e-4`）：第 1 轮价值预热 `value_only=1.0` 且 `bc_coef=0.5` 未衰减，第 2–4 轮联合更新 `bc_coef` 依次衰减为 `0.48 / 0.4608 / 0.4424`，`bc_valid_frac=1.0`，`bc_acc` 为 `0.398 / 0.552 / 0.225`，`approx_kl` 稳定在 `0.014–0.031`。D 侧联合验收通过，等待 B 侧数值对拍确认即可正式冻结。

## Mock 复现命令

从仓库根目录执行。如果已有 `runs/teacher_v2_verified_mock/demo_0.npz`，可直接从第二条开始。

```bash
python scripts/mcrl.py demo --env mock --device cpu \
  --run runs/teacher_v2_verified_mock --num-envs 2 --steps 3100 \
  --tasks nightfall,survive_day --fixed-tasks nightfall,survive_day --train-seeds 1000-1003

python scripts/mcrl.py bc --env mock --device cpu \
  --run runs/d0p12_interface/bc --demos runs/teacher_v2_verified_mock/demo_0.npz --epochs 2

python scripts/mcrl.py ppo --env mock --device cpu \
  --run runs/d0p12_interface/dapg --init runs/d0p12_interface/bc/bc.pt \
  --tasks wood,craft --train-seeds 1000-1003 --num-envs 2 \
  --rollout-steps 16 --minibatch 32 --epochs 1 --critic-warmup 0 \
  --total-steps 64 --bc-coef 0.5 --bc-decay 0.98 --bc-min 0
```

D0+14 的真实数据采集前，C 需先用真实训练种子复测木剑攻击、拾肉和进食。当前真实回放验证了种子 1000 的上岸和种子 1001 的工具合成，完整狩猎链已经在 mock 回放中复现。正式采集可用较宽的训练种子范围（如 `1000-1999`），采完核对两组样本数和验证集占比，并统计整体及各任务的 `noop` 占比。若占比较高，结合回放排查老师提议是否频繁被掩码替换。
