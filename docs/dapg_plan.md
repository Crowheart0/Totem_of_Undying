# 路线 3（DAPG）整合方案与训练配置（D）

> 维护人：D（DAPG 整合 · 实验管理 · 展示统筹）  
> 对应交付物：`todo_D` D0+4 整合方案文档 / D0+8 DAPG 训练脚本  
> 更新日期：2026-11-30

---

## 1. 路线选择与 DAPG 整合架构

本组选择**路线 3（混合 DAPG）**：

1. **离线模仿初始化（BC / DAgger → `--init`）**：直接使用 C 交付的 `checkpoints/bc_v4_dagger.pt`（主推，诊断 2/4 通关、中位存活 21,086 刻）作为策略网络热启动，`checkpoints/bc_v4.pt` 作为备选初始化与消融对照。
2. **价值头预热（`--critic-warmup 3`）**：离线 BC/DAgger 仅训练策略头（Actor），价值头（Critic）参数仍处于初始状态。DAPG 起步前 3 次更新仅更新价值头（`value_only=1.0`），不计算策略梯度、不衰减 `bc_coef`，避免初期失真的优势估计破坏已学好的技能链。
3. **在线 PPO + 持续模仿损失（`--bc-coef` / `--bc-decay` / `--bc-min`）**：预热结束后进入联合更新，在 B 实现的 `ppo_loss` 中叠加在线老师动作的掩码交叉熵 `bc_coef * bc_loss`。前期通过较大 `bc_coef` 锚定砍树/合成/庇护/进食等核心技能，随着训练推进按 `bc_decay` 指数衰减至 `bc_min`，逐步释放 PPO 自主优化长时生存鲁棒性的空间。

---

## 2. 课程设计与对比方案

框架支持两种任务调度方式，本阶段设计为对照实验：

| 方案 | 参数 | 规则说明 | 适用场景 |
| --- | --- | --- | --- |
| **A. 固定权重联合微调（首训主推）** | `--staged 0 --tasks wood,craft,survive_day --task-weights '{"wood":0.25,"craft":0.15,"survive_day":0.6}'` | 跳过最基础阶段，将采样算力集中在采木、合成与完整一天生存 | `bc_v4_dagger.pt` 已具备前置基础技能，直接针对 `survive_day` 优化性价比最高 |
| **B. 5 阶段课程解锁（对照）** | `--staged 1`（默认 10 核心任务） | 前沿阶段满足以下任一条件即解锁下一阶段：①成功率 ≥ 0.5；②得分均值 ≥ 50；③该阶段每个任务跑满 12 局；`survive_day` 权重最高（2.0），`torch` 最低（0.3） | 验证渐进式课程解锁对工具/进食/火把等高阶技能链的增益 |

---

## 3. 文件所有权与协作接口

遵循《分工总方案》与《D0+12 BC 与 DAPG 接口对齐方案》：

- **D 维护文件**：`docs/dapg_plan.md`、`scripts/train_dapg.sh`、最终交付权重 `weights/best.pt`、消融汇总与报告统稿 / PPT 拼装。
- **接口边界（严守不改他人核心算法文件）**：
  - 调用 **B** 的 `mc_rl/ppo.py`（`compute_gae`、`ppo_loss` 含 `bc_coef` 在线模仿损失、`train_ppo`）；
  - 调用 **C** 的初始化权重 `checkpoints/bc_v4_dagger.pt` / `checkpoints/bc_v4.pt` 与在线 `TaskEnv.expert_action()`；
  - 向 **A** 交付候选/最终 `weights/best.pt`，复核 `submission.py`（`deterministic=True`、`pov_size=64`、相对路径加载、无训练副作用）；
  - 禁止修改 `survive_day/` 与 `mc_rl/tasks.py`。
- **种子严格隔离**：训练种子限定 `1000-1999`，调参选型仅使用独立验证种子（`--validation`），严禁使用官方 10 评测种子（`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`）调参。

---

## 4. 训练与消融实验配置矩阵

所有命令统一封装于 `scripts/train_dapg.sh`，按环境资源通过环境变量调整 `NUM_ENVS` 与 `DEVICE`（单机 16GB 笔记本建议 `NUM_ENVS=1~2, DEVICE=cpu`；多核服务器建议 `NUM_ENVS=4~8, DEVICE=cpu|cuda`）：

| 实验组 | 脚本入口 | 初始化 | 持续模仿损失 | 任务调度 | 目的 |
| --- | --- | --- | --- | --- | --- |
| Mock 接口验收 | `bash scripts/train_dapg.sh mock` | `bc_v4_dagger.pt` | `0.5 / 0.98 / 0` | `wood,craft` | 验证 B/C/D 联合更新、`bc_coef` 衰减与 `last.pt` 重载 |
| 真实环境冒烟 | `bash scripts/train_dapg.sh smoke` | `bc_v4_dagger.pt` | `0.5 / 0.96 / 0.02` | `staged=0` | 3–5 分钟快速验证真实 Minecraft + Xdummy 端到端稳定运行 |
| **M3 首训主线 (`dapg_v1`)** | `bash scripts/train_dapg.sh train` | `bc_v4_dagger.pt` | `0.5 / 0.96 / 0.02` | `staged=0` | `lr=1e-4`, `critic_warmup=3`, `total_steps=100000`, `max_episodes=100` |
| 课程解锁对照 (`dapg_staged`) | `bash scripts/train_dapg.sh staged` | `bc_v4_dagger.pt` | `0.5 / 0.98 / 0.02` | `staged=1` | 对比 5 阶段课程解锁 vs 固定权重微调 |
| **整合消融：无持续模仿 (`bc_init_only`)** | `bash scripts/train_dapg.sh ablation_no_bc` | `bc_v4_dagger.pt` | `0 / 1.0 / 0` | `staged=0` | 仅保留 BC 初始化 + 纯 PPO，隔离验证持续模仿损失贡献 |
| 外部对照（B 提供） | 纯 PPO | 无 | `0` | — | 隔离验证 BC 初始化贡献 |
| 外部对照（C 提供） | 纯 BC / DAgger | `bc_v4*.pt` | — | — | 隔离验证在线 PPO 微调贡献 |

### 调参优先级（D0+12 ~ D0+16）

1. **学习率 `lr`**：`1e-4`（基线） vs `5e-5`（若出现策略遗忘或 `approx_kl` 偏高则下调）；
2. **持续模仿衰减 `bc_coef / bc_decay / bc_min`**：`(0.5, 0.96, 0.02)` vs `(0.3, 0.98, 0.05)`；
3. **任务权重 / 课程阶段**：根据 C 的技能链回放核查结果，补强工具/进食/庇护短板任务权重；
4. **贪心一致性核查**：每次产出候选 `best.pt` 后，必须按 `submission.py` 口径（`deterministic=True`）在独立验证种子复测，排查贪心死循环。

---

## 5. M4 中期门禁与降级决策规则（12/12 硬节点）

在 **D0+18（12/12）** 联合 A/B/C 完成候选模型核查，按以下标准拍板（最晚 **D0+24 = 12/18** 锁定，不拖到 D0+26）：

1. **通过标准（采用 DAPG `best.pt`）**：
   - 独立验证及 10 种子评测的中位存活步数和 `survival_steps >= 23800` 通关率不低于单组件基线（纯 PPO、纯 BC/DAgger）且显著优于三基线；
   - 回放核查确认砍树、合成、庇护及进阶技能在多个种子复现，无“挖坑封顶蹲一夜”刷分行为。
2. **降级预案**：
   - 若 DAPG 经两轮调参仍不收敛、出现灾难性遗忘或全面弱于单组件，则果断降级提交表现最佳的 **C 的 `bc_v4_dagger.pt`** 或 **B 的纯 PPO checkpoint** 作为 `weights/best.pt`；
   - 在报告中如实呈现完整对比曲线、消融表与降级决策依据。

---

## 6. 已完成验证记录（2026-11-30）

### 6.1 Mock 端到端联调（`runs/d0p12_dapg_check`）

- 接入 B 的 `mc_rl/ppo.py`（PR #2）与 C 的 `checkpoints/bc_v4_dagger.pt`（PR #3），参数 `--num-envs 2 --rollout-steps 16 --minibatch 32 --epochs 1 --critic-warmup 0 --total-steps 64 --bc-coef 0.5 --bc-decay 0.98 --bc-min 0`；
- **结果**：
  - Update 1：`bc_coef=0.49`，`bc_loss=6.1746`，`bc_acc=0.0`，`bc_valid_frac=1.0`；
  - Update 2：`bc_coef=0.4802`，`bc_loss=3.6747`，`bc_acc=0.0`，`bc_valid_frac=1.0`；
  - `last.pt` 重新加载通过（`ActorCritic`, `pov_size=64`）。

### 6.2 真实 Minecraft 环境 DAPG 冒烟（`runs/dapg_smoke_real`）

- 平台：WSL2 Ubuntu 26.04.1 LTS（OpenJDK `1.8.0_514` + Xdummy `:1` + `TMPDIR` 独立主盘目录）；
- 参数：`--init checkpoints/bc_v4_dagger.pt --pov-size 64 --tasks wood,craft,survive_day --staged 0 --num-envs 1 --total-steps 1024 --max-episodes 2 --critic-warmup 1 --bc-coef 0.5 --bc-decay 0.96 --bc-min 0.02 --lr 1e-4 --device cpu`；
- **结果（4 次更新，共 12,320 游戏刻，~30.5 ticks/s）**：
  - Update 1（Critic 预热）：`value_only=1.0`，`vf_loss=10.644`，`bc_coef=0.5`（未衰减，省略模仿统计项，符合设计）；
  - Update 2（联合更新）：`vf_loss=3.379`，`entropy=1.265`，`approx_kl=0.0311`，`bc_loss=1.962`，`bc_acc=0.398`，`bc_valid_frac=1.0`，`bc_coef=0.48`；
  - Update 3（联合更新）：`vf_loss=2.412`，`entropy=1.148`，`approx_kl=0.0241`，`bc_loss=1.479`，`bc_acc=0.552`，`bc_valid_frac=1.0`，`bc_coef=0.4608`；
  - Update 4（联合更新）：`vf_loss=7.675`，`entropy=1.357`，`approx_kl=0.0143`，`bc_loss=3.716`，`bc_acc=0.225`，`bc_valid_frac=1.0`，`bc_coef=0.4424`。

---

## 7. `chop=6` + `cnn_v2` 真实环境调参消融与候选权重归档（2026-12-05）

为保持与 A 的三基线及 B 的纯 PPO 宏动作口径完全一致，在分支 `exp/bc-chop6-dapg` 上将 `mc_rl/macros.py` 回退至官方 `chop=6`（48 刻），仅保留 `models.py`（`cnn_v2`）、`features.py`（69 维显式 `low_air` / `shelter_time`）与 `imitation.py`（`load_demos` 自动补算 69 维 + `stuck_dropout`），用全量 `chop=6` 清洗数据离线重训得初始化底座 `checkpoints/bc_v6_chop6.pt`，并在云端（16c32G，训练种子 `1300-1999`，预算 `60,000` 步 / `≤90` 局，严格在 10 万步 / 100 局预算内）完成三组关键在线微调对照。

### 7.1 四版本 9 种子 `greedy`（`deterministic=True`）同口径对比

评测种子：干地诊断 `1162, 1222, 1242` + 独立验证 `10010-10015`（与所有训练种子及官方 10 评测种子严格隔离），官方 `chop=6`，`water_guard=False`：

| 版本 | 在线微调配置 | 9 种子通关 | 中位存活 | 采木 (`log1`) | 工作台 | 木制工具（木剑/木镐） | 确认封顶 | 关键诊断 |
| --- | --- | :---: | ---: | :---: | :---: | :---: | :---: | --- |
| `bc_v6_chop6.pt` | 纯 BC 初始化（4 轮 36 局均值） | 7.5/9（83.3%） | ~23,945 | 3.0/9 | 1.8/9 | 1.0/9 | 7.5/9 | 强冷启动底座，偶发白天掉洞/夜怪死 |
| `dapg_v6_chop6/best.pt`（u15） | `bc_coef=0.15, lr=3e-5, ent=0.002, rollout=256` | 6/9（66.7%） | 23,895 | 0/9 | 0/9 | 0/9 | 6/9 | **反面消融**：未清洗在线 `bc_loss` 比 `pg_loss` 大 50–200×，灌爆 `turn_right_big`（43–98%）且夜晚熵由 `0.04` 飙升至 `0.85` |
| `dapg_v6_chop6_nobc/best.pt`（u28） | `bc_coef=0, lr=1e-5, ent=0.0005, vf=0.25, rollout=512, warmup=10, survive_day=0.8` | 8/9（88.9%） | 23,960 | 1/9 | 1/9 | 1/9（木剑） | 7/9 | 彻底治愈打转（`0.2–1.8%`）与熵爆（`0.06`），训练分 `35.0→60.2` 单调提升，但 `survive_day` 占比过高使采木变保守 |
| **`checkpoints/ppo_v6_chop6_skill_last.pt`**（u30） | 同上防崩超参 + 技能平衡配比 `wood:0.40, craft:0.25, survive_day:0.35` | **9/9（100% 满血）** | **23,956** | **3/9** | **3/9** | **2/9（1 木剑 + 1 木镐）** | **8/9** | **生存率、工作台、木制工具、封顶全面最优**（0 死亡；`1162` 采木→木剑装备、`10013` 采木→工作台、`10015` 采木→木镐；离线 `val_acc` `0.670→0.692`） |

### 7.2 候选归档与提交注意事项

- **已归档最终候选权重**：`checkpoints/ppo_v6_chop6_skill_last.pt`（SHA-256：`c73fd29ffd35fa9c9d8bcd6aea8f53c13c1e342d389c7e5d67232ed6dea83790`），本地同步放置于 `weights/best.pt` 供 `submission.py` 加载；
- **待 A 同步的打包白名单**：因 `macros.py` 已保持官方 `chop=6`，打包提交时 A 只需在 `scripts/package_submission.py`（`CODE_FILES`）和 `scripts/check_submission.py`（`REQUIRED_FILES`）中追加 `models.py` 与 `features.py`；
- **待完成 M5 正式评测**：按 `submission.py` 口径（`deterministic=True`）在官方 10 个固定种子（`EVAL_SEEDS`）上评测并录回放 HTML，产出最终 `results/policy.json` 与 `results/replay/`。
