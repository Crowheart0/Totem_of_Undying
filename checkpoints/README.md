# BC / DAgger 初始化权重（C 交付给 D 用于 DAPG）

本目录用于组内共享模仿学习初始化权重，供 D 在路线 3（DAPG）中通过 `--init` 加载；最终打包提交时 `scripts/package_submission.py` 按白名单只打包 `weights/best.pt`，本目录不会进入提交压缩包。

## 权重清单

| 文件 | 来源 | 推荐用途 | 架构 / 特征 | 画面尺寸 | 离线指标（独立世界种子验证） | 真机闭环诊断（独立未见种子） | SHA-256 |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `bc_v7_chop6.pt` | 自包含 v7 老师全技能链示范 + 阶段清洗 + 夜间避难因果不变性增强（总样本 86,091 条，121 训练 / 11 验证世界，官方 `chop=6`） | **最新主推 DAPG `--init`** | `cnn_v2` / 69 维 | `64×64` | `val_acc 74.2%` / `skill_acc 51.8%` / `vis_acc 28.3%` / `craft_acc 72.3%` / `day_trb 7.6%` / `night_ent 0.25` | 9 种子纯贪心 2 轮实测（18 局，无 `water_guard`）：**16/18（88.9%）满血通关（8/9 + 8/9）**，中位 **23,953 刻**，**0 溺水**，均分 **83.06**（第 1 轮 **85.56**，`log 4/9 · table 3/9 · tool 3/9 · shelter 8/9`，2 局 100/100 完整链） | `d220e55ec9be1bf3b49d9b7be1bf97daa63a313828b8d61508b7ff21eb2a0247` |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | 历史对照 | `cnn` / 67 维 | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 诊断种子 1102/1122：中位存活 **21,086 刻**，**2/4 通关**，**3/3 首次缺氧恢复** | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 旧版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 历史消融对照 | `cnn` / 67 维 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 诊断种子 1102/1122：中位存活 **16,256 刻**，**1/4 通关** | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

> 种子隔离：
> - `bc_v7_chop6.pt` 训练/验证世界来自 `4000-4999`（v7 老师全技能链）与 `2000-2061`（v4 `chop=6` 与缺氧恢复），按 `seed % 20 == 1` 严格固定划分 121 训练 / 11 验证世界，与官方 10 评测种子（`EVAL_SEEDS`）、9 种子闭环验证集（`1162, 1222, 1242, 10010-10015`）及 D 的 DAPG 预留种子（`1300-1999`）完全不相交。
> - `bc_v7_chop6.pt` 的 69 维特征与 `cnn_v2` 架构完全向后兼容旧 67 维权重，并直接兼容 `main` 原版 `mc_rl/ppo.py`（已通过 `mock` 环境 `--init` 端到端冒烟）；最终提交打包时请 A 确认白名单包含 `mc_rl/models.py` 与 `mc_rl/features.py`。

## `bc_v7_chop6.pt` 9 种子纯贪心实测对照（`deterministic=True`，无 `water_guard`）

测试种子：`1162, 1222, 1242, 10010, 10011, 10012, 10013, 10014, 10015`（与 `submission.py` 推理口径完全一致，官方 `chop=6`）。

| 模型 | 通关率（满血） | 中位存活刻数 | 均分 | `log` | `table` | `tool` | `shelter` | 溺水 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧基线 `bc_v6_chop6.pt`（4 轮均值） | 7.5/9 (83.3%) | ~23,945 | — | 3.0/9 | 1.8/9 | 1.0/9 | 7.5/9 | 0 |
| **`bc_v7_chop6.pt`（第 1 轮）** | **8/9 (88.9%，8 满血)** | **23,949** | **85.56** | **4/9** | **3/9** | **3/9** | **8/9** | **0** |
| **`bc_v7_chop6.pt`（第 2 轮）** | **8/9 (88.9%，8 满血)** | **23,957** | **80.56** | 2/9 | 0/9 | 0/9 | 6/9 | **0** |
| **`bc_v7_chop6.pt`（2 轮合计 18 局）** | **16/18 (88.9%，16 满血)** | **23,953** | **83.06** | **3.0/9** | **1.5/9** | **1.5/9** | **7.0/9** | **0/18** |

- 两轮实测覆盖了全部 9 个独立种子满血通关，夜间 `place_table / craft_planks` 死锁归零（`0/18`），第 1 轮在 `seed 1242` 与 `seed 10015` 均以纯贪心打出 **100/100 完整技能链**（砍树→工作台→木剑+木镐→5–6 格深井封顶）。
- 后续若需扩展 `homing / combat / cook` 技能，可直接基于现有 `runs/bc_v7/` 示范库增量追加对应子任务 `.npz` 续训（69 维向量与 33 个宏动作已预留扩展位）。

### 已知边界与 DAPG 协作建议

- **主生存链已扎实掌握**：防溺水（0/18 溺水）、砍树→工作台→木剑/木镐、日落前深井封顶与夜间零 `place_table` 死锁均已通过 18 局纯贪心实测验证，可直接稳定支撑 `survive_day` 满分 100/100。
- **狩猎 / 进食 / 火把尚未在实战中掌握**：虽然新版老师（`mc_rl/expert.py`）已补齐三项技能链且 `mc_rl/imitation.py` 已内置对应的因果增强，但受限于单帧 `64×64` 无记忆视野、`action_repeat=8` 控制粒度与本版权重（`bc_v7_h`）训练集中稀缺样本数（`attack 176`、`equip_meat / eat` 各 `2`、`craft_torch / place_torch` 各 `4`），当前权重在 18 局 `survive_day` 实测中 `meat / eat / torch` 触发率均为 `0/18`（已具备手持肉 `eat` 与有煤+棍 `craft_torch` 响应，但尚不会主动追杀移动动物、主动挖地表煤矿或自动切肉 `equip_meat`）。
- **给 D 的 DAPG 聚焦建议**：由于 `survive_day` 官方评分与训练奖励表均不依赖狩猎、进食动作或火把，建议 DAPG 将预算集中在 `wood,craft,tools,survive_day` 拉稳主链触发率并消除白天局部发呆，不要把算力分散到 `hunt / eat / torch`；若后续要重点攻克移动目标狩猎，建议在模型侧引入多帧堆叠（`frame_stack`）后再行补训。

### 复现训练命令

```bash
python scripts/mcrl.py bc \
  --run runs/bc_v7/bc_v7_h \
  --demos runs/bc_v7/d1_survive/demo_101_clean.npz \
          runs/bc_v7/d1_val/demo_105.npz \
          runs/bc_v7/d1b_nightfall/demo_104.npz \
          runs/bc_v7/d2_precraft/demo_102.npz \
          runs/bc_v7/d3_scarce/demo_103.npz \
          runs/bc_v7/teacher_reverify/demo_21.npz \
          runs/bc_v4/demo_v4.npz \
          runs/water_recovery/recovery_train.npz \
  --arch cnn_v2 --epochs 20 --lr 3e-4 --balance 0.22 \
  --stuck-dropout 0.75 --chop-boost 1.4 --align-survive-onehot 0.75 \
  --post-craft-trb-frac 0.15 --post-craft-wander-frac 0.60 \
  --transition-upsample 4 --focus-vis-select --device cuda --seed 0
```

## D 的 DAPG 启动参考命令

已在 `mock` 环境下结合 `main` 原版 `mc_rl/ppo.py` 完成 `checkpoints/bc_v7_chop6.pt` 的端到端联调冒烟（含 `critic_warmup`、联合 `bc_loss`、`bc_coef` 衰减与 `last.pt` 重载）。

```bash
python scripts/mcrl.py ppo \
  --run runs/dapg_v7 \
  --init checkpoints/bc_v7_chop6.pt \
  --pov-size 64 \
  --tasks wood,craft,tools,survive_day \
  --train-seeds 1300-1999 \
  --staged 0 \
  --task-weights '{"wood":0.2,"craft":0.15,"tools":0.15,"survive_day":0.5}' \
  --num-envs 4 \
  --total-steps 100000 \
  --max-episodes 100 \
  --critic-warmup 3 \
  --bc-coef 0.5 \
  --bc-decay 0.96 \
  --bc-min 0.02 \
  --lr 1e-4 \
  --device cuda
```

> 建议：正式选定 `best.pt` 后，用 `deterministic=True`（与 `submission.py` 口径一致、关闭 `water_guard`）在独立验证种子复测确认无贪心死循环。
