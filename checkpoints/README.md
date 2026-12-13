# BC / DAgger 初始化权重（C 交付给 D 用于 DAPG）

本目录用于组内共享模仿学习初始化权重，供 D 在路线 3（DAPG）中通过 `--init` 加载；最终打包提交时 [scripts/package_submission.py](../scripts/package_submission.py) 按白名单只打包 `weights/best.pt`，本目录不会进入提交压缩包。

- **当前主推 v9 DAPG 底座**：[`bc_v9_wood_tools_r3s1.pt`](bc_v9_wood_tools_r3s1.pt)（73 维纯标准观测、全程 `aux_coef=0` 无特权辅助监督、无 `water_guard` 外挂；基于 v9 自然开局两阶段纯 BC 底座 R3 做纯离线稳定性与入夜庇护边界修复，冻结视觉编码器 `pov` 与价值头 `v`）。
- **历史基线对照**：[`bc_v7_chop6.pt`](bc_v7_chop6.pt)（69 维 / 33 宏动作）、[`bc_v4_dagger.pt`](bc_v4_dagger.pt) / [`bc_v4.pt`](bc_v4.pt)（67 维）。
- **已清理说明**：含训练期特权辅助头（`--aux-coef 1.5`）的 `bc_v8_chop6.pt` 及旧版 `bc_v9_wh_safe.pt`（见历史提交 `94fcf7b`）已从本分支移除，不再作为候选提交底座。

## 权重清单

| 文件 | 来源 | 推荐用途 | 架构 / 特征 | 画面尺寸 | 离线指标（独立世界验证） | 真机闭环评测（`deterministic=True`，无 `water_guard`） | SHA-256 |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `bc_v9_wood_tools_r3s1.pt` | v9 白名单自然开局示范（214 训练 / 19 验证世界，共 77,292 条，`aux_coef=0`，`start_profile=none`）两阶段纯 BC + 纯离线稳定性与入夜庇护边界修复（`S1G`，冻结 `pov` 与 `v`） | **当前推荐：全合规 DAPG `--init` 主底座** | `cnn_v2` + `CoordConv` / 73 维（含 `no_progress` / `torches_placed` / `torch_fails`）/ 34 宏动作（1 帧） | `64×64` | `kl=0.0048`（相对 R3） / `val_loss 0.4224` / `vis_acc 47.9%` / `chop 121/166` / `2log 1.76%`（`tools 1.40%`，贪心 `0/384`） / `air0 384/384 (91.3%)` / `night_p85` 零 `look_level` 串味 / 独立 19 验证世界 `dig_down 10/12 (83.3%)` | **10 官方固定种子只读对照（`11..607`，`action_repeat=1`）：8/10 满血通关（中位 23,965 刻，均分 79.50，0 夜怪死，1 洞穴 + 1 溺水），`log 7/10`、`place_table 7/10`、`wooden_sword 7/10`、`both_tools 6/10`、`shelter 6/10`、3 局 100/100 完整链**；非官方 `VAL_DIAG_SEEDS`（9 种子）：**7/9 满血通关（入夜 7/7 = 100%，0 溺水 / 0 夜怪死，中位 23,968 刻），`both_tools 4/9 (44.4%)`、3 局 100/100**；非官方 `18510–18518`（9 种子）：**7/9 通关（入夜 7/7 = 100%，0 溺水 / 0 夜怪死，中位 23,968 刻），`both_tools 3/9`、2 局 100/100**；12 局冻结随机采样（`19400–19411`）：**12/12 零死亡**，`wood` 里程碑奖励 52.0（`log3 2/6`），`tools` 双工具 1/6 | `c661ad417f27afde899d5ff340a149eb0d849479e3d0d39bd010eaf56015015f` |
| `bc_v7_chop6.pt` | 自包含 v7 老师全技能链示范 + 阶段清洗 + 夜间避难因果不变性增强（86,091 条，121 训练 / 11 验证世界，官方 `chop=6`） | 历史主基线对照 | `cnn_v2` / 69 维 / 33 宏动作 | `64×64` | `val_acc 74.2%` / `skill_acc 51.8%` / `vis_acc 28.3%` / `craft_acc 72.3%` / `day_trb 7.6%` / `night_ent 0.25` | `VAL_DIAG_SEEDS` 9 种子 2 轮（18 局）：16/18（88.9%）满血通关，中位 23,953 刻，0 溺水 / 2 夜怪或洞穴死，均分 83.06，`log 6/18`、`table 3/18`、`both_tools 2/18`、2 局 100/100 | `d220e55ec9be1bf3b49d9b7be1bf97daa63a313828b8d61508b7ff21eb2a0247` |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | 历史对照 | `cnn` / 67 维 | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 诊断种子 1102/1122：中位存活 21,086 刻，2/4 通关，3/3 首次缺氧恢复 | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 旧版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 历史消融对照 | `cnn` / 67 维 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 诊断种子 1102/1122：中位存活 16,256 刻，1/4 通关 | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

> 合规边界、种子隔离与打包兼容性说明：
> - **`bc_v9_wood_tools_r3s1.pt`**：严格使用 214 训练 / 19 验证白名单世界（77,292 条），全程 `aux_coef=0`、`start_profile=none`，只使用标准观测与教师动作，无任何训练期或推理期特权监督与规则守卫。训练/验证集与官方 10 评测种子（`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`）、`VAL_DIAG_SEEDS`（`1162, 1222, 1242, 10010–10015`）、开发/回归/采样种子（`18510–18518`、`19400–19411`）及 D 的 DAPG 预留种子（`1300–1999`）**零交集**；官方 10 种子仅在冻结后做一次性只读对照，未用于调参或选模。
> - **框架兼容性**：原生 73 维 1 帧 `cnn_v2 + CoordConv` / 34 宏动作，已通过 CPU 重载、`--init` 精确对齐与 mock DAPG（3 轮价值预热 + 2 轮联合更新，`bc_valid_frac=1.0`）校验，直接兼容 `submission.py` 与 `mc_rl/ppo.py`；`survive_day/` 与 `mc_rl/tasks.py` 与官方 v1.2.0 保持零改动一致。
> - **给 A 同学的打包提醒**：[scripts/package_submission.py](../scripts/package_submission.py) 当前 `CODE_FILES = ["agents.py", "ppo.py", "imitation.py", "expert.py"]`；最终使用 v9 权重（或基于其训出的 DAPG `best.pt`）打包提交时，请务必将 **`mc_rl/models.py`、`mc_rl/features.py`、`mc_rl/macros.py`** 一并加入白名单（以支持 `CoordConv`、73 维特征与 34 宏动作 `attack_chase`）。

## 官方 10 固定种子只读对照（对比 A 的三基线，见 [docs/report_A.md](../docs/report_A.md)）

测试种子：`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`（`action_repeat=1`、`deterministic=True`、关闭 `water_guard`，与 `submission.py` / `evaluate(agent)` 完全一致；此表仅作与三基线的只读对照及纯 BC 消融行）。

| 策略 | 中位存活步数 | 活过一天（≥23800） | 满血通关 | 官标均分 | `log1` / `place_table` / `both_tools` / `shelter` | 死因分布 |
| --- | ---: | :---: | :---: | :---: | :---: | --- |
| `noop` | 17,498.5 | 1/10 | — | — | — | `night_monster×6, fall×1, other×1, cave×1` |
| `daytime`（含守卫） | 18,570.5 | 3/10 | — | — | — | `night_monster×4, cave×3` |
| `random_macro` | 23,076.5 | 5/10 | — | — | — | `cave×3, night_monster×2` |
| **`bc_v9_wood_tools_r3s1.pt`（纯 BC）** | **23,965.0** | **8/10** | **8/10** | **79.50** | **7/10 · 7/10 · 6/10 · 6/10** | **`cave×1, drown×1`（0 夜怪死）** |

## 非官方全天验证汇总（跨 18 局未见世界，`deterministic=True`，无 `water_guard`）

| 测试集 | 模型 | 通关率（满血） | 入夜存活率 | 中位刻数 | 官标均分 | `log1` | `table` | `both_tools` | 100/100 局数 | 溺水 / 夜怪死 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VAL_DIAG_SEEDS`（9 种子 × 2 轮） | `bc_v7_chop6.pt` | 16/18 (88.9%, 16) | 16/18 (88.9%) | 23,953 | 83.06 | 6/18 (33.3%) | 3/18 (16.7%) | 2/18 (11.1%) | 2/18 (11.1%) | 0 / 2 |
| `VAL_DIAG_SEEDS`（9 种子 × 1 轮） | **`bc_v9_wood_tools_r3s1.pt`** | 7/9 (77.8%, 7) | **7/7 (100%)** | **23,968** | 73.89 | **5/9 (55.6%)** | **4/9 (44.4%)** | **4/9 (44.4%)** | **3/9 (33.3%)** | **0 / 0** |
| `18510–18518`（9 种子 × 1 轮） | **`bc_v9_wood_tools_r3s1.pt`** | **7/9 (77.8%, 6)** | **7/7 (100%)** | **23,968** | **73.33** | 3/9 (33.3%) | **3/9 (33.3%)** | **3/9 (33.3%)** | **2/9 (22.2%)** | **0 / 0** |

> 跨 28 局未见全天世界合计：`22/28 (78.6%)` 通关、`21/28` 满血、`0/28` 夜怪死、`1/28` 溺水、`both_tools 13/28 (46.4%)`、100/100 完整链 `8/28 (28.6%)`。剩余主要提升空间为白天探索避洞/避岩浆与持剑后主动狩猎拾肉，正好交由 DAPG 在线强化学习优化。

## D 的 DAPG 启动参考命令

正式启动前请按[作业第七节](../Homework2-Minecraft.md#L542)核对 10 万决策步 / 100 局剩余额度，并定期归档快照：

```bash
out=$(mktemp -d runs/dapg_v9_r3s1_XXXXXX)
python scripts/mcrl.py ppo --env minerl --device cuda --run "$out" \
  --init checkpoints/bc_v9_wood_tools_r3s1.pt \
  --start-profile none --pov-size 64 --action-repeat 8 \
  --tasks wood,tools,survive_day --staged 0 --train-seeds 1300-1999 \
  --task-weights '{"wood":0.30,"tools":0.30,"survive_day":0.40}' \
  --num-envs 3 --rollout-steps 256 --minibatch 256 --epochs 4 \
  --critic-warmup 3 --lr 3e-5 --ent-coef 0.005 \
  --bc-coef 0.15 --bc-decay 0.97 --bc-min 0.02 \
  --total-steps 100000 --max-episodes 100 --seed 42
```

> 建议：正式选定 `best.pt` 后，用 `deterministic=True`（与 `submission.py` 口径一致、关闭 `water_guard`）在独立验证种子复测工具链、狩猎与全天存活确认无贪心死循环；最终提交打包前请 A 核对 `scripts/package_submission.py` 的 `CODE_FILES` 已加入 `models.py`、`features.py`、`macros.py`。
