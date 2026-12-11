# BC / DAgger 初始化权重（C 交付给 D 用于 DAPG）

本目录用于组内共享模仿学习初始化权重，供 D 在路线 3（DAPG）中通过 `--init` 加载；最终打包提交时 `scripts/package_submission.py` 按白名单只打包 `weights/best.pt`，本目录不会进入提交压缩包。

## 权重清单

| 文件 | 来源 | 推荐用途 | 架构 / 特征 | 画面尺寸 | 离线指标（独立世界种子验证） | 真机闭环诊断（独立未见种子） | SHA-256 |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `bc_v9_wh_safe.pt` | v9 73 维去死锁 + 像素可见狩猎/中段进食火把补采（合并 `demo_700 / demo_720_trim / demo_730 / demo_750` 共 63,167 条，官方 `chop=6`，从零 20 轮，无推理黑科技） | **采木/工具/狩猎向 DAPG `--init`（73 维技能增强底座）** | `cnn_v2` + `CoordConv` / 73 维（含 `no_progress` / `torches_placed` / `torch_fails`）/ 34 宏动作（1 帧） | `64×64` | `val_acc 89.0%` / `skill_acc 57.0%` / `vis_acc 38.1%` / `rare_acc 51.5%` / `attack 40.0%` / `attack_chase 28.6%` / `chop 62.0%` / `place_table 100%` / `sneak 100%` / `day_trb 3.6%` / `surv_trb 3.4%` / 探针 `eat 100% · fed_guard 100% · torch_stop 100%` | 9 种子纯贪心全天 `survive_day`（无看门狗/无 `water_guard`）：**6/9 通关（5 满血），0 溺水，0 夜怪死亡**（3 死全为做完工具后白天进洞/地形），**`log1 6/9 (4× v8)`、`log3 4/9`、`table_placed 6/6 (12× v8)`、`sword 5/9 (10× v8)`、`both_tools 2/9`（2 局满分 100）、自然全天 `meat1+ate 1/9`（`seed 10015` 完整砍木→建台→做剑→击杀→拾肉→进食）、3 次射线命中（仅 19 次挥剑零乱挥）**；6 种子 `tools` 短测 **`1/6` 满分 100（`max_chop=8`、0 死）**；暗井 `shelter_torch` 原生无看门狗 `sneak 97.6%–98.9%` | `1a5fa23ce7f067523c67a38e98c0b698d2e2dd71ac02172a3e027a547a948d86` |
| `bc_v8_chop6.pt` | v8 学生友好老师新采集（纯成功 `hunt / tools / survive_day`，含特权辅助视觉标签）+ 旧示范毒帧/空转清洗（总样本 57,569 条，167 训练 / 12 验证世界，官方 `chop=6`） | **稳健保底生存向 DAPG `--init`（不覆盖基线）** | `cnn_v2` + `CoordConv` / 70 维 / 34 宏动作（1 帧） | `64×64` | `val_acc 88.1%` / `skill_acc 52.0%` / `vis_acc 34.6%` / `rare_acc 53.6%` / `chop 77.2%` / `craft_pickaxe 100%` / `place_table 100%` / `day_trb 3.2%` / `surv_trb 2.0%` / `night_ent 0.18` | 9 种子纯贪心 2 轮实测（18 局，无 `water_guard`）：**17/18（94.4%）满血通关（9/9 + 8/9）**，中位 **23,955 刻**，**0 溺水**，**0 夜间遇怪死亡**，官标均分 **86.11**（第 1 轮 **90.56**，`shelter 16/18`，`seed 10015` 首次在自然全天 `survive_day` 完成建台→木剑→追杀拾肉→满血通关）；10 种子自然 `hunt` 短测 **`success 1/10 · meat3 1/10`**（可视动物条件转化率 50%） | `94465d4ec79968e06cc55161815657945406f023d004bbe3496eef769ab35c1e` |
| `bc_v7_chop6.pt` | 自包含 v7 老师全技能链示范 + 阶段清洗 + 夜间避难因果不变性增强（总样本 86,091 条，121 训练 / 11 验证世界，官方 `chop=6`） | 历史主基线对照 | `cnn_v2` / 69 维 / 33 宏动作 | `64×64` | `val_acc 74.2%` / `skill_acc 51.8%` / `vis_acc 28.3%` / `craft_acc 72.3%` / `day_trb 7.6%` / `night_ent 0.25` | 9 种子纯贪心 2 轮实测（18 局，无 `water_guard`）：**16/18（88.9%）满血通关（8/9 + 8/9）**，中位 **23,953 刻**，**0 溺水**，均分 **83.06**（第 1 轮 **85.56**，`log 4/9 · table 3/9 · tool 3/9 · shelter 8/9`，2 局 100/100 完整链） | `d220e55ec9be1bf3b49d9b7be1bf97daa63a313828b8d61508b7ff21eb2a0247` |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | 历史对照 | `cnn` / 67 维 | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 诊断种子 1102/1122：中位存活 **21,086 刻**，**2/4 通关**，**3/3 首次缺氧恢复** | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 旧版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 历史消融对照 | `cnn` / 67 维 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 诊断种子 1102/1122：中位存活 **16,256 刻**，**1/4 通关** | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

> 种子隔离与兼容性说明：
> - `bc_v9_wh_safe.pt` 在 `bc_v8_chop6.pt` 干净训练集基础上增补独立新种子段 `7000–7699` 的中段 `eat/torch`、`shelter_torch`（尾部裁剪至 391 帧）及 12 局像素可见成功 `hunt` 示范（共 63,167 条），同样按 `seed % 20 == 1` 固定划分独立世界验证集，与官方 10 评测种子（`EVAL_SEEDS`）、闭环诊断种子（`1162, 1222, 1242, 10010-10016`）及 DAPG 预留种子（`1300-1999`）**零交集**；为 73 维 1 帧 `cnn_v2 + CoordConv`（追加 `no_progress` / `torches_placed` / `torch_fails`），原生兼容 `submission.py` 默认 `PolicyAgent(model, deterministic=True)` 与 `mc_rl/ppo.py`。
> - `bc_v8_chop6.pt` 训练/验证样本来自 `6000-6748`（v8 学生友好老师纯成功 `hunt / tools / survive_day`）、`4000-4999`（v7 清洗后段）与 `1000-2061`（v4 入夜/缺氧恢复段），按 `seed % 20 == 1` 严格固定划分 **167 训练 / 12 验证世界**（共 57,569 条），已通过脚本断言与官方 10 评测种子（`EVAL_SEEDS`）、10 种子闭环诊断集（`1162, 1222, 1242, 10010-10016`）及 D 的 DAPG 预留种子（`1300-1999`）**零交集**。
> - `bc_v8_chop6.pt` 为 1 帧 `cnn_v2 + CoordConv`（70 维向量，追加第 69 列学生可观测 `place_fails`；34 宏动作，追加第 33 动作 `attack_chase`），**直接兼容 `main` 原版 `mc_rl/ppo.py`（未修改一行）与 `submission.py`**（均已通过 `mock` 端到端冒烟与 `action_repeat=1` 验证）。
> - **给 A 同学的打包提醒**：`scripts/package_submission.py` 当前 `CODE_FILES = ["agents.py", "ppo.py", "imitation.py", "expert.py"]`；最终使用 v8 权重打包提交时，请务必将 **`mc_rl/models.py`、`mc_rl/features.py`、`mc_rl/macros.py`** 一并加入白名单（以支持 `CoordConv`、70 维 `place_fails` 与 34 宏动作 `attack_chase`）。

## `bc_v8_chop6.pt` vs `bc_v7_chop6.pt` 9 种子纯贪心实测对照（`deterministic=True`，无 `water_guard`）

测试种子：`1162, 1222, 1242, 10010, 10011, 10012, 10013, 10014, 10015`（与 `submission.py` 推理口径完全一致，官方 `chop=6`）。

| 模型 | 通关率（满血） | 中位存活刻数 | 官标均分 (0–100) | `shelter` (≤12600) | `log1` | `table` | `both_tools` | `meat1` | 溺水 / 夜怪死 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧基线 `bc_v6_chop6.pt`（4 轮均值） | 7.5/9 (83.3%) | ~23,945 | — | 7.5/9 | 3.0/9 | 1.8/9 | 1.0/9 | 0 | 0 / — |
| `bc_v7_chop6.pt`（2 轮合计 18 局） | 16/18 (88.9%，16 满血) | 23,953 | 83.06 | 14/18 (77.8%) | 6/18 | 3/18 | 2/18 | 0/18 | 0 / 2 |
| **`bc_v8_chop6.pt`（第 1 轮）** | **9/9 (100.0%，9 满血)** | **23,951** | **90.56** | **8/9** | 2/9 | 1/9 | 0/9 | **1/9** | **0 / 0** |
| **`bc_v8_chop6.pt`（第 2 轮）** | **8/9 (88.9%，8 满血)** | **23,959** | **81.67** | **8/9** | 1/9 | 0/9 | 0/9 | 0/9 | **0 / 0** |
| **`bc_v8_chop6.pt`（2 轮合计 18 局）** | **17/18 (94.4%，17 满血)** | **23,955** | **86.11 (+3.05)** | **16/18 (88.9%)** | 3/18 | 1/18 | 0/18 | **1/18** | **0 / 0** |
| **`bc_v9_wh_safe.pt`（73 维技能增强底座，9 局）** | 6/9 (66.7%，5 满血) | **23,970** | 64.44 | 3/9 | **6/9 (66.7%)** | **6/9 (66.7%)** | **2/9** | **1/9** (`ate=1/9`) | **0 / 0**（3 死全为白天进洞/险地） |
| 消融参考 `runs/bc_v8/v8_zb_champ/bc.pt`（高探索帕累托点） | 14/18 (77.8%，14 满血) | 23,962 | 80.28 | 13/18 | **10/18** | **6/18** | **3/18** | 0/18 | 0 / 3 |
| 消融参考 `runs/bc_v8/v85_h1_bal/bc.pt`（v8.5 去死锁，第 1 轮 9 局） | 5/9 (55.6%，5 满血) | 23,938 | — | — | 4/9 | 3/9 | **2/9** | 0/9 | 1 / **0** |
| 消融参考 `runs/bc_v8/v85_m1_clean/bc.pt`（v8.5 安全换向+防自锁，第 1 轮 9 局） | 5/9 (55.6%，5 满血) | 23,937 | — | — | **7/9 (77.8%)** | **4/9** | 0/9 | 0/9 | 1 / **0** |

- **10 种子子任务短测对照**（`1162, 1222, 1242, 10010-10016`，`deterministic=True`）：
  - 自然 `hunt`：`bc_v8_chop6.pt` 取得 **`success=1/10 · meat1=1/10 · meat3=1/10`**（`seed 1162` 零前缀独立击杀拾取 3 块肉，可视动物条件转化率 **50.0% = 1/2**，`log1=3/10`，全 10 局 `max_trb_run ≤ 3`），对比 `bc_v7_chop6.pt`（`success=0/10 · meat=0/10 · log1=2/10`）实现首次 0→1 突破；`v85_h1_bal` 为 `log1=4/10 · tbl=3/3 · both_tools=1/10 · meat=0/10`（仅 1 局成剑且该局未遇可视动物）。
  - 自然 `tools`：`bc_v8_chop6.pt` 保守转角下为 `avg_score=7.5 · log1=2/10 · tbl=1/1 · max_trb_run=6`（对比 `bc_v7` 的 `max_trb_run=667` 彻底消除转圈死锁）；同构高探索消融 `runs/bc_v8/v8_zb_champ/bc.pt` 达到 `avg_score=33.0 · success=3/10 · log3=4/10 · tbl=4/4 · both_tools=2/10`；加入 71 维客观只读特征 `no_progress`（第 70 列）与防死锁因果增强的 **`runs/bc_v8/v85_h1_bal/bc.pt`** 进一步刷新历史纪录至 **`avg_score=35.5 (3.55× v7) · success=4/10 · log1=7/10（见树转化率 100%）· log3=4/10 · tbl=5/5 · both_tools=3/10 · sum_osc=22（降 98%）· max_chop_run=7`**。
- **v8.5 去死锁消融与止损结论**：通过逐帧诊断并修复 `stuck=4.0` 夜间越界、`chop` 百连空挥（引入 `NO_PROGRESS_COL=70`）及大转不重置 `stuck` 导致的转圈自锁（`yaw_delta ≥ 45°` 清零 `stuck`），`v85_m1_clean` 已将全天 `survive_day` 首木率推高至 **7/9（77.8%，见树 100% 砍到原木）**、`tbl=4/4`、**0 夜间怪物死亡**；但纯离线 BC 在白天解除死锁充分漫游后，缺乏环境 `-40` 死亡负反馈，会在陌生矿洞（`seed 10013`）、沙漠地形危险（`seed 1222`）及水下岩洞（`seed 1242`）遇险，导致全天满血通关率落回 `5/9`，未过 `≥16/18` 替换门槛。按止损规则，**保持 `checkpoints/bc_v8_chop6.pt`（17/18 = 94.4% 满血底盘）作为主交付权重不覆盖**，将 `v85_m1_clean` / `v85_h1_bal` / `v8_zb_champ` 归档为高采木消融底座，建议直接转入 D 同学的 **DAPG 在线 PPO 闭环**（用环境真实死亡惩罚与技能奖励打破纯 BC 的“漫游采木 ↔ 白天遇险”帕累托边界）。
- **架构消融结论**：3 帧堆叠（`--frame-stack 3`）因 `Δtick / Δyaw` 泄露上一步动作造成闭环动作惯性（真机 `tools` `both_tools=0/10`，`hunt_ready 0/3`），已实证淘汰；最终采用 **1 帧 `CoordConv + 训练期辅助视觉检测头`**（推理无辅助头零开销，且 D 的 DAPG 采样速度比 3 帧快约 3×）。

### 已知边界与给 D 同学的 DAPG 协作建议

- **生存底盘达到历史最强**：`bc_v8_chop6.pt` 将 18 局全天满血通关率从 `88.9% (16/18)` 推高至 **`94.4% (17/18)`**（第 1 轮 **9/9 = 100%**），**0 溺水、0 夜间遇怪死亡**，官标均分提升至 **86.11**，意味着 DAPG 在线采样几乎不会因夜间/水体死亡浪费 `-40` 惩罚样本。
- **近中距狩猎实现 0→1 突破但受 64×64 物理边界约束**：已在自然全天 `survive_day`（`seed 10015` 建台做剑追杀拾肉）和自然 `hunt`（`seed 1162` 获 3 肉）均实现纯贪心零前缀实测击杀；但在 64×64 单帧视野下移动动物横向脱靶仍较常见，符合预期物理边界。
- **给 D 的 DAPG 聚焦建议**：`bc_v8_chop6.pt` 因对称抑制左右大转（`surv_trb 2.0%`）白天偏保守，**最适合作为 DAPG 的稳健高分底座**——通过 `--tasks wood,craft,tools,survive_day` 在线探索拉高白天砍树/建台/双工具触发率（网络内 `craft_pickaxe 100%`、`place_table 100%` 与 `aug_pick_priority` 顺序先验均已就位，一经砍到木头即可稳定串联双工具），同时借助 `bc_coef` 锚定其 94.4% 满血生存底盘。若希望对比更高白天探索起点的消融底座，也可对照 `runs/bc_v8/v8_zb_champ/bc.pt`。

### `bc_v8_chop6.pt` 复现训练命令

```bash
python scripts/mcrl.py bc \
  --run runs/bc_v8/v8_zc_champ \
  --demos runs/bc_v8/d1_hunt_clean/demo_600.npz \
          runs/bc_v8/d1b_hunt_clean/demo_660.npz \
          runs/bc_v8/d2_tools_aux/demo_641.npz \
          runs/bc_v8/d3_survive_new/demo_620.npz \
          runs/bc_v7/d2_precraft/demo_102.npz \
          runs/bc_v7/d4_torch/demo_403.npz \
          runs/bc_v7/d4_eat_v3/demo_405.npz \
          runs/water_recovery/recovery_train.npz \
  --drop-post-craft-from \
          runs/bc_v7/d1_survive/demo_101_clean.npz \
          runs/bc_v7/d1_val/demo_105.npz \
          runs/bc_v7/d1b_nightfall/demo_104.npz \
  --drop-from runs/bc_v7/d3_scarce/demo_103.npz --drop-tasks hunt \
  --drop-day-from runs/bc_v4/demo_v4.npz \
  --drop-val-from runs/bc_v4/demo_v4.npz \
  --drop-dry-stuck-fj \
  --arch cnn_v2 --coord-conv --frame-stack 1 --epochs 20 --lr 3e-4 \
  --balance 0.22 --stuck-dropout 0.25 --trb-weight 0.58 --trb-cap 0.055 \
  --craft-planks-weight 0.85 --sneak-cap 0.15 --chop-boost 1.30 \
  --attack-boost 2.2 --transition-upsample 3 --hunt-engage-upsample 5 \
  --aux-coef 1.5 --align-survive-onehot 0.65 --focus-vis-select \
  --device cuda --seed 301
```

## D 的 DAPG 启动参考命令

已在 `mock` 环境下结合 `main` 原版 `mc_rl/ppo.py` 完成 `checkpoints/bc_v8_chop6.pt` 的端到端联调冒烟（含 `critic_warmup`、联合 `bc_loss`、`bc_coef` 衰减、`last.pt` 重载 `vec_dim=70 / num_actions=34 / coord_conv=True` 与 `submission.py` 的 `action_repeat=1` 推理验证）。

```bash
python scripts/mcrl.py ppo \
  --run runs/dapg_v8 \
  --init checkpoints/bc_v8_chop6.pt \
  --pov-size 64 \
  --tasks wood,craft,tools,survive_day \
  --train-seeds 1300-1999 \
  --staged 0 \
  --task-weights '{"wood":0.25,"craft":0.15,"tools":0.20,"survive_day":0.40}' \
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

> 建议：正式选定 `best.pt` 后，用 `deterministic=True`（与 `submission.py` 口径一致、关闭 `water_guard`）在独立验证种子复测确认无贪心死循环；最终提交打包前请 A 核对 `scripts/package_submission.py` 的 `CODE_FILES` 已加入 `models.py`、`features.py`、`macros.py`。

### `bc_v9_wh_safe.pt` 复现训练与 DAPG 启动参考命令

```bash
# 1) BC 复现命令（73 维 1 帧去死锁采木 + 狩猎增强，从零 20 轮）
python scripts/mcrl.py bc \
  --run runs/bc_v9/v9_wh_safe \
  --demos runs/bc_v8/d1_hunt_clean/demo_600.npz \
          runs/bc_v8/d1b_hunt_clean/demo_660.npz \
          runs/bc_v8/d2_tools_aux/demo_641.npz \
          runs/bc_v8/d3_survive_new/demo_620.npz \
          runs/bc_v7/d2_precraft/demo_102.npz \
          runs/bc_v7/d4_torch/demo_403.npz \
          runs/bc_v7/d4_eat_v3/demo_405.npz \
          runs/water_recovery/recovery_train.npz \
          runs/bc_v9/d_mid_eat_torch/demo_700.npz \
          runs/bc_v9/d_mid_shelter_torch/demo_720_trim.npz \
          runs/bc_v9/d_mid_hunt/demo_730.npz \
          runs/bc_v9/d_mid_hunt_2/demo_750.npz \
  --drop-post-craft-from \
          runs/bc_v7/d1_survive/demo_101_clean.npz \
          runs/bc_v7/d1_val/demo_105.npz \
          runs/bc_v7/d1b_nightfall/demo_104.npz \
  --drop-from runs/bc_v7/d3_scarce/demo_103.npz --drop-tasks hunt \
  --drop-day-from runs/bc_v4/demo_v4.npz \
  --drop-val-from runs/bc_v4/demo_v4.npz \
  --drop-dry-stuck-fj \
  --arch cnn_v2 --coord-conv --frame-stack 1 --epochs 20 --lr 3e-4 \
  --balance 0.22 --stuck-dropout 0.25 --trb-weight 0.44 --trb-cap 0.045 \
  --craft-planks-weight 0.85 --sneak-cap 0.15 --chop-boost 1.35 \
  --attack-boost 2.8 --transition-upsample 3 --hunt-engage-upsample 7 \
  --aux-coef 1.5 --align-survive-onehot 0.65 --focus-vis-select \
  --ensure-rare-val --device cuda --seed 312

# 2) 以 bc_v9_wh_safe.pt 为底座的 DAPG 启动参考命令（聚焦采木/工具/狩猎 + 保全天底盘）
python scripts/mcrl.py ppo \
  --run runs/dapg_v9_wh_safe \
  --init checkpoints/bc_v9_wh_safe.pt \
  --pov-size 64 \
  --tasks wood,tools,hunt,survive_day \
  --start-profile auto \
  --train-seeds 1300-1999 \
  --staged 0 \
  --task-weights '{"wood":0.15,"tools":0.15,"hunt":0.20,"survive_day":0.50}' \
  --num-envs 3 \
  --total-steps 100000 \
  --max-episodes 120 \
  --critic-warmup 3 \
  --bc-coef 0.4 \
  --bc-decay 0.96 \
  --bc-min 0.03 \
  --lr 1e-4 \
  --device cuda
```
