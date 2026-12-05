# BC / DAgger 初始化权重（C 交付给 D 用于 DAPG）

本目录用于组内共享模仿学习初始化权重，供 D 在路线 3（DAPG）中通过 `--init` 加载；最终打包提交时 `scripts/package_submission.py` 按白名单只打包 `weights/best.pt`，本目录不会进入提交压缩包。

## 权重清单

| 文件 | 来源 | 推荐用途 | 画面尺寸 | 离线指标（独立验证 3 世界） | 真实评测 / 诊断结果 | SHA-256 |
| --- | --- | --- | ---: | --- | --- | --- |
| `ppo_v6_chop6_skill_last.pt` | **`bc_v6_chop6.pt` + 20 轮 PPO 技能平衡微调（u30 `last.pt`）**：`cnn_v2` + 69维 + 官方 `chop=6`；`wood:0.40, craft:0.25, survive_day:0.35`、`bc_coef=0`、`lr=1e-5`、`ent_coef=0.0005`、`vf_coef=0.25`、`rollout_steps=512`、`critic_warmup=10`（60,000 步 / 72 局） | **最终候选 `weights/best.pt`（待 M5 官方 10 种子正式评测）** | `64×64` | `val_acc 69.2%` / `skill_acc 49.6%`（`val_loss 0.987`, `chop 31%`, `pre_ent 1.12`, `night_ent 0.04`） | **9 种子 `greedy` 9/9（100%）全满血通关**（中位 **23,956 刻**，0 死亡；干地 `1162` 2 木→工作台→**木剑+装备**；验证 `10013` 采木→工作台、`10015` 2 木→工作台→**木镐**；8/9 确认封顶） | `c73fd29ffd35fa9c9d8bcd6aea8f53c13c1e342d389c7e5d67232ed6dea83790` |
| `bc_v6_chop6.pt` | **路线 B 清洗版（回退官方 `chop=6`）**：`cnn_v2 (dropout=0.0)` + 69维 + `chop=6`（与三基线/PPO 动作原语一致）+ 全量 `chop=6` 清洗数据 + `wood/craft/survive_day` 多任务 one-hot + `stuck` 因果 Dropout | **同口径 `chop=6` DAPG `--init` 主推 / 纯 BC 对照** | `64×64` | `val_acc 67.0%` / `skill_acc 53.0%` / `rare_acc 63.3%`（`val_loss 1.014`, `day_ent 1.23`, `night_ent 0.04`） | 9 种子 `greedy` 4 轮 36 局均值 **30/36（83.3%）满血通关**（12/36 采木、7/36 工作台、4/36 木剑）；`1102/1122` `greedy` 2/2 满血通关（90/80 分），**4/4 极速缺氧上岸** | `dc513f76f22c8d491937c64f1e13eabfeb4783eb997bd9898884d5bbd758ecb9` |
| `bc_v6_clean.pt` | **实验分支路线 B 清洗版**：`cnn_v2 (dropout=0.0)` + 69维 + `chop=8` + 过滤 `trb` 污染 + `wood/craft/survive_day` 多任务 one-hot + `stuck` 因果 Dropout | 路线 B `chop=8` 对照（需同步改 `macros.py`） | `64×64` | `val_acc 61.5%` / `skill_acc 50.0%`（`day_ent 0.99`, `night_ent 0.05`） | **4/4 全零伤满血通关**（全 90 分、**4/4 正式 `shelter`**、均值 Return **+157.93**）；干地 `1162` 纯 `greedy` 自主跑通 `采木(3)→工作台→木剑+装备` | `70f263ed7f9617b0c737f6652293ebfb90802be76f33ae198df6592a5c67ebac` |
| `bc_v6_causal.pt` | 实验分支路线 B 初版（未清洗 `trb` / 单任务 one-hot） | 路线 B 消融对照 | `64×64` | `val_acc 61.2%` / `skill_acc 42.0%` / `rare_acc 31.3%`（`val_loss 1.068`） | 中位存活 **23,965 刻**，**3/4 零伤通关**（均分 **71.25**、均值 Return **+98.61**、零溺死/零怪死）；干地 `1162/1242` `sampled` 2/3 跑通木镐/木剑 | `d90a29d214ac3d36b492fc6e9a1fac4d9e9e44c983b852f931702cae03230ce2` |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | `C/work` 基线主推 DAPG `--init` | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 中位存活 **21,086 刻**，**2/4 通关**（`greedy 1102` 23,953 刻、`sampled 1122` 23,995 刻 80 分），**3/3 首次缺氧恢复** | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 新版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 备选初始化 / 消融对照 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 中位存活 **16,256 刻**，**1/4 通关**（`sampled 1102` 23,952 刻 90 分无伤封顶） | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

> 种子隔离：BC 训练/验证世界来自 `2000-8032`，PPO 微调训练种子来自 `1300-1999`，独立验证种子为 `10010-10015`，与官方 10 评测种子（`EVAL_SEEDS`）严格不相交。
> 若采用 `ppo_v6_chop6_skill_last.pt` 或 `bc_v6_chop6.pt`（均保持官方 `chop=6`），A 只需同步将 `models.py`、`features.py` 加入 `scripts/package_submission.py` 的 `CODE_FILES`（以及 `scripts/check_submission.py` 白名单），无需改动 `macros.py`；若采用 `bc_v6_clean.pt`（`chop=8`），则还需额外加入 `macros.py`。

## D 的 DAPG / PPO 微调复现命令（已验证的最优防遗忘配方）

> 关键教训：从清洗后的强 BC 底座（`bc_v6_chop6.pt`）启动在线微调时，未清洗的高权重在线 `bc_coef=0.15` 会把 `turn_right_big` 重新灌爆（`greedy` 通关从 8/9 跌到 6/9、0/9 采木）；改为 `bc_coef=0` + 保守超参（`lr=1e-5, ent_coef=0.0005, vf_coef=0.25, epochs=2, rollout_steps=512, critic_warmup=10`）+ 技能平衡任务配比（`wood:0.40, craft:0.25, survive_day:0.35`）后，产出 `ppo_v6_chop6_skill_last.pt`（update 30），在 9 种子 `greedy` 下实现 **9/9（100%）全满血通关**。

```bash
python scripts/mcrl.py ppo \
  --run runs/dapg_v6_chop6_skill \
  --init checkpoints/bc_v6_chop6.pt \
  --pov-size 64 \
  --tasks wood,craft,survive_day \
  --staged 0 \
  --task-weights '{"wood":0.40,"craft":0.25,"survive_day":0.35}' \
  --train-seeds 1300-1999 \
  --num-envs 4 \
  --rollout-steps 512 \
  --epochs 2 \
  --minibatch 256 \
  --total-steps 60000 \
  --max-episodes 90 \
  --critic-warmup 10 \
  --lr 1e-5 \
  --clip 0.1 \
  --vf-coef 0.25 \
  --ent-coef 0.0005 \
  --bc-coef 0 \
  --bc-decay 1.0 \
  --bc-min 0 \
  --device cpu
```

> 注意：① `mc_rl/ppo.py` 当前在 `critic_warmup` 期间也会触发 `best.pt` 保存，若预热期偶然打出高分，`best.pt` 可能是未更新 Actor 的初始权重，验收时务必核对 `extra["update"] > critic_warmup`（本轮真正更新后的权重为 update 30 的 `last.pt`）；② 正式选定 `best.pt` 后，用 `deterministic=True`（与 `submission.py` 口径一致）复测确认无贪心死循环。
