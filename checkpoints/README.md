# BC / DAgger 初始化权重（C 交付给 D 用于 DAPG）

本目录用于组内共享模仿学习初始化权重，供 D 在路线 3（DAPG）中通过 `--init` 加载；最终打包提交时 `scripts/package_submission.py` 按白名单只打包 `weights/best.pt`，本目录不会进入提交压缩包。

## 权重清单

| 文件 | 来源 | 推荐用途 | 画面尺寸 | 离线指标（独立验证 3 世界） | 真实诊断（种子 1102/1122，greedy+sampled） | SHA-256 |
| --- | --- | --- | ---: | --- | --- | --- |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | **主推 DAPG `--init`** | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 中位存活 **21,086 刻**，**2/4 通关**（`greedy 1102` 23,953 刻、`sampled 1122` 23,995 刻 80 分），**3/3 首次缺氧恢复** | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 新版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 备选初始化 / 消融对照 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 中位存活 **16,256 刻**，**1/4 通关**（`sampled 1102` 23,952 刻 90 分无伤封顶） | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

> 种子隔离：两个权重的训练/验证世界均来自 `2000-3080`，与官方 10 评测种子（`EVAL_SEEDS`）及诊断种子（`1102, 1122, 1162-1242`）严格不相交。

## D 的 DAPG 启动参考命令

已在 `mock` 环境下结合 B 的 `mc_rl/ppo.py` 完成两份权重的端到端联调冒烟（含 `critic_warmup`、联合 `bc_loss`、`bc_coef` 衰减与 `last.pt` 重载）。

```bash
python scripts/mcrl.py ppo \
  --run runs/dapg_v1 \
  --init checkpoints/bc_v4_dagger.pt \
  --pov-size 64 \
  --tasks wood,craft,survive_day \
  --staged 0 \
  --task-weights '{"wood":0.25,"craft":0.15,"survive_day":0.6}' \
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

> 建议：正式选定 `best.pt` 后，用 `deterministic=True`（与 `submission.py` 口径一致）复测确认无贪心死循环。
