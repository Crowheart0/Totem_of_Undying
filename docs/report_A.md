# 报告章节初稿 · A（环境与任务 / 三基线 / 评测口径）

> 由 A 维护，D0+26 前定稿交给 D 统稿。`【】` 内为待填数字（用 WSL2 真实评测结果替换）。
> 报告整体结构按作业 §5.5 建议，本章节覆盖第 1、3 部分中 A 主责的内容。

---

## 环境与任务

- **任务**：用 MineRL 0.4.4 训练智能体，在真实 Minecraft 生存世界从清晨活到第二天
  （24000 游戏刻）。世界会时间流逝、天黑刷怪、饥饿掉血。
- **路线**：路线 3（混合 DAPG）——行为克隆初始化 + PPO + 持续模仿损失；覆盖全部 5 个 TODO。
- **环境**：Linux / WSL2 + Python 3.8 + JDK 8（精确 8）+ Xvfb；`minerl-0.4.4` 预构建 wheel
  （PyPI 源码包有构建缺陷，不从源码装）；NumPy 兼容补丁 `scripts/install_compat.py`。
- **验证**：`tests.test_survival` 14 项通过、`tests.test_mc_rl` 23 项通过 / 6 项跳过
  （跳过 = 未选路线 TODO + 自创任务接口）；真实环境 `REAL_ENV_RESET_OK`。
- **算力**：CPU 即可；单实例约 3 核 / 2.3 GB，单局 7–20 分钟。

## 三基线

三个不学习的对照（对应作业 4.2 节命令，`--workers` 按机器核数调）：

| 基线 | 说明 | 作用 |
| --- | --- | --- |
| `noop` | 随机空操作 | 下界 |
| `daytime` | 白天脚本（TODO 1）：太阳亮转向+挥击→2 原木→木板/木棍/工作台→蹲下 | 手写规则参照 |
| `random_macro` | 合法宏动作均匀随机 | 消融对照（零学习） |

**结果（10 固定种子）**

| 策略 | 中位存活步数 | 活过一天（≥23800） | 死因分布 |
| --- | --- | --- | --- |
| noop | 【】 | 【】/10 | 【】 |
| daytime | 【】 | 【】/10 | 【】 |
| random_macro | 【】 | 【】/10 | 【】 |
| 学习策略（DAPG） | 【】 | 【】/10 | 【】 |

> 数据来源：`runs/eval/{noop,daytime,random_macro,policy}.json`（`scripts/eval_baselines.sh` 产出，
> `scripts/aggregate_results.py` 汇总）。判定口径 `survival_steps >= 23800`。

**白天脚本行为核查**（TODO 1 的回放/统计佐证）：在 10 个评测种子中，白天脚本完成
「原木→木板→木棍→工作台」全链的种子数为【】（本地 mock 验证时为 4/10，真实环境以回放为准）；
宏动作直方图见各 json 的 `macro_hist` 字段。白天脚本不进食、不打怪、不挖洞，
夜间无庇护，死因预期以 `night_monster` 为主。

## 评测口径

- **入口**：助教统一用 `evaluate(agent)`（Python API）在未改动的 `survive_day/` 上串行跑
  10 个固定种子（`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`）；
  小组自测用 CLI `--agent policy --checkpoint ... --workers 10 --record`（并行、可出回放）。
- **判定**：「活过一天」= `survival_steps >= 23800`；`survived_day` 字段几乎恒为 False，不用。
- **提交接口**：`submission.py` 模块级 `agent(observation, env) -> action`，
  `Path(__file__).parent` 相对加载权重，导入无训练副作用（本地已通过三行评测自测）。
- **合规**：`scripts/check_submission.py` 逐项核对（学号目录 / 英文文件名 / 无 `__pycache__` /
  不改 `survive_day/` 与 `mc_rl/tasks.py` / `code/` 只放改过的算法文件 / 权重只放实际加载的）。
- **死因分类口径**：`starvation` / `fall` / `night_monster` / `cave` / `drown` / `other`
  （按最后 6 个决策步判定），用于失败分析（与 C 的章节互引）。
