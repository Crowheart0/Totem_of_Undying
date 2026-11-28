# 报告章节初稿 · A（环境与任务 / 三基线 / 评测口径）

> 由 A 维护，D0+26 前定稿交给 D 统稿。`【】` 内为待填数字（用 WSL2 真实评测结果替换）。
> 报告整体结构按作业 §5.5 建议，本章节覆盖第 1、3 部分中 A 主责的内容。

---

## 环境与任务

- **任务**：用 MineRL 0.4.4 训练智能体，在真实 Minecraft 生存世界从清晨活到第二天
  （24000 游戏刻）。世界会时间流逝、天黑刷怪、饥饿掉血。
- **路线**：路线 3（混合 DAPG）——行为克隆初始化 + PPO + 持续模仿损失；覆盖全部 5 个 TODO。
- **环境**：Linux / WSL2 + Python 3.8 + JDK 8（精确 8）；`minerl-0.4.4` 预构建 wheel
  （PyPI 源码包有构建缺陷，不从源码装）；NumPy 兼容补丁 `scripts/install_compat.py`。
- **无头显示**：Ubuntu 26.04 的 Xvfb 会让 LWJGL 2.9 崩溃（RandR 输出枚举为空），改用
  **Xdummy 驱动 + Mesa llvmpipe 软件渲染**（`scripts/start_xserver.sh` + `dummy-xorg.conf`）。
- **框架版本**：官方 v1.2.0（23800 统一完成阈值、兔肉/羊/鸡纳入狩猎、pov_size 声明、评测受限视图）。
- **验证**：mock 测试套件 65 项通过（含新增规格/基础设施测试）；真实环境 `REAL_ENV_RESET_OK`。
- **算力**：CPU 即可；单实例约 3 核 / 2.3 GB；llvmpipe 下真实环境单局约 7.7 分钟（seed 11 实测 462 秒）。

## 三基线

三个不学习的对照（对应作业 4.2 节命令，`--workers` 按机器核数调）：

| 基线 | 说明 | 作用 |
| --- | --- | --- |
| `noop` | 随机空操作 | 下界 |
| `daytime` | 白天脚本（TODO 1）：太阳亮转向+挥击→2 原木→木板/木棍/工作台→蹲下 | 手写规则参照 |
| `random_macro` | 合法宏动作均匀随机 | 消融对照（零学习） |

**结果（10 固定种子，2026-11-28 真实环境实测）**

| 策略 | 中位存活步数 | 活过一天（≥23800） | 死因分布 |
| --- | --- | --- | --- |
| noop | 17921.0 | 0/10 | night_monster×9, cave×1 |
| daytime | 19030.0 | 1/10 | night_monster×3, cave×3, drown×2, other×1 |
| random_macro | 21524.5 | 4/10 | cave×3, night_monster×2, drown×1 |
| 学习策略（DAPG） | 【】 | 【】/10 | 【】 |

> 数据来源：`runs/eval/{noop,daytime,random_macro,policy}.json`（`scripts/eval_baselines.sh` 产出，
> `scripts/aggregate_results.py` 汇总）。判定口径 `survival_steps >= 23800`（v1.2.0 `completed_day_count`）。

**每种子明细（survival_steps）**：

| seed | noop | daytime | random_macro |
| --- | --- | --- | --- |
| 11 | 17110 | **23930** | 770 |
| 23 | 22762 | 2598 | 23996 |
| 47 | 16716 | 19933 | 20865 |
| 83 | 22202 | 2114 | 23936 |
| 149 | 17761 | 20321 | 23950 |
| 211 | 18485 | 18201 | 21552 |
| 307 | 14919 | 6355 | 21497 |
| 401 | 14181 | 21613 | 19844 |
| 503 | 21185 | 19859 | 23949 |
| 607 | 18081 | 16273 | 19513 |

**白天脚本行为核查**（TODO 1，真实环境 10 种子实测）：7/10 种子砍到原木并开始合成，
4/10 完整走通「原木×2 → 木板 → 木棍 → 工作台」合成链（`craft_table` 达成），1/10 活过一天
（seed 11：23930 刻，`completed_day=true`，life 20 / food 20）。白天脚本不进食、不打怪、不挖洞，
夜间只蹲下；主要死因是盲走探索时掉进洞穴/溺水（cave×3、drown×2）——这是「转向+挥击」盲扫基线
的固有弱点，回放可核查。

**真实环境迭代记录（seed 11）**：

| 版本 | 核心改动 | 结果 |
| --- | --- | --- |
| v1 | chop×2→转向→前进循环 | 228 挥击 0 原木；15785 刻死于夜间怪物 |
| v4 | 12 拍集中爆点 | 全天仅 2.6 轮扫描；1 原木→木板+木棍；23977 刻 |
| v5 | 3 拍爆点（144 攻击刻）+ 扫 90° 即跳走换位 | 2 原木→全链；23992 刻活过一天 |

结论：真实环境与 mock 的关键差异是①挥击必须连续（徒手砍断原木约需 60 攻击刻，转向/移动打断瞄准）、
②出生点植被距离分布不同——基线经真实环境三轮迭代后达标。

## 评测口径

- **入口**：助教统一用 `evaluate(agent)`（Python API）在未改动的 `survive_day/` 上串行跑
  10 个固定种子（`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`）；
  小组自测用 CLI `--agent policy --checkpoint ... --workers 10 --record`（并行、可出回放）。
- **判定**：「活过一天」= `survival_steps >= 23800`；v1.2.0 起 `completed_day` / `completed_day_count`
  字段按此阈值统计（旧版 `survived_day` 只在精确 24000 时为真，已由框架修复）。
- **提交接口**：`submission.py` 模块级 `agent(observation, env) -> action`，
  `Path(__file__).parent` 相对加载权重，导入无训练副作用（本地已通过三行评测自测）。
- **合规**：`scripts/check_submission.py` 逐项核对（学号目录 / 英文文件名 / 无 `__pycache__` /
  不改 `survive_day/` 与 `mc_rl/tasks.py` / `code/` 只放改过的算法文件 / 权重只放实际加载的）。
- **死因分类口径**：`starvation` / `fall` / `night_monster` / `cave` / `drown` / `other`
  （按最后 6 个决策步判定），用于失败分析（与 C 的章节互引）。
