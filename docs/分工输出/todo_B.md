# 个人任务清单 · B

**角色：PPO / RL（GAE + PPO 损失）**
**一句话目标：** 把 `ppo.py` 的 GAE 与 PPO 损失做对、调稳，产出可消融、可降级的 PPO 基线。

> 时间基准 D0 = 2026-11-24（周二）。你的任务分布均匀：第 1–2 周写核心代码，第 3 周消融，第 4 周文档与 dashboard。**D0+12 的接口签名冻结是你的硬节点。**

---

## 任务清单（带 DDL）

### 第 1 周：GAE 与 PPO 损失

- [ ] **D0+4（11/28）** 实现 `ppo.py:193` GAE：按时间倒序、`dones` 截断、最后一步自举价值 → **GAE + mock 单测**
- [ ] **D0+7（12/1）** 实现 `ppo.py:203` PPO 损失：裁剪策略目标 + 价值 MSE − 熵（只对合法动作）+ 可选 BC 交叉熵；单样本 minibatch 不除 std → **PPO loss + 单测（M2）**

### 第 2 周：mock 调通 → 纯 PPO 基线

- [ ] **D0+10（12/4）** mock PPO 训练调通（`--env mock --num-envs 4 --total-ticks 50000 --device cpu`）；记录训练曲线
- [ ] **D0+12（12/6）** 与 C 对拍 BC 接口：`bc_coef` / BC 损失入口的**签名与数值约定定稿** → **接口冻结（M3）**
- [ ] **D0+14（12/8）** 纯 PPO 真实环境小规模训练（`--arch mlp`）；提供 PPO baseline checkpoint + 曲线

### 第 3 周：DAPG 对接与消融

- [ ] **D0+18（12/12）** 与 D 对接 DAPG：验证 `bc_coef` 端到端可用；调 PPO 超参 → 配合 **M4 中期门禁**（若 DAPG 降级，你的 PPO checkpoint 是保底）
- [ ] **D0+22（12/16）** 消融：PPO only / DAPG 无持续模仿 / 无 GAE / 无熵等；出图表；dashboard 初版

### 第 4 周：文档与收尾

- [ ] **D0+26（12/20）** 报告 RL 章节定稿；dashboard 定稿（并入 M5 评测数据）；交叉 review C 的 BC 接口
- [ ] **D0+27（12/21）** 参加彩排（两轮）
- [ ] **D0+28（12/22）** 小组展示：主讲 4 min（GAE、PPO 裁剪、训练曲线、RL 消融）

---

## 交付物

| 交付物 | DDL |
| --- | --- |
| `code/mc_rl/ppo.py`（GAE + PPO 损失 + `bc_coef` 接口） | D0+7 核心 / D0+12 接口冻结 |
| mock PPO 训练曲线 | D0+10 |
| 纯 PPO baseline checkpoint + 曲线 | D0+14 |
| RL 消融图表（PPO only / 无 GAE / 无熵 / 无 BC） | D0+22 |
| `results/dashboard.html`（训练曲线 + 评测曲线汇总） | D0+26 |
| 报告 RL 章节 + PPT 1 页 | D0+26 / D0+24 交 D |

## 与队友的接口

- 给 **C**：`ppo.py` 的 BC 损失入口（`bc_coef`）——D0+12 签名定稿，此后改动必须群里同步；
- 给 **D**：PPO 训练能力与 checkpoint（DAPG 的 PPO 阶段复用它）；若 M4 降级，你的 PPO checkpoint 就是最终提交候选；
- 给 **A**：训练曲线数据（dashboard 用）。

## 报告与展示

- 报告章节：「GAE 与 PPO 损失」「训练曲线与超参」「RL 消融」；
- 展示 4 min 要点：GAE 截断处理、PPO 裁剪公式、`--arch mlp`（向量）选择理由、消融说明 PPO 的贡献。

## 风险提醒

- 单样本 minibatch **不除 std**、熵**只对合法动作**算——这是测试会卡的点，先过 mock 单测再上真实环境；
- mock 与真实环境结果差很多是正常的（mock 只是替身），曲线对比要注明口径；
- 你的 PPO baseline 是全组的**降级保底**，务必在 D0+14 前拿到可复现 checkpoint。
