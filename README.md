# minecraft-survive-one-day

> **大作业2：在 Minecraft 里活过一天（RL / IL）**
> 技术路线：**路线 3 —— 混合 DAPG**（行为克隆初始化 + PPO + 持续模仿损失）
> 四人小组作业仓库 · D0 = 2026-11-24

---

## 项目简介

用 MineRL 0.4.4 训练一个智能体，在真实 Minecraft 生存世界里从清晨活到第二天（24000 游戏刻）。我们在四条官方路线中选择了**路线 3（混合 DAPG）**：覆盖全部 5 个 TODO（白天脚本基线、GAE、PPO 损失、BC、老师生存策略），三种学习组件可独立消融，生存分与技能分兼顾；若 DAPG 不收敛，可降级提交纯 PPO 或 BC checkpoint。

- **生存目标**：10 个固定种子（`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`）评测，判定口径 `survival_steps >= 23800`（**不要用 `survived_day` 字段**，Malmo 常在 24000 刻前几十刻结束）。
- **技能目标**：砍树、合成、庇护、工具、进食、火把等技能类里程碑在多个种子中复现——「挖坑封顶蹲一夜」生存分再高，技能分（参考 40 分）也拿不到。
- **评分**：生存结果 40 / 里程碑技能 40 / 课堂展示 20（参考权重）。

## 分工与里程碑

| 成员 | 主责 | 关键交付 | 展示 |
| --- | --- | --- | --- |
| A | 基础设施·基线·交付 | `agents.py`（白天基线）、`submission.py`、三基线 json、评测流水线 | 4 min |
| B | PPO / RL | `ppo.py`（GAE + PPO 损失）、纯 PPO 基线、RL 消融、dashboard | 4 min |
| C | 模仿学习·老师 | `imitation.py`（BC）、`expert.py`（老师）、技能链核查、回放 | 4 min |
| D | DAPG 整合·统筹 | DAPG 训练整合、`weights/best.pt`、整合消融、报告/PPT 统稿 | 4 min |

| 里程碑 | DDL | 验收标准 |
| --- | --- | --- |
| M1 环境跑通 | 11/27 | 14 + 23 项测试通过、`tables` 可用、`REAL_ENV_RESET_OK` |
| M2 mock + 公共基线 | 12/1 | mock PPO 冒烟；daytime 基线完成；GAE/PPO/BC 单测过 |
| M3 模块完成 + 首训 | 12/6 | 老师 v1、BC、PPO、DAPG 首训均能跑；**接口冻结** |
| M4 中期门禁 | 12/12 | 候选 `best.pt`；技能链回放核查；决定是否降级 PPO/BC |
| M5 正式评测 | 12/17 | 10 种子 `policy.json` + 三基线 json + dashboard + 回放 |
| M6 提交包冻结 | 12/20 | 学号目录合规；三行评测自测通过 |
| M7 彩排 + 小组展示 | 12/21–22 | 统一 PPT、两轮彩排、全员 Q&A |

> 完整方案、每人任务与个人 DDL 见 `docs/分工输出/`（`分工总方案.pdf` + `todo_A~D.pdf`，含 markdown 源文件，可在外部目录改后重编）。若展示日与假设（12/22）不同，以实际展示日倒推锚定 M6/M7，其余按比例压缩。

## 环境搭建（Linux / WSL2）

```bash
# Python 3.8 + JDK 8（必须精确 8，9+ 会导致 Minecraft 1.11.2 启动失败）
conda create -n mc python=3.8 -y && conda activate mc
conda install -y -c conda-forge openjdk=8
export JAVA_HOME="$CONDA_PREFIX" && export PATH="$JAVA_HOME/bin:$PATH"

# minerl 0.4.4：用发布包自带预构建 wheel，勿从 PyPI 源码安装（构建缺陷）
python -m pip install ./minerl-0.4.4-cp38-cp38-linux_x86_64.whl

# NumPy 兼容补丁（np.bool / np.int / np.float）+ 其余依赖
python scripts/install_compat.py
python -m pip install -r requirements.txt

# 无头显示（Ubuntu 24.04+/26.04 必须）：Xvfb 会崩 LWJGL2，用 Xdummy + Mesa 软件渲染
sudo apt install -y xserver-xorg-video-dummy x11-utils x11-xserver-utils mesa-utils \
    libgl1-mesa-dri libglx-mesa0 libgl1 xauth
```

验证（不启动游戏）：

```bash
python -m unittest tests.test_survival   # 14 项通过
python -m unittest tests.test_mc_rl      # 23 项通过 / 6 项跳过（未选路线为正常）
python scripts/mcrl.py tables
```

验证真实环境（先起 Xdummy，再跑验收），看到 `REAL_ENV_RESET_OK` 即链路全通：

```bash
bash scripts/start_xserver.sh && export DISPLAY=:1
python -c "from survive_day import make_env; \
env = make_env(11, action_repeat=8, strip_reward=True); \
print('REAL_ENV_RESET_OK', sorted(env.reset().keys())); env.close()"
```

## 常用命令

```bash
# 三基线（单条跑时用这个；先 export DISPLAY=:1）
python scripts/mcrl.py eval --agent noop         --workers 10 --out runs/eval/noop.json
python scripts/mcrl.py eval --agent daytime      --workers 10 --out runs/eval/daytime.json
python scripts/mcrl.py eval --agent random_macro --workers 10 --out runs/eval/random_macro.json

bash scripts/start_xserver.sh && export DISPLAY=:1   # 先起 Xdummy（每次新开终端都要 export DISPLAY）

# 三基线一键跑批（含环境自检、死因统计、对比表；后台跑：nohup bash scripts/eval_baselines.sh 4 ...）
bash scripts/eval_baselines.sh 4

# 结果汇总（对比表 + 每种子明细，输出 runs/eval/summary_baselines.md）
python scripts/aggregate_results.py runs/eval/noop.json runs/eval/daytime.json runs/eval/random_macro.json --md runs/eval/summary_baselines.md

# 提交合规检查（打包前必跑）与打包
python scripts/check_submission.py --dir release/<学号> --sid <学号>
python scripts/package_submission.py --sid <学号>

# mock 冒烟（任何代码改动先在这里验证）
python scripts/mcrl.py ppo --env mock --run runs/mock --num-envs 4 --total-ticks 50000 --device cpu

# 路线 3 训练链：老师示范 → BC → DAPG（模仿初始化 + PPO + 持续模仿损失）
python scripts/mcrl.py demo --run runs/demo --num-envs 8 --steps 1500
python scripts/mcrl.py bc   --run runs/bc --demos runs/demo/demo_0.npz
python scripts/mcrl.py ppo  --run runs/dapg --init runs/bc/bc.pt \
    --num-envs 8 --total-ticks 100000 --bc-coef 0.5 --bc-decay 0.98 --lr 1e-4 --device cpu

# 自测与可视化
python scripts/mcrl.py eval --agent policy --checkpoint runs/dapg/best.pt --workers 10 --record --out runs/eval/policy.json
python scripts/mcrl.py render --run runs/eval --npz runs/eval/replays/eval_policy_seed11.npz
python scripts/mcrl.py dashboard --runs 'runs/sweep/*' --evals 'runs/eval/*.json' --out runs/dashboard.html
```

## 目录结构

```
.
├── mc_rl/               # 算法与训练框架（5 个 TODO(学生) 在这里，改这里）
│   ├── agents.py        #   TODO 1：白天脚本基线（A）
│   ├── ppo.py           #   TODO 2/3：GAE 与 PPO 损失（B）
│   ├── imitation.py     #   TODO 4：BC 单步训练（C）
│   └── expert.py        #   TODO 5：老师生存策略（C）
├── survive_day/         # 评测环境与包装器（禁止修改）
├── baselines/           # 基线智能体
├── scripts/             # mcrl.py 命令行入口、sweep 参数对比、兼容补丁
├── tests/               # 单元测试（14 + 29 项）
├── 大作业2-Minecraft.md # 任务说明书全文（评分/提交口径以此为准）
└── submission.py        # 助教评测唯一入口（小组自建，见下）
```

## 提交（组长学号.zip）

```
学号/
├── submission.py        # 必交：助教只跑三行——from submission import agent;
│                        #       evaluate(agent); write_report(...)
├── weights/best.pt      # 必交：submission.py 实际加载的权重
├── code/                # 只放改过的算法文件（ppo.py / imitation.py / expert.py / agents.py）
├── results/             # policy.json、三基线 json、dashboard.html、replay/（≥1 局）
├── pre.pptx             # 课堂展示 PPT
└── report.pdf           # 项目报告
```

- **不要放**：`__pycache__`、`.ipynb_checkpoints`、`runs/` 临时检查点、Minecraft 客户端、数据集。
- **不要改**：`survive_day/` 和 `mc_rl/tasks.py`。
- `submission.py` 必须：模块级 `agent(observation, env) -> action`；用 `Path(__file__).parent / "weights" / "best.pt"` 自加载权重；导入无训练副作用。

## 常见坑

1. **JDK 必须精确 8**，检查 `java -version` 显示 1.8.x；
2. **打猎**要先做木剑、按下-松开攻击——徒手伤害 1，动物会被击退逃跑；
3. **不要只靠「挖坑封顶蹲一夜」**：技能类里程碑（砍树/合成/庇护/工具/进食/火把）才是技能分依据；
4. **判定「活过一天」用 `survival_steps >= 23800`**，不用 `survived_day` 字段；
5. mock 与真实环境结果差很多是正常的——mock 只是替身，用来验证代码逻辑；
6. 正式评测单局 7–20 分钟，10 种子串行约 70–200 分钟，跑批前预约算力。
