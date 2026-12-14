<!-- BC_DELIVERY -->
# BC v9 权重与 DAPG 初始化

**建议 D 先比较 S1G 和 H4E。** 在固定 10 种子的对照中，S1G 活过全天的局数最多（8 局），H4E 同局做齐木镐、木剑并活过全天的次数最多（6 局）。若要单独验证进食，比较 H4E 和 H4F。若要验证追踪与脱困，比较 H4F 和 H4G。

## 四个版本有什么区别

**每个 `.pt` 都能独立加载，选一个即可。** 四版共用 S1G 的采木、合成和生存主干，动作集中都包含狩猎和进食。后续版本逐步增加专门的决策分支。

| 版本 | 权重文件 | 策略差异 |
| --- | --- | --- |
| **S1G · 采木与生存** | [`bc_v9_wood_tools_r3s1.pt`](bc_v9_wood_tools_r3s1.pt) | 由主干直接选择宏动作，用于衡量后续改动对采木、制作工具和全天生存的影响。 |
| **H4E · 出手前对准** | [`bc_v9_wood_tools_r3s1_h4e.pt`](bc_v9_wood_tools_r3s1_h4e.pt) | 在 S1G 上增加视觉定位。白天持剑追击时，在 12 刻内每 3 刻复查一次画面并调整镜头，目标居中且在画面中足够大时才出手。 |
| **H4F · 拾肉后进食** | [`bc_v9_wood_tools_r3s1_h4f.pt`](bc_v9_wood_tools_r3s1_h4f.pt) | 保留 H4E 的狩猎策略。背包有肉、饱食度未满且环境允许时，仅调整“拿出肉”和“进食”两个动作的分数。无肉时与 H4E 一致。 |
| **H4G · 出手后追踪与脱困** | [`bc_v9_wood_tools_r3s1_h4g.pt`](bc_v9_wood_tools_r3s1_h4g.pt) | 保留 H4F 的进食分支。出手后最多跟踪目标 36 刻，根据后续画面调整追击方向。追击受阻时，可改选前跳、转向等动作。 |

## 冻结 BC 的全天表现

各版本使用作业 v1.2.0 的 10 个固定种子，自然开局完成 `survive_day` 评测。**双工具且全天**按同局统计。例如 H4G 做齐双工具和活过全天各有 7 局，同时达成的只有 4 局。

| 版本 | 完成全天 | 首木 | 双工具 | 双工具且全天 | 拾肉 | 进食 | 中位存活刻 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1G | **8/10** | 7/10 | 6/10 | 4/10 | 0/10 | 0/10 | 23,965 |
| H4E | 7/10 | 6/10 | 6/10 | **6/10** | 1/10 | 0/10 | 23,944 |
| H4F | 4/10 | 6/10 | 6/10 | 4/10 | 2/10 | 0/10 | 12,581 |
| H4G | 7/10 | 7/10 | **7/10** | 4/10 | 1/10 | 0/10 | 23,968 |

- **为什么保留 H4E？** H4E 做齐双工具的 6 局全部活过全天，其中 1 局确认主动狩猎并拾肉。H4F 虽有 2 局确认主动狩猎并拾肉，但全天只完成 4 局。它的 6 次死亡都发生在获得肉之前，无法归因于新增的进食分支。
- **H4F 为什么没有进食？** 两局拾肉后饱食度始终为 20，角色一直处于饱食状态。另做的预置食物测试中，开局饱食度为 10–17 时，H4F 有 8/8 局成功进食，H4E 为 1/8。该专项测试单独统计。
- **H4G 的追踪有效吗？** 本轮证据有限。唯一一次拾肉发生在首次持剑之前，未确认主动狩猎。17 次产生追踪信号的决策中，13 次来自同一处白桦树桩的误识别。受阻恢复分支未触发。

S1G 和 H4E 取自已核验的历史记录。相同种子的实际出生点也可能不同，以上结果不能预测 DAPG 排名。最终由 D 在独立验证世界比较训练后的表现。

[评测口径与逐局分析](../docs/v9_r3s1_bc_fullday.md) · [40 局明细](../docs/v9_r3s1_bc_fullday.csv)

组内交接包 `BC_v9_for_D.zip` 另附四版同步回放和逐版 JSON。

## D 如何加载和比较

1. **选权重。** 直接调用 [`scripts/mcrl.py ppo`](../scripts/mcrl.py) 时，用 `--init` 指定上表中的文件。`scripts/train_dapg.sh` 默认加载旧版 `bc_v4_dagger.pt`。使用该脚本时需显式指定文件，例如 `export INIT_CKPT=checkpoints/bc_v9_wood_tools_r3s1_h4e.pt`。
2. **统一训练条件。** 固定任务比例、训练种子和决策预算。启用持续模仿时，S1G、H4E 的生存老师默认在饱食度低于 15 时考虑进食，H4F、H4G 的阈值为 18。建议对照时统一传入 `--teacher-eat-below 18`。这项参数只影响训练老师。
3. **比较同局表现。** 先看全天存活和同局完成双工具，再看主动狩猎拾肉、持肉且饥饿时的进食。按作业第七节累计全组策略训练用量，10 万决策步或 100 局先到为准。用独立种子调参，固定评测种子留给冻结后的报告。

以 H4E 为例，以下参数可加入现有的 `python scripts/mcrl.py ppo` 命令。

```text
--init checkpoints/bc_v9_wood_tools_r3s1_h4e.pt --pov-size 64 --action-repeat 8 --start-profile none --teacher-eat-below 18
```

**H4G 接入时请检查输入维度。** 四版主干都是 73 维。H4G 运行时还需要 4 个目标关联特征和 1 个受阻标记，共 78 维。使用本版 `PolicyAgent` 或配置了 `contact_branch` 的 `TaskEnv` 会自动补齐。只传 73 维时，H4G 的动作分数与 H4F 相同。

<details>
<summary>模型配置、环境节奏和源码依赖</summary>

四版均使用单帧 64×64 RGB、`cnn_v2`、CoordConv 和 34 个宏动作。加载时由权重配置自动启用下列分支，无需另配定位器或加载前一版权重。

| 版本 | 视觉定位与出手复查 | 进食 | 追踪与脱困 | 运行时向量 |
| --- | --- | --- | --- | ---: |
| S1G | 关闭 | 关闭 | 关闭 | 73 |
| H4E | 开启 | 关闭 | 关闭 | 73 |
| H4F | 开启 | 开启 | 关闭 | 73 |
| H4G | 开启 | 开启 | 开启 | 78 |

已逐项核对权重。H4E 保留 S1G 的全部 28 个模型张量，H4F 保留 H4E 的全部 100 个，H4G 保留 H4F 的全部 104 个。新增分支会改变动作选择，实际走过的路线和存活结果仍可能不同。

- [模型](../mc_rl/models.py)读取 `hunt_centered`、`meal_branch`、`hunt_follow` 和 `hunt_recovery` 等配置。[代理](../mc_rl/agents.py)和[视觉模块](../mc_rl/hunt_vision.py)使用标准观测和自身动作历史。H4G 的追踪由 `PursuitMemory` 实现。
- 教师可以用训练环境的特权观测选择动作。示范只保存标准观测、动作标签和序列元数据。加载旧示范会忽略额外字段，狩猎样本仅按教师的攻击或追击动作加权。
- 训练时使用配套的[特征](../mc_rl/features.py)、[宏动作](../mc_rl/macros.py)、[老师](../mc_rl/expert.py)、[任务环境](../mc_rl/task_env.py)和[并行环境](../mc_rl/vec_env.py)。H4 系列在训练入口自动启用底层逐刻反馈，常规宏动作保持 8 刻节奏。
- 固定种子的冻结评测使用 CPU、`deterministic=True`、`water_guard=False`，底层环境 `action_repeat=1`。组内包的 `reference/` 可用于核对源码。

</details>

<details>
<summary>只读检查四份权重的 SHA-256、架构和分支配置</summary>

在包含四份权重的仓库根目录执行。预期每个版本各打印一行 `OK`，不会启动游戏或训练。

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path
from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint

files = {
    "S1G": ("bc_v9_wood_tools_r3s1.pt", "c661ad417f27afde899d5ff340a149eb0d849479e3d0d39bd010eaf56015015f"),
    "H4E": ("bc_v9_wood_tools_r3s1_h4e.pt", "36b8cc93604366cff3d9ce62a049884ef07186843592cab0d58c39feef65a096"),
    "H4F": ("bc_v9_wood_tools_r3s1_h4f.pt", "021dabd7ca472e5d6ad8683488140c767335636d90422e0e96c4a01613a155ca"),
    "H4G": ("bc_v9_wood_tools_r3s1_h4g.pt", "f046f26adc34864e289cbe3c24287a049ece97ea280577af591eab60cef76981"),
}
for name, (filename, digest) in files.items():
    path = Path("checkpoints") / filename
    assert sha256(path.read_bytes()).hexdigest() == digest, name
    model, _ = load_checkpoint(path, device="cpu", upgrade=True)
    agent = PolicyAgent(model, device="cpu", deterministic=True, water_guard=False)
    assert (model.vec_dim, model.num_actions, agent.pov_size) == (73, 34, 64)
    config = model.config()
    assert config["arch"] == "cnn_v2" and config["coord_conv"]
    assert config.get("frame_stack", 1) == 1
    assert (agent.contact_branch is not None) == (name != "S1G")
    assert bool(config.get("hunt_centered")) == (name != "S1G")
    assert bool(config.get("meal_branch")) == (name in {"H4F", "H4G"})
    for key in ("hunt_follow", "hunt_recovery"):
        assert bool(config.get(key)) == (name == "H4G")
    print(name, "OK")
PY
```

</details>

<!-- /BC_DELIVERY -->

## 归档与正式提交

四份 v9 权重供组内选型。正式作业按[第五节](../Homework2-Minecraft.md)和[打包脚本](../scripts/package_submission.py)收集 `submission.py` 实际使用的 `weights/best.pt`、修改过的算法源码和规定的评测材料。原始示范、各轮实验脚本和中间检查点留在本地归档。

<details>
<summary>训练来源、共享基线与历史验证记录</summary>

S1G 使用 214 个训练世界、19 个验证世界，共 77,292 条样本，自然开局。BC 从标准观测学习教师示范动作。这些世界与固定评测种子及 D 的预留种子 `1300–1999` 分开。下列三个历史权重继续保留，供旧脚本和早期实验使用。

| 文件 | 来源 | 推荐用途 | 架构 / 特征 | 画面尺寸 | 离线指标（验证世界） | 真机闭环评测（`deterministic=True`，无 `water_guard`） | SHA-256 |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `bc_v7_chop6.pt` | 自包含 v7 老师全技能链示范 + 阶段清洗 + 夜间避难因果不变性增强（86,091 条，121 训练 / 11 验证世界，官方 `chop=6`） | 历史主基线对照 | `cnn_v2` / 69 维 / 33 宏动作 | `64×64` | `val_acc 74.2%` / `skill_acc 51.8%` / `vis_acc 28.3%` / `craft_acc 72.3%` / `day_trb 7.6%` / `night_ent 0.25` | `VAL_DIAG_SEEDS` 9 种子 2 轮（18 局）：16/18（88.9%）满血通关，中位 23,953 刻，0 溺水 / 2 夜怪或洞穴死，均分 83.06，`log 6/18`、`table 3/18`、`both_tools 2/18`、2 局 100/100 | `d220e55ec9be1bf3b49d9b7be1bf97daa63a313828b8d61508b7ff21eb2a0247` |
| `bc_v4_dagger.pt` | BC v4 + 2 轮真实 DAgger（累积 36,565 条） | 历史对照 | `cnn` / 67 维 | `64×64` | `val_acc 59.1%` / `skill_acc 49.6%` / `rare_acc 29.9%` | 诊断种子 1102/1122：中位存活 21,086 刻，2/4 通关，3/3 首次缺氧恢复 | `47d13b071d2dc280344c39e607d9cd13d926dbc4081b875463c90c35eec86c32` |
| `bc_v4.pt` | 旧版老师纯 BC v4（29,365 条，15 训练 + 3 验证世界） | 历史消融对照 | `cnn` / 67 维 | `64×64` | `val_acc 68.2%` / `skill_acc 48.9%` / `rare_acc 23.8%` | 诊断种子 1102/1122：中位存活 16,256 刻，1/4 通关 | `d148d1c99eeb81abe5f23dafc0f7b4dac3a11adf8bace99396df0a77a31ddce8` |

### S1G 与[三种基线策略](../docs/report_A.md)的固定种子对照

测试种子：`11, 23, 47, 83, 149, 211, 307, 401, 503, 607`（`action_repeat=1`、`deterministic=True`、关闭 `water_guard`，与 `submission.py` / `evaluate(agent)` 完全一致；此表仅作与三基线的只读对照及纯 BC 消融行）。

| 策略 | 中位存活步数 | 活过一天（≥23800） | 满血通关 | 官标均分 | `log1` / `place_table` / `both_tools` / `shelter` | 死因分布 |
| --- | ---: | :---: | :---: | :---: | :---: | --- |
| `noop` | 17,498.5 | 1/10 | — | — | — | `night_monster×6, fall×1, other×1, cave×1` |
| `daytime`（含守卫） | 18,570.5 | 3/10 | — | — | — | `night_monster×4, cave×3` |
| `random_macro` | 23,076.5 | 5/10 | — | — | — | `cave×3, night_monster×2` |
| **`bc_v9_wood_tools_r3s1.pt`（纯 BC）** | **23,965.0** | **8/10** | **8/10** | **79.50** | **7/10 · 7/10 · 6/10 · 6/10** | **`cave×1, drown×1`（0 夜怪死）** |

### S1G 与 v7 的独立验证结果

| 测试集 | 模型 | 通关率（满血） | 入夜存活率 | 中位刻数 | 官标均分 | `log1` | `table` | `both_tools` | 100/100 局数 | 溺水 / 夜怪死 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VAL_DIAG_SEEDS`（9 种子 × 2 轮） | `bc_v7_chop6.pt` | 16/18 (88.9%, 16) | 16/18 (88.9%) | 23,953 | 83.06 | 6/18 (33.3%) | 3/18 (16.7%) | 2/18 (11.1%) | 2/18 (11.1%) | 0 / 2 |
| `VAL_DIAG_SEEDS`（9 种子 × 1 轮） | **`bc_v9_wood_tools_r3s1.pt`** | 7/9 (77.8%, 7) | **7/7 (100%)** | **23,968** | 73.89 | **5/9 (55.6%)** | **4/9 (44.4%)** | **4/9 (44.4%)** | **3/9 (33.3%)** | **0 / 0** |
| `18510–18518`（9 种子 × 1 轮） | **`bc_v9_wood_tools_r3s1.pt`** | **7/9 (77.8%, 6)** | **7/7 (100%)** | **23,968** | **73.33** | 3/9 (33.3%) | **3/9 (33.3%)** | **3/9 (33.3%)** | **2/9 (22.2%)** | **0 / 0** |

合并固定种子 10 局与独立验证 18 局，S1G 共 22/28 局完成全天，21/28 局满血完成，13/28 局获得双工具。此处统计仅用于回顾 S1G。

</details>
