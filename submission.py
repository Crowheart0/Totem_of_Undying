"""大作业2 提交入口：助教评测的唯一接口。

助教只执行下面三行（不会运行任何训练脚本）：

    from submission import agent
    from survive_day.eval import evaluate, write_report
    report = evaluate(agent)
    write_report(report, "policy.json")

因此本文件必须满足：
- 模块级 callable `agent(observation, env) -> action`；
- 导入时只做「建网络 + 读权重」，无训练副作用、不联网、不启动 Minecraft、不改 survive_day/；
- 权重路径相对本文件，用 Path(__file__).parent，不写死绝对路径；
- 只用标准观测（strip_reward=True），不用特权观测。
"""

from pathlib import Path

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint

HERE = Path(__file__).resolve().parent

# best.pt 由 D 在整合阶段产出（D0+16 候选、D0+20 定稿），放到 weights/ 下即可。
# 评测时 deterministic=True：10 个固定种子各建一个新 env，Agent 内部会按 env 自动重置记忆。
# v1.2.0 口径：评测端读 agent.pov_size 决定画面尺寸，PolicyAgent 默认 64（训练也用默认 64，保持一致）；
# 评测端只给 agent 传 action_space/action_repeat 的受限视图，PolicyAgent 只用标准观测，兼容。
model, _ = load_checkpoint(str(HERE / "weights" / "best.pt"), device="cpu")
agent = PolicyAgent(model, device="cpu", deterministic=True)
