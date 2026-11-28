"""多种子评测。会启动 Minecraft，因此不要在导入时创建环境。"""

import argparse
import json

from survive_day.constants import EVAL_SEEDS
from survive_day.scoring import check_seeds, summarize
from survive_day.survive_specs import make_env, normalize_resolution


DEFAULT_POV_SIZE = 64


class AgentEnvView:
    """Minimal environment surface exposed to untrusted evaluation agents."""

    __slots__ = ("action_space", "action_repeat")

    def __init__(self, env):
        self.action_space = env.action_space
        self.action_repeat = getattr(env, "action_repeat", 1)


def agent_pov_size(agent):
    """读 agent 声明的画面尺寸。

    - agent.pov_size 显式给出（整数或二元组）-> 用它；
    - 置空（None / ""）-> 自动检测：尝试从 agent.model 的配置推断，取不到用 64；
    - 没有这个属性（老提交）-> 默认 64，行为完全不变。

    这里只决定"环境给多大的 pov"；自定义策略仍需自己把该尺寸的画面喂给自己的网络。
    """
    explicit = getattr(agent, "pov_size", None)
    if explicit not in (None, ""):
        return normalize_resolution(explicit)
    # 置空或老提交：自动检测。框架自带的 PovEncoder 固定吃 64×64。
    model = getattr(agent, "model", None)
    detected = getattr(model, "pov_size", None)
    return normalize_resolution(detected, default=DEFAULT_POV_SIZE)


def _plain(value):
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            return item()
        except (ValueError, AttributeError):
            return value
    return value


def run_episode(agent, seed, action_repeat, resolution=(64, 64)):
    env = make_env(seed, action_repeat=action_repeat, strip_reward=True,
                   resolution=resolution)
    agent_env = AgentEnvView(env)
    try:
        observation = env.reset()
        done = False
        info = {
            "survival_steps": 0,
            "survived_day": False,
            "life": None,
            "food": None,
        }
        while not done:
            action = agent(observation, agent_env)
            observation, _reward, done, info = env.step(action)
    finally:
        env.close()
    return {
        "seed": int(seed),
        "survival_steps": int(info["survival_steps"]),
        "survived_day": bool(info["survived_day"]),
        "life": _plain(info["life"]),
        "food": _plain(info["food"]),
        "alive": bool(info.get("alive", True)),
    }


def evaluate(agent, seeds=EVAL_SEEDS, action_repeat=1):
    """agent(observation, env) -> action。奖励已被评测包装器丢掉。"""
    selected = tuple(seeds)
    check_seeds(selected)
    resolution = agent_pov_size(agent)
    episodes = [
        run_episode(agent, seed, action_repeat=action_repeat, resolution=resolution)
        for seed in selected
    ]
    report = summarize(episodes)
    report["pov_size"] = list(resolution)
    return report


def write_report(report, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv=None):
    from baselines.random_agent import act as random_act

    parser = argparse.ArgumentParser(description="评测 MineRLSurviveDay-v0")
    parser.add_argument("--out", required=True, help="结果 JSON 路径")
    parser.add_argument("--action-repeat", type=int, default=1)
    parser.add_argument("--agent", choices=("random",), default="random")
    args = parser.parse_args(argv)
    if args.agent != "random":
        raise SystemExit("仓库只附带随机空操作。学习策略由学生自己接入 evaluate()。")
    report = evaluate(random_act, action_repeat=args.action_repeat)
    write_report(report, args.out)
    print(
        f"中位存活步数 {report['median_survival_steps']} / "
        f"{report['max_episode_steps']}，"
        f"活过一天 {report['completed_day_count']} / {len(report['episodes'])}"
    )


if __name__ == "__main__":
    main()
