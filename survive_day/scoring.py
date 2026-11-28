"""评测汇总。不导入 MineRL。"""

from survive_day.constants import DAY_COMPLETION_STEPS, EVAL_SEEDS, MAX_EPISODE_STEPS


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise ValueError("没有可汇总的数值")
    middle = count // 2
    if count % 2 == 1:
        return float(ordered[middle])
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def completed_day(episode):
    """Apply the published completion rule, including historical v1.1 reports."""
    if int(episode["survival_steps"]) < DAY_COMPLETION_STEPS:
        return False
    if episode.get("alive") is False:
        return False
    life = episode.get("life")
    try:
        if life is not None and float(life) <= 0:
            return False
    except (TypeError, ValueError):
        pass
    return True


def summarize(episodes):
    if not episodes:
        raise ValueError("没有评测局")
    rows = []
    for episode in episodes:
        row = dict(episode)
        row["completed_day"] = completed_day(row)
        rows.append(row)
    return {
        "episodes": rows,
        "median_survival_steps": median(
            episode["survival_steps"] for episode in rows
        ),
        "survived_day_count": sum(
            1 for episode in rows if episode["survived_day"]
        ),
        "completed_day_count": sum(1 for episode in rows if episode["completed_day"]),
        "completion_threshold": DAY_COMPLETION_STEPS,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "seeds": [episode["seed"] for episode in rows],
    }


def check_seeds(seeds):
    unknown = [seed for seed in seeds if seed not in EVAL_SEEDS]
    if unknown:
        raise ValueError(
            f"种子 {unknown} 不在固定评测列表 {list(EVAL_SEEDS)} 里"
        )
