"""MineRLSurviveDay-v0。

写法对齐 MineRL 0.4.4 的 ObtainDiamond：继承 SimpleEmbodimentEnvSpec，
用 handler 拼出 Gym Dict，再由 herobraine 渲染成 Malmo 任务 XML。
"""

from functools import lru_cache
import re
import shutil
import subprocess
from typing import List

try:
    from minerl.herobraine.env_specs.simple_embodiment import SimpleEmbodimentEnvSpec
    from minerl.herobraine.hero import handlers
    from minerl.herobraine.hero.handler import Handler
    from minerl.herobraine.hero.mc import INVERSE_KEYMAP, MS_PER_STEP
except ModuleNotFoundError as error:  # Keep helpers importable when MineRL itself is absent.
    if error.name != "minerl":
        raise

    class SimpleEmbodimentEnvSpec:
        def __init__(self, *args, **kwargs):
            raise ModuleNotFoundError("MineRL 0.4.4 is required to start the real environment")

    class _MissingHandlers:
        class DefaultWorldGenerator:
            def __init__(self, *args, **kwargs):
                raise ModuleNotFoundError("MineRL 0.4.4 is required to start the real environment")

        def __getattr__(self, name):
            raise ModuleNotFoundError("MineRL 0.4.4 is required to start the real environment")

    handlers = _MissingHandlers()
    Handler = object
    INVERSE_KEYMAP = {"use": "use"}
    MS_PER_STEP = 50

from survive_day.constants import (
    CRAFT_ITEMS,
    ENV_ID,
    EQUIP_ITEMS,
    EQUIPPED_OBSERVATION_ITEMS,
    INVENTORY_ITEMS,
    MAX_EPISODE_STEPS,
    MS_PER_STEP as EXPECTED_MS_PER_STEP,
    NEARBY_CRAFT_ITEMS,
    NEARBY_SMELT_ITEMS,
    PLACE_ITEMS,
    REWARD_SCHEDULE,
)
from survive_day.wrappers import SurviveDayWrapper

if MS_PER_STEP != EXPECTED_MS_PER_STEP:
    raise RuntimeError(
        "本作业只支持 minerl 0.4.4：MS_PER_STEP 应为 "
        f"{EXPECTED_MS_PER_STEP}，当前是 {MS_PER_STEP}。"
    )


def _java_major(version_output):
    match = re.search(r'version "(\d+)(?:\.(\d+))?', version_output)
    if match is None:
        return None
    first, second = int(match.group(1)), match.group(2)
    return int(second) if first == 1 and second is not None else first


@lru_cache(maxsize=1)
def require_java8():
    """Fail before MineRL's slow retry loop when PATH does not resolve to Java 8."""
    executable = shutil.which("java")
    if executable is None:
        raise RuntimeError("找不到 java；请安装 JDK 8 并设置 JAVA_HOME/PATH")
    result = subprocess.run([executable, "-version"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    output = result.stdout.strip()
    if result.returncode != 0 or _java_major(output) != 8:
        first_line = output.splitlines()[0] if output else "无版本输出"
        raise RuntimeError(f"MineRL 0.4.4 必须使用 Java 8；当前 {executable}: {first_line}")
    return executable


class SeededWorldGenerator(handlers.DefaultWorldGenerator):
    """给 Malmo 的 DefaultWorldGenerator 补上 seed 属性。

    MineRL 0.4.4 自带的 handler 只写出 forceReset 和 generatorOptions。
    Malmo 在种子为空时会随机生成世界，Gym 的 env.seed() 也改不到地形。
    """

    def __init__(self, seed, force_reset=True, generator_options="{}"):
        super().__init__(force_reset=force_reset, generator_options=generator_options)
        self.seed = str(seed)

    def xml_template(self) -> str:
        return """<DefaultWorldGenerator
            seed="{{ seed }}"
            forceReset="{{ force_reset | string | lower }}"
            generatorOptions='{{ generator_options }}'/>"""


class SurviveDayEnvSpec(SimpleEmbodimentEnvSpec):
    """从清晨开始的生存世界。活过 24000 个游戏刻即过完一个日夜。"""

    def __init__(self, world_seed, resolution=(64, 64)):
        self.world_seed = str(world_seed)
        super().__init__(
            ENV_ID,
            max_episode_steps=MAX_EPISODE_STEPS,
            resolution=resolution,
        )

    def create_observables(self):
        return super().create_observables() + [
            handlers.FlatInventoryObservation(list(INVENTORY_ITEMS)),
            handlers.EquippedItemObservation(
                items=list(EQUIPPED_OBSERVATION_ITEMS),
                _default="air",
                _other="other",
            ),
            handlers.ObservationFromLifeStats(),
            handlers.ObservationFromCurrentLocation(),
        ]

    def create_actionables(self):
        return super().create_actionables() + [
            handlers.KeybasedCommandAction("use", INVERSE_KEYMAP["use"]),
            handlers.CraftAction(list(CRAFT_ITEMS), _other="none", _default="none"),
            handlers.CraftNearbyAction(
                list(NEARBY_CRAFT_ITEMS), _other="none", _default="none"
            ),
            handlers.SmeltItemNearby(
                list(NEARBY_SMELT_ITEMS), _other="none", _default="none"
            ),
            handlers.EquipAction(list(EQUIP_ITEMS), _other="none", _default="none"),
            handlers.PlaceBlock(list(PLACE_ITEMS), _other="none", _default="none"),
        ]

    def create_rewardables(self) -> List[Handler]:
        return [handlers.RewardForCollectingItemsOnce(list(REWARD_SCHEDULE))]

    def create_agent_start(self) -> List[Handler]:
        return []

    def create_agent_handlers(self) -> List[Handler]:
        # 死亡退出放在 SurviveDayWrapper 里。这里不挂“拥有某物品就结束”。
        return []

    def create_server_world_generators(self) -> List[Handler]:
        return [SeededWorldGenerator(self.world_seed, force_reset=True)]

    def create_server_quit_producers(self) -> List[Handler]:
        return [
            handlers.ServerQuitFromTimeUp(
                time_limit_ms=MAX_EPISODE_STEPS * MS_PER_STEP
            ),
            handlers.ServerQuitWhenAnyAgentFinishes(),
        ]

    def create_server_decorators(self) -> List[Handler]:
        return []

    def create_server_initial_conditions(self) -> List[Handler]:
        return [
            handlers.TimeInitialCondition(allow_passage_of_time=True, start_time=0),
            handlers.WeatherInitialCondition("clear"),
            handlers.SpawningInitialCondition(allow_spawning=True),
        ]

    def is_from_folder(self, folder: str) -> bool:
        return False

    def determine_success_from_rewards(self, rewards: list) -> bool:
        # 通关看是否活到时间上限，不看物品奖励总和。
        return False

    def get_docstring(self):
        return (
            "在随机生存世界里从清晨活过一个 Minecraft 日夜（24000 刻）。"
            "死亡即结束。评测种子见 survive_day.constants.EVAL_SEEDS。"
        )


def normalize_resolution(value, default=64):
    """把显式尺寸 / 自动检测结果归一成 (width, height)。

    接受 128 或 (128, 128) 或 [128, 96]；None / 空串 -> 默认 64。
    显式声明非法时立即报错，避免静默回退后与训练输入尺寸不一致。
    """
    if value is None or value == "":
        return (default, default)
    try:
        if isinstance(value, (int, float)):
            width = height = int(value)
        else:
            pair = tuple(value)
            if len(pair) != 2:
                raise ValueError
            width, height = int(pair[0]), int(pair[1])
    except (TypeError, ValueError):
        raise ValueError("pov_size must be an integer or a (width, height) pair") from None
    if width < 48 or height < 48 or width > 512 or height > 512:
        raise ValueError("pov_size dimensions must be between 48 and 512")
    return (width, height)


def make_env(world_seed, action_repeat=1, strip_reward=False, resolution=(64, 64)):
    """创建一个带死亡判定和存活奖励的环境。

    直接用 EnvSpec.make()，不经过 gym.make 的 TimeLimit。
    24000 刻的限制由 Malmo 的 ServerQuitFromTimeUp 和包装器共同保证。
    每个种子单独构造规格，因为世界生成器在规格初始化时就把种子写进 XML。
    resolution 默认 64×64；显式声明用 normalize_resolution 归一化。
    """
    require_java8()
    size = normalize_resolution(resolution)
    spec = SurviveDayEnvSpec(world_seed=world_seed, resolution=size)
    env = spec.make()
    return SurviveDayWrapper(
        env,
        action_repeat=action_repeat,
        strip_reward=strip_reward,
        max_episode_steps=MAX_EPISODE_STEPS,
    )
