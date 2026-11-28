"""不启动 Minecraft，核对包装器、奖励表和评测汇总。"""

import unittest

from survive_day.constants import (
    CRAFT_ITEMS,
    DAY_COMPLETION_STEPS,
    EVAL_SEEDS,
    INVENTORY_ITEMS,
    MAX_EPISODE_STEPS,
    MS_PER_STEP,
    NEARBY_CRAFT_ITEMS,
    NEARBY_SMELT_ITEMS,
    REWARD_SCHEDULE,
    STEP_ALIVE_REWARD,
    SURVIVE_DAY_BONUS,
    VECTOR_OBSERVATION_FIELDS,
)
from survive_day.scoring import check_seeds, median, summarize
from survive_day.wrappers import SurviveDayWrapper, action_for_repeat


class FakeClock:
    """第 t 步之后，若 t > alive_for，则 is_alive 为假。内层不主动结束。"""

    def __init__(self, alive_for, inner_reward=1.0):
        self.alive_for = alive_for
        self.inner_reward = inner_reward
        self.t = 0
        self.actions = []
        self.action_space = None
        self.closed = False
        try:
            from gym.spaces import Box, Dict, Discrete

            self.observation_space = Dict(
                {"life_stats": Dict({"is_alive": Discrete(2), "life": Box(0, 20, (1,)), "food": Box(0, 20, (1,))})}
            )
            self.reward_range = (-float("inf"), float("inf"))
            self.metadata = {}
        except ImportError:
            pass

    def reset(self):
        self.t = 0
        self.actions = []
        return self._observation()

    def _observation(self):
        alive = self.t <= self.alive_for
        return {
            "life_stats": {
                "is_alive": alive,
                "life": 20.0 if alive else 0.0,
                "food": 17 if alive else 0,
            }
        }

    def step(self, action):
        self.actions.append(dict(action))
        self.t += 1
        return self._observation(), self.inner_reward, False, {"source": "fake"}

    def close(self):
        self.closed = True


class SpecificationTests(unittest.TestCase):
    def test_day_length_matches_minecraft_ticks(self):
        self.assertEqual(MAX_EPISODE_STEPS, 24000)
        self.assertEqual(MS_PER_STEP, 50)
        self.assertEqual(MAX_EPISODE_STEPS * MS_PER_STEP, 20 * 60 * 1000)

    def test_eval_seeds_are_the_ten_fixed_worlds(self):
        self.assertEqual(
            EVAL_SEEDS, (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)
        )

    def test_item_rewards_are_once_each_and_match_the_assignment(self):
        rewards = {item["type"]: item["reward"] for item in REWARD_SCHEDULE}
        self.assertEqual(
            rewards,
            {
                "log": 1,
                "planks": 2,
                "stick": 4,
                "crafting_table": 4,
                "wooden_pickaxe": 8,
                "wooden_sword": 8,
                "beef": 16,
                "porkchop": 16,
                "mutton": 16,
                "chicken": 16,
                "rabbit": 16,
                "coal": 16,
                "torch": 32,
                "cooked_beef": 64,
                "cooked_porkchop": 64,
                "cooked_mutton": 64,
                "cooked_chicken": 64,
                "cooked_rabbit": 64,
            },
        )
        self.assertTrue(all(item["amount"] == 1 for item in REWARD_SCHEDULE))

    def test_craft_lists_do_not_overlap(self):
        self.assertFalse(set(CRAFT_ITEMS) & set(NEARBY_CRAFT_ITEMS) - {"none"})
        self.assertFalse(set(CRAFT_ITEMS) & set(NEARBY_SMELT_ITEMS) - {"none"})
        for item in ("beef", "porkchop", "mutton", "chicken", "rabbit",
                     "cooked_beef", "cooked_rabbit", "log"):
            self.assertIn(item, INVENTORY_ITEMS)

    def test_resolution_declaration_is_normalized(self):
        from survive_day.survive_specs import _java_major, normalize_resolution

        self.assertEqual(normalize_resolution(96), (96, 96))
        self.assertEqual(normalize_resolution((128, 96)), (128, 96))
        self.assertEqual(normalize_resolution(None), (64, 64))
        with self.assertRaisesRegex(ValueError, "between 48 and 512"):
            normalize_resolution((32, 32))
        with self.assertRaisesRegex(ValueError, "width, height"):
            normalize_resolution((96,))
        self.assertEqual(_java_major('openjdk version "1.8.0_392"'), 8)
        self.assertEqual(_java_major('openjdk version "11.0.24"'), 11)
        self.assertIsNone(_java_major("not a java version"))

    def test_minerl_handlers_accept_every_documented_resolution(self):
        from survive_day.survive_specs import SurviveDayEnvSpec

        for size in (64, 96, 128):
            try:
                spec = SurviveDayEnvSpec(world_seed=11, resolution=(size, size))
            except ModuleNotFoundError as error:
                self.skipTest(f"MineRL optional integration test: {error}")
            self.assertEqual(len(spec.create_observables()), 5)
            self.assertEqual(len(spec.create_actionables()), 15)
            self.assertEqual(len(spec.create_rewardables()), 1)

    def test_eval_resolution_prefers_explicit_then_model_metadata(self):
        from survive_day.eval import agent_pov_size

        class Agent:
            pass

        explicit = Agent()
        explicit.pov_size = (128, 96)
        self.assertEqual(agent_pov_size(explicit), (128, 96))
        detected = Agent()
        detected.model = type("Model", (), {"pov_size": 96})()
        self.assertEqual(agent_pov_size(detected), (96, 96))
        self.assertEqual(agent_pov_size(Agent()), (64, 64))

    def test_evaluate_reports_the_resolution_and_completion_rule(self):
        from unittest.mock import patch
        from survive_day.eval import evaluate

        agent = type("Agent", (), {"pov_size": 96})()
        episode = {
            "seed": 11,
            "survival_steps": DAY_COMPLETION_STEPS,
            "survived_day": True,
            "alive": True,
            "life": 20,
            "food": 12,
        }
        with patch("survive_day.eval.run_episode", return_value=episode) as run:
            report = evaluate(agent, seeds=(11,))
        self.assertEqual(report["pov_size"], [96, 96])
        self.assertEqual(report["completed_day_count"], 1)
        self.assertEqual(run.call_args.kwargs["resolution"], (96, 96))

    def test_eval_agent_gets_action_surface_but_not_raw_environment(self):
        from unittest.mock import patch
        from survive_day.eval import run_episode

        class Space:
            def no_op(self):
                return {"attack": 0}

        class Env:
            action_space = Space()
            action_repeat = 3
            secret_seed = 11

            def reset(self):
                return {}

            def step(self, action):
                return {}, 0.0, True, {
                    "survival_steps": 1, "survived_day": False,
                    "life": 20, "food": 20, "alive": True,
                }

            def close(self):
                pass

        seen = {}

        def agent(_observation, env):
            seen["repeat"] = env.action_repeat
            seen["has_step"] = hasattr(env, "step")
            seen["has_seed"] = hasattr(env, "secret_seed")
            return env.action_space.no_op()

        with patch("survive_day.eval.make_env", return_value=Env()):
            run_episode(agent, 11, action_repeat=3)
        self.assertEqual(seen, {"repeat": 3, "has_step": False, "has_seed": False})

    def test_vector_features_leave_out_the_image(self):
        flat_names = [name for _group, name in VECTOR_OBSERVATION_FIELDS]
        self.assertNotIn("pov", flat_names)
        self.assertIn("sun_brightness", flat_names)

    def test_unknown_seed_is_rejected_for_grading(self):
        check_seeds(EVAL_SEEDS)
        with self.assertRaises(ValueError):
            check_seeds([11, 999])


class WrapperTests(unittest.TestCase):
    def test_death_ends_the_episode_without_the_survival_bonus(self):
        env = SurviveDayWrapper(FakeClock(alive_for=1), action_repeat=1)
        env.reset()
        _observation, reward, done, info = env.step({"attack": 1, "craft": "planks"})
        self.assertFalse(done)
        self.assertEqual(reward, 1.0 + STEP_ALIVE_REWARD)
        observation, reward, done, info = env.step({"attack": 1, "craft": "stick"})
        self.assertTrue(done)
        self.assertFalse(info["survived_day"])
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["survival_steps"], 2)
        self.assertEqual(info["life"], 0.0)
        self.assertNotEqual(reward, 1.0 + SURVIVE_DAY_BONUS)

    def test_living_until_the_time_limit_adds_the_bonus_once(self):
        env = SurviveDayWrapper(
            FakeClock(alive_for=100), action_repeat=2, max_episode_steps=4
        )
        env.reset()
        _observation, reward, done, info = env.step(
            {"forward": 1, "craft": "planks", "use": 1}
        )
        self.assertFalse(done)
        self.assertEqual(reward, 2 * (1.0 + STEP_ALIVE_REWARD))
        self.assertEqual(env.env.actions[0]["craft"], "planks")
        self.assertEqual(env.env.actions[1]["craft"], "none")
        self.assertEqual(env.env.actions[1]["use"], 1)
        observation, reward, done, info = env.step({"forward": 1, "craft": "stick"})
        self.assertTrue(done)
        self.assertTrue(info["survived_day"])
        self.assertEqual(info["survival_steps"], 4)
        self.assertEqual(reward, 2 * (1.0 + STEP_ALIVE_REWARD) + SURVIVE_DAY_BONUS)
        self.assertEqual(observation["life_stats"]["food"], 17)

    def test_alive_malmo_timeup_near_day_end_counts_as_survived(self):
        class EarlyTimeUp(FakeClock):
            def step(self, action):
                observation, reward, _done, info = super().step(action)
                return observation, reward, True, info

        env = SurviveDayWrapper(EarlyTimeUp(alive_for=100), action_repeat=1)
        env.reset()
        env.steps = DAY_COMPLETION_STEPS - 1
        _observation, reward, done, info = env.step({"attack": 0})
        self.assertTrue(done)
        self.assertTrue(info["survived_day"])
        self.assertEqual(info["survival_steps"], DAY_COMPLETION_STEPS)
        self.assertEqual(reward, 1.0 + STEP_ALIVE_REWARD + SURVIVE_DAY_BONUS)

    def test_eval_mode_drops_reward_but_keeps_the_step_count(self):
        env = SurviveDayWrapper(
            FakeClock(alive_for=100),
            action_repeat=1,
            strip_reward=True,
            max_episode_steps=2,
        )
        env.reset()
        env.step({"attack": 0})
        _observation, reward, done, info = env.step({"attack": 0})
        self.assertTrue(done)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["survival_steps"], 2)
        self.assertTrue(info["survived_day"])

    def test_repeat_helper_does_not_mutate_the_original_action(self):
        action = {"craft": "torch", "attack": 1}
        repeated = action_for_repeat(action, first=False)
        self.assertEqual(action["craft"], "torch")
        self.assertEqual(repeated["craft"], "none")
        self.assertEqual(repeated["attack"], 1)
        self.assertEqual(action_for_repeat(action, first=True)["craft"], "torch")

    def test_death_inside_a_repeat_window_does_not_send_more_actions(self):
        env = SurviveDayWrapper(FakeClock(alive_for=0), action_repeat=4)
        env.reset()
        _observation, reward, done, info = env.step({"craft": "planks", "forward": 1})
        self.assertTrue(done)
        self.assertEqual(len(env.env.actions), 1)
        self.assertFalse(info["survived_day"])
        self.assertEqual(reward, 1.0)

    def test_wrapper_closes_the_inner_env(self):
        inner = FakeClock(alive_for=1)
        env = SurviveDayWrapper(inner)
        env.close()
        self.assertTrue(inner.closed)


class ScoringTests(unittest.TestCase):
    def test_median_of_ten_sorted_survival_times(self):
        episodes = [
            {
                "seed": seed,
                "survival_steps": steps,
                "survived_day": steps >= MAX_EPISODE_STEPS,
            }
            for seed, steps in zip(EVAL_SEEDS, range(1000, 11000, 1000))
        ]
        report = summarize(episodes)
        self.assertEqual(report["median_survival_steps"], 5500.0)
        self.assertEqual(report["survived_day_count"], 0)
        self.assertEqual(len(report["seeds"]), 10)

    def test_odd_count_median_picks_the_middle(self):
        self.assertEqual(median([3, 1, 2]), 2.0)

    def test_published_completion_threshold_repairs_historical_false_flag(self):
        report = summarize([{
            "seed": 11,
            "survival_steps": DAY_COMPLETION_STEPS,
            "survived_day": False,
            "alive": True,
            "life": 20,
        }])
        self.assertEqual(report["survived_day_count"], 0)
        self.assertEqual(report["completed_day_count"], 1)
        self.assertTrue(report["episodes"][0]["completed_day"])


if __name__ == "__main__":
    unittest.main()
