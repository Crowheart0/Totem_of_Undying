"""Regression tests for the two evaluation-time chase schedules."""
import numpy as np
import pytest

from mc_rl.agents import MacroAgent
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACROS, expand
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


def test_chase_override_leaves_other_macros_and_defaults_alone():
    state = snapshot(MockSurviveEnv(seed=3).reset(), EpisodeMemory())
    for name in MACROS:
        original = expand(name, state, 8)
        explicit = expand(name, state, 8, attack_chase_style="forward_both")
        np.testing.assert_equal(original, explicit)
        shorter = expand(name, state, 8, attack_chase_style="forward_second")
        if name != "attack_chase":
            np.testing.assert_equal(original, shorter)
    with pytest.raises(ValueError, match="attack_chase"):
        MacroAgent(attack_chase_style="unknown")


class ChaseAgent(MacroAgent):
    def choose(self, observation, state):
        return "attack_chase"


@pytest.mark.parametrize("repeat", [1, 8])
def test_chase_schedules_are_per_agent_and_do_not_change_decision_timing(repeat):
    env = MockSurviveEnv(seed=42, privileged=False, action_repeat=repeat)
    try:
        obs = env.reset()
        view = AgentEnvView(env)
        short = ChaseAgent(attack_chase_style="forward_second")
        original = ChaseAgent()
        for tick in range(0, 32, repeat):
            a, b = short(obs, view), original(obs, view)
            assert a["attack"] == b["attack"] == (tick % 16 < 8)
            assert a["forward"] == (tick % 16 >= 8)
            assert b["forward"] == 1
            assert short.mem.decisions == original.mem.decisions == 1 + tick // 16
        assert not short.queue and not original.queue
        assert short.mem.ticks == original.mem.ticks == 32
    finally:
        env.close()
