"""Checks for the optional RGB-only R4H2-B evaluation controller."""
import numpy as np
import pytest
import torch

from mc_rl.agents import MacroAgent
from mc_rl.hunt_vision import AnimalLocator, HuntAim
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView


@pytest.fixture
def aim(tmp_path):
    path = tmp_path / "locator.pt"
    torch.save(AnimalLocator().state_dict(), path)
    return HuntAim(path, "cpu")


def test_locator_scale_and_xy(aim):
    image = torch.zeros(1, 64, 64, 3, dtype=torch.uint8)
    score, x, y, size = aim.detector.predict(image)[0].tolist()
    assert 0 <= score <= 1 and size > 0
    assert 0 <= x < 64 and 0 <= y < 64
    assert not aim.detector.training


def test_aim_before_moving_and_reacquire(aim):
    assert aim.correct([.65, 38, 40, 12], 0, "forward") is None
    name, steps = aim.correct([.65, 38, 40, 12], 8, "attack")
    np.testing.assert_allclose(np.sum([s["camera"] for s in steps], axis=0), [5., 5.])
    assert len(steps) == 4 and all(set(s) == {"camera"} for s in steps)
    name, steps = aim.correct([.55, 36, 34, 11], 12, "forward")
    assert name == "forward" and all(s["forward"] and "attack" not in s for s in steps)
    name, steps = aim.correct([.55, 32, 32, 10], 16, "forward")
    assert name == "attack_chase" and all(s["forward"] for s in steps)
    assert [s.get("attack", 0) for s in steps] == [1, 0, 0, 0]
    for tick, expected in [(20, "forward"), (24, "noop")]:
        assert aim.correct([.2, 20, 36, 16], tick, "attack")[0] == expected
    assert aim.correct([.2, 20, 36, 16], 28, "attack") is None


def test_stationary_close_target_and_timeout(aim):
    for tick in range(0, 96, 4):
        name, steps = aim.correct([.8, 32, 32, 18], tick, "attack_chase")
        assert name == ("attack" if tick % 12 == 0 else "noop")
        assert not any("forward" in s for s in steps)
    assert aim.correct([.8, 32, 32, 18], 96, "attack") is None
    assert aim.pause_until == 128
    aim.reset()
    assert aim.info is None and aim.pause_until == 0
    assert aim.correct([.55, 32, 32, 10], 0, "attack") is None


def test_visual_gates_skip_inference(aim):
    rgb = np.zeros((64, 64, 3), np.uint8)
    base = dict(ticks=100, hand="wooden_sword", air=300, meat=0)
    for changes in [dict(hand="air"), dict(air=290), dict(meat=1), dict(ticks=10800)]:
        assert aim.plan(rgb, {**base, **changes}, "attack", 1) is None
    for name in ("craft_pickaxe", "equip_meat", "eat", "place_table", "dig_down"):
        assert aim.plan(rgb, base, name, 1) is None
    assert aim.plan(rgb, base, "attack", 8) is None
    assert aim.info is None


class ForwardAgent(MacroAgent):
    def choose(self, observation, state):
        return "forward"


def test_survive_day_waits_for_pick_and_updates_ticks(aim, monkeypatch):
    env = MockSurviveEnv(seed=42, privileged=False, action_repeat=1)
    try:
        obs = env.reset()
        obs["equipped_items"]["mainhand"]["type"] = "wooden_sword"
        agent = ForwardAgent(task="survive_day")
        agent.aim = aim
        monkeypatch.setattr(aim.detector, "predict", lambda rgb: torch.tensor([[.9, 32, 32, 16]]))
        view = AgentEnvView(env)
        for _ in range(8):
            assert agent(obs, view)["forward"]
        assert aim.info is None and agent.mem.ticks == 8
        obs["inventory"]["wooden_pickaxe"] = np.array(1)
        assert [agent(obs, view)["attack"] for _ in range(8)] == [1] + [0] * 7
        assert agent.mem.ticks == 16
        assert agent.macros == ["forward", "attack", "noop"]
        agent.reset()
        assert aim.info is None and not agent.queue
    finally:
        env.close()
