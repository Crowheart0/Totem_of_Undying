"""BC-only wood and crafting interventions. No change to policy action masks at evaluation."""
import numpy as np
import torch

from mc_rl.features import EpisodeMemory, NO_PROGRESS_COL, VECTOR_NAMES, snapshot, vectorize
from mc_rl.imitation import _augment_scarce_skills, _augment_wood_tools
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.tasks import TASK_INDEX


def batch(n, task, action, **inventory):
    env = MockSurviveEnv(seed=2)
    state = snapshot(env.reset(), EpisodeMemory())
    env.close()
    state.update(ticks=2400, sun=1., hand="other")
    state.update(inventory)
    vec = np.tile(vectorize(state, TASK_INDEX[task]), (n, 1))
    mask = np.tile(action_mask(state), (n, 1))
    return vec, mask, np.full(n, MACRO_INDEX[action]), state


def test_dual_order_and_hunt_isolation():
    for task in ("tools", "survive_day", "hunt"):
        vec, mask, labels, state = batch(100, task, "craft_sword", table_near=1, planks=6, stick=4)
        _augment_wood_tools(vec, mask, labels, np.random.default_rng(42))
        if task == "hunt":
            assert (labels == MACRO_INDEX["craft_sword"]).all()
            assert (vec == vectorize(state, TASK_INDEX[task])).all()
            continue
        second = labels == MACRO_INDEX["craft_sword"]
        assert second.any() and (~second).any()
        assert (labels[~second] == MACRO_INDEX["craft_pickaxe"]).all()
        assert (vec[~second] == vectorize(state, TASK_INDEX[task])).all()
        post = dict(state, wooden_pickaxe=1, planks=3, stick=2)
        np.testing.assert_allclose(vec[second], np.tile(vectorize(post, TASK_INDEX[task]), (second.sum(), 1)))
        assert (mask[second] == action_mask(post)).all()
        assert mask[np.arange(len(labels)), labels].all()


def test_two_log_negatives_and_pick_before_equipping():
    v, m, y, state = batch(200, "survive_day", "chop")
    _augment_wood_tools(v, m, y, np.random.default_rng(30))
    two = v[:, len(VECTOR_NAMES) + 2] > 0
    assert two.any() and (~two).any()
    assert (m[two] == action_mask(dict(state, log=2))).all()
    assert (y == MACRO_INDEX["chop"]).all()
    v, m, y, _ = batch(2, "tools", "equip_sword", table_near=1, planks=4, stick=3, wooden_sword=1)
    m[1, MACRO_INDEX["craft_pickaxe"]] = False
    _augment_wood_tools(v, m, y, np.random.default_rng(30))
    assert list(y) == [MACRO_INDEX["craft_pickaxe"], MACRO_INDEX["equip_sword"]]


def test_recovery_marks_stalled_day_only():
    v, m, y, _ = batch(4, "survive_day", "chop", no_progress=6)
    v[1, 67] = 1
    v[2, 68] = 1
    v[3, NO_PROGRESS_COL] = .3
    recovered = np.zeros(len(y), bool)
    obs = dict(vec=torch.tensor(v), mask=torch.tensor(m))
    labels, modified = _augment_scarce_skills(
        obs, y, np.random.default_rng(17), "cpu", return_modified=True,
        wood_tools=True, recovery_mask=recovered)
    assert recovered.tolist() == [True, False, False, False]
    assert modified[0] and labels[0] == MACRO_INDEX["turn_right_big"]
    assert (y == MACRO_INDEX["chop"]).all()
