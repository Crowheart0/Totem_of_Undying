"""Temporal matching uses only RGB peaks and the player's own orientation."""
import numpy as np
import pytest
import torch

from mc_rl.hunt_tracker import HuntTracker
from mc_rl.hunt_vision import AnimalLocator


@pytest.fixture
def tracker(tmp_path):
    path = tmp_path / "locator.pt"
    torch.save(AnimalLocator().state_dict(), path)
    return HuntTracker(path, "cpu")


def step(tracker, tick, *peaks, proposed="forward", **state):
    obs = dict(ticks=tick, air=300, hand="wooden_sword", meat=0, yaw=0., pitch=0.)
    obs.update(state)
    tracker.detector.candidates = lambda _: peaks
    return tracker.plan(np.zeros((64, 64, 3), np.uint8), obs, proposed, 1)


def test_heatmap_preserves_strongest_and_alternatives():
    detector = AnimalLocator().eval()
    rgb = torch.zeros(64, 64, 3)
    scores = torch.full((1, 32, 32), -4.)
    scores[0, 8, 9], scores[0, 9, 10], scores[0, 15, 20] = 2., 1.8, 1.4
    detector._maps = lambda _: (scores, torch.zeros_like(scores))
    peaks = detector.candidates(rgb)
    np.testing.assert_allclose(peaks[0], detector.predict(rgb[None])[0])
    assert peaks[1][1:] == [40., 30., 10.]


def test_track_keeps_nearby_peak_over_distant_distractor(tracker):
    step(tracker, 0, [.8, 48, 36, 14])
    name, _ = step(tracker, 4, [.78, 24, 28, 4], [.65, 48, 38, 14])
    assert name == "turn_right" and tracker.info["x"] == 48
    assert tracker.info["peak"][1] == 24
    tracker.reset()
    assert tracker.bearing is None and tracker.info is None


def test_camera_rotation_and_wrap_are_not_target_motion(tracker):
    step(tracker, 0, [.8, 42, 32, 8], yaw=355.)
    step(tracker, 4, [.87, 42, 32, 8], [.8, 34, 32, 8], yaw=5.)
    assert tracker.info["x"] == 34
    assert abs(tracker.velocity[0]) < .1


def test_weak_or_missing_location_only_rotates_then_reacquires(tracker):
    step(tracker, 0, [.8, 18, 32, 9])
    step(tracker, 4, [.8, 16, 32, 9])
    for tick, score, mode in [(8, .47, "weak"), (12, .1, "predict")]:
        name, actions = step(tracker, tick, [score, 14, 34, 7], proposed="forward_jump")
        assert tracker.info["mode"] == mode and name == "turn_left"
        assert len(actions) == 4 and all(set(s) == {"camera"} for s in actions)
        assert tracker.last_seen == 4
    step(tracker, 16, [.65, 14, 32, 8])
    assert tracker.info["mode"] == "reacquire" and tracker.last_seen == 16


def test_low_scores_never_start_or_extend_track_forever(tracker):
    weak = [.45, 32, 32, 10]
    assert step(tracker, 0, weak) is None
    for tick in [4, 8]:
        step(tracker, tick, [.8, 32, 32, 5])
    for tick in range(12, 28, 4):
        assert step(tracker, tick, weak, proposed="attack")[0] == "noop"
    assert step(tracker, 28, weak) is None and tracker.bearing is None


def test_static_patch_release_and_pause(tracker):
    target = [.85, 32, 32, 15]
    assert step(tracker, 0, target)[0] == "attack"
    for tick in [4, 8, 12]:
        assert step(tracker, tick, target)[0] == "noop"
    assert tracker.info["mode"] == "static"
    assert step(tracker, 16, target) is None
    assert step(tracker, 44, target)[0] == "attack"


def test_ineligible_observations_cancel_history(tracker):
    peak = [.8, 44, 32, 9]
    step(tracker, 0, peak)
    assert step(tracker, 4, peak, proposed="craft_pickaxe") is None
    assert tracker.info is None and tracker.bearing is None
    assert step(tracker, 8, [.59, 44, 32, 9]) is None
