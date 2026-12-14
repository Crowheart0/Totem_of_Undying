"""H4F preserves H4E before the first pickup, including legal moves and sampling."""
import torch

from mc_rl.features import MEAT_ITEMS, snapshot, vectorize
from mc_rl.macros import MACRO_INDEX, NUM_MACROS, action_mask
from mc_rl.models import ActorCritic, MealBranch, load_checkpoint, save_checkpoint
from mc_rl.tasks import TASK_INDEX


def state(item="mutton", food=14, **changes):
    s = snapshot({"inventory": {item: 1, "wooden_sword": 1}, "life_stats": {"food": food}})
    s.update(hand="wooden_sword")
    s.update(changes)
    return s


def encode(s, task="survive_day"):
    return torch.from_numpy(vectorize(s, TASK_INDEX[task]))


def test_scope_all_meats():
    branch = MealBranch(NUM_MACROS)
    with torch.no_grad():
        branch.net[-1].bias.fill_(2)
    active = [encode(state(item)) for item in MEAT_ITEMS]
    active += [encode(state(ticks=14000, sealed=1, sky=0)), encode(state(food=19), "eat")]
    inactive = [encode(state(item="dirt")), encode(state(food=20)), encode(state(air=280)),
                encode(state(ticks=11000)), encode(state(ticks=13000, sealed=1, sky=1)),
                encode(state(), "hunt"), encode(state(), "tools")]
    out = branch(torch.stack(active + inactive))
    assert (out[:len(active), branch.actions] == 2).all()
    assert int(out.count_nonzero()) == len(active)*2


def test_restricted_logits_and_upgrade(tmp_path):
    model = ActorCritic(73, NUM_MACROS, arch="cnn_v2", hunt_branch=True,
                        hunt_refined=True, hunt_centered=True, meal_branch=True).eval()
    states = [state(), state(hand="mutton"), state(food=20), state(item="planks")]
    obs = dict(vec=torch.stack([encode(s) for s in states]),
               pov=torch.randint(256, (4, 64, 64, 3), dtype=torch.uint8),
               mask=torch.stack([torch.from_numpy(action_mask(s)) for s in states]))
    with torch.no_grad():
        base, v = model(obs)
        model.meal_branch.net[-1].bias.fill_(3)
        out, v2 = model(obs)
        assert torch.equal(v, v2)
        assert (out != base).nonzero().tolist() == [
            [0, MACRO_INDEX["equip_meat"]], [1, MACRO_INDEX["eat"]]]
        seq = {k: t[:, None] for k, t in obs.items()}
        assert torch.equal(model.forward_seq(seq)[0], out)
        save_checkpoint(tmp_path/"model.pt", model)
        loaded = load_checkpoint(tmp_path/"model.pt", upgrade=True)[0].eval()
        assert loaded.config() == model.config()
        assert torch.equal(loaded(obs)[0], out)
    loaded(obs)[0][0, MACRO_INDEX["equip_meat"]].backward()
    assert loaded.meal_branch.net[-1].bias.grad.tolist() == [1, 0]


def test_training_teacher_matches_meal_labels(monkeypatch):
    from types import SimpleNamespace
    from mc_rl.expert import Expert
    from mc_rl.features import EpisodeMemory
    from mc_rl.tasks import TaskTracker, get_task
    from scripts.mcrl import _vec

    monkeypatch.setattr("mc_rl.vec_env.SubprocVecEnv", lambda n, spec: spec)
    args = SimpleNamespace(env="mock", action_repeat=8, num_envs=1)
    assert "expert_kwargs" not in _vec(args)
    assert "expert_kwargs" not in _vec(args, expert=False, teacher_eat_below=18)
    teacher = Expert(**_vec(args, teacher_eat_below=18)["expert_kwargs"])
    task = get_task("survive_day")
    for s, expected in [(state(food=17), "equip_meat"), (state(food=17, hand="mutton"), "eat"),
                        (state(food=18), None), (state(food=16, air=220), None)]:
        mem = EpisodeMemory()
        mem.observe(s)
        teacher.reset(task)
        act = teacher.act(s, None, mem, TaskTracker(task))
        if expected:
            assert act == expected
        else:
            assert act not in ("equip_meat", "eat")
