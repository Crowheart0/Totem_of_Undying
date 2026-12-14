"""BC checkpoint, contact memory and observation parity for H4G."""
import numpy as np
import pytest
import torch

from mc_rl.agents import PolicyAgent
from mc_rl.hunt_vision import ContactSequence, PursuitMemory
from mc_rl.macros import MACRO_INDEX as A, NUM_MACROS
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
from mc_rl.task_env import TaskEnv
from survive_day.eval import AgentEnvView


def actor(recovery=False):
    return ActorCritic(73, NUM_MACROS, arch="cnn_v2", hunt_branch=True, hunt_refined=True,
                       hunt_centered=True, meal_branch=True, hunt_follow=True,
                       hunt_recovery=recovery).eval()


def state(t, **updates):
    return dict(dict(ticks=t, hand="wooden_sword", yaw=179., pitch=0., sun=1., air=300., meat=0),
                **updates)


def test_follow_preserves_other_logits_and_weight_loading(tmp_path):
    net = actor()
    head = net.hunt_branch
    vec = torch.zeros(7, 77)
    vec[1:, 35] = 1
    vec[:, 73:] = torch.tensor([.9, 0., 0., 15.])
    vec[1, 67], vec[2, 68], vec[3, 29], vec[4, 61], vec[5, 73] = 1, 1, .2, .2, 0
    batch = dict(vec=vec, pov=torch.randint(256, (7, 64, 64, 3), dtype=torch.uint8),
                 mask=torch.ones(7, NUM_MACROS, dtype=torch.bool))
    with torch.no_grad():
        head.follow[-1].bias.fill_(2.)
        ref, v = net(dict(batch, vec=vec[:, :73]))
        pred, new = net(batch)
        assert torch.equal(v, new) and torch.equal(ref[:6], pred[:6])
        assert set((pred[-1] != ref[-1]).nonzero().flatten().tolist()) == set(head.follow_ids)
        seq = {k: x[:, None] for k, x in batch.items()}
        assert torch.equal(net.forward_seq(seq)[0], pred)
        save_checkpoint(tmp_path/"g.pt", net)
        reloaded = load_checkpoint(tmp_path/"g.pt", upgrade=True)[0].eval()
        assert reloaded.config()["hunt_follow"]
        assert torch.equal(reloaded(batch)[0], pred)
        assert torch.allclose(head.matches(batch["pov"][:1])[0, :4],
                              head.locate(batch["pov"][:1])[0], atol=1e-4)
    net(batch)[0][-1, A["forward"]].backward()
    assert head.follow[-1].bias.grad.count_nonzero() == 1


def test_camera_wrap_and_competing_peaks():
    mem = PursuitMemory(None)
    mem.remember(state(1), [.9, 0, 0, 12], pressed=True)
    same = [.74, -2., 0, 11., .54]
    other = [.99, 9., 0, 15., .99]
    assert mem.select(state(5, yaw=-179), [other, same]) == same[:4]
    assert mem.select(state(5), [[.1, 0, 0, 12, 1.]]) is None
    assert mem.select(state(5), [[.99, 25, 0, 12, .92]]) is None


def test_stalled_stride_needs_motion_no_click_and_two_failed_steps():
    branch = actor(True).hunt_branch
    branch.locate = lambda rgb: torch.tensor([[.95, 0., 0., 5.]])
    env = SwordEnv(seed=9, action_repeat=1, privileged=False)
    obs = env.reset()
    mem = PursuitMemory(branch)
    for t in (0, 12):
        steps = ContactSequence.plan(branch, "attack_chase", state(t), 1, mem)
        commands = [s(obs) for s in steps]
        assert all(c.get("forward") and not c.get("attack") for c in commands)
        count = 1+t//12
        st = state(t+12, stuck=count, no_progress=count)
        assert mem.features(None, st)[4] == (count >= 2)
    for updates in (dict(meat=1), dict(air=280), dict(stuck=0), dict(no_progress=0)):
        assert not mem.features(None, {**st, **updates})[4]
    assert not mem.features(None, dict(st, ticks=25))[4]


def test_stalled_recovery_preserves_unrelated_scores_and_probability(tmp_path):
    net = actor(True)
    head = net.hunt_branch.escape
    x = torch.randn(4, NUM_MACROS)
    vec = torch.zeros(4, 78)
    vec[1:, 77] = 1
    vec[:, 15] = torch.tensor([.25, .25, .375, .9])
    y = head(x, vec)
    assert torch.equal(x[0], y[0])
    assert torch.allclose(x.logsumexp(1), y.logsumexp(1))
    unchanged = sorted(set(range(NUM_MACROS))-set(head.ids))
    assert torch.equal(x[:, unchanged], y[:, unchanged])
    save_checkpoint(tmp_path/"g.pt", net)
    loaded = load_checkpoint(tmp_path/"g.pt", upgrade=True)[0].eval()
    assert loaded.config()["hunt_recovery"]
    assert torch.equal(y, loaded.hunt_branch.escape(x, vec))


@pytest.mark.parametrize("change", [dict(meat=1), dict(air=288), dict(sun=.4),
                                     dict(hand="air"), dict(ticks=10800)])
def test_inactive_states_clear_memory(change):
    mem = PursuitMemory(None)
    mem.remember(state(10797), [.92, 0., 0., 10.], pressed=True)
    assert not mem.observe(None, state(10798, **change)).any()
    assert mem.bearing is None


class SwordEnv(MockSurviveEnv):
    def reset(self):
        super().reset()
        self.hand = "wooden_sword"
        self.inv[self.hand] = 1
        self.animals.clear()
        self.actions = []
        return self._obs()

    def step(self, action):
        self.actions.append(action)
        return super().step(action)


def test_occlusion_never_clicks_and_tracking_expires():
    branch = actor().hunt_branch
    mem = PursuitMemory(branch)
    mem.remember(state(0), [.92, 0, 0, 10], pressed=True)
    rgb = np.zeros((64, 64, 3), np.uint8)
    branch.matches = lambda x: torch.tensor([[.12, 0., 0., 10., .7]])
    assert not mem.observe(rgb, state(3)).any()
    assert mem.bearing is not None
    branch.matches = lambda x: torch.tensor([[.93, 1., 0., 11., .8]])
    assert mem.observe(rgb, state(6))[0] > .9
    assert not mem.observe(rgb, state(22)).any() and mem.bearing is None
    mem.remember(state(23), [.92, 0, 0, 10], pressed=True)
    for tick in (30, 40, 50, 59):
        assert mem.observe(rgb, state(tick)).any()
    assert not mem.observe(rgb, state(60)).any()
    env = SwordEnv(seed=3, action_repeat=1, privileged=False)
    obs = env.reset()
    mem.remember(state(0), [.92, 0, 0, 10], pressed=True)
    branch.matches = lambda x: torch.tensor([[.09, 0., 0., 10., .7]])
    seq = ContactSequence.plan(branch, "attack_chase", state(1), 1, mem)
    assert not any(s(obs).get("attack") for s in seq)
    assert ContactSequence.plan(branch, "eat", state(2), 1, mem) is None


@pytest.mark.parametrize("recovery", [False, True])
def test_same_tracking_in_restricted_agent_and_task(recovery):
    net = actor(recovery)
    b = net.hunt_branch
    b.locate = lambda rgb: torch.tensor([[.95, 0., 0., 11.]])
    b.matches = lambda rgb: torch.tensor([[.96, 1., 1., 11., .88]])
    agent = PolicyAgent(net, deterministic=True)
    env = SwordEnv(seed=9, action_repeat=1, privileged=False)
    view = AgentEnvView(env)
    task = TaskEnv(lambda seed: SwordEnv(seed=seed, action_repeat=1, privileged=False),
                   action_repeat=8, contact_branch=b)
    obs, s = env.reset(), task.reset("survive_day", 9)
    assert task.obs_size == len(s["vec"]) == 77 + int(recovery) and not s["vec"][73:].any()
    original = agent.choose
    for macro, duration in [("attack", 12), ("forward", 8), ("attack_chase", 12)]:
        def choose(raw, current):
            original(raw, current)
            assert np.array_equal(current["pursuit"], s["vec"][73:])
            return macro
        agent.choose = choose
        for _ in range(duration):
            obs, _, _, _ = env.step(agent(obs, view))
        s = task.step(A[macro])[0]
        assert task.mem.ticks == agent.mem.ticks and not agent.queue
    assert [i for i, a in enumerate(env.actions) if a["attack"]] == [0, 20]
    assert len(env.actions) == len(task.base.actions)
    for left, right in zip(env.actions, task.base.actions):
        assert all(np.array_equal(left[k], right[k]) for k in left)
    agent.reset()
    assert agent.pursuit.bearing is None
    assert not task.reset("survive_day", 9)["vec"][-4:].any()
    task.close()
