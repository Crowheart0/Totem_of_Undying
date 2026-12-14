"""H4E visual feedback. Only standard observations and one macro proposal are needed."""
import numpy as np
import pytest
import torch

from mc_rl.agents import PolicyAgent
from mc_rl.hunt_vision import ContactSequence
from mc_rl.macros import MACRO_INDEX, NUM_MACROS
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
from mc_rl.task_env import TaskEnv
from survive_day.eval import AgentEnvView


def actor():
    return ActorCritic(73, NUM_MACROS, arch="cnn_v2", hunt_branch=True,
                       hunt_refined=True, hunt_centered=True).eval()


def test_h4e_action_scope_and_roundtrip(tmp_path):
    model = actor()
    branch = model.hunt_branch
    vec = torch.zeros(4, 73)
    vec[1:, 35] = 1
    vec[2, 67] = 1
    vec[3, 68] = 1
    obs = dict(vec=vec, pov=torch.randint(256, (4, 64, 64, 3), dtype=torch.uint8),
               mask=torch.ones(4, NUM_MACROS, dtype=torch.bool))
    with torch.no_grad():
        ref, value = model(obs)
        branch.contact_bias[MACRO_INDEX["attack"]] = 1.
        pred, new_value = model(obs)
        assert torch.equal(value, new_value)
        assert (pred != ref).nonzero().tolist() == [[1, MACRO_INDEX["attack"]]]
        xy, span, conf = branch.geometry(*branch.encode(obs["pov"], vec))
        assert torch.allclose(branch.locate(obs["pov"]), torch.cat((conf, xy*10, span.exp()*10), 1))
        filename = str(tmp_path/"centered.pt")
        save_checkpoint(filename, model)
        reloaded = load_checkpoint(filename, upgrade=True)[0].eval()
        assert reloaded.config()["hunt_centered"]
        assert torch.equal(reloaded(obs)[0], pred)
    reloaded.train()
    b = reloaded.hunt_branch
    assert not b.vision.training
    for mod in (b.vision, b.gate, b.appearance, b.refine, b.contact):
        assert not any(p.requires_grad for p in mod.parameters())
    assert any(p.requires_grad for p in b.policy.parameters())


def plan(**kwargs):
    state = dict(hand="wooden_sword", sun=1., ticks=6, air=300, meat=0)
    name, repeat = kwargs.pop("name", "attack"), kwargs.pop("repeat", 1)
    return ContactSequence.plan(None, name, {**state, **kwargs}, repeat)


@pytest.mark.parametrize("override", [
    {"name":"chop"}, {"name":"craft_sword"}, {"name":"forward"}, {"hand":"air"},
    {"sun":.4}, {"ticks":10800}, {"air":291}, {"repeat":8}, {"meat":1},
])
def test_non_contact_macros_and_legacy_repeat(override):
    assert plan(**override) is None


class HeldMock(MockSurviveEnv):
    def reset(self):
        super().reset()
        self.hand = "wooden_sword"
        self.inv[self.hand] = 1
        self.record = []
        return self._obs()

    def step(self, action):
        self.record.append(action)
        return super().step(action)


def test_feedback_same_in_task_and_restricted_agent():
    model = actor()
    branch = model.hunt_branch
    seq = [[.95, 7., -8., 12.], [.95, 0., 0., 12.], [.9, 2., 2., 14.], [.2, 0., 0., 10.]]
    agent = PolicyAgent(model, deterministic=True)
    agent.choose = lambda obs, state: "attack_chase"
    env = HeldMock(action_repeat=1, privileged=False)
    view = AgentEnvView(env)
    obs = env.reset()
    it = iter(seq)
    branch.locate = lambda rgb: torch.tensor([next(it)])
    for _ in range(12):
        obs, _, _, _ = env.step(agent(obs, view))
    assert agent.mem.ticks == 12 and agent.mem.decisions == 1 and not agent.queue
    assert [i for i,a in enumerate(env.record) if a["attack"]] == [3]
    assert env.record[0]["camera"][0] < 0 < env.record[0]["camera"][1]
    assert not np.any(env.record[2]["camera"])
    assert not env.record[3]["forward"]
    it = iter(seq)
    task = TaskEnv(lambda seed: HeldMock(seed, action_repeat=1, privileged=False),
                   action_repeat=8, contact_branch=branch)
    task.reset("hunt", 0)
    task.step(MACRO_INDEX["attack_chase"])
    assert task.mem.ticks == 12 and task.mem.decisions == 1
    assert len(task.base.record) == len(env.record)
    for a,b in zip(task.base.record, env.record):
        for key in a:
            assert np.array_equal(a[key], b[key])
    task.step(MACRO_INDEX["turn_left"])
    assert task.mem.ticks == 20 and task.mem.decisions == 2
    assert np.isclose(sum(a["camera"][1] for a in task.base.record[12:]), -15)
    task.close()
    # The first action in another environment is independent of a previous unfinished queue.
    it = iter(seq)
    agent(obs, view)
    assert len(agent.queue) == 11
    it = iter([seq[1]])
    press = agent(env.reset(), AgentEnvView(env))
    assert press["attack"] and agent.mem.decisions == 1


def test_no_blind_click_after_loss_or_persistent_error():
    seq = ContactSequence(None, True)
    assert not seq.update(.9, 0, 0, 6) and seq.motion["forward"]
    assert not seq.update(.95, 0, -8, 12) and seq.motion["camera"][0] < 0
    assert not seq.update(.1, 0, 0, 12) and "camera" not in seq.motion
    assert not seq.update(.9, 0, -10, 20)
    assert not seq.clicked
