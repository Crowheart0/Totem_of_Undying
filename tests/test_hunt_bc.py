"""BC policy branches and checkpoint compatibility."""
import pytest
import torch

from mc_rl.macros import MACRO_INDEX, NUM_MACROS
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint


def test_branch_checkpoint_and_mask(tmp_path):
    torch.manual_seed(44)
    model = ActorCritic(73, NUM_MACROS, arch="cnn_v2", coord_conv=True, hunt_branch=True)
    branch = model.hunt_branch
    model.train()
    assert not branch.vision.training
    assert all(not x.requires_grad for x in branch.vision.parameters())
    model.eval()
    obs = dict(pov=torch.randint(256, (3,64,64,3), dtype=torch.uint8),
               mask=torch.ones(3,NUM_MACROS,dtype=torch.bool),vec=torch.zeros(3,73))
    obs["vec"][1:,branch.hand] = 1
    obs["mask"][2,MACRO_INDEX["attack_chase"]] = False
    with torch.no_grad():
        branch.background.fill_(1)
        branch.policy[-1].bias.fill_(1)
        logits, value = model(obs)
        raw = model.pi(model.features(obs))
        assert torch.equal(logits[0], raw[0])
        assert torch.allclose(logits[1],raw[1]+1)
        assert logits[2,MACRO_INDEX["attack_chase"]] < -1e6
        path = str(tmp_path/"test.pt")
        save_checkpoint(path,model)
        restored,_ = load_checkpoint(path,upgrade=True)
        restored.eval()
        seq = {k:v[:,None] for k,v in obs.items()}
        log2,v2,_ = restored.forward_seq(seq)
        assert torch.equal(logits,log2) and torch.equal(value,v2)
    logits,_ = model(obs)
    logits[1].sum().backward()
    assert branch.policy[-1].bias.grad.abs().sum() > 0


def test_other_models_keep_old_config():
    original = ActorCritic(73, NUM_MACROS, arch="cnn_v2")
    assert "hunt_branch" not in original.config()
    with pytest.raises(ValueError):
        ActorCritic(73, NUM_MACROS, arch="cnn_v2", pov_size=128, hunt_branch=True)


def test_h4d_neutral_init_and_recovery_checkpoint(tmp_path):
    from mc_rl.models import RefinedHuntBranch

    torch.manual_seed(391)
    actor = ActorCritic(73, NUM_MACROS, arch="cnn_v2", coord_conv=True, hunt_branch=True).eval()
    vec = torch.zeros(5, 73)
    vec[1:, 35] = 1
    vec[:, 15] = .25
    vec[2, 15] = 0
    vec[3, 67] = 1
    vec[4, 68] = 1
    obs = dict(pov=torch.randint(256, (5,64,64,3), dtype=torch.uint8),
               vec=vec, mask=torch.ones(5, NUM_MACROS, dtype=torch.bool))
    branch = RefinedHuntBranch(NUM_MACROS).eval()
    with torch.no_grad():
        actor.hunt_branch.policy[-1].weight.normal_()
        actor.hunt_branch.background.normal_()
        ref, value = actor(obs)
        branch.load_state_dict(actor.hunt_branch.state_dict(), strict=False)
        actor.hunt_branch = branch
        assert torch.equal(ref, actor(obs)[0])
        feature, local = branch.vision.describe(obs["pov"])
        assert torch.equal(feature, branch.vision.predict(obs["pov"]))
        assert local.shape == (5, 102)
        branch.recovery.weight[2, MACRO_INDEX["forward_jump"]] = 2.
        expected = actor(obs)[0]
        assert (expected != ref).any(1).tolist() == [False, True, False, False, False]
        assert "hunt_refined" in actor.config()
        file = str(tmp_path/"refined.pt")
        save_checkpoint(file, actor)
        saved = load_checkpoint(file, upgrade=True)[0].eval()
        result, new_value, _ = saved.forward_seq({k: a[:, None] for k, a in obs.items()})
        assert torch.equal(result, expected)
        assert torch.equal(new_value, value)
    saved.train()
    assert not saved.hunt_branch.vision.training
    saved(obs)[0].sum().backward()
    assert saved.hunt_branch.appearance[-1].bias.grad.abs().sum() > 0
    assert not saved.hunt_branch.recovery.weight.grad[0].any()
