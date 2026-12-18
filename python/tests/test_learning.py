import json

import numpy as np
import pytest
import torch

from vivarium.league import fit_elo
from vivarium.ppo import Agent, PPOConfig, gae, train
from vivarium.simulator import Simulator, decode, encode
from vivarium.universal import Dataset, UniversalBrain
from vivarium.universal_ppo import FinetuneConfig, finetune, load_brain, log_prob, unpack

OSC = {"amp": 0.4, "phase": 0.0, "off": 0.0, "turn": 0.0}


def quadruped():
    def leg(pos, phase):
        hip, knee = dict(OSC, phase=phase), dict(OSC, phase=phase + 0.25, off=-0.3)
        return {"seg": 0, "pos": pos, "azimuth": 1.2, "mirror": True, "mirrorPhase": 0.5, "links": [
            {"len": 0.3, "rad": 0.06, "pitch": 0, "splay": 0.2, "joint": [hip, dict(OSC, amp=0)]},
            {"len": 0.3, "rad": 0.05, "pitch": 0, "splay": 0, "joint": [knee]}]}
    spine = [{"len": 0.6, "rad": 0.12, "joint": [dict(OSC, amp=0), dict(OSC, amp=0)]}]
    return {"genome": {"freq": 1.5, "spine": spine, "limbs": [leg(0.8, 0), leg(-0.8, 0.5)]}}


@pytest.fixture(scope="module")
def sim():
    with Simulator(2) as s:
        yield s


def test_float_encoding_round_trip():
    x = np.random.default_rng(0).normal(size=100).astype(np.float32)
    assert np.array_equal(decode(encode(x)), x)


def test_gae_matches_direct_sum():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=(1, 6)), rng.normal(size=(1, 7))
    ends = np.zeros((1, 6))
    ends[0, 3] = 1
    nxt = v[:, 1:] * (1 - ends)
    got = gae(r, v[:, :6], nxt, ends, 0.9, 1.0)
    # Avec lambda = 1 : somme actualisée des récompenses moins la valeur.
    assert got[0, 0] == pytest.approx(sum(0.9 ** t * r[0, t] for t in range(4)) - v[0, 0])
    assert got[0, 4] == pytest.approx(r[0, 4] + 0.9 * r[0, 5] + 0.81 * v[0, 6] - v[0, 4])


def test_typescript_and_pytorch_policies_agree(sim):
    """Le simulateur renvoie log-probabilités et actions : PyTorch doit retrouver les mêmes."""
    sizes = sim.call(0, {"cmd": "sizes", "creature": quadruped()})
    agent = Agent(sizes["obs"], sizes["action"])
    torch.nn.init.normal_(agent.policy[-1].weight, std=0.3)
    sim.call(0, {"cmd": "init", "mode": "chase", "creature": quadruped(), "envs": 2, "seed": 3})
    r = sim.call(0, {"cmd": "collect", "policy": agent.to_json(), "logStd": agent.log_std.tolist(), "horizon": 64})
    obs = torch.from_numpy(decode(r["obs"]).copy()).view(-1, sizes["obs"])
    actions = torch.from_numpy(decode(r["actions"]).copy()).view(-1, sizes["action"])
    with torch.no_grad():
        logp = agent.log_prob(agent.policy(agent.normalize(obs)), actions)
    assert np.allclose(logp.numpy(), decode(r["logp"]), atol=1e-3)


def test_policy_json_round_trip():
    a, b = Agent(10, 4), Agent(10, 4)
    b.load_json(json.loads(json.dumps(a.to_json())))
    x = torch.randn(5, 10)
    assert torch.allclose(a.policy(x), b.policy(x))


def test_invalid_reward_is_rejected(sim):
    request = {"cmd": "init", "mode": "chase", "creature": quadruped(), "envs": 1, "seed": 1,
               "reward": {"terms": [{"feature": "os.system", "weight": 1}]}}
    with pytest.raises(RuntimeError, match="mesure inconnue"):
        sim.call(0, request)


def test_training_improves_reward(sim):
    # Sur 4 graines, le gain à 300 000 pas va de 0,14 à 0,19 ; sans mise à jour du réseau, il reste sous 0,05.
    _, curve = train(sim, quadruped(), "chase", PPOConfig(steps=300_000, batch=256), log=lambda *_: None)
    assert np.mean([c["reward"] for c in curve[-8:]]) > np.mean([c["reward"] for c in curve[:8]]) + 0.1


def test_elo_recovers_known_gap():
    elo = fit_elo(np.array([[0, 7600], [2400, 0]]), np.array([[0, 10000], [10000, 0]]))
    assert elo[0] - elo[1] == pytest.approx(200, abs=2)
    assert elo.mean() == pytest.approx(1000)


def test_universal_brain_matches_typescript(sim):
    """Le Transformer TypeScript joue l'expert : PyTorch doit prédire exactement ses actions."""
    torch.manual_seed(0)
    small = quadruped()
    small["genome"]["limbs"].pop()
    brain, data = UniversalBrain(), Dataset(np.float32)
    for body in (quadruped(), small):  # deux tailles de corps dans le même lot
        data.add(sim.call(0, {"cmd": "distill", "creature": body, "expert": brain.to_json(), "student": None,
                              "steps": 40, "seed": 5}))
    globals_, joints, mask, wanted = data.freeze().batch(torch.randperm(80))
    with torch.no_grad():
        got = brain(globals_, joints, mask).clamp(-1, 1)
    real = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
    assert sorted(mask.sum(1).unique().tolist()) == [6, 12]
    assert torch.allclose(got[real], wanted[real], atol=1e-4)


def small_quadruped():
    body = quadruped()
    body["genome"]["limbs"].pop()
    return body


def test_universal_log_probabilities_match_typescript(sim):
    """Collecte multi-corps : PyTorch retrouve les log-probabilités du simulateur, corps mélangés."""
    torch.manual_seed(1)
    brain = UniversalBrain()
    torch.nn.init.normal_(brain.head.weight, std=0.3)
    log_std = torch.tensor([-1.0, -0.5])
    sim.call(0, {"cmd": "bodies", "bodies": [quadruped(), small_quadruped()], "envs": 1, "seed": 4})
    r = sim.call(0, {"cmd": "collectBrain", "brain": brain.to_json(), "logStd": log_std.tolist(), "horizon": 40})
    data = unpack([r], 40)
    globals_, joints, mask = data["inputs"]
    assert sorted(mask.sum(1).unique().tolist()) == [6, 12]
    idx = torch.randperm(80)  # lot mélangé : chaque pas complété au plus grand corps
    with torch.no_grad():
        logp = log_prob(brain, log_std, globals_[idx], joints[idx], mask[idx], data["actions"][idx])
    assert torch.allclose(logp, data["logp"][idx], atol=1e-3)
    assert load_brain(brain.to_json()).to_json() == brain.to_json()


def test_universal_finetune_smoke(sim):
    start = UniversalBrain().to_json()
    states = []
    cfg = FinetuneConfig(steps=2 * 3 * 32, horizon=32, batch=32, epochs=2, warmup=1)
    policy, curve, log_std = finetune(sim, [quadruped(), small_quadruped()], start, cfg, log=lambda *_: None,
                                      save=states.append, save_every=2)
    assert len(curve) == 3 and policy["weights"] != start["weights"] and len(log_std) == 2
    assert all(np.isfinite(c["reward"]) for c in curve) and len(states) == 2
