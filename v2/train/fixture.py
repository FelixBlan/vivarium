"""Petit cerveau au hasard et ses sorties, pour verifier que brain.ts calcule la même chose."""

import json
from pathlib import Path

import torch

from brain import GLOBAL_INPUTS, JOINT_INPUTS, Brain

torch.manual_seed(3)
brain = Brain(16, 4, 2)
with torch.no_grad():
    brain.head.weight *= 20
    brain.head_tempo.weight *= 20
    g, j = torch.randn(1, GLOBAL_INPUTS), torch.randn(1, 7, JOINT_INPUTS)
    # Trois jetons de remplissage en plus : ils ne doivent rien changer.
    wide = torch.cat([j, torch.randn(1, 3, JOINT_INPUTS)], 1)
    out, _ = brain(g, j, torch.tensor([7]))
    masked, _ = brain(g, wide, torch.tensor([7]))
    assert torch.allclose(out[:, :7], masked[:, :7], atol=1e-5) and torch.allclose(out[:, 7], masked[:, 10], atol=1e-5)
data = {"brain": brain.to_json(), "globals": g[0].tolist(), "tokens": j[0].flatten().tolist(), "action": out[0].tolist()}
(Path(__file__).resolve().parents[1] / "test" / "brain.json").write_text(json.dumps(data))
