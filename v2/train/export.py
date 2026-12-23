"""Ecrit le cerveau d'un entrainement en JSON pour le navigateur : py export.py <nom> [sortie]"""

import json
import sys
from pathlib import Path

import torch

from brain import Brain

RUNS = Path(__file__).resolve().parents[1] / "runs"
saved = torch.load(RUNS / f"{sys.argv[1]}.pt")
brain = Brain(**saved["config"])
brain.load_state_dict(saved.get("smooth", saved["brain"]))
out = Path(sys.argv[2]) if len(sys.argv) > 2 else RUNS / f"{sys.argv[1]}.json"
out.write_text(json.dumps({**brain.to_json(), "steps": saved["steps"]}))
print(out, saved["steps"])
