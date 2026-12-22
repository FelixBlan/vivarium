"""Exporte les corps réservés de l'ancienne version au format de v2/sim/body.ts.

    py v2/train/old_bodies.py

Ecrit v2/data/validation.json (16 corps) et v2/data/test.json (36 corps, à ne mesurer qu'une fois, à la fin).
Seule la géométrie est gardée : freq, mirrorPhase et joint décrivent la démarche, pas le corps.
Le décalage de posture des anciens oscillateurs (`off`) est donc ignoré : pose de repos = géométrie.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from vivarium.__main__ import RUNS, TEST_SEED, VALIDATION_SEED, test_bodies, validation_bodies  # noqa: E402

OUT = ROOT / "v2" / "data"
MAX_DOFS = MAX_PARTS = 24  # comme dans v2/sim/body.ts


def convert(name, genome):
    return {
        "name": name,
        "spine": [{k: s[k] for k in ("len", "rad")} for s in genome["spine"]],
        "limbs": [{**{k: l[k] for k in ("seg", "pos", "azimuth", "mirror")},
                   "links": [{k: x[k] for k in ("len", "rad", "pitch", "splay")} for x in l["links"]]}
                  for l in genome["limbs"]],
    }


def size(body):
    """(articulations, pièces), le même compte que countDofs et countParts."""
    sides = [(len(l["links"]), 2 if l["mirror"] else 1) for l in body["limbs"]]
    spine = len(body["spine"])
    return 2 * (spine - 1) + sum((n + 1) * k for n, k in sides), spine + sum(n * k for n, k in sides)


def export(file, lots):
    bodies = [convert(f"{lot}-{c['cell']:02d}", c["genome"]) for lot, cells in lots.items() for c in cells]
    (OUT / file).write_text(json.dumps(bodies, indent=1), encoding="utf-8")
    sizes = {b["name"]: size(b) for b in bodies}
    # Un corps trop grand reste dans le fichier : il est signalé, jamais retiré en silence.
    large = {n: s for n, s in sizes.items() if s[0] > MAX_DOFS or s[1] > MAX_PARTS}
    print(f"{file} : {len(bodies)} corps, au plus {max(s[0] for s in sizes.values())} articulations "
          f"et {max(s[1] for s in sizes.values())} pièces, hors limites : {len(large)} {large or ''}")


if __name__ == "__main__":
    for seed in (VALIDATION_SEED, TEST_SEED):  # sinon lineage() relancerait une évolution
        if not (RUNS / f"evolution-{seed}.json").exists():
            sys.exit(f"runs/evolution-{seed}.json manque")
    OUT.mkdir(exist_ok=True)
    export("validation.json", {"validation": validation_bodies()})
    export("test.json", test_bodies())
