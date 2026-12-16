"""Ligne de commande : ``python -m vivarium <étape>``, dans l'ordre select, chase, sumo, league, universal.

Chaque étape écrit dans ``data/``. ``chase`` ignore les créatures déjà entraînées et ``select`` refuse
d'effacer des politiques existantes, sauf avec ``--force``. ``sumo`` repart des politiques actuelles.
``measure`` refait toutes les mesures de vitesse sans réentraîner.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .league import tournament
from .ppo import PPOConfig, train
from .simulator import DEFAULT_WORKERS, ROOT, Simulator
from .universal import distill

DATA = ROOT / "data"
LIGHT = ["Puce", "Criquet", "Brindille", "Musaraigne"]
MEDIUM = ["Lynx", "Varan", "Comète", "Renard"]
HEAVY = ["Buffle", "Rhino", "Tonnerre", "Mammouth"]


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")


def roster() -> list[dict]:
    return [read(DATA / c["file"]) for c in read(DATA / "index.json")["creatures"]]


def save_creature(creature: dict, **summary):
    write(DATA / "creatures" / f"{creature['id']}.json", creature)
    index = read(DATA / "index.json")
    next(c for c in index["creatures"] if c["id"] == creature["id"]).update(summary)
    write(DATA / "index.json", index, indent=1)


def save_curve(creature_id: str, mode: str, curve: list[dict]):
    path = DATA / "training" / f"{creature_id}.json"
    key = "speed" if mode == "chase" else "winRate"
    rows = [{"steps": c["steps"], "reward": c["reward"], key: c["score"]} for c in curve]
    write(path, {**read(path, {"chase": [], "sumo": []}), mode: rows})


def select(args):
    """Choisit des espèces rapides mais différentes les unes des autres dans l'archive."""
    if (DATA / "index.json").exists() and not args.force and any(any(c["policies"].values()) for c in roster()):
        raise SystemExit("des créatures sont déjà entraînées : --force pour les effacer")
    for old in (DATA / "training").glob("*.json"):
        old.unlink()
    evolution = read(DATA / "evolution.json")
    cells, grid = list(evolution["cells"]), evolution["grid"]
    best = max(c["fitness"] for c in cells)
    chosen = []
    while len(chosen) < args.count and cells:
        def merit(c):
            distance = min((np.hypot((c["x"] - o["x"]) / grid["nx"], (c["y"] - o["y"]) / grid["ny"])
                            for o in chosen), default=1.0)
            return 0.5 * c["fitness"] / best + 2 * min(distance, 0.5)
        pick = max(cells, key=merit)
        cells.remove(pick)
        chosen.append(pick)
    chosen.sort(key=lambda c: c["y"])
    names = {"light": iter(LIGHT), "medium": iter(MEDIUM), "heavy": iter(HEAVY)}
    entries = []
    with Simulator(1) as sim:
        for k, cell in enumerate(chosen, 1):
            genome = cell["genome"]
            size = sim.call(0, {"cmd": "sizes", "creature": {"genome": genome}})
            speed = sim.call(0, {"cmd": "run", "creature": {"genome": genome}})["speed"]
            family = "light" if size["mass"] < 45 else "medium" if size["mass"] < 100 else "heavy"
            name = next(names[family], f"Espèce {k}")
            creature = {"id": f"c{k:02d}", "name": name, "genome": genome, "policies": {"chase": None, "sumo": None}}
            write(DATA / "creatures" / f"{creature['id']}.json", creature)
            entries.append({
                "id": creature["id"], "name": name, "file": f"creatures/{creature['id']}.json",
                "limbs": sum(2 if limb["mirror"] else 1 for limb in genome["limbs"]), "parts": size["parts"],
                "mass": round(size["mass"], 1), "runSpeed": round(speed, 2), "chaseSpeed": None, "elo": None,
            })
            print(f"{creature['id']} {name:12} {entries[-1]['limbs']} membres  {size['mass']:5.0f} kg  {speed:.2f} m/s")
    write(DATA / "index.json", {"creatures": entries}, indent=1)


def evaluate(sim, creature, policy, episodes=64) -> tuple[float, float]:
    """(vitesse moyenne vers la cible, part de chutes) sans bruit d'exploration."""
    per_worker = -(-episodes // len(sim))
    body = {"genome": creature["genome"]}
    sim.call_all(lambda i: {"cmd": "init", "mode": "chase", "creature": body, "envs": 1, "seed": 777_000 + i})
    results = sim.call_all(lambda _: {"cmd": "evaluate", "policy": policy, "episodes": per_worker})
    return (float(np.mean([s for r in results for s in r["scores"]])),
            sum(r["falls"] for r in results) / (per_worker * len(sim)))


def chase(args):
    """PPO : suivre une cible mobile malgré les bousculades."""
    reward = read(args.reward) if args.reward else None
    with Simulator(args.workers) as sim:
        for creature in roster():
            if (args.ids and creature["id"] not in args.ids) or (creature["policies"]["chase"] and not args.force):
                continue
            t = time.time()
            before, falls_before = evaluate(sim, creature, None)
            print(f"{creature['name']} : contrôleur évolué {before:.2f} m/s, {falls_before:.0%} de chutes", flush=True)
            policy, curve = train(sim, creature, "chase", PPOConfig(steps=args.steps, reward=reward),
                                  log=lambda m: print(m, flush=True))
            after, falls = evaluate(sim, creature, policy)
            creature["policies"]["chase"] = policy
            save_creature(creature, chaseSpeed=round(after, 2), chaseSpeedBefore=round(before, 2),
                          falls=round(falls, 3), fallsBefore=round(falls_before, 3))
            save_curve(creature["id"], "chase", curve)
            print(f"{creature['name']} : après PPO {after:.2f} m/s, {falls:.0%} de chutes ({time.time() - t:.0f} s)", flush=True)


def measure(args):
    """Refait les mesures de vitesse et de chutes de toutes les créatures."""
    with Simulator(args.workers) as sim:
        for creature in roster():
            body = {"genome": creature["genome"]}
            run = sim.call(0, {"cmd": "run", "creature": body})["speed"]
            (before, falls_before), (after, falls) = (evaluate(sim, creature, p, args.episodes)
                                                      for p in (None, creature["policies"]["chase"]))
            save_creature(creature, runSpeed=round(run, 2), chaseSpeed=round(after, 2), falls=round(falls, 3),
                          chaseSpeedBefore=round(before, 2), fallsBefore=round(falls_before, 3))
            print(f"{creature['name']:12} {before:.2f} -> {after:.2f} m/s   chutes {falls_before:.0%} -> {falls:.0%}",
                  flush=True)


def body_distance(a: dict, b: dict) -> float:
    """Plus grand écart de forme entre deux corps (m ou rad) ; infini si leurs structures diffèrent."""
    def shape(g):
        return ((len(g["spine"]), *((x["seg"], x["mirror"], len(x["links"])) for x in g["limbs"])),
                [s[k] for s in g["spine"] for k in ("len", "rad")]
                + [v for x in g["limbs"] for v in (x["pos"], x["azimuth"],
                   *(k[n] for k in x["links"] for n in ("len", "rad", "pitch", "splay")))])
    (structure_a, va), (structure_b, vb) = shape(a), shape(b)
    return max(abs(x - y) for x, y in zip(va, vb)) if structure_a == structure_b else float("inf")


def genes(genome) -> set:
    """Valeurs exactes des gènes : deux espèces parentes en partagent beaucoup."""
    if isinstance(genome, dict):
        return set().union(*(genes(v) for v in genome.values()))
    if isinstance(genome, list):
        return set().union(*(genes(v) for v in genome))
    return {genome} if isinstance(genome, float) else set()


def is_related(a: dict, b: dict) -> bool:
    ga, gb = genes(a), genes(b)
    return len(ga & gb) > 0.15 * min(len(ga), len(gb)) or body_distance(a, b) < 0.2


def sumo(args):
    """Auto-apprentissage : chaque créature affronte les versions actuelles et passées des autres."""
    with Simulator(args.workers) as sim:
        creatures = roster()
        strip = lambda c: {"genome": c["genome"], "policies": json.loads(json.dumps(c["policies"]))}
        pool = [(c["id"], strip(c)) for c in creatures]
        history = {c["id"]: [] for c in creatures}
        for generation in range(1, args.generations + 1):
            for creature in creatures:
                opponents = [o for owner, o in pool if owner != creature["id"]][-3 * len(creatures):]
                start = creature["policies"]["sumo"] or creature["policies"]["chase"]
                policy, curve = train(sim, creature, "sumo",
                                      PPOConfig(steps=args.steps, gamma=0.99, seed=generation), opponents, start,
                                      log=lambda _: None)
                creature["policies"]["sumo"] = policy
                done = history[creature["id"]][-1]["steps"] if history[creature["id"]] else 0
                history[creature["id"]] += [{**row, "steps": row["steps"] + done} for row in curve]
                print(f"génération {generation}  {creature['name']:12} victoires {curve[0]['score']:.0%} -> "
                      f"{curve[-1]['score']:.0%}", flush=True)
                save_creature(creature)
                save_curve(creature["id"], "sumo", history[creature["id"]])
            pool += [(c["id"], strip(c)) for c in creatures]


def league(args):
    """Tournoi complet et classement."""
    with Simulator(args.workers) as sim:
        creatures = roster()
        wins, elo = tournament(sim, creatures, args.fights)
    for creature, rating in zip(creatures, elo):
        save_creature(creature, elo=round(float(rating)))
    write(DATA / "league.json", {"ids": [c["id"] for c in creatures], "elo": np.round(elo).tolist(),
                                 "wins": np.round(wins, 3).tolist()})
    for i in np.argsort(-elo):
        print(f"{creatures[i]['name']:12} {elo[i]:5.0f}   {wins[i].sum() / (len(elo) - 1):.0%} de victoires")


def universal(args):
    """Distille tous les experts dans un seul Transformer, et le teste aussi sur des corps inconnus."""
    with Simulator(args.workers) as sim:
        creatures = roster()
        brain, curve = distill(sim, creatures, rounds=args.rounds, log=lambda m: print(m, flush=True))
        weights = brain.to_json()
        known = []
        for creature in creatures:
            speeds = [evaluate(sim, creature, p) for p in (None, creature["policies"]["chase"], weights)]
            known.append({"id": creature["id"], **{f"{k}Speed": round(v, 2) for k, (v, _) in
                                                   zip(("evolved", "expert", "universal"), speeds)},
                          "universalFalls": round(speeds[2][1], 3)})
            print(f"{creature['name']:12} évolué {speeds[0][0]:.2f}   expert {speeds[1][0]:.2f}   "
                  f"universel {speeds[2][0]:.2f} m/s", flush=True)
        # Corps jamais vus : les meilleures espèces de l'archive absentes de l'entraînement.
        # On écarte aussi leurs cousins : l'évolution laisse des copies presque identiques.
        cells = sorted(read(DATA / "evolution.json")["cells"], key=lambda c: -c["fitness"])
        unknown = []
        for cell in [c for c in cells if not any(is_related(c["genome"], o["genome"]) for o in creatures)][:args.unseen]:
            (evolved, evolved_falls), (transferred, falls) = (evaluate(sim, cell, p, 32) for p in (None, weights))
            unknown.append({"cell": cell["cell"], "evolvedSpeed": round(evolved, 2), "universalSpeed": round(transferred, 2),
                            "evolvedFalls": round(evolved_falls, 3), "universalFalls": round(falls, 3)})
        print(f"corps inconnus : évolué {np.mean([u['evolvedSpeed'] for u in unknown]):.2f}   "
              f"universel {np.mean([u['universalSpeed'] for u in unknown]):.2f} m/s")
    write(DATA / "universal.json", {"policy": weights, "curve": curve, "known": known, "unseen": unknown})


def main():
    parser = argparse.ArgumentParser(prog="python -m vivarium", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="processus de simulation")
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("select", help=select.__doc__)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=select)
    p = commands.add_parser("measure", help=measure.__doc__)
    p.add_argument("--episodes", type=int, default=128)
    p.set_defaults(run=measure)
    p = commands.add_parser("chase", help=chase.__doc__)
    p.add_argument("--steps", type=int, default=2_500_000)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--reward", help="fichier JSON de récompense (voir docs/INTERFACE.md)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=chase)
    p = commands.add_parser("sumo", help=sumo.__doc__)
    p.add_argument("--steps", type=int, default=400_000, help="pas par créature et par génération")
    p.add_argument("--generations", type=int, default=3)
    p.set_defaults(run=sumo)
    p = commands.add_parser("league", help=league.__doc__)
    p.add_argument("--fights", type=int, default=40, help="combats par paire")
    p.set_defaults(run=league)
    p = commands.add_parser("universal", help=universal.__doc__)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--unseen", type=int, default=12, help="corps inconnus à tester")
    p.set_defaults(run=universal)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
