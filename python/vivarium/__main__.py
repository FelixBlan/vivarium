"""Ligne de commande : ``python -m vivarium <étape>``, dans l'ordre select, chase, sumo, league,
teachers, universal, finetune.

Chaque étape écrit dans ``data/``. ``chase`` ignore les créatures déjà entraînées et ``select`` refuse
d'effacer des politiques existantes, sauf avec ``--force``. ``sumo`` repart des politiques actuelles.
``measure`` refait toutes les mesures de vitesse sans réentraîner.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .league import tournament
from .ppo import PPOConfig, train
from .simulator import DEFAULT_WORKERS, ROOT, Simulator
from .universal import distill
from .universal_ppo import FinetuneConfig, finetune

DATA, RUNS = ROOT / "data", ROOT / "runs"  # runs/ : calculs intermédiaires, hors du dépôt
# Évolutions indépendantes : professeurs, réglages, mesure finale.
TRAIN_SEEDS, VALIDATION_SEED, TEST_SEED = (101, 102, 103, 104, 105, 106), 201, 301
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


def pick_diverse(evolution: dict, count: int, cells: list[dict] | None = None) -> list[dict]:
    """Espèces rapides mais éloignées les unes des autres dans la grille."""
    grid, best = evolution["grid"], max(c["fitness"] for c in evolution["cells"])
    cells, chosen = list(evolution["cells"] if cells is None else cells), []

    def merit(c):
        distance = min((np.hypot((c["x"] - o["x"]) / grid["nx"], (c["y"] - o["y"]) / grid["ny"])
                        for o in chosen), default=1.0)
        return 0.5 * c["fitness"] / best + 2 * min(distance, 0.5)

    while len(chosen) < count and cells:
        pick = max(cells, key=merit)
        cells.remove(pick)
        chosen.append(pick)
    return chosen


def select(args):
    """Choisit des espèces rapides mais différentes les unes des autres dans l'archive."""
    if (DATA / "index.json").exists() and not args.force and any(any(c["policies"].values()) for c in roster()):
        raise SystemExit("des créatures sont déjà entraînées : --force pour les effacer")
    for old in (DATA / "training").glob("*.json"):
        old.unlink()
    evolution = read(DATA / "evolution.json")
    chosen = pick_diverse(evolution, args.count)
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


def lineage(seed: int) -> dict:
    """Archive d'une évolution indépendante, calculée au premier appel (environ 2 minutes)."""
    path = RUNS / f"evolution-{seed}.json"
    if not path.exists():
        RUNS.mkdir(exist_ok=True)
        subprocess.run(["node", "src/train/evolve.ts", "--evaluations", "40000", "--seed", str(seed),
                        "--out", str(path) + ".partial"], cwd=ROOT, check=True)
        Path(str(path) + ".partial").replace(path)  # une évolution interrompue ne passe pas pour terminée
    return read(path)


def test_bodies() -> dict[str, list[dict]]:
    """Corps réservés à la mesure finale. Aucun corps d'entraînement ne doit leur ressembler.

    ``archive`` : espèces de l'archive principale sans parenté avec les 8 créatures.
    ``lineage`` : espèces d'une évolution indépendante, dont rien n'a servi ailleurs.
    """
    creatures = roster()
    cells = sorted(read(DATA / "evolution.json")["cells"], key=lambda c: -c["fitness"])
    archive = [c for c in cells if not any(is_related(c["genome"], o["genome"]) for o in creatures)][:12]
    return {"archive": archive, "lineage": pick_diverse(lineage(TEST_SEED), 24)}


def training_bodies(per_lineage: int) -> list[dict]:
    """Corps variés issus de plusieurs évolutions, sans parenté avec ceux de test ni de validation."""
    reserved = [c["genome"] for cells in test_bodies().values() for c in cells]
    reserved += [c["genome"] for c in validation_bodies()]
    bodies = []
    for seed in (None, *TRAIN_SEEDS):
        evolution = lineage(seed) if seed else read(DATA / "evolution.json")
        free = [c for c in evolution["cells"]
                if c["fitness"] > 0.5 and not any(is_related(c["genome"], g) for g in reserved)]
        bodies += [{"id": f"s{seed or 1}-{c['cell']:02d}", "genome": c["genome"]}
                   for c in pick_diverse(evolution, per_lineage, free)]
    return bodies


def validation_bodies() -> list[dict]:
    """Corps servant à comparer les réglages, pour ne jamais choisir sur les corps de test."""
    return pick_diverse(lineage(VALIDATION_SEED), 16)


def teachers(args):
    """Entraîne un expert PPO par corps varié ; ils serviront de professeurs au cerveau universel."""
    bodies = training_bodies(args.per_lineage)
    with Simulator(args.workers) as sim:
        for k, body in enumerate(bodies, 1):
            path = RUNS / "teachers" / f"{body['id']}.json"
            if path.exists():
                continue
            t = time.time()
            before, _ = evaluate(sim, body, None, 32)
            policy, _ = train(sim, body, "chase", PPOConfig(steps=args.steps), log=lambda _: None)
            after, falls = evaluate(sim, body, policy, 32)
            write(path, {**body, "policies": {"chase": policy}, "evolvedSpeed": round(before, 3),
                         "expertSpeed": round(after, 3), "expertFalls": round(falls, 3)})
            print(f"{k}/{len(bodies)} {body['id']:8} {before:.2f} -> {after:.2f} m/s   chutes {falls:.0%}   "
                  f"{time.time() - t:.0f} s", flush=True)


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


def professors() -> list[dict]:
    """Les 8 créatures et les experts de ``teachers`` qui ont vraiment appris à suivre leur cible."""
    creatures = roster()
    taught = [read(path) for path in sorted((RUNS / "teachers").glob("*.json"))]
    return creatures + [t for t in taught if t["expertSpeed"] > 0.5 and t["expertFalls"] < 0.5
                        and all(t["genome"] != c["genome"] for c in creatures)]


def transfer(sim, bodies: list[dict], brain: dict, episodes=32) -> list[dict]:
    """Compare, corps par corps, la démarche évoluée et le cerveau universel."""
    rows = []
    for body in bodies:
        (evolved, evolved_falls), (speed, falls) = (evaluate(sim, body, p, episodes) for p in (None, brain))
        rows.append({"cell": body["cell"], "evolvedSpeed": round(evolved, 2), "universalSpeed": round(speed, 2),
                     "evolvedFalls": round(evolved_falls, 3), "universalFalls": round(falls, 3)})
    return rows


def summary(rows: list[dict]) -> str:
    mean = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k != "cell"}
    better = sum(r["universalSpeed"] > r["evolvedSpeed"] for r in rows)
    return (f"évolué {mean['evolvedSpeed']:.2f} m/s ({mean['evolvedFalls']:.0%} de chutes)   universel "
            f"{mean['universalSpeed']:.2f} m/s ({mean['universalFalls']:.0%})   meilleur sur {better}/{len(rows)} corps")


def universal(args):
    """Distille les experts dans un seul Transformer, puis le mesure sur des corps de validation.

    Les réglages se comparent sur la validation. ``--final`` ajoute la mesure sur les corps de test et
    écrit ``data/universal.json`` : à lancer une seule fois, quand tout est choisi.
    """
    say = lambda m: print(m, flush=True)
    path = RUNS / f"universal-{args.name}.json"
    with Simulator(args.workers) as sim:
        result = read(path)
        if not result:
            bodies = professors()
            say(f"{len(bodies)} professeurs")
            brain, curve = distill(sim, bodies, args.rounds, args.steps, args.epochs, dim=args.dim,
                                   layers=args.layers, variety=args.variety, log=say)
            result = {"policy": brain.to_json(), "curve": curve, "professors": len(bodies)}
            write(path, result)
        if "validation" not in result:
            result["validation"] = transfer(sim, validation_bodies(), result["policy"])
            write(path, result)
        say(f"validation : {summary(result['validation'])}")
        if not args.final:
            return
        known = []
        for creature in roster():
            speeds = [evaluate(sim, creature, p) for p in (None, creature["policies"]["chase"], result["policy"])]
            known.append({"id": creature["id"], **{f"{k}Speed": round(v, 2) for k, (v, _) in
                                                   zip(("evolved", "expert", "universal"), speeds)},
                          "universalFalls": round(speeds[2][1], 3)})
            say(f"{creature['name']:12} évolué {speeds[0][0]:.2f}   expert {speeds[1][0]:.2f}   "
                f"universel {speeds[2][0]:.2f} m/s")
        tests = {name: transfer(sim, bodies, result["policy"]) for name, bodies in test_bodies().items()}
        for name, rows in tests.items():
            say(f"test {name} : {summary(rows)}")
    write(DATA / "universal.json", {"policy": result["policy"], "curve": result["curve"],
                                    "professors": result.get("professors", len(roster())), "known": known,
                                    "unseen": tests["archive"], "unseenLineage": tests["lineage"]})


def finetune_stage(args):
    """Affine un cerveau distillé par PPO sur tous les professeurs à la fois, puis le mesure en validation.

    Écrit ``runs/universal-<name>.json``, que ``universal --name <name> --final`` sait reprendre. Un point
    de reprise (``.partial.json``) permet de relancer la même commande après une interruption.
    """
    say = lambda m: print(m, flush=True)
    path, partial = RUNS / f"universal-{args.name}.json", RUNS / f"universal-{args.name}.partial.json"
    start = read(RUNS / f"universal-{args.start}.json")
    if not start:
        raise SystemExit(f"cerveau de départ introuvable : runs/universal-{args.start}.json")
    with Simulator(args.workers) as sim:
        result = read(path)
        if not result:
            bodies = professors()
            resume = read(partial)
            say(f"{len(bodies)} corps, départ {args.start}" + (f", reprise à {resume['steps'] / 1e6:.2f} M pas"
                                                               if resume else ""))
            if "validation" in start:
                say(f"validation du départ : {summary(start['validation'])}")
            cfg = FinetuneConfig(steps=args.steps, horizon=args.horizon, envs=args.envs, lr=args.lr, seed=args.seed)
            policy, curve, log_std = finetune(sim, bodies, start["policy"], cfg, log=say, resume=resume,
                                              save=lambda state: write(partial, state))
            result = {"policy": policy, "curve": curve, "logStd": log_std, "start": args.start,
                      "professors": len(bodies), "config": dict(vars(cfg))}
            write(path, result)
            partial.unlink(missing_ok=True)
        if "validation" not in result:
            result["validation"] = transfer(sim, validation_bodies(), result["policy"])
            write(path, result)
        say(f"validation : {summary(result['validation'])}")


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
    p = commands.add_parser("teachers", help=teachers.__doc__)
    p.add_argument("--per-lineage", type=int, default=10, help="corps retenus par évolution")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.set_defaults(run=teachers)
    p = commands.add_parser("universal", help=universal.__doc__)
    p.add_argument("--name", default="essai", help="nom de l'essai, gardé dans runs/")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--steps", type=int, default=1000, help="exemples par corps et par tour")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--variety", type=float, default=0.0, help="variation des proportions, par exemple 0.1")
    p.add_argument("--final", action="store_true", help="mesure aussi sur les corps de test")
    p.set_defaults(run=universal)
    p = commands.add_parser("finetune", help=finetune_stage.__doc__)
    p.add_argument("--start", default="a64", help="cerveau distillé de départ (runs/universal-<start>.json)")
    p.add_argument("--name", default="ppo", help="nom de l'essai, gardé dans runs/")
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--envs", type=int, default=1, help="environnements par corps")
    p.add_argument("--lr", type=float, default=3e-5, help="pas initial de la politique, adapté ensuite selon la KL")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(run=finetune_stage)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
