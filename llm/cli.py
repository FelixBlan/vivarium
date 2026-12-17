"""Ligne de commande de la couche LLM. Depuis la racine du dépôt :

  python -m llm doctor                                 vérifie Node, le moteur et le fournisseur LLM
  python -m llm design "un scarabée trapu qui pousse fort"
  python -m llm eureka "sauter le plus haut possible" --creature llm/out/creatures/xxx.json
  python -m llm evolve --generations 12                évolution guidée par LLM vs mutations aléatoires
  python -m llm curriculum --creature llm/out/creatures/xxx.json
  python -m llm vision --axis "rampe:galope" --axis "trapu:élancé"
  python -m llm serve                                  API HTTP pour web/ (port 8765)

Ajoute --provider mock pour tout faire hors ligne.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import OUT_DIR, ROOT, Settings
from .providers import make_llm
from .sim import Simulator, load_json


def _llm(args):
    s = Settings.from_env(provider=args.provider, model=args.model)
    return make_llm(s)


def _creature(path: str | None, sim: Simulator) -> dict:
    """Charge une créature : fichier JSON (créature, ou rapport Eureka), sinon la meilleure de l'archive."""
    if path:
        data = load_json(path)
        return data.get("creature", data) if "genome" not in data else data
    archive = ROOT / "data" / "evolution.json"
    if archive.is_file():
        cells = load_json(archive)["cells"]
        ranked = sorted(cells, key=lambda c: -c["fitness"])
        for c in ranked[:20]:  # la première qui tient encore avec la physique actuelle
            if sim.evaluate(c["genome"])["fitness"] > 0:
                return {"name": f"Espèce {c['cell']}", "genome": c["genome"]}
        return {"name": f"Espèce {ranked[0]['cell']}", "genome": ranked[0]["genome"]}
    raise SystemExit("aucune créature : passe --creature ou lance d'abord `npm run evolve`")


def cmd_doctor(args):
    s = Settings.from_env(provider=args.provider, model=args.model)
    print(f"Fournisseur : {s.describe()}")
    with Simulator() as sim:
        print(f"Moteur : OK ({len(sim.limits['limits'])} bornes lues dans le cœur)")
    llm = make_llm(s)
    c = llm.chat([{"role": "user", "content": "Réponds juste : prêt"}], task="ping", max_tokens=400)
    print(f"LLM : « {c.text.strip()[:60]} » en {c.latency:.2f} s")


def cmd_design(args):
    from .designer import design, save_creature
    llm = _llm(args)
    with Simulator() as sim:
        for i, prompt in enumerate(args.prompt):
            creature = design(prompt, llm, sim, tune=args.tune, seed=args.seed + i)
            path = save_creature(creature, Path(args.out) if args.out else None)
            print(f"→ {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    print(f"Appels LLM : {json.dumps(llm.stats.as_dict(), ensure_ascii=False)}")


def cmd_eureka(args):
    from .eureka import Eureka, save_report
    llm = _llm(args)
    with Simulator() as sim:
        creature = _creature(args.creature, sim)
        opponent = None
        if args.mode == "sumo":
            opponent = _creature(args.opponent, sim) if args.opponent else creature
        e = Eureka(llm, sim, objective=args.objective, genome=creature["genome"], mode=args.mode, iterations=args.iterations,
                   samples=args.samples, evaluations=args.evaluations, seconds=args.seconds, seed=args.seed,
                   morphology=args.morphology, opponent=opponent,
                   baseline=Path(args.baseline).read_text(encoding="utf-8") if args.baseline else None,
                   judge=Path(args.judge).read_text(encoding="utf-8") if args.judge else None,
                   seeds=[int(x) for x in args.seeds.split(",")])
        report = e.run()
    out = save_report(report, Path(args.out) if args.out else None)
    best = report["best"]
    comp = report["comparison"]
    for name in ("baseline", "llm"):
        c = comp.get(name)
        if c:
            j = c["humanJudge"] or c["llmJudge"]
            print(f"{'référence humaine' if name == 'baseline' else 'récompense du LLM':>18} : score {j['mean']:.3f} ± {j['std']:.3f} "
                  f"sur {j['n']} graines" if j else f"{name} : aucun score valide")
    print(f"→ {out}")


def cmd_evolve(args):
    from .llm_evolution import LLMEvolution
    llm = _llm(args)
    archive = ROOT / "data" / "evolution.json"
    if not archive.is_file():
        raise SystemExit("data/evolution.json manquant : lance d'abord `npm run evolve`")
    with Simulator() as sim:
        result = LLMEvolution(llm, sim, generations=args.generations, tune=args.tune, seed=args.seed).run(
            load_json(archive)["cells"], compare=not args.no_compare)
    out = Path(args.out) if args.out else OUT_DIR / "llm-evolution.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, r in result["runs"].items():
        print(f"{label:>10} : record {r['best']['fitness']:.3f} m/s")
    print(f"→ {out}")


def cmd_curriculum(args):
    from .curriculum import Curriculum, save_curriculum
    llm = _llm(args)
    judge = make_llm(Settings.from_env(provider=args.provider, model=args.judge_model)) if args.judge_model else None
    with Simulator() as sim:
        creature = _creature(args.creature, sim)
        result = Curriculum(llm, sim, genome=creature["genome"], creature_name=creature.get("name", ""), tasks=args.tasks,
                            evaluations=args.evaluations, seed=args.seed, judge=judge).run()
    out = save_curriculum(result, Path(args.out) if args.out else None)
    print(f"{result['learned']} tâches apprises sur {len(result['archive'])} → {out}")


def cmd_vision(args):
    from .vision_elites import VisionElites, save_vision
    llm = _llm(args)
    axes, metric_axes = [], {}
    for i, spec in enumerate(args.axis):
        parts = spec.split(":")
        if parts[0] == "metric":  # metric:mesure:min:max:pôle gauche:pôle droit
            if len(parts) != 6:
                raise SystemExit('axe mesuré : "metric:airborneFrac:0:0.4:au sol:en l\'air"')
            metric_axes[i] = (parts[1], float(parts[2]), float(parts[3]))
            axes.append((parts[4], parts[5]))
        elif len(parts) == 2:
            axes.append((parts[0], parts[1]))
        else:
            raise SystemExit('un axe jugé à l\'œil s\'écrit "pôle gauche:pôle droit"')
    archive = ROOT / "data" / "evolution.json"
    cells = load_json(archive)["cells"] if archive.is_file() else []
    if args.seed_pick == "best":
        cells = sorted(cells, key=lambda c: -c["fitness"])[: args.seeds]
    else:  # espèces réparties sur toute la grille du cœur (membres x masse) : départ plus varié
        cells = sorted([c for c in cells if c["fitness"] > 0], key=lambda c: c["cell"])
        step = max(1, len(cells) // max(1, args.seeds))
        cells = cells[::step][: args.seeds]
    seeds = [c["genome"] for c in cells]
    for p in args.creature or []:
        seeds.append(load_json(p)["genome"])
    with Simulator() as sim:
        ve = VisionElites(llm, sim, axes=axes, bins=args.bins, batch=args.batch, seed=args.seed,
                          ratings=args.ratings, design_every=args.design_every, metric_axes=metric_axes)
        result = ve.run(seeds, generations=args.generations)
        out = save_vision(result, sim, Path(args.out) if args.out else None)
    print(f"{len(result['cells'])} cases remplies → {out}")


def cmd_serve(args):
    from .server import serve
    serve(args.host, args.port, provider=args.provider, model=args.model)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents dans la console Windows
    p = argparse.ArgumentParser(prog="python -m llm", description="Couche LLM des créatures virtuelles")
    p.add_argument("--provider", help="mock | gemini | groq | openrouter | mistral | openai | lmstudio | ollama")
    p.add_argument("--model")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="vérifie l'installation").set_defaults(fn=cmd_doctor)

    d = sub.add_parser("design", help="texte -> créature")
    d.add_argument("prompt", nargs="+")
    d.add_argument("--tune", type=int, default=150, help="essais de réglage de la démarche (0 = aucun)")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out")
    d.set_defaults(fn=cmd_design)

    e = sub.add_parser("eureka", help="récompenses écrites et améliorées par le LLM")
    e.add_argument("objective")
    e.add_argument("--creature")
    e.add_argument("--opponent")
    e.add_argument("--mode", default="run", choices=["run", "chase", "sumo"])
    e.add_argument("--iterations", type=int, default=3)
    e.add_argument("--samples", type=int, default=3)
    e.add_argument("--evaluations", type=int, default=150)
    e.add_argument("--seconds", type=float, default=8)
    e.add_argument("--morphology", default="fixed", choices=["fixed", "free"])
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--seeds", default="1,2,3", help="graines d'optimisation pour la comparaison finale")
    e.add_argument("--baseline", help="récompense écrite à la main (fichier JS), ex. llm/baselines/saut_recompense.js")
    e.add_argument("--judge", help="juge humain fixe (fichier JS), ex. llm/baselines/saut_juge.js")
    e.add_argument("--out")
    e.set_defaults(fn=cmd_eureka)

    v = sub.add_parser("evolve", help="évolution guidée par le LLM")
    v.add_argument("--generations", type=int, default=12)
    v.add_argument("--tune", type=int, default=40)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--no-compare", action="store_true")
    v.add_argument("--out")
    v.set_defaults(fn=cmd_evolve)

    u = sub.add_parser("curriculum", help="curriculum ouvert : le LLM invente les tâches (OMNI-EPIC)")
    u.add_argument("--creature")
    u.add_argument("--tasks", type=int, default=6)
    u.add_argument("--evaluations", type=int, default=150)
    u.add_argument("--judge-model", help="modèle (plus léger) pour le juge d'intérêt")
    u.add_argument("--seed", type=int, default=1)
    u.add_argument("--out")
    u.set_defaults(fn=cmd_curriculum)

    w = sub.add_parser("vision", help="MAP-Elites à axes en langage naturel, notés par un modèle de vision")
    w.add_argument("--axis", action="append", default=None, help='"rampe:galope" (2 fois pour une grille)')
    w.add_argument("--bins", type=int, default=3)
    w.add_argument("--ratings", type=int, default=2, help="notations moyennées par créature")
    w.add_argument("--design-every", type=int, default=0, help="toutes les N générations, le LLM dessine une créature pour une case vide")
    w.add_argument("--seed-pick", default="diverse", choices=["diverse", "best"])
    w.add_argument("--batch", type=int, default=4)
    w.add_argument("--seeds", type=int, default=8, help="graines tirées de data/evolution.json")
    w.add_argument("--creature", action="append", help="créature à ajouter aux graines")
    w.add_argument("--generations", type=int, default=10)
    w.add_argument("--seed", type=int, default=1)
    w.add_argument("--out")
    w.set_defaults(fn=cmd_vision)

    s = sub.add_parser("serve", help="API HTTP pour l'arène web")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    if getattr(args, "cmd", "") == "vision" and not args.axis:
        args.axis = ["rampe au sol:galope en bondissant", "trapu et bas:élancé et haut"]
    args.fn(args)
