"""Évolution guidée par un LLM (dans l'esprit d'« Evolution through Large Models » et d'OPRO).

Au lieu de mutations aléatoires, le LLM lit les meilleures créatures trouvées et leurs scores,
puis propose un nouveau plan de corps : il sert d'opérateur de mutation et de croisement
« intelligent ». La même boucle, avec le même budget, tourne aussi avec les mutations aléatoires
du cœur, pour comparer honnêtement les deux courbes.
"""

from __future__ import annotations

import json
import random
import time

from . import prompts
from .jsonio import ValidationFailed, ask_json
from .morphology import genome_to_plan, plan_to_genome, schema_text
from .providers import LLM
from .sim import SimError, Simulator, round_genome

RUN_REWARD = "function reward(s, prev) {\n  return { avance: s.vx * s.dt, debout: 0.3 * s.upright * s.dt, effort: -0.1 * s.effort * s.dt };\n}"


class LLMEvolution:
    def __init__(self, llm: LLM, sim: Simulator, *, generations: int = 12, elites: int = 5, tune: int = 40,
                 seed: int = 1, log=print):
        self.llm, self.sim = llm, sim
        self.generations, self.elites, self.tune, self.seed = generations, elites, tune, seed
        self.log = log
        self.limits = sim.limits["limits"]
        self.rng = random.Random(seed)

    def fitness(self, genome: dict) -> tuple[float, dict]:
        """Score de course du cœur, après un court réglage de la démarche (corps figé)."""
        if self.tune:
            genome = self.sim.optimize(genome, RUN_REWARD, evaluations=self.tune, seed=self.seed)["genome"]
        return self.sim.evaluate(genome)["fitness"], genome

    def seeds(self, archive_cells: list[dict], n: int) -> list[dict]:
        cells = sorted(archive_cells, key=lambda c: -c["fitness"])[: max(n * 3, n)]
        picked = self.rng.sample(cells, min(n, len(cells)))
        out = []
        for i, c in enumerate(picked):
            plan = genome_to_plan(c["genome"], name=f"ancêtre-{i + 1}")
            genome, _ = plan_to_genome(plan, self.limits)
            f, genome = self.fitness(genome)
            out.append({"plan": genome_to_plan(genome, plan["name"]), "genome": genome, "fitness": f, "origin": "graine"})
        return out

    def ask(self, population: list[dict]) -> dict:
        top = sorted(population, key=lambda e: -e["fitness"])[: self.elites]
        shown = [{"score": round(e["fitness"], 3), "plan": e["plan"]} for e in top]
        messages = [
            {"role": "system", "content": prompts.MUTATOR + schema_text(self.limits)},
            {"role": "user", "content": "Meilleures créatures (score décroissant) :\n```json\n"
             + json.dumps(shown, ensure_ascii=False) + "\n```\nPropose une créature qui fera mieux."},
        ]

        def validate(v):
            if not isinstance(v, dict) or "plan" not in v:
                raise ValidationFailed(['réponds par {"reasoning": ..., "plan": ...}'])
            genome, _ = plan_to_genome(v["plan"], self.limits)
            check = self.sim.check(genome)
            if not check["ok"]:
                raise ValidationFailed(check["errors"])
            return {"reasoning": str(v.get("reasoning", ""))[:300], "plan": v["plan"], "genome": genome}

        out, _ = ask_json(self.llm, messages, validate=validate, task="mutate", temperature=1.0, retries=2)
        return out

    def random_child(self, population: list[dict]) -> dict:
        """Opérateur de référence : les mutations aléatoires du cœur, sur un parent du top."""
        top = sorted(population, key=lambda e: -e["fitness"])[: self.elites]
        parent = self.rng.choice(top)
        child = self.sim.call("mutate", genome=parent["genome"], seed=self.rng.randrange(1 << 30))
        return {"plan": genome_to_plan(child), "genome": child, "reasoning": "mutation aléatoire"}

    def run(self, archive_cells: list[dict], *, compare: bool = True) -> dict:
        started = time.time()
        self.log("· graines tirées de l'archive MAP-Elites")
        start = self.seeds(archive_cells, 4)
        runs = {}
        for label, make in (("llm", self.ask), ("aleatoire", self.random_child)):
            if label == "aleatoire" and not compare:
                continue
            self.log(f"· évolution, opérateur : {label}")
            pop = [dict(e) for e in start]
            curve = [max(e["fitness"] for e in pop)]
            journal = []
            for g in range(self.generations):
                try:
                    child = make(pop)
                    f, genome = self.fitness(child["genome"])
                except (ValidationFailed, SimError) as e:
                    journal.append({"generation": g + 1, "error": str(e)[:200]})
                    curve.append(curve[-1])
                    continue
                entry = {"plan": genome_to_plan(genome, child["plan"].get("name", "")), "genome": genome, "fitness": f,
                         "origin": label, "reasoning": child["reasoning"]}
                pop.append(entry)
                curve.append(max(curve[-1], f))
                journal.append({"generation": g + 1, "fitness": round(f, 3), "reasoning": child["reasoning"]})
                self.log(f"  gén. {g + 1:>2} : {f:6.3f}  (record {curve[-1]:.3f})  {child['reasoning'][:70]}")
            best = max(pop, key=lambda e: e["fitness"])
            runs[label] = {"curve": [round(v, 4) for v in curve], "journal": journal,
                           "best": {"fitness": round(best["fitness"], 4), "plan": best["plan"], "genome": round_genome(best["genome"])}}
        return {"generations": self.generations, "tune": self.tune, "model": self.llm.model, "runs": runs,
                "llm": self.llm.stats.as_dict(), "seconds": round(time.time() - started, 1)}
