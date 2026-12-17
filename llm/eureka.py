"""Récompenses écrites par un LLM, améliorées par réflexion (dans l'esprit d'Eureka, 2023).

Boucle :
  0. le LLM écrit une fois pour toutes un score de réussite `score(m)` de l'objectif (le juge) ;
  1. il propose plusieurs fonctions de récompense `reward(s, prev)` en JavaScript ;
  2. chacune est compilée dans un bac à sable, puis la démarche est optimisée sous cette récompense ;
  3. le juge note chaque comportement obtenu ; la meilleure récompense est gardée ;
  4. le LLM reçoit l'évolution de chaque composante pendant l'optimisation et les mesures
     finales (« reward reflection »), analyse les échecs et réécrit la récompense ; on recommence.
Une récompense écrite à la main sert de référence pour mesurer l'apport du LLM.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import prompts
from .config import OUT_DIR
from .designer import GAIT_REWARD, slugify
from .jsonio import extract_code
from .morphology import describe_genome
from .providers import LLM
from .sim import SimError, Simulator, round_genome


def _metrics_short(m: dict) -> dict:
    keys = ["distanceX", "distanceZ", "meanSpeed", "maxHeight", "restHeight", "jumpHeight", "meanHeight", "fallenFrac", "airborneFrac", "meanEffort", "totalTurn", "broken"]
    return {k: (round(m[k], 3) if isinstance(m.get(k), float) else m.get(k)) for k in keys}


def _clean(v):
    """-inf (échec) -> None, pour un JSON valide."""
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def reflection_table(history: list[dict]) -> str:
    names = sorted({n for h in history for n in h["components"]})
    head = "| essais | " + " | ".join(names) + " | vitesse X | gain de hauteur | sur le dos |"
    rows = [head, "|" + "---|" * (len(names) + 4)]
    for h in history:
        comp = [f"{h['components'][n]['sum']:.2f}" if n in h["components"] else "-" for n in names]
        m = h["metrics"]
        rows.append(f"| {h['evaluations']} | " + " | ".join(comp)
                    + f" | {m.get('meanSpeed') or 0:.2f} | {m.get('jumpHeight') or 0:.2f} | {m.get('fallenFrac') or 0:.2f} |")
    return "\n".join(rows)


class Eureka:
    def __init__(self, llm: LLM, sim: Simulator, *, objective: str, genome: dict, mode: str = "run",
                 iterations: int = 3, samples: int = 3, evaluations: int = 150, seconds: float = 8,
                 seed: int = 1, morphology: str = "fixed", opponent: dict | None = None,
                 baseline: str | None = None, judge: str | None = None, seeds: list[int] | None = None, log=print):
        self.llm, self.sim = llm, sim
        self.objective, self.genome, self.mode = objective, genome, mode
        self.iterations, self.samples, self.evaluations = iterations, samples, evaluations
        self.seconds, self.seed, self.morphology, self.opponent = seconds, seed, morphology, opponent
        self.log = log
        # Référence écrite à la main pour le même objectif, et juge humain fixe (facultatifs).
        # Avec un juge humain, c'est lui qui choisit la meilleure récompense (comme dans Eureka) :
        # le juge écrit par le LLM est seulement rapporté, il ne peut pas se noter lui-même.
        self.baseline_code = baseline or GAIT_REWARD[mode]
        self.human_judge = judge
        self.seeds = seeds or [1, 2, 3]
        self.metric_code = ""
        self.candidates: list[dict] = []
        self.best: dict | None = None

    # Juge ---------------------------------------------------------------------------

    def write_metric(self) -> str:
        msg = [{"role": "user", "content": prompts.METRIC.format(objective=self.objective, mode=self.mode)}]
        for attempt in range(3):
            code = extract_code(self.llm.chat(msg, task="metric", temperature=0.2).text)
            try:
                self.sim.call("score", code=code, metrics=[{"seconds": 8, "distanceX": 1, "distanceZ": 0, "distance": 1, "meanSpeed": 0.1,
                                                            "maxHeight": 0.5, "restHeight": 0.4, "jumpHeight": 0.1, "meanHeight": 0.3, "fallenFrac": 0, "airborneFrac": 0.1,
                                                            "meanEffort": 0.3, "totalTurn": 0, "broken": False, "mass": 30, "parts": 6}])
                self.metric_code = code
                return code
            except SimError as e:
                msg += [{"role": "assistant", "content": code}, {"role": "user", "content": f"Erreur : {e}. Corrige."}]
        raise RuntimeError("le LLM n'a pas su écrire de score valide")

    def score(self, metrics: dict, code: str | None = None) -> float:
        if metrics.get("broken"):
            return float("-inf")
        v = self.sim.call("score", code=code or self.selection_code, metrics=[metrics])[0]
        return float("-inf") if v is None else float(v)

    @property
    def selection_code(self) -> str:
        return self.human_judge or self.metric_code

    # Entraînement d'une récompense ----------------------------------------------------

    def train(self, code: str) -> dict:
        res = self.sim.optimize(self.genome, code, evaluations=self.evaluations, mode=self.mode, seconds=self.seconds,
                                seed=self.seed, morphology=self.morphology, opponent=self.opponent)
        # Note finale sur une autre graine : on vérifie que le comportement tient hors entraînement.
        check = self.sim.rollout(res["genome"], code, mode=self.mode, seconds=self.seconds, seed=self.seed + 1000, opponent=self.opponent)
        res["score"] = self.score(check["metrics"])
        res["llmJudge"] = self.score(check["metrics"], self.metric_code)
        res["humanJudge"] = self.score(check["metrics"], self.human_judge) if self.human_judge else None
        res["checkMetrics"] = check["metrics"]
        return res

    def replicate(self, code: str) -> dict:
        """Réentraîne avec plusieurs graines d'optimisation : moyenne et écart des scores et mesures."""
        runs = []
        for seed in self.seeds:
            saved, self.seed = self.seed, seed
            try:
                r = self.train(code)
            finally:
                self.seed = saved
            runs.append({"seed": seed, "llmJudge": r["llmJudge"], "humanJudge": r["humanJudge"], "metrics": _metrics_short(r["checkMetrics"])})

        def stat(values):
            v = [x for x in values if x is not None and x != float("-inf")]
            if not v:
                return None
            m = sum(v) / len(v)
            return {"mean": round(m, 4), "std": round((sum((x - m) ** 2 for x in v) / len(v)) ** 0.5, 4), "n": len(v)}

        keys = ["jumpHeight", "maxHeight", "airborneFrac", "fallenFrac", "meanSpeed"]
        return {"runs": runs, "llmJudge": stat([r["llmJudge"] for r in runs]), "humanJudge": stat([r["humanJudge"] for r in runs]),
                "metrics": {k: stat([r["metrics"].get(k) for r in runs]) for k in keys}}

    def propose(self, messages: list[dict], label: str) -> dict:
        cand = {"label": label, "code": "", "error": None, "score": float("-inf")}
        msgs = list(messages)
        for attempt in range(2):
            c = self.llm.chat(msgs, task="reward", temperature=0.9, max_tokens=1500)
            cand["code"] = extract_code(c.text)
            cand["explanation"] = c.text.split("```")[0].strip()[:600]
            try:
                self.sim.compile_reward(cand["code"])
                cand["error"] = None
                break
            except SimError as e:
                cand["error"] = str(e)
                msgs += [{"role": "assistant", "content": c.text},
                         {"role": "user", "content": f"Ce code ne compile pas ou plante : {e}\nCorrige-le."}]
        if cand["error"] is None:
            try:
                res = self.train(cand["code"])
                cand.update(score=res["score"], llmJudge=res["llmJudge"], humanJudge=res["humanJudge"],
                            genome=res["genome"], metrics=_metrics_short(res["checkMetrics"]),
                            components={k: round(v["sum"], 3) for k, v in res["components"].items()},
                            history=res["history"], rewardErrors=res["rewardErrors"])
            except SimError as e:
                cand["error"] = str(e)
        self.candidates.append(cand)
        shown = "échec : " + cand["error"][:80] if cand["error"] else f"score {cand['score']:.3f}"
        self.log(f"  {label} -> {shown}")
        return cand

    # Boucle ---------------------------------------------------------------------------

    def run(self) -> dict:
        started = time.time()
        self.log(f"· juge de l'objectif : « {self.objective} »")
        self.write_metric()
        self.log("· référence : récompense écrite à la main")
        baseline = self.train(self.baseline_code)
        base = {"code": self.baseline_code, "score": baseline["score"], "metrics": _metrics_short(baseline["checkMetrics"])}
        self.log(f"  score {baseline['score']:.3f}")

        system = {"role": "system", "content": prompts.EUREKA}
        first = {"role": "user", "content": prompts.EUREKA_FIRST.format(
            objective=self.objective, mode=self.mode, creature=describe_genome(self.genome))}
        iterations = []
        for it in range(self.iterations):
            self.log(f"· itération {it + 1}/{self.iterations}")
            if self.best is None:
                messages = [system, first]
            else:
                b = self.best
                others = [c for c in self.candidates[-self.samples:] if c is not b]
                lines = "\n".join(f"Autre essai : score {c['score']:.3f}" + (f" (erreur : {c['error'][:120]})" if c["error"] else "") for c in others)
                messages = [system, first, {"role": "assistant", "content": f"```javascript\n{b['code']}\n```"},
                            {"role": "user", "content": prompts.EUREKA_REFLECT.format(
                                iteration=it, code=b["code"], table=reflection_table(b["history"]),
                                metrics=json.dumps(b["metrics"], ensure_ascii=False), score=b["score"],
                                others=lines, objective=self.objective)}]
            batch = [self.propose(messages, f"it{it + 1}.{k + 1}") for k in range(self.samples)]
            ok = [c for c in batch if c["error"] is None]
            top = max(ok, key=lambda c: c["score"], default=None)
            if top and (self.best is None or top["score"] > self.best["score"]):
                self.best = top
            iterations.append({"iteration": it + 1, "scores": [c["score"] if c["error"] is None else None for c in batch],
                               "best": self.best["score"] if self.best else None})

        best = self.best
        self.log(f"· comparaison sur {len(self.seeds)} graines d'optimisation : référence humaine puis meilleure récompense du LLM")
        comparison = {"seeds": self.seeds, "baseline": self.replicate(self.baseline_code),
                      "llm": self.replicate(best["code"]) if best else None}
        report = {
            "objective": self.objective, "mode": self.mode, "model": self.llm.model,
            "settings": {"iterations": self.iterations, "samples": self.samples, "evaluations": self.evaluations,
                         "seconds": self.seconds, "seed": self.seed, "morphology": self.morphology, "seeds": self.seeds,
                         "selection": "juge humain" if self.human_judge else "juge écrit par le LLM"},
            "metric": self.metric_code, "humanJudge": self.human_judge, "baseline": base, "comparison": comparison, "iterations": iterations,
            "best": None if best is None else {k: best.get(k) for k in ("label", "code", "explanation", "score", "llmJudge", "humanJudge", "metrics", "components")},
            "creature": None if best is None else {"name": f"Eureka : {self.objective[:40]}", "genome": round_genome(best["genome"]), "policies": {}},
            "candidates": [{k: c.get(k) for k in ("label", "score", "llmJudge", "humanJudge", "error", "metrics", "components", "code")} for c in self.candidates],
            "llm": self.llm.stats.as_dict(), "seconds": round(time.time() - started, 1),
        }
        return _clean(report)


def save_report(report: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or OUT_DIR / "eureka" / slugify(report["objective"], 40)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    best = report["best"]
    lines = [
        f"# Eureka : {report['objective']}", "",
        f"Modèle : `{report['model']}` · mode `{report['mode']}` · {report['settings']['iterations']} itérations "
        f"× {report['settings']['samples']} récompenses × {report['settings']['evaluations']} essais · {report['seconds']} s", "",
        "## Score de réussite (écrit par le LLM, fixe)", "", "```javascript", report["metric"], "```", "",
        "## Progression", "", "| itération | scores des candidates | meilleur |", "|---|---|---|",
    ]
    for it in report["iterations"]:
        scores = ", ".join("échec" if s is None else f"{s:.3f}" for s in it["scores"])
        lines.append(f"| {it['iteration']} | {scores} | {it['best'] if it['best'] is None else round(it['best'], 3)} |")
    sel = report["settings"].get("selection", "")
    lines += ["", f"Sélection des récompenses : {sel}.", ""]
    if report.get("humanJudge"):
        lines += ["## Juge humain (fixe)", "", "```javascript", report["humanJudge"], "```", ""]
    comp = report.get("comparison") or {}
    if comp:
        def fmt(x):
            return "—" if not x else f"{x['mean']:.3f} ± {x['std']:.3f}"
        lines += [f"## Comparaison sur {len(comp['seeds'])} graines d'optimisation ({', '.join(map(str, comp['seeds']))})", "",
                  "| | récompense humaine | récompense du LLM |", "|---|---|---|"]
        rows = [("juge humain", "humanJudge"), ("juge écrit par le LLM", "llmJudge")]
        for label, key in rows:
            lines.append(f"| {label} | {fmt(comp['baseline'].get(key))} | {fmt((comp.get('llm') or {}).get(key))} |")
        for key, label in (("jumpHeight", "gain de hauteur (m)"), ("maxHeight", "hauteur max après 1 s (m)"),
                           ("airborneFrac", "part du temps en l'air"), ("fallenFrac", "part du temps sur le dos"), ("meanSpeed", "vitesse vers +X (m/s)")):
            lines.append(f"| {label} | {fmt(comp['baseline']['metrics'].get(key))} | {fmt(((comp.get('llm') or {}).get('metrics') or {}).get(key))} |")
        lines.append("")
        lines += ["Récompense humaine :", "", "```javascript", report["baseline"]["code"], "```", ""]
    if best:
        lines += [f"Meilleure récompense du LLM ({best['label']}) :", "", best.get("explanation") or "", "",
                  "```javascript", best["code"], "```", ""]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if report.get("creature"):
        (out_dir / "creature.json").write_text(json.dumps(report["creature"], ensure_ascii=False), encoding="utf-8")
    return out_dir
