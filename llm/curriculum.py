"""Curriculum ouvert : le LLM invente les tâches suivantes (dans l'esprit d'OMNI-EPIC, 2024).

Boucle :
  1. le LLM lit l'archive (tâches apprises et ratées) et écrit une nouvelle tâche *en code* :
     description, scénario d'environnement (ballons, bousculades, cible mobile), récompense,
     score de réussite et seuil ;
  2. un second appel joue le « modèle d'intérêt » : la tâche est-elle vraiment nouvelle ?
     Si non, on redemande ;
  3. la créature part du comportement appris sur la tâche « parente » et s'entraîne ;
  4. échec ? une passe de réflexion façon Eureka réécrit la récompense, puis nouvel essai ;
  5. la tâche entre dans l'archive, réussie ou ratée, et oriente la suite.
L'archive forme un arbre de compétences : chaque tâche apprise sert de tremplin aux suivantes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import prompts
from .config import OUT_DIR
from .eureka import _metrics_short, reflection_table
from .jsonio import ValidationFailed, ask_json, extract_code
from .morphology import describe_genome
from .providers import LLM
from .sim import SimError, Simulator, round_genome


class Curriculum:
    def __init__(self, llm: LLM, sim: Simulator, *, genome: dict, creature_name: str = "", tasks: int = 6,
                 evaluations: int = 150, seconds: float = 8, seed: int = 1, judge: LLM | None = None, log=print):
        self.llm, self.judge, self.sim = llm, judge or llm, sim
        self.base_genome, self.creature_name = genome, creature_name
        self.tasks, self.evaluations, self.seconds, self.seed = tasks, evaluations, seconds, seed
        self.log = log
        self.archive: list[dict] = []

    # Archive ----------------------------------------------------------------------------

    def archive_text(self) -> str:
        if not self.archive:
            return "(vide : propose une première tâche simple et fondatrice)"
        lines = []
        for t in self.archive:
            mark = "APPRISE" if t["success"] else "RATÉE"
            lines.append(f"- [{mark}] {t['name']} (parent : {t['parent'] or 'aucun'}) : {t['description']} "
                         f"| score {t['score']:.3f} / seuil {t['threshold']}")
        return "\n".join(lines)

    def _validate(self, v):
        if not isinstance(v, dict):
            raise ValidationFailed(["réponds par un objet JSON"])
        errors = []
        for key in ("name", "description", "reward", "score", "success"):
            if key not in v:
                errors.append(f"champ `{key}` manquant")
        if errors:
            raise ValidationFailed(errors)
        if v.get("mode") not in ("run", "chase"):
            v["mode"] = "run"
        if any(t["name"] == v["name"] for t in self.archive):
            raise ValidationFailed([f"le nom « {v['name']} » existe déjà dans l'archive"])
        learned = {t["name"] for t in self.archive if t["success"]}
        if v.get("parent") not in learned:
            v["parent"] = None
        try:
            v["success"] = float(v["success"])
        except (TypeError, ValueError):
            raise ValidationFailed(["`success` doit être un nombre"]) from None
        v["reward"], v["score"] = extract_code(v["reward"]), extract_code(v["score"])
        v["scenario"] = extract_code(v.get("scenario") or "")
        for what, cmd, code in (("reward", "compileReward", v["reward"]), ("scenario", "compileScenario", v["scenario"])):
            if what == "scenario" and not code.strip():
                continue
            try:
                self.sim.call(cmd, code=code)
            except SimError as e:
                errors.append(f"`{what}` ne compile pas ou plante : {e}")
        try:
            self.sim.call("score", code=v["score"], metrics=[{"seconds": 8, "distanceX": 1, "distanceZ": 0, "distance": 1, "meanSpeed": 0.1,
                                                              "maxHeight": 0.5, "restHeight": 0.4, "jumpHeight": 0.1, "meanHeight": 0.3, "fallenFrac": 0, "airborneFrac": 0,
                                                              "meanEffort": 0.3, "totalTurn": 0, "broken": False, "ballsThrown": 0,
                                                              "minBallDistance": None, "closeBallFrac": 0, "targetsReached": 0,
                                                              "finalTargetDistance": None, "mass": 50, "parts": 8}])
        except SimError as e:
            errors.append(f"`score` ne compile pas ou plante : {e}")
        if errors:
            raise ValidationFailed(errors)
        return v

    def propose(self) -> dict:
        messages = [
            {"role": "system", "content": prompts.CURRICULUM},
            {"role": "user", "content": f"Créature : {self.creature_name} ; {describe_genome(self.base_genome)}.\n"
                                        f"Archive :\n{self.archive_text()}\n\nPropose la prochaine tâche."},
        ]
        for attempt in range(3):
            task, _ = ask_json(self.llm, messages, validate=self._validate, task="curriculum", temperature=1.0, max_tokens=4000)
            if not self.archive:
                return task
            verdict, _ = ask_json(self.judge, [{"role": "user", "content": prompts.INTERESTINGNESS.format(
                archive=self.archive_text(), task=json.dumps({k: task[k] for k in ("name", "description", "mode")}, ensure_ascii=False))}],
                task="interest", temperature=0.2, max_tokens=800)
            task["interest"] = verdict.get("reason", "")
            if verdict.get("interesting", True):
                return task
            self.log(f"  rejetée (pas assez nouvelle) : {task['name']} : {verdict.get('reason', '')[:90]}")
            messages += [{"role": "assistant", "content": json.dumps(task, ensure_ascii=False)},
                         {"role": "user", "content": f"Rejetée par le juge d'intérêt : {verdict.get('reason', '')}. Propose autre chose."}]
        return task

    # Entraînement ---------------------------------------------------------------------

    def attempt(self, task: dict, genome: dict, reward: str) -> dict:
        kw = {"mode": task["mode"], "seconds": self.seconds, "scenario": task["scenario"] or None}
        res = self.sim.optimize(genome, reward, evaluations=self.evaluations, seed=self.seed, **kw)
        check = self.sim.rollout(res["genome"], reward, seed=self.seed + 1000, **kw)
        score = self.sim.call("score", code=task["score"], metrics=[check["metrics"]])[0]
        res["score"] = float("-inf") if score is None or check["metrics"].get("broken") else float(score)
        res["check"] = check
        return res

    def run(self) -> dict:
        started = time.time()
        for i in range(self.tasks):
            self.log(f"· tâche {i + 1}/{self.tasks} : génération")
            try:
                task = self.propose()
            except ValidationFailed as e:
                self.log(f"  génération ratée : {e}")
                continue
            parent = next((t for t in self.archive if t["name"] == task["parent"]), None)
            genome = parent["genome"] if parent else self.base_genome
            self.log(f"  « {task['name']} » : {task['description']}" + (f" (part de « {parent['name']} »)" if parent else ""))
            reward, tries = task["reward"], []
            res = None
            for k in range(2):
                try:
                    res = self.attempt(task, genome, reward)
                except SimError as e:
                    self.log(f"  entraînement impossible : {e}")
                    break
                tries.append({"reward": reward, "score": res["score"]})
                self.log(f"  essai {k + 1} : score {res['score']:.3f} (seuil {task['success']})")
                if res["score"] >= task["success"] or k == 1:
                    break
                # Réflexion : le LLM voit pourquoi ça échoue et réécrit la récompense.
                msg = [{"role": "system", "content": prompts.EUREKA},
                       {"role": "user", "content": prompts.EUREKA_REFLECT.format(
                           iteration=1, code=reward, table=reflection_table(res["history"]),
                           metrics=json.dumps(_metrics_short(res["check"]["metrics"]), ensure_ascii=False), score=res["score"],
                           others=f"Score de réussite (seuil {task['success']}) :\n{task['score']}",
                           objective=task["description"])}]
                new = extract_code(self.llm.chat(msg, task="reward", temperature=0.8, max_tokens=2500).text)
                try:
                    self.sim.compile_reward(new)
                    reward = new
                except SimError:
                    break
            if res is None:
                continue
            entry = {
                "name": task["name"], "description": task["description"], "why": task.get("why", ""), "interest": task.get("interest", ""),
                "mode": task["mode"], "parent": parent["name"] if parent else None, "scenario": task["scenario"], "reward": reward,
                "scoreCode": task["score"], "threshold": task["success"], "score": res["score"], "success": res["score"] >= task["success"],
                "tries": len(tries), "metrics": _metrics_short(res["check"]["metrics"]), "genome": round_genome(res["genome"]),
            }
            self.archive.append(entry)
            self.log(f"  → {'APPRISE' if entry['success'] else 'ratée'}")
        for t in self.archive:
            if t["score"] == float("-inf"):
                t["score"] = None
        return {"settings": {"tasks_requested": self.tasks, "evaluations": self.evaluations, "seconds": self.seconds, "seed": self.seed,
                             "judge_model": self.judge.model},
                "creature": self.creature_name, "model": self.llm.model, "archive": self.archive,
                "learned": sum(t["success"] for t in self.archive), "llm": self.llm.stats.as_dict(),
                "seconds": round(time.time() - started, 1)}


def save_curriculum(result: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or OUT_DIR / "curriculum"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "archive.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Curriculum ouvert : {result['creature']}", "",
             f"Modèle `{result['model']}` · {result['learned']} tâches apprises sur {len(result['archive'])} · {result['seconds']} s", "",
             "```mermaid", "flowchart TD"]
    ids = {t["name"]: f"t{i}" for i, t in enumerate(result["archive"])}
    for t in result["archive"]:
        label = t["name"].replace('"', "'") + (" ✓" if t["success"] else " ✗")
        lines.append(f'  {ids[t["name"]]}["{label}"]')
        if t["parent"] in ids:
            lines.append(f"  {ids[t['parent']]} --> {ids[t['name']]}")
    lines += ["```", ""]
    for t in result["archive"]:
        score = "échec" if t["score"] is None else f"{t['score']:.3f}"
        lines += [f"## {'✓' if t['success'] else '✗'} {t['name']}", "", t["description"], "",
                  f"*Pourquoi :* {t['why']}", "", f"Score {score} / seuil {t['threshold']} · {t['tries']} essai(s)"
                  + (f" · part de « {t['parent']} »" if t["parent"] else ""), ""]
        if t["scenario"]:
            lines += ["```javascript", t["scenario"], "```", ""]
        lines += ["```javascript", t["reward"], "```", ""]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir
