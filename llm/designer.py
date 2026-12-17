"""Du texte à la créature : « un scarabée trapu qui pousse fort » -> fichier créature jouable.

Étapes :
1. le LLM écrit un plan de corps (JSON) et un objectif d'entraînement ;
2. le plan est validé et traduit en génome ; les erreurs de structure sont renvoyées au LLM,
   qui corrige (boucle d'auto-réparation) ;
3. le simulateur vérifie que le corps tient debout ; sinon, nouvelle correction ;
4. la démarche est réglée par évolution, corps figé, pour que la créature avance vraiment.
Le résultat est au format de `data/creatures/<id>.json` (voir docs/INTERFACE.md).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from . import prompts
from .config import OUT_DIR
from .jsonio import ValidationFailed, ask_json
from .morphology import describe_genome, plan_to_genome, schema_text
from .providers import LLM
from .sim import Simulator, round_genome

# Proche du score de course du cœur : vitesse vers +X, dérive, effort et chutes pénalisés.
TUNE_REWARD = ("function reward(s, prev) {\n  return { avance: s.vx * s.dt, derive: -0.3 * Math.abs(s.vz) * s.dt,"
               " effort: -0.1 * s.effort * s.dt, chute: s.fallen ? -0.5 * s.dt : 0 };\n}")

GAIT_REWARD = {
    "run": "function reward(s, prev) {\n  return { avance: s.vx * s.dt, debout: 0.3 * s.upright * s.dt, effort: -0.1 * s.effort * s.dt };\n}",
    "chase": "function reward(s, prev) {\n  const d = prev && prev.target ? prev.target.distance - s.target.distance : 0;\n  return { approche: 3 * d, debout: 0.3 * s.upright * s.dt };\n}",
    "sumo": "function reward(s, prev) {\n  return { avance: s.forward * s.dt, debout: 0.5 * s.upright * s.dt };\n}",
}


def slugify(text: str, n: int = 32) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "creature"


def design(prompt: str, llm: LLM, sim: Simulator, *, tune: int = 150, seed: int = 1, retries: int = 3,
           log=print) -> dict:
    limits = sim.limits["limits"]
    messages = [
        {"role": "system", "content": prompts.DESIGNER + schema_text(limits)},
        {"role": "user", "content": f"Description : {prompt}"},
    ]
    notes: dict = {}

    def validate(value):
        if not isinstance(value, dict):
            raise ValidationFailed(["réponds par un objet JSON {\"plan\": ..., \"task\": ...}"])
        plan = value.get("plan", value)
        genome, warnings = plan_to_genome(plan, limits)
        check = sim.check(genome)
        if not check["ok"]:
            raise ValidationFailed(check["errors"])
        if check["height"] is not None and check["height"] < 0.06:
            raise ValidationFailed([f"le torse s'écrase au sol (hauteur {check['height']:.2f} m) : allonge les pattes ou allège le torse"])
        run = sim.evaluate(genome)
        if run["fitness"] <= -1:
            raise ValidationFailed(["la simulation explose quand la créature bouge (membres trop longs ou trop fins pour leur masse, "
                                    "ou amplitudes trop grandes) : raccourcis les longs membres, épaissis-les ou réduis swing/lift"])
        task = value.get("task") or {}
        if task.get("mode") not in ("run", "chase", "sumo"):
            task["mode"] = "run"
        notes.update(warnings=warnings, check=check)
        return {"plan": plan, "genome": genome, "task": task}

    log(f"· conception du corps ({llm.model})")
    out, attempts = ask_json(llm, messages, validate=validate, task="design", retries=retries, max_tokens=2500)
    plan, genome, task = out["plan"], out["genome"], out["task"]
    log(f"  {plan.get('name', '?')} : {describe_genome(genome)} ; {notes['check']['mass']:.1f} kg"
        + (f" ; {len(attempts) - 1} correction(s)" if len(attempts) > 1 else ""))

    before = sim.evaluate(genome)["fitness"]
    tuned = None
    if tune > 0:
        log(f"· réglage de la démarche ({tune} essais, corps figé)")
        # Démarche de base réglée en course (comme le score du cœur) ; on ne garde que si c'est mieux.
        tuned = sim.optimize(genome, TUNE_REWARD, evaluations=tune, mode="run", seed=seed, morphology="fixed")
        if sim.evaluate(tuned["genome"])["fitness"] > before:
            genome = tuned["genome"]
    after = sim.evaluate(genome)["fitness"]
    log(f"  score de course : {before:.2f} -> {after:.2f} m/s")

    name = str(plan.get("name") or "Créature")[:40]
    creature = {
        "id": f"llm-{slugify(name, 20)}-{seed}",
        "name": name,
        "description": plan.get("description", ""),
        "prompt": prompt,
        "task": task,
        "plan": plan,
        "genome": round_genome(genome),
        "policies": {},
        "stats": {
            "mass": round(notes["check"]["mass"], 2), "parts": notes["check"]["parts"], "limbs": notes["check"]["limbs"],
            "runSpeedBefore": round(before, 3), "runSpeed": round(after, 3),
            "repairs": len(attempts) - 1, "warnings": notes["warnings"],
        },
        "model": llm.model,
    }
    return creature


def save_creature(creature: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or OUT_DIR / "creatures"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{creature['id']}.json"
    base, k = creature["id"], 2
    while path.exists():  # même nom et même graine : on ne remplace jamais une créature existante
        creature["id"] = f"{base}-v{k}"
        path = out_dir / f"{creature['id']}.json"
        k += 1
    path.write_text(json.dumps(creature, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
