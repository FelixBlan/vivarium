"""Plan de corps lisible par un LLM  <->  génome du moteur (src/core/genome.ts).

Le génome brut (angles en radians, oscillateurs par axe) est peu intuitif pour un modèle de
langage. On lui fait donc écrire un « plan » sémantique (torse, paires de pattes, cou, queue,
amplitude des foulées...), que ce module valide, borne et traduit en génome exact.
"""

from __future__ import annotations

import math
from typing import Any

from .jsonio import ValidationFailed

# Repli si le simulateur n'est pas disponible ; les vraies bornes viennent du cœur (`limits`).
DEFAULT_LIMITS = {
    "maxSpine": 3, "maxLimbs": 4, "maxLinks": 3, "maxParts": 16,
    "torsoLen": [0.2, 0.8], "torsoRad": [0.08, 0.2], "limbLen": [0.12, 0.65], "limbRad": [0.035, 0.1],
    "freq": [0.5, 3],
}

LIMB_TYPES = {
    # type : (miroir, inclinaison de base) ; inclinaison 0 = vers le bas, +pi/2 = vers l'avant
    "leg_pair": (True, 0.0),
    "leg": (False, 0.0),
    "neck": (False, math.pi / 2),
    "tail": (False, -math.pi / 2),
    "arm_pair": (True, math.pi / 4),
}

PLAN_SCHEMA = """{
  "name": "nom court et original de l'espèce",
  "description": "2 phrases : silhouette et façon de bouger",
  "rhythm_hz": 1.5,                      // fréquence de la démarche, {freq0} à {freq1}
  "torso": [                             // 1 à {maxSpine} segments, de l'avant vers l'arrière
    {"length": 0.45, "radius": 0.12, "flex": 0.2}   // length {torsoLen0}-{torsoLen1} m, radius {torsoRad0}-{torsoRad1} m, flex 0-0.6
  ],
  "limbs": [                             // 1 à {maxLimbs} membres
    {
      "type": "leg_pair",                // leg_pair | arm_pair (paires symétriques), leg | neck | tail (uniques)
      "segment": 0,                      // indice du segment de torse porteur
      "position": 0.6,                   // -1 = arrière du segment, 1 = avant
      "spread": 1.0,                     // écartement latéral des paires, 0.2 à 2.6 rad
      "splay": 0.3,                      // ouverture vers l'extérieur, -0.5 à 1.5
      "tilt": 0.0,                       // inclinaison ajoutée (rad, + vers l'avant)
      "gait_offset": 0.5,                // décalage gauche/droite en tour : 0.5 = alterné, 0 = bond
      "links": [                         // 1 à {maxLinks} articulations, de la base vers le bout
        {"length": 0.3, "radius": 0.06, "swing": 0.6, "lift": 0.3, "phase": 0.0}
        // length {limbLen0}-{limbLen1} m, radius {limbRad0}-{limbRad1} m,
        // swing = amplitude avant/arrière 0-1.2, lift = amplitude haut/bas 0-1.2, phase en tour 0-1
      ]
    }
  ]
}
Pièces : chaque segment de torse compte 1, chaque articulation compte 1 (2 pour une paire).
Total maximum : {maxParts} pièces."""


def schema_text(limits: dict) -> str:
    fmt = {k: v for k, v in limits.items() if not isinstance(v, list)}
    for k, v in limits.items():
        if isinstance(v, list):
            fmt[f"{k}0"], fmt[f"{k}1"] = v
    out = PLAN_SCHEMA
    for k, v in fmt.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _num(d: dict, key: str, default: float, lo: float, hi: float, where: str, warnings: list[str]) -> float:
    v = d.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        warnings.append(f"{where}.{key} n'est pas un nombre ({v!r}) : {default} utilisé")
        return default
    if not math.isfinite(v):
        return default
    if v < lo or v > hi:
        warnings.append(f"{where}.{key}={v:g} ramené dans [{lo:g}, {hi:g}]")
        v = min(hi, max(lo, v))
    return v


def count_parts(plan: dict) -> int:
    n = len(plan.get("torso", []))
    for limb in plan.get("limbs", []):
        mirror = LIMB_TYPES.get(limb.get("type"), (False, 0))[0]
        n += len(limb.get("links", [])) * (2 if mirror else 1)
    return n


def plan_to_genome(plan: Any, limits: dict | None = None) -> tuple[dict, list[str]]:
    """Valide un plan et le traduit en génome. Lève `ValidationFailed` sur les erreurs de structure
    (que le LLM doit corriger) ; les valeurs hors bornes sont ramenées et signalées."""
    L = limits or DEFAULT_LIMITS
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(plan, dict):
        raise ValidationFailed(["le plan doit être un objet JSON"])
    torso = plan.get("torso")
    limbs = plan.get("limbs")
    if not isinstance(torso, list) or not torso:
        errors.append("`torso` doit être une liste d'au moins un segment")
        torso = []
    if len(torso) > L["maxSpine"]:
        errors.append(f"{len(torso)} segments de torse, maximum {L['maxSpine']}")
    if not isinstance(limbs, list) or not limbs:
        errors.append("`limbs` doit être une liste d'au moins un membre")
        limbs = []
    if len(limbs) > L["maxLimbs"]:
        errors.append(f"{len(limbs)} membres, maximum {L['maxLimbs']} (une paire compte pour un)")
    for i, limb in enumerate(limbs):
        if not isinstance(limb, dict):
            errors.append(f"limbs[{i}] doit être un objet")
            continue
        if limb.get("type") not in LIMB_TYPES:
            errors.append(f"limbs[{i}].type={limb.get('type')!r} inconnu (attendu : {', '.join(LIMB_TYPES)})")
        links = limb.get("links")
        if not isinstance(links, list) or not links:
            errors.append(f"limbs[{i}].links doit contenir au moins une articulation")
        elif len(links) > L["maxLinks"]:
            errors.append(f"limbs[{i}] a {len(links)} articulations, maximum {L['maxLinks']}")
        seg = limb.get("segment", 0)
        if not isinstance(seg, int) or not 0 <= seg < max(1, len(torso)):
            errors.append(f"limbs[{i}].segment={seg!r} : il faut un indice de 0 à {max(0, len(torso) - 1)}")
    if not errors and count_parts(plan) > L["maxParts"]:
        errors.append(f"{count_parts(plan)} pièces au total, maximum {L['maxParts']} : retire des articulations ou des membres")
    if errors:
        raise ValidationFailed(errors)

    freq = _num(plan, "rhythm_hz", 1.4, *L["freq"], "rhythm_hz", warnings)
    spine = []
    for i, s in enumerate(torso):
        w = f"torso[{i}]"
        flex = _num(s, "flex", 0.2, 0, 0.6, w, warnings)
        spine.append({
            "len": _num(s, "length", 0.4, *L["torsoLen"], w, warnings),
            "rad": _num(s, "radius", 0.12, *L["torsoRad"], w, warnings),
            "joint": [
                {"amp": flex, "phase": (0.15 * i) % 1, "off": 0.0, "turn": 0.3},
                {"amp": 0.5 * flex, "phase": (0.15 * i + 0.25) % 1, "off": 0.0, "turn": 0.0},
            ],
        })
    genome_limbs = []
    for i, limb in enumerate(limbs):
        w = f"limbs[{i}]"
        mirror, base_pitch = LIMB_TYPES[limb["type"]]
        tilt = _num(limb, "tilt", 0.0, -1.5, 1.5, w, warnings)
        links = []
        for j, k in enumerate(limb["links"]):
            wk = f"{w}.links[{j}]"
            phase = _num(k, "phase", 0.0, -10, 10, wk, warnings) % 1
            swing = _num(k, "swing", 0.5, 0, 1.2, wk, warnings)
            lift = _num(k, "lift", 0.25, 0, 1.2, wk, warnings)
            joint = [{"amp": swing, "phase": phase, "off": 0.0, "turn": 0.4 if mirror else 0.2}]
            if j == 0:
                joint.append({"amp": lift, "phase": (phase + 0.25) % 1, "off": 0.0, "turn": 0.0})
            links.append({
                "len": _num(k, "length", 0.3, *L["limbLen"], wk, warnings),
                "rad": _num(k, "radius", 0.06, *L["limbRad"], wk, warnings),
                "pitch": base_pitch + tilt + (0.35 if j > 0 and limb["type"] in ("leg_pair", "leg") else 0.0),
                "splay": _num(limb, "splay", 0.3, -0.5, 1.5, w, warnings) if j == 0 else 0.0,
                "joint": joint,
            })
        genome_limbs.append({
            "seg": limb.get("segment", 0),
            "pos": _num(limb, "position", 0.0, -1, 1, w, warnings),
            "azimuth": _num(limb, "spread", 1.0, 0.2, 2.6, w, warnings),
            "mirror": mirror,
            "mirrorPhase": _num(limb, "gait_offset", 0.5, -10, 10, w, warnings) % 1,
            "links": links,
        })
    return {"freq": freq, "spine": spine, "limbs": genome_limbs}, warnings


def describe_genome(g: dict) -> str:
    """Résumé compact d'un génome, pour le donner à lire à un LLM."""
    limbs = []
    for l in g["limbs"]:
        kind = "paire" if l["mirror"] else "membre"
        limbs.append(f"{kind} sur seg {l['seg']} ({len(l['links'])} artic., long. {sum(k['len'] for k in l['links']):.2f} m)")
    return f"{len(g['spine'])} seg. de torse, {len(g['limbs'])} membres [{'; '.join(limbs)}], rythme {g['freq']:.2f} Hz"


def genome_to_plan(g: dict, name: str = "") -> dict:
    """Traduction inverse (approchée) : un génome du cœur vers un plan lisible par le LLM."""
    torso = [{"length": round(s["len"], 3), "radius": round(s["rad"], 3), "flex": round(s["joint"][0]["amp"], 3)} for s in g["spine"]]
    limbs = []
    for l in g["limbs"]:
        pitch = l["links"][0]["pitch"]
        if l["mirror"]:
            kind = "arm_pair" if pitch > 0.5 else "leg_pair"
        else:
            kind = "neck" if pitch > 0.8 else "tail" if pitch < -0.8 else "leg"
        base = LIMB_TYPES[kind][1]
        limbs.append({
            "type": kind, "segment": l["seg"], "position": round(l["pos"], 3), "spread": round(l["azimuth"], 3),
            "splay": round(l["links"][0]["splay"], 3), "tilt": round(max(-1.5, min(1.5, pitch - base)), 3),
            "gait_offset": round(l["mirrorPhase"], 3),
            "links": [{
                "length": round(k["len"], 3), "radius": round(k["rad"], 3), "swing": round(k["joint"][0]["amp"], 3),
                "lift": round(k["joint"][1]["amp"], 3) if len(k["joint"]) > 1 else 0.0, "phase": round(k["joint"][0]["phase"], 3),
            } for k in l["links"]],
        })
    plan = {"rhythm_hz": round(g["freq"], 3), "torso": torso, "limbs": limbs}
    if name:
        plan = {"name": name, **plan}
    return plan
