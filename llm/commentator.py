"""Commentateur de combats et de courses.

1. Un détecteur à règles lit les images du match (positions, marges au bord du ring, chutes...)
   et en tire les moments forts : premier contact, créature au bord, chute, changement de tête...
2. Le LLM transforme ces faits en répliques dans la peau d'un personnage (sport, documentaire,
   chercheuse). Il ne reçoit que des faits mesurés : il ne peut pas inventer l'issue.
3. Les répliques sont horodatées : web/ rejoue le même match (même graine, mêmes créatures,
   moteur déterministe) et affiche chaque réplique au bon moment.
Sans LLM disponible, des phrases types prennent le relais (`fallback`).
"""

from __future__ import annotations

import json
import random

from . import prompts
from .jsonio import ValidationFailed, ask_json
from .providers import LLM, LLMError


def display_names(creatures: list[dict]) -> list[str]:
    names = [str(c.get("name") or f"Créature {i + 1}") for i, c in enumerate(creatures)]
    if len(set(names)) < len(names):  # combat miroir : on distingue les deux
        names = [f"{n} n°{i + 1}" for i, n in enumerate(names)]
    return names


def detect_events(match: dict, quiet: float = 4.0) -> list[dict]:
    frames, names, mode = match["frames"], display_names(match["creatures"]), match["mode"]
    events: list[dict] = []
    if not frames:
        return events

    def add(t, kind, text, who=None):
        events.append({"t": round(t, 2), "kind": kind, "who": who, "facts": text})

    first = frames[0]
    roster = ", ".join(f"{names[i]} ({c['mass']} kg, {c['limbs']} membres)" for i, c in enumerate(match["creatures"]))
    add(first["t"], "start", f"Début : {roster}." + (" Ring de rayon 3 m qui rétrécit à partir de 8 s." if mode == "sumo" else " Course tout droit."))
    contact = False
    down = [False] * len(names)
    last_danger = [-99.0] * len(names)
    leader = None
    shrink = False
    for f in frames[1:]:
        t, ag = f["t"], f["agents"]
        if mode == "sumo":
            if not contact and f["gap"] is not None and f["gap"] < 1.0:
                contact = True
                fast = max(range(len(ag)), key=lambda i: ag[i]["speed"])
                add(t, "contact", f"Premier contact. {names[fast]} arrive le plus vite ({ag[fast]['speed']:.1f} m/s).", fast)
            if not shrink and f["ring"] is not None and f["ring"] < 2.95:
                shrink = True
                add(t, "shrink", f"Le ring commence à rétrécir (rayon {f['ring']:.1f} m).")
            for i, a in enumerate(ag):
                if a["margin"] is not None and a["margin"] < 0.45 and t - last_danger[i] > 2.5:
                    last_danger[i] = t
                    add(t, "danger", f"{names[i]} est à {max(0.0, a['margin']):.2f} m du bord, adversaire à {f['gap']:.2f} m.", i)
        else:
            lead = max(range(len(ag)), key=lambda i: ag[i]["progress"])
            if leader is None:
                leader = lead
            elif lead != leader and abs(ag[lead]["progress"] - ag[leader]["progress"]) > 0.15:
                add(t, "lead", f"{names[lead]} passe en tête ({ag[lead]['progress']:.1f} m contre {ag[leader]['progress']:.1f} m).", lead)
                leader = lead
        for i, a in enumerate(ag):
            if not down[i] and a["upright"] < 0.1:
                down[i] = True
                add(t, "fall", f"{names[i]} bascule sur le flanc ou sur le dos (redressement {a['upright']:.2f}).", i)
            elif down[i] and a["upright"] > 0.6:
                down[i] = False
                add(t, "recover", f"{names[i]} se remet d'aplomb.", i)
        if t - events[-1]["t"] >= quiet:
            if mode == "sumo":
                state = "; ".join(f"{names[i]} à {a['margin']:.1f} m du bord, {a['speed']:.1f} m/s" for i, a in enumerate(ag))
                add(t, "lull", f"Ring {f['ring']:.1f} m, écart {f['gap']:.1f} m. {state}.")
            else:
                state = "; ".join(f"{names[i]} {a['progress']:.1f} m" for i, a in enumerate(ag))
                add(t, "lull", f"Positions : {state}.")
    last = frames[-1]
    w = match["winner"]
    if mode == "sumo":
        result = "Match nul, les deux sortent ensemble." if w == -1 else f"{names[w]} gagne : {names[1 - w]} est sorti du ring." if w is not None else "Temps écoulé, pas de vainqueur."
    else:
        result = f"{names[w]} gagne la course avec {last['agents'][w]['progress']:.1f} m."
    add(match["seconds"], "end", result + f" Durée {match['seconds']:.1f} s.", w)
    return events


FALLBACK = {
    "start": ["Les deux créatures prennent place, l'arène retient son souffle !", "C'est parti pour ce duel !"],
    "contact": ["Et c'est le choc !", "Contact ! Ça pousse de toutes ses pattes !"],
    "shrink": ["Le ring se resserre, il va falloir trancher !"],
    "danger": ["Attention, on frôle la sortie !", "Au bord du gouffre !"],
    "fall": ["Oh, la culbute !", "Le voilà les pattes en l'air !"],
    "recover": ["Quel rétablissement !"],
    "lead": ["Changement en tête de course !"],
    "lull": ["Phase d'observation, chacun cherche l'ouverture."],
    "end": ["Fin du combat !"],
}


def fallback(events: list[dict], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return [{"t": e["t"], "text": (e["facts"] if e["kind"] in ("end", "start") else rng.choice(FALLBACK[e["kind"]])), "kind": e["kind"]} for e in events]


def commentate(match: dict, llm: LLM | None, *, style: str = "sport", events: list[dict] | None = None) -> dict:
    events = events if events is not None else detect_events(match)
    persona, sport = prompts.PERSONAS.get(style, prompts.PERSONAS["sport"])
    if match["mode"] != "sumo":
        sport = "course"
    lines, source = None, "fallback"
    if llm is not None:
        messages = [
            {"role": "system", "content": prompts.COMMENTATOR.format(persona=persona, sport=sport)},
            {"role": "user", "content": "Moments du match (faits mesurés) :\n```json\n"
             + json.dumps([{"t": e["t"], "faits": e["facts"]} for e in events], ensure_ascii=False) + "\n```"},
        ]
        times = [e["t"] for e in events]

        def validate(v):
            items = v.get("lines") if isinstance(v, dict) else None
            if not isinstance(items, list) or not items:
                raise ValidationFailed(['réponds par {"lines": [{"t": ..., "text": ...}]}'])
            out = []
            for i, item in enumerate(items[: len(times)]):
                text = str(item.get("text", "")).strip() if isinstance(item, dict) else ""
                if text:
                    out.append({"t": times[i], "text": text[:220], "kind": events[i]["kind"]})
            if len(out) < max(1, len(times) // 2):
                raise ValidationFailed([f"il faut une réplique pour chacun des {len(times)} moments"])
            return out

        try:
            lines, _ = ask_json(llm, messages, validate=validate, task="comment", temperature=0.9, max_tokens=3000)
            source = llm.model
        except (ValidationFailed, LLMError):
            lines = None
    if lines is None:
        lines = fallback(events, match.get("seed", 0))
    return {"mode": match["mode"], "seed": match["seed"], "style": style, "source": source,
            "creatures": match["creatures"], "winner": match["winner"], "seconds": match["seconds"],
            "events": events, "lines": lines}


def live_line(frames: list[dict], creatures: list[dict], mode: str, llm: LLM | None, *, style: str = "sport",
              said: list[str] | None = None) -> dict | None:
    """Commentaire en direct : web/ envoie les dernières images, on répond par une réplique."""
    match = {"mode": mode, "frames": frames, "creatures": creatures, "winner": None, "seconds": frames[-1]["t"] if frames else 0, "seed": 0}
    events = [e for e in detect_events(match, quiet=3.0) if e["kind"] not in ("start", "end")]
    if not events:
        return None
    e = events[-1]
    if llm is None:
        return fallback([e])[0]
    persona, sport = prompts.PERSONAS.get(style, prompts.PERSONAS["sport"])
    messages = [{"role": "system", "content": prompts.COMMENTATOR.format(persona=persona, sport=sport)},
                {"role": "user", "content": "Déjà dit : " + json.dumps((said or [])[-5:], ensure_ascii=False)
                 + "\nMoment :\n```json\n" + json.dumps([{"t": e["t"], "faits": e["facts"]}], ensure_ascii=False) + "\n```"}]
    try:
        v, _ = ask_json(llm, messages, task="comment", temperature=0.9, max_tokens=300, retries=1)
        text = str(v["lines"][0]["text"])[:220]
        return {"t": e["t"], "text": text, "kind": e["kind"]}
    except (ValidationFailed, LLMError, KeyError, IndexError, TypeError):
        return fallback([e])[0]
