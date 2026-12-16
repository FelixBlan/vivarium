"""Fournisseur factice : répond sans réseau, par règles, de façon déterministe.

Il sert aux tests, aux démonstrations hors ligne et à vérifier toute la chaîne avant de
dépenser des appels à un vrai modèle. Ses réponses ont exactement le format attendu des vrais.
"""

from __future__ import annotations

import hashlib
import json
import random
import re

from .jsonio import ValidationFailed, extract_json
from .providers import LLM, Completion

SYLLABLES = ["ka", "zu", "mo", "ri", "tal", "pex", "bo", "nyx", "ura", "gor", "fi", "lam", "dra", "kel"]


def _has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


def _last_json(text: str):
    blocks = re.findall(r"```json\s*\n(.*?)```", text, re.S)
    for b in reversed(blocks):
        try:
            return json.loads(b)
        except json.JSONDecodeError:
            continue
    try:
        return extract_json(text)
    except ValidationFailed:
        return None


class MockLLM(LLM):
    name = "mock"

    def __init__(self, settings):
        super().__init__(settings)
        self.calls = 0

    @property
    def model(self) -> str:
        return "mock"

    def _complete(self, messages, *, task, temperature, max_tokens, json_mode) -> Completion:
        self.calls += 1
        user = messages[-1]["content"]
        seed = int(hashlib.md5((str(user)[:5000] + str(self.calls)).encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        handler = getattr(self, f"_{task}", None)
        text = handler(user, messages, rng) if handler else "D'accord."
        return Completion(text, "mock", len(str(messages)) // 4, len(text) // 4)

    # Conception ----------------------------------------------------------------------

    def _design(self, user, messages, rng):
        if "problèmes" in user:  # demande de correction : on renvoie une version sûre
            d = "défaut"
        else:
            d = user.lower()
        heavy = _has(d, "trapu", "lourd", "costaud", "massif", "tank")
        fast = _has(d, "rapide", "fin", "léger", "sprint", "élancé")
        legs = 0.42 if fast else 0.3
        rad = 0.16 if heavy else 0.11
        link = lambda length, phase=0.0: {"length": length, "radius": 0.07 if heavy else 0.05, "swing": 0.7, "lift": 0.35, "phase": phase}
        if _has(d, "araignée", "spider", "arachn"):
            torso = [{"length": 0.35, "radius": rad, "flex": 0.1}]
            limbs = [{"type": "leg_pair", "segment": 0, "position": p, "spread": 1.2, "splay": 0.6, "gait_offset": 0.5,
                      "links": [link(legs, ph), link(legs * 0.8, ph)]} for p, ph in ((0.9, 0), (0.3, 0.25), (-0.3, 0.5), (-0.9, 0.75))]
            limbs = [{**l, "links": l["links"][:1]} for l in limbs]
        elif _has(d, "insecte", "fourmi", "scarab", "coléo", "beetle", "ant"):
            torso = [{"length": 0.3, "radius": rad, "flex": 0.1}, {"length": 0.45, "radius": rad + 0.02, "flex": 0.15}]
            limbs = [{"type": "leg_pair", "segment": s, "position": p, "spread": 1.1, "splay": 0.5, "gait_offset": 0.5,
                      "links": [link(legs, ph), link(legs * 0.7, ph)]} for s, p, ph in ((0, 0.2, 0), (1, 0.8, 0.33), (1, -0.6, 0.66))]
        elif _has(d, "serpent", "ver", "lézard", "salamandre", "croco", "reptile"):
            torso = [{"length": 0.45, "radius": rad, "flex": 0.5} for _ in range(3)]
            limbs = [{"type": "leg_pair", "segment": s, "position": 0.6, "spread": 1.4, "splay": 0.9, "gait_offset": 0.5,
                      "links": [link(0.22, 0.5 * s)]} for s in (0, 2)] + [{"type": "tail", "segment": 2, "position": -1, "links": [link(0.4), link(0.3, 0.2)]}]
        else:  # quadrupède générique
            torso = [{"length": 0.4, "radius": rad, "flex": 0.2}, {"length": 0.4, "radius": rad, "flex": 0.2}]
            limbs = [{"type": "leg_pair", "segment": s, "position": 0.5 - s, "spread": 1.0, "splay": 0.3, "gait_offset": 0.5,
                      "links": [link(legs, 0.25 * s), link(legs * 0.8, 0.25 * s)]} for s in (0, 1)]
            if _has(d, "cou", "girafe", "tête"):
                limbs.append({"type": "neck", "segment": 0, "position": 1, "tilt": -0.4, "links": [link(0.35), link(0.25)]})
            if _has(d, "queue", "tail", "dragon"):
                limbs.append({"type": "tail", "segment": 1, "position": -1, "links": [link(0.35)]})
        mode = "sumo" if _has(d, "sumo", "combat", "pousse", "lutte", "bélier") else "chase" if _has(d, "chass", "poursui", "proie") else "run"
        name = "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()
        plan = {"name": name, "description": f"Créature dessinée à partir de : {user[:80]}", "rhythm_hz": 1.8 if fast else 1.3,
                "torso": torso, "limbs": limbs}
        return json.dumps({"plan": plan, "task": {"mode": mode, "objective": "avancer vite sans tomber" if mode == "run" else "gagner"}}, ensure_ascii=False)

    def _mutate(self, user, messages, rng):
        data = _last_json(user) or []
        plan = json.loads(json.dumps(data[0]["plan"])) if data else json.loads(self._design("défaut", messages, rng))["plan"]
        what = rng.choice(["legs", "rhythm", "phase", "swing"])
        for l in plan["limbs"]:
            for k in l["links"]:
                if what == "legs":
                    k["length"] = round(min(0.6, k["length"] * rng.uniform(1.0, 1.2)), 3)
                if what == "swing":
                    k["swing"] = round(min(1.2, k.get("swing", 0.5) * rng.uniform(0.9, 1.3)), 3)
                if what == "phase":
                    k["phase"] = round((k.get("phase", 0) + rng.uniform(-0.1, 0.1)) % 1, 3)
        if what == "rhythm":
            plan["rhythm_hz"] = round(min(3, max(0.5, plan.get("rhythm_hz", 1.4) * rng.uniform(0.85, 1.2))), 3)
        why = {"legs": "Des pattes plus longues allongent la foulée du meilleur individu.",
               "rhythm": "Le rythme du meilleur semble sous-exploité : je le modifie.",
               "phase": "Je décale légèrement les phases pour mieux coordonner les appuis.",
               "swing": "J'augmente l'amplitude des foulées pour gagner en vitesse."}[what]
        return json.dumps({"reasoning": why, "plan": plan}, ensure_ascii=False)

    # Récompenses -----------------------------------------------------------------------

    @staticmethod
    def _objective(messages) -> str:
        for m in messages:
            mm = re.search(r"Objectif( rappelé)? ?: (.*)", m["content"])
            if mm:
                return mm.group(2).lower()
        return ""

    def _reward(self, user, messages, rng):
        obj = self._objective(messages)
        w = round(rng.uniform(0.5, 2.0), 2)
        if _has(obj, "saut", "sauter", "bond", "jump", "haut"):
            body = f"  const air = s.airborne ? 1 : 0;\n  return {{ hauteur: {w} * Math.max(0, s.vy) * s.dt, envol: 0.5 * air * s.dt, debout: 0.3 * s.upright * s.dt }};"
            why = "Je récompense la vitesse verticale positive et le temps passé en l'air, sans oublier de rester debout."
        elif _has(obj, "recul", "arrière", "backward"):
            body = f"  return {{ recul: -{w} * s.vx * s.dt, debout: 0.3 * s.upright * s.dt, effort: -0.05 * s.effort * s.dt }};"
            why = "La vitesse vers -X est récompensée ; la stabilité est un bonus léger."
        elif _has(obj, "tourn", "pivot", "spin", "toupie"):
            body = f"  return {{ rotation: {w} * Math.abs(s.turnRate) * s.dt, sur_place: -0.5 * s.speed * s.dt, debout: 0.3 * s.upright * s.dt }};"
            why = "On récompense la vitesse de rotation et on pénalise le déplacement pour un pivot sur place."
        else:
            body = f"  return {{ avance: {w} * s.vx * s.dt, debout: 0.3 * s.upright * s.dt, effort: -0.1 * s.effort * s.dt }};"
            why = "La progression vers +X domine ; la posture et l'effort régularisent."
        if "Analyse" in user:
            why = "Réflexion : la composante principale domine bien ; j'ajuste son échelle et je garde la posture. " + why
        return f"{why}\n\n```javascript\nfunction reward(s, prev) {{\n{body}\n}}\n```"

    def _metric(self, user, messages, rng):
        obj = user.lower().split("objectif :")[-1]
        if _has(obj, "saut", "sauter", "bond", "jump", "haut"):
            expr = "m.maxHeight + 0.5 * m.airborneFrac - m.fallenFrac"
        elif _has(obj, "recul", "arrière", "backward"):
            expr = "-m.meanSpeed - m.fallenFrac"
        elif _has(obj, "tourn", "pivot", "spin", "toupie"):
            expr = "Math.abs(m.totalTurn) / m.seconds - 0.5 * m.distance / m.seconds - m.fallenFrac"
        else:
            expr = "m.meanSpeed - 0.3 * Math.abs(m.distanceZ) / m.seconds - m.fallenFrac"
        return f"```javascript\nfunction score(m) {{\n  if (m.broken) return -100;\n  return {expr};\n}}\n```"

    def _vision(self, user, messages, rng):
        n = sum(1 for part in user if isinstance(part, dict) and part.get("type") == "image_url")
        k = len(re.findall(r"↔", user[0]["text"])) if isinstance(user, list) else 2
        return json.dumps({"creatures": [{"image": i + 1, "axes": [round(rng.random(), 2) for _ in range(k)],
                                          "description": rng.choice(["trottine en zigzag", "rampe sur le ventre", "galope par bonds"])}
                                         for i in range(n)]}, ensure_ascii=False)

    # Curriculum ------------------------------------------------------------------------

    TASKS = [
        ("marcher", "avancer droit vers +X", "", "function reward(s) { return { avance: s.vx * s.dt, debout: 0.3 * s.upright * s.dt }; }",
         "function score(m) { return m.meanSpeed; }", 0.1),
        ("esquiver", "avancer malgré des ballons lancés de face", "function scenario(s, api) { if (s.step % 45 === 0) api.throwBall([s.x + 4, 0.6, s.z], [-7, 1, 0], 0.25, 3); }",
         "function reward(s) { return { avance: s.vx * s.dt, debout: 0.5 * s.upright * s.dt }; }", "function score(m) { return m.meanSpeed - m.fallenFrac; }", 0.05),
        ("tenir bon", "rester debout malgré des bousculades latérales", "function scenario(s, api) { if (s.step % 40 === 20) api.push([0, 0, 1.5]); }",
         "function reward(s) { return { debout: s.upright * s.dt, avance: 0.5 * s.vx * s.dt }; }", "function score(m) { return 1 - m.fallenFrac; }", 0.9),
        ("pivot", "tourner sur place", "", "function reward(s) { return { rotation: Math.abs(s.turnRate) * s.dt }; }",
         "function score(m) { return Math.abs(m.totalTurn) / m.seconds; }", 0.5),
    ]

    def _curriculum(self, user, messages, rng):
        done = re.findall(r"\] (.+?) \(parent", user)
        for name, desc, scen, rew, score, thr in self.TASKS:
            if name not in done:
                break
        learned = re.findall(r"\[APPRISE\] (.+?) \(parent", user)
        return json.dumps({"name": name, "description": desc, "why": "étape suivante logique", "mode": "run",
                           "parent": learned[-1] if learned else None, "scenario": scen, "reward": rew, "score": score,
                           "success": thr}, ensure_ascii=False)

    def _interest(self, user, messages, rng):
        return json.dumps({"interesting": True, "reason": "compétence différente des précédentes"})

    # Commentaire -----------------------------------------------------------------------

    def _comment(self, user, messages, rng):
        moments = _last_json(user) or []
        lines = []
        for m in moments:
            facts = m.get("faits", "")
            intro = rng.choice(["Incroyable !", "Regardez-moi ça !", "Quelle intensité !", "Oh là là !", "Attention !"])
            lines.append({"t": m.get("t", 0), "text": f"{intro} {facts}"[:200]})
        return json.dumps({"lines": lines}, ensure_ascii=False)
