"""MAP-Elites dont les axes de diversité sont décrits en langage naturel et notés par un modèle
de vision (dans l'esprit de QDHF / « Quality-Diversity through AI feedback », 2023).

Le MAP-Elites du cœur range les créatures par nombre de membres et par masse : des mesures
faciles à calculer mais pauvres. Ici on choisit des axes qui parlent à un humain, par exemple
« rampe ↔ galope » et « trapu ↔ élancé » : chaque créature est filmée (planche d'images), le
modèle de vision la place sur chaque axe, et l'archive garde la plus rapide de chaque case.
On obtient une faune variée selon des critères qu'aucune formule ne capture simplement.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from .config import OUT_DIR
from .jsonio import ValidationFailed, ask_json
from .providers import LLM
from .render import Canvas, data_url, filmstrip, png_bytes
from .sim import SimError, Simulator, round_genome

VISION = """Tu es un éthologue qui classe des créatures virtuelles d'après leur façon de bouger.
Chaque image est une planche : rangée du haut = vue de côté (le sol est la ligne horizontale),
rangée du bas = vue de dessus ; le temps avance de gauche à droite sur 4 secondes ; la caméra suit
la créature, les traits verticaux fins sont des repères fixes du sol tous les 0,5 m (s'ils défilent,
la créature avance). Torse en rouge, membres en bleu.
Pour chaque créature, place-la sur chaque axe par un nombre entre 0 (pôle de gauche) et 1
(pôle de droite), décris sa locomotion en moins de 10 mots, et donne-lui un nom d'espèce
court et évocateur (un seul mot, inventé).
Axes :
{axes}
Réponds uniquement par un JSON :
{{"creatures": [{{"image": 1, "axes": [<nombre>, ...], "description": "...", "name": "..."}}, ...]}}"""


def _rank(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else None


class VisionElites:
    def __init__(self, llm: LLM, sim: Simulator, *, axes: list[tuple[str, str]], bins: int = 3, batch: int = 4,
                 seed: int = 1, ratings: int = 2, design_every: int = 0, metric_axes: dict | None = None, log=print):
        self.llm, self.sim, self.axes, self.bins, self.batch = llm, sim, axes, bins, batch
        # Axes mesurés par la physique plutôt qu'à l'œil : {indice: (mesure, min, max)}.
        self.metric_axes = metric_axes or {}
        self.vision_idx = [i for i in range(len(axes)) if i not in self.metric_axes]
        self.ratings, self.design_every = max(1, ratings), design_every
        self.designs: list[dict] = []
        self.rng = random.Random(seed)
        self._seed = seed
        self.log = log
        self.archive: dict[tuple, dict] = {}
        self.evaluations = 0
        self.history: list[dict] = []

    def describe(self, genomes: list[dict]) -> list[dict]:
        vaxes = [self.axes[i] for i in self.vision_idx]
        listed = "\n".join(f"{i + 1}. {a} (0) ↔ {b} (1)" for i, (a, b) in enumerate(vaxes)) or "(aucun : laisse `axes` vide)"
        content = [{"type": "text", "text": VISION.format(axes=listed)}]
        for i, g in enumerate(genomes):
            frames = self.sim.call("film", creatures=[{"genome": g}], seconds=4, frames=6)["frames"]
            content += [{"type": "text", "text": f"Image {i + 1} :"}, {"type": "image_url", "image_url": {"url": data_url(filmstrip(frames))}}]

        def validate(v):
            items = v.get("creatures") if isinstance(v, dict) else None
            if not isinstance(items, list) or len(items) != len(genomes):
                raise ValidationFailed([f"il faut exactement {len(genomes)} créatures dans `creatures`"])
            out = []
            for it in sorted(items, key=lambda x: x.get("image", 0) if isinstance(x, dict) else 0):
                axes = it.get("axes") if isinstance(it, dict) else None
                if not isinstance(axes, list) or len(axes) != len(vaxes):
                    raise ValidationFailed([f"chaque créature doit avoir {len(vaxes)} valeurs dans `axes`"])
                try:
                    axes = [min(1.0, max(0.0, float(a))) for a in axes]
                except (TypeError, ValueError):
                    raise ValidationFailed(["les valeurs des axes doivent être des nombres entre 0 et 1"]) from None
                out.append({"axes": axes, "description": str(it.get("description", ""))[:120], "name": str(it.get("name", ""))[:30]})
            return out

        result, _ = ask_json(self.llm, [{"role": "user", "content": content}], validate=validate, task="vision", temperature=0.2, max_tokens=2000)
        return result

    def cell(self, axes: list[float]) -> tuple:
        return tuple(min(self.bins - 1, int(a * self.bins)) for a in axes)

    def rate(self, genomes: list[dict]) -> list[dict]:
        """Moyenne de plusieurs notations, chacune avec les images dans un ordre différent :
        réduit le bruit du juge et l'effet de position dans le lot."""
        runs = []
        for k in range(self.ratings):
            order = list(range(len(genomes)))
            if k:
                self.rng.shuffle(order)
            try:
                labels = self.describe([genomes[i] for i in order])
            except Exception as e:  # noqa: BLE001
                self.log(f"  notation ratée : {str(e)[:80]}")
                continue
            back = [None] * len(genomes)
            for pos, i in enumerate(order):
                back[i] = labels[pos]
            runs.append(back)
        if not runs:
            raise ValidationFailed(["aucune notation valide"])
        out = []
        nv = len(self.vision_idx)
        for i in range(len(genomes)):
            vals = [r[i]["axes"] for r in runs]
            vmean = [sum(v[k] for v in vals) / len(vals) for k in range(nv)]
            vspread = [max(v[k] for v in vals) - min(v[k] for v in vals) for k in range(nv)]
            axes, spread, measured = [0.0] * len(self.axes), [0.0] * len(self.axes), {}
            for k, idx in enumerate(self.vision_idx):
                axes[idx], spread[idx] = vmean[k], vspread[k]
            if self.metric_axes:
                m = self.sim.rollout(genomes[i], seconds=8)["metrics"]
                for idx, (key, lo, hi) in self.metric_axes.items():
                    v = m.get(key) or 0.0
                    measured[key] = round(v, 4)
                    axes[idx] = min(1.0, max(0.0, (v - lo) / (hi - lo)))
            out.append({"axes": axes, "spread": spread, "measured": measured, "ratings": len(vals),
                        "description": runs[0][i]["description"], "name": runs[0][i].get("name", "")})
        return out

    def target_prompt(self, cell: tuple) -> str:
        words = []
        for k, (a, b) in enumerate(self.axes):
            c = (cell[k] + 0.5) / self.bins
            words.append(f"nettement {b}" if c > 0.66 else f"nettement {a}" if c < 0.34 else f"entre « {a} » et « {b} »")
        return "Une créature " + " ; ".join(words) + ". Dessine un corps qui rende ce style évident à l'œil."

    def design_for_empty(self) -> list[dict]:
        """Le LLM dessine une créature pour une case vide : il sert d'« émetteur » d'exploration."""
        from .designer import design
        import itertools
        empty = [c for c in itertools.product(range(self.bins), repeat=len(self.axes)) if c not in self.archive]
        if not empty:
            return []
        target = self.rng.choice(empty)
        prompt = self.target_prompt(target)
        try:
            creature = design(prompt, self.llm, self.sim, tune=60, seed=self.rng.randrange(1000), log=lambda m: None)
        except Exception as e:  # noqa: BLE001
            self.log(f"  dessin raté pour la case {target} : {str(e)[:80]}")
            self.designs.append({"target": list(target), "prompt": prompt, "error": str(e)[:200]})
            return []
        self.log(f"  Gemini dessine « {creature['name']} » pour la case {target}")
        self.designs.append({"target": list(target), "prompt": prompt, "name": creature["name"], "genome": creature["genome"]})
        return [creature["genome"]]

    def add(self, genomes: list[dict], origin: str, targets: list | None = None) -> None:
        fits = []
        for g in genomes:
            fits.append(self.sim.evaluate(g)["fitness"])
        keep = [(g, f) for g, f in zip(genomes, fits) if f > -1]
        if not keep:
            return
        try:
            labels = self.rate([g for g, _ in keep])
        except (ValidationFailed, Exception) as e:  # noqa: BLE001  un lot raté ne doit pas arrêter la recherche
            self.log(f"  lot ignoré : {str(e)[:100]}")
            return
        for (g, f), lab in zip(keep, labels):
            self.evaluations += 1
            key = self.cell(lab["axes"])
            for d in self.designs:
                if d.get("genome") is g:
                    d["obtained"], d["axes"] = list(key), [round(a, 3) for a in lab["axes"]]
            old = self.archive.get(key)
            if old is None or f > old["fitness"]:
                self.archive[key] = {"cell": list(key), "axes": lab["axes"], "spread": lab.get("spread"), "measured": lab.get("measured"),
                                     "name": lab.get("name", ""), "description": lab["description"], "fitness": f,
                                     "genome": g, "origin": origin}
        fit = [e["fitness"] for e in self.archive.values()]
        self.history.append({"evaluations": self.evaluations, "filled": len(fit), "best": max(fit), "mean": sum(fit) / len(fit)})
        self.log(f"  {self.evaluations:>3} évaluées · {len(fit)}/{self.bins ** len(self.axes)} cases · record {max(fit):.2f} m/s")

    # Contrôles d'honnêteté ------------------------------------------------------------

    def audit(self, max_items: int = 8) -> dict:
        """1) Stabilité : on refait noter les élites dans un autre ordre et on mesure l'écart.
        2) Validité : corrélation (Spearman) entre chaque axe et des mesures physiques simples."""
        elites = sorted(self.archive.values(), key=lambda e: -e["fitness"])[:max_items]
        order = elites[:]
        self.rng.shuffle(order)
        again = []
        for i in range(0, len(order), self.batch):
            chunk = order[i:i + self.batch]
            try:
                labels = self.rate([e["genome"] for e in chunk])
            except Exception as e:  # noqa: BLE001
                self.log(f"  re-notation ratée : {str(e)[:80]}")
                continue
            again += [(e, lab) for e, lab in zip(chunk, labels)]
        diffs = [[abs(e["axes"][k] - lab["axes"][k]) for (e, lab) in again] if k in self.vision_idx else [] for k in range(len(self.axes))]
        stability = {"items": len(again), "meanAbsDiff": [round(sum(d) / len(d), 3) if d else None for d in diffs],
                     "sameCell": round(sum(self.cell(lab["axes"]) == tuple(e["cell"]) for e, lab in again) / len(again), 3) if again else None}

        keys = ["meanHeight", "restHeight", "airborneFrac", "meanSpeed", "meanEffort", "fallenFrac"]
        rows = []
        for e in self.archive.values():
            m = self.sim.rollout(e["genome"], seconds=8)["metrics"]
            rows.append((e["axes"], {k: m.get(k) for k in keys}, self.sim.check(e["genome"])))
        corr = {}
        for k_axis, (a, b) in enumerate(self.axes):
            name = f"{a} ↔ {b}"
            corr[name] = {}
            for key in keys + ["parts", "mass"]:
                xs, ys = [], []
                for axes, m, chk in rows:
                    v = chk.get(key) if key in ("parts", "mass") else m.get(key)
                    if v is not None:
                        xs.append(axes[k_axis]); ys.append(v)
                corr[name][key] = _spearman(xs, ys)
        return {"stability": stability, "spearman": corr, "n": len(rows)}

    def run(self, seeds: list[dict], generations: int = 10) -> dict:
        started = time.time()
        self.log("· graines")
        for i in range(0, len(seeds), self.batch):
            self.add(seeds[i:i + self.batch], "graine")
        for gen in range(generations):
            self.log(f"· génération {gen + 1}/{generations}")
            if not self.archive:
                break
            n_mut = self.batch
            designed = []
            if self.design_every and (gen + 1) % self.design_every == 0:
                designed = self.design_for_empty()
                n_mut -= len(designed)
            parents = [self.rng.choice(list(self.archive.values()))["genome"] for _ in range(n_mut)]
            children = list(designed)
            for p in parents:
                try:
                    children.append(self.sim.call("mutate", genome=p, seed=self.rng.randrange(1 << 30)))
                except SimError:
                    pass
            self.add(children[:len(designed)], "dessinée par le LLM") if designed else None
            self.add(children[len(designed):], "mutation")
        self.log("· contrôles : re-notation et corrélations physiques")
        audit = self.audit()
        cells = sorted(self.archive.values(), key=lambda e: e["cell"])
        return {"settings": {"seed": self._seed, "bins": self.bins, "batch": self.batch, "generations": generations, "seeds": len(seeds),
                             "ratings": self.ratings, "designEvery": self.design_every,
                             "metricAxes": {str(k): {"metric": v[0], "min": v[1], "max": v[2]} for k, v in self.metric_axes.items()},
                             "film": {"seconds": 4, "frames": 6}, "fitness": "score de course du cœur (evaluate, 10 s)"},
                "audit": audit,
                "designs": [{k: v for k, v in d.items() if k != "genome"} for d in self.designs],
                "axes": [list(a) for a in self.axes], "bins": self.bins, "model": self.llm.model, "evaluations": self.evaluations,
                "history": self.history, "cells": [{**c, "genome": round_genome(c["genome"])} for c in cells],
                "llm": self.llm.stats.as_dict(), "seconds": round(time.time() - started, 1)}


def mosaic(result: dict, sim: Simulator, cell: int = 120) -> bytes:
    """Grille des élites (2 premiers axes) : chaque case montre l'élite vue de côté."""
    bins = result["bins"]
    c = Canvas(cell * bins, cell * bins)
    for e in result["cells"]:
        x, y = e["cell"][0], (e["cell"][1] if len(e["cell"]) > 1 else 0)
        frames = sim.call("film", creatures=[{"genome": e["genome"]}], seconds=2, frames=2)["frames"]
        a = frames[-1]["agents"][0]
        cx = a["com"]["x"]
        ox, oy = x * cell, (bins - 1 - y) * cell
        ground = oy + int(cell * 0.8)
        c.rect(ox, ground, ox + cell, ground + 1, (120, 110, 95))
        for p in sorted(a["parts"], key=lambda p: -(p["a"][2] + p["b"][2])):
            col = (196, 84, 56) if p["kind"] == "torso" else (64, 112, 170)
            s = 55
            c.capsule(ox + cell / 2 + (p["a"][0] - cx) * s, ground - p["a"][1] * s, ox + cell / 2 + (p["b"][0] - cx) * s,
                      ground - p["b"][1] * s, p["r"] * s, col)
    for i in range(bins + 1):
        c.rect(i * cell, 0, i * cell + 1, cell * bins, (180, 170, 150))
        c.rect(0, i * cell, cell * bins, i * cell + 1, (180, 170, 150))
    return png_bytes(c.w, c.h, c.px)


def save_vision(result: dict, sim: Simulator, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or OUT_DIR / "vision-elites"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "archive.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "mosaic.png").write_bytes(mosaic(result, sim))
    ax = result["axes"]
    lines = [f"# MAP-Elites jugé par un modèle de vision", "",
             f"Axes : **{ax[0][0]} ↔ {ax[0][1]}** (horizontal)" + (f", **{ax[1][0]} ↔ {ax[1][1]}** (vertical, bas → haut)" if len(ax) > 1 else ""),
             f"Modèle `{result['model']}` · {result['evaluations']} créatures notées · {len(result['cells'])} cases remplies", "",
             "![élites](mosaic.png)", "", "| case | vitesse (m/s) | nom donné par le modèle | description du modèle |", "|---|---|---|---|"]
    for e in sorted(result["cells"], key=lambda e: -e["fitness"]):
        lines.append(f"| {tuple(e['cell'])} | {e['fitness']:.2f} | {e.get('name', '')} | {e['description']} |")
    au = result.get("audit")
    if au:
        st = au["stability"]
        same = "—" if st["sameCell"] is None else f"{100 * st['sameCell']:.0f} %"
        diffs = ", ".join("—" if d is None else f"{d:.2f}" for d in st["meanAbsDiff"])
        lines += ["", "## Contrôles", "",
                  f"Re-notation de {st['items']} élites dans un autre ordre : écart moyen par axe {diffs} "
                  f"(échelle 0-1), même case dans {same} des cas.", "",
                  f"Corrélation de Spearman entre chaque axe et des mesures physiques ({au['n']} élites) :", ""]
        keys = list(next(iter(au["spearman"].values())).keys())
        lines += ["| axe | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for axis, row in au["spearman"].items():
            lines.append(f"| {axis} | " + " | ".join("—" if row[k] is None else f"{row[k]:+.2f}" for k in keys) + " |")
    ds = result.get("designs") or []
    if ds:
        ok = [d for d in ds if "obtained" in d]
        hits = sum(d["obtained"] == d["target"] for d in ok)
        lines += ["", "## Créatures dessinées par le LLM pour les cases vides", "",
                  f"{len(ds)} demandes, {len(ok)} créatures valides, {hits} tombées dans la case visée.", "",
                  "| case visée | case obtenue | créature |", "|---|---|---|"]
        for d in ds:
            lines.append(f"| {tuple(d['target'])} | {tuple(d['obtained']) if 'obtained' in d else 'échec'} | {d.get('name', d.get('error', ''))[:60]} |")
    st = result.get("settings", {})
    lines += ["", f"Réglages : graine {st.get('seed')}, {st.get('seeds')} graines de départ, {st.get('generations')} générations "
              f"de {st.get('batch')} enfants, grille {result['bins']}×{result['bins']}, "
              f"{st.get('ratings', 1)} notation(s) moyennée(s) par créature, dessin LLM toutes les {st.get('designEvery') or '—'} générations."]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir
