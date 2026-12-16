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
(pôle de droite), et décris sa locomotion en moins de 10 mots.
Axes :
{axes}
Réponds uniquement par un JSON :
{{"creatures": [{{"image": 1, "axes": [<nombre>, ...], "description": "..."}}, ...]}}"""


class VisionElites:
    def __init__(self, llm: LLM, sim: Simulator, *, axes: list[tuple[str, str]], bins: int = 5, batch: int = 4,
                 seed: int = 1, log=print):
        self.llm, self.sim, self.axes, self.bins, self.batch = llm, sim, axes, bins, batch
        self.rng = random.Random(seed)
        self.log = log
        self.archive: dict[tuple, dict] = {}
        self.evaluations = 0
        self.history: list[dict] = []

    def describe(self, genomes: list[dict]) -> list[dict]:
        content = [{"type": "text", "text": VISION.format(axes="\n".join(f"{i + 1}. {a} (0) ↔ {b} (1)" for i, (a, b) in enumerate(self.axes)))}]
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
                if not isinstance(axes, list) or len(axes) != len(self.axes):
                    raise ValidationFailed([f"chaque créature doit avoir {len(self.axes)} valeurs dans `axes`"])
                try:
                    axes = [min(1.0, max(0.0, float(a))) for a in axes]
                except (TypeError, ValueError):
                    raise ValidationFailed(["les valeurs des axes doivent être des nombres entre 0 et 1"]) from None
                out.append({"axes": axes, "description": str(it.get("description", ""))[:120]})
            return out

        result, _ = ask_json(self.llm, [{"role": "user", "content": content}], validate=validate, task="vision", temperature=0.2, max_tokens=2000)
        return result

    def cell(self, axes: list[float]) -> tuple:
        return tuple(min(self.bins - 1, int(a * self.bins)) for a in axes)

    def add(self, genomes: list[dict], origin: str) -> None:
        fits = []
        for g in genomes:
            fits.append(self.sim.evaluate(g)["fitness"])
        keep = [(g, f) for g, f in zip(genomes, fits) if f > -1]
        if not keep:
            return
        try:
            labels = self.describe([g for g, _ in keep])
        except (ValidationFailed, Exception) as e:  # noqa: BLE001  un lot raté ne doit pas arrêter la recherche
            self.log(f"  lot ignoré : {str(e)[:100]}")
            return
        for (g, f), lab in zip(keep, labels):
            self.evaluations += 1
            key = self.cell(lab["axes"])
            old = self.archive.get(key)
            if old is None or f > old["fitness"]:
                self.archive[key] = {"cell": list(key), "axes": lab["axes"], "description": lab["description"], "fitness": f,
                                     "genome": g, "origin": origin}
        fit = [e["fitness"] for e in self.archive.values()]
        self.history.append({"evaluations": self.evaluations, "filled": len(fit), "best": max(fit), "mean": sum(fit) / len(fit)})
        self.log(f"  {self.evaluations:>3} évaluées · {len(fit)}/{self.bins ** len(self.axes)} cases · record {max(fit):.2f} m/s")

    def run(self, seeds: list[dict], generations: int = 10) -> dict:
        started = time.time()
        self.log("· graines")
        for i in range(0, len(seeds), self.batch):
            self.add(seeds[i:i + self.batch], "graine")
        for gen in range(generations):
            self.log(f"· génération {gen + 1}/{generations}")
            if not self.archive:
                break
            parents = [self.rng.choice(list(self.archive.values()))["genome"] for _ in range(self.batch)]
            children = []
            for p in parents:
                try:
                    children.append(self.sim.call("mutate", genome=p, seed=self.rng.randrange(1 << 30)))
                except SimError:
                    pass
            self.add(children, "mutation")
        cells = sorted(self.archive.values(), key=lambda e: e["cell"])
        return {"axes": [list(a) for a in self.axes], "bins": self.bins, "model": self.llm.model, "evaluations": self.evaluations,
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
             "![élites](mosaic.png)", "", "| case | vitesse (m/s) | description du modèle |", "|---|---|---|"]
    for e in sorted(result["cells"], key=lambda e: -e["fitness"]):
        lines.append(f"| {tuple(e['cell'])} | {e['fitness']:.2f} | {e['description']} |")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir
