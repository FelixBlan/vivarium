"""Ligue de sumo : auto-apprentissage contre un vivier d'adversaires, puis classement Elo."""

from __future__ import annotations

import numpy as np

from .simulator import Simulator


def fit_elo(scores: np.ndarray, games: np.ndarray, iterations=4000) -> np.ndarray:
    """Elo de moyenne 1000 par maximum de vraisemblance (modèle de Bradley-Terry).

    ``scores[i, j]`` : points pris par i contre j ; une partie nulle fictive par duel évite les
    écarts infinis quand un camp gagne tout.
    """
    n = len(scores)
    off = ~np.eye(n, dtype=bool)
    total = (scores + 0.5 * off).sum(axis=1)
    count = games + 1.0 * off
    strength = np.ones(n)
    for _ in range(iterations):
        strength = total / (count / (strength[:, None] + strength)).sum(axis=1)
        strength /= np.exp(np.log(strength).mean())
    return 1000 + 400 * np.log10(strength)


def tournament(sim: Simulator, creatures: list[dict], fights=40, seed=10_000) -> tuple[np.ndarray, np.ndarray]:
    """Toutes les paires, ``fights`` combats chacune en échangeant les côtés. Renvoie (points, Elo)."""
    n = len(creatures)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    seeds = [seed + k for k in range(fights // 2)]
    scores = np.zeros((n, n))
    for start in range(0, len(pairs), len(sim)):
        chunk = pairs[start:start + len(sim)]
        results = sim.call_all([{"cmd": "match", "a": creatures[i], "b": creatures[j], "seeds": seeds}
                                for i, j in chunk])
        for (i, j), r in zip(chunk, results):
            winners = np.array(r["winners"])
            scores[i, j] += (winners == 0).sum() + 0.5 * (winners == -1).sum()
            scores[j, i] += (winners == 1).sum() + 0.5 * (winners == -1).sum()
    games = np.where(np.eye(n, dtype=bool), 0, 2 * len(seeds))
    return scores / np.maximum(games, 1), fit_elo(scores, games)
