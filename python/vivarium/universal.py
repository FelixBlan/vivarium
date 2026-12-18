"""Cerveau universel : un seul Transformer qui apprend, par imitation, à piloter tous les corps.

Chaque créature a d'abord son propre expert (PPO). On distille ensuite ces experts dans un réseau
commun avec DAgger : l'élève agit dans le simulateur, et l'expert du corps concerné indique à chaque
instant ce qu'il aurait fait. Le miroir exact de ``forward`` est dans ``src/core/transformer.ts``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .simulator import Simulator, decode, encode

GLOBAL_INPUTS, JOINT_INPUTS = 24, 22


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.qkv, self.out = RMSNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.norm2, self.up, self.down = RMSNorm(dim), nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1))
        mixed = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.out(mixed.transpose(1, 2).reshape(b, n, d))
        return x + self.down(self.up(self.norm2(x)).relu())


class UniversalBrain(nn.Module):
    def __init__(self, dim=64, heads=4, layers=2):
        super().__init__()
        self.config = {"kind": "transformer", "dim": dim, "heads": heads, "layers": layers}
        self.embed_global = nn.Linear(GLOBAL_INPUTS, dim)
        self.embed_joint = nn.Linear(JOINT_INPUTS, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm, self.head = RMSNorm(dim), nn.Linear(dim, 1)

    def forward(self, globals_, joints, mask):
        """``mask`` [lot, articulations] : vrai pour les articulations réelles. Sortie [lot, 1 + art.]."""
        x = torch.cat([self.embed_global(globals_.clamp(-5, 5))[:, None], self.embed_joint(joints)], 1)
        mask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))[..., 0]

    def to_json(self) -> dict:
        # L'ordre de déclaration des paramètres est aussi l'ordre de lecture côté TypeScript.
        weights = np.concatenate([p.detach().numpy().ravel() for p in self.parameters()])
        return {**self.config, "weights": encode(weights)}


class Dataset:
    """Transitions de corps différents, stockées bout à bout en demi-précision pour tenir en mémoire."""

    def __init__(self, dtype=np.float16):
        self.dtype = dtype
        self.globals, self.joints, self.targets, self.counts = [], [], [], []

    def add(self, response: dict):
        globals_ = decode(response["globals"]).reshape(-1, GLOBAL_INPUTS)
        n = len(globals_)
        joints, targets = decode(response["joints"]).reshape(-1, JOINT_INPUTS), decode(response["targets"]).reshape(n, -1)
        ordered = np.concatenate([targets[:, -1:], targets[:, :-1]], 1)  # tempo d'abord, sur le jeton global
        self.globals.append(torch.from_numpy(globals_.clip(-5, 5).astype(self.dtype)))
        self.joints.append(torch.from_numpy(joints.astype(self.dtype)))
        self.targets.append(torch.from_numpy(ordered.astype(self.dtype).ravel()))
        self.counts.append(torch.full((n,), len(joints) // n))

    def freeze(self):
        """Regroupe les morceaux reçus ; à appeler avant ``batch``."""
        for name in ("globals", "joints", "targets", "counts"):
            setattr(self, name, [torch.cat(getattr(self, name))])
        self.first = self.counts[0].cumsum(0) - self.counts[0]
        return self

    def __len__(self):
        return sum(map(len, self.counts))

    def batch(self, idx):
        """(globales, articulations, masque, cible), complétés à la taille du plus grand corps du lot."""
        counts, first = self.counts[0][idx, None], self.first[idx, None]
        slots = torch.arange(int(counts.max()))[None]
        mask = slots < counts
        joints = self.joints[0][first + slots.minimum(counts - 1)].float() * mask[..., None]
        slots = torch.arange(int(counts.max()) + 1)[None]
        wanted = self.targets[0][first + idx[:, None] + slots.minimum(counts)].float() * (slots <= counts)
        return self.globals[0][idx].float(), joints, mask, wanted


def imitation_loss(brain, globals_, joints, mask, wanted):
    weight = torch.cat([torch.ones_like(mask[:, :1]), mask], 1).float()
    return ((brain(globals_, joints, mask) - wanted).pow(2) * weight).sum() / weight.sum()


def perturb(genome: dict, rng, amount: float) -> dict:
    """Corps voisin : mêmes membres, proportions et démarche légèrement différentes."""
    def vary(value, key=None):
        if isinstance(value, dict):
            return {k: vary(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [vary(v) for v in value]
        if key in ("len", "rad", "amp", "freq"):
            return value * float(np.exp(amount * rng.normal()))
        if key in ("phase", "off", "pitch", "splay"):
            return value + 0.5 * amount * float(rng.normal())
        return value
    return vary(genome)


def distill(sim: Simulator, creatures: list[dict], rounds=6, steps=3000, epochs=3, batch=512, dim=64, layers=2,
            variety=0.0, log=print):
    """Renvoie (cerveau, courbe). Chaque tour ajoute des données puis réentraîne sur l'ensemble.

    ``steps`` : exemples par corps et par tour. ``variety`` : ampleur des variations de proportions.
    """
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    brain, data, curve = UniversalBrain(dim, layers=layers), Dataset(), []
    optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-3, weight_decay=1e-4)
    total, done = rounds * epochs, 0
    for r in range(rounds):
        student = brain.to_json() if r else None
        jobs = [{"cmd": "distill", "creature": {"genome": perturb(c["genome"], rng, variety * k)},
                 "expert": c["policies"]["chase"], "student": student, "steps": steps // 2, "seed": 1000 * r + 7 * k + i}
                for i, c in enumerate(creatures) for k in range(2)]
        for start in range(0, len(jobs), len(sim)):
            for response in sim.call_all(jobs[start:start + len(sim)]):
                data.add(response)
        data.freeze()
        for _ in range(epochs):
            losses, order = [], torch.randperm(len(data)).split(batch)
            for k, idx in enumerate(order):
                optimizer.param_groups[0]["lr"] = 1e-3 * (1 - 0.95 * (done + k / len(order)) / total)
                loss = imitation_loss(brain, *data.batch(idx))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
            done += 1
        curve.append({"samples": len(data), "loss": float(np.mean(losses))})
        log(f"  tour {r + 1}/{rounds}   {len(data)} exemples   erreur {np.mean(losses):.4f}")
    return brain, curve
