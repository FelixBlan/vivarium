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

GLOBAL_INPUTS, JOINT_INPUTS, MAX_JOINTS = 24, 22, 32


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
    """Transitions de corps différents, complétées à ``MAX_JOINTS`` articulations."""

    def __init__(self):
        self.parts: list[tuple[torch.Tensor, ...]] = []

    def add(self, response: dict):
        globals_ = decode(response["globals"]).reshape(-1, GLOBAL_INPUTS)
        n = len(globals_)
        joints, targets = decode(response["joints"]).reshape(n, -1, JOINT_INPUTS), decode(response["targets"]).reshape(n, -1)
        k = joints.shape[1]
        padded, mask = np.zeros((n, MAX_JOINTS, JOINT_INPUTS), np.float32), np.zeros((n, MAX_JOINTS), bool)
        wanted = np.zeros((n, MAX_JOINTS + 1), np.float32)
        padded[:, :k], mask[:, :k] = joints, True
        wanted[:, 0], wanted[:, 1:k + 1] = targets[:, -1], targets[:, :-1]  # tempo sur le jeton global
        self.parts.append(tuple(map(torch.from_numpy, (globals_.copy(), padded, mask, wanted))))

    def tensors(self):
        return [torch.cat(columns) for columns in zip(*self.parts)]


def imitation_loss(brain, globals_, joints, mask, wanted):
    weight = torch.cat([torch.ones_like(mask[:, :1]), mask], 1).float()
    return ((brain(globals_, joints, mask) - wanted).pow(2) * weight).sum() / weight.sum()


def distill(sim: Simulator, creatures: list[dict], rounds=6, steps=1500, epochs=3, batch=512, log=print):
    """Renvoie (cerveau, courbe). Chaque tour ajoute des données puis réentraîne sur l'ensemble."""
    torch.manual_seed(0)
    brain, data, curve = UniversalBrain(), Dataset(), []
    optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-3, weight_decay=1e-4)
    total = rounds * epochs
    for r in range(rounds):
        student = brain.to_json() if r else None
        jobs = [{"cmd": "distill", "creature": {"genome": c["genome"]}, "expert": c["policies"]["chase"],
                 "student": student, "steps": steps, "seed": 1000 * r + 7 * k + i}
                for i, c in enumerate(creatures) for k in range(2)]
        for start in range(0, len(jobs), len(sim)):
            for response in sim.call_all(jobs[start:start + len(sim)]):
                data.add(response)
        tensors = data.tensors()
        for epoch in range(epochs):
            optimizer.param_groups[0]["lr"] = 1e-3 * (1 - 0.9 * (r * epochs + epoch) / total)
            losses = []
            for idx in torch.randperm(len(tensors[0])).split(batch):
                loss = imitation_loss(brain, *(t[idx] for t in tensors))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
        curve.append({"samples": len(tensors[0]), "loss": float(np.mean(losses))})
        log(f"  tour {r + 1}/{rounds}   {len(tensors[0])} exemples   erreur {np.mean(losses):.4f}")
    return brain, curve
