"""Le cerveau : un petit Transformer, un jeton par articulation plus un jeton pour tout le corps."""

import base64

import numpy as np
import torch
from torch import nn

GLOBAL_INPUTS, JOINT_INPUTS, MAX_DOFS = 20, 36, 24


class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.qkv, self.out = Norm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.norm2, self.up, self.down = Norm(dim), nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)

    def forward(self, x, hidden):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        score = q @ k.transpose(-1, -2) * (d // self.heads) ** -0.5
        mixed = score.masked_fill(hidden, -1e9).softmax(-1) @ v
        x = x + self.out(mixed.transpose(1, 2).reshape(b, n, d))
        return x + self.down(self.up(self.norm2(x)).relu())


class Brain(nn.Module):
    def __init__(self, dim=64, heads=4, layers=2):
        super().__init__()
        self.config = {"dim": dim, "heads": heads, "layers": layers}
        self.embed_global = nn.Linear(GLOBAL_INPUTS, dim)
        self.embed_joint = nn.Linear(JOINT_INPUTS, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = Norm(dim)
        self.head = nn.Linear(dim, 1)          # commande de chaque articulation
        self.head_tempo = nn.Linear(dim, 1)
        # Sert seulement a l'entrainement.
        self.head_value = nn.Linear(dim, 1)
        self.log_std = nn.Parameter(torch.tensor([-0.7, -1.0]))
        with torch.no_grad():
            for h in (self.head, self.head_tempo):
                h.weight *= 0.05
                h.bias.zero_()

    def forward(self, globals_, joints, counts):
        """Renvoie (commandes [lot, articulations + tempo], valeur)."""
        n = joints.shape[1]
        hidden = torch.arange(n + 1)[None] > counts[:, None]
        x = torch.cat([self.embed_global(globals_)[:, None], self.embed_joint(joints)], 1)
        for block in self.blocks:
            x = block(x, hidden[:, None, None])
        x = self.norm(x)
        return torch.cat([self.head(x[:, 1:])[..., 0], self.head_tempo(x[:, 0])], 1), self.head_value(x[:, 0])[:, 0]

    def to_json(self):
        weights = {}
        for name, p in self.named_parameters():
            if not name.startswith(("head_value", "log_std")):
                weights[name] = {"shape": list(p.shape),
                                 "data": base64.b64encode(p.detach().numpy().astype("<f4").tobytes()).decode()}
        return {**self.config, "weights": weights}


def split(frame):
    """Découpe une trame du simulateur : (mesures, globales, jetons)."""
    head = frame[:, :6]
    g = frame[:, 6:6 + GLOBAL_INPUTS]
    return head, g, frame[:, 6 + GLOBAL_INPUTS:].reshape(len(frame), MAX_DOFS, JOINT_INPUTS)


FRAME = 6 + GLOBAL_INPUTS + MAX_DOFS * JOINT_INPUTS


def to_sim(actions, counts):
    """Le simulateur veut le tempo juste après la derniere articulation du corps."""
    n = actions.shape[1] - 1
    out = np.zeros((len(actions), MAX_DOFS + 1), np.float32)
    out[:, :n] = actions[:, :n]
    out[np.arange(len(actions)), counts] = actions[:, n]
    return out
