"""PPO (Proximal Policy Optimization) avec PyTorch, sur le simulateur parallèle."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .simulator import Simulator, decode, encode

# Les entrées de tâche (direction du but, ring...) sont déjà à l'échelle : on ne les normalise pas.
TASK = slice(12, 24)


@dataclass
class PPOConfig:
    steps: int = 3_000_000
    hidden: tuple[int, ...] = (64, 64)
    envs: int = 4                   # environnements par processus
    horizon: int = 256
    epochs: int = 6
    batch: int = 1024
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002
    target_kl: float = 0.012
    lr: float = 3e-4
    reward_scale: float = 0.1
    log_std: float = -1.0
    seed: int = 1
    reward: dict | None = field(default=None)  # voir docs/INTERFACE.md ; None : récompense par défaut


def mlp(sizes, last_gain):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(a, b)
        last = i == len(sizes) - 2
        nn.init.orthogonal_(linear.weight, last_gain if last else 1.0)
        nn.init.zeros_(linear.bias)
        layers += [linear] if last else [linear, nn.Tanh()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """Politique gaussienne, fonction de valeur et normalisation des observations."""

    def __init__(self, obs_size, action_size, hidden=(64, 64), log_std=-1.0):
        super().__init__()
        self.sizes = [obs_size, *hidden, action_size]
        self.policy = mlp(self.sizes, 0.01)
        self.value = mlp([obs_size, *hidden, 1], 0.1)
        self.log_std = nn.Parameter(torch.full((action_size,), float(log_std)))
        self.register_buffer("mean", torch.zeros(obs_size))
        self.register_buffer("std", torch.ones(obs_size))

    def normalize(self, obs):
        return ((obs - self.mean) / self.std).clamp(-5, 5)

    def log_prob(self, mu, actions):
        z = (actions - mu) / self.log_std.exp()
        return (-0.5 * z * z - self.log_std).sum(-1)  # à une constante près, comme côté simulateur

    def to_json(self) -> dict:
        """Format lu par ``src/core/policy.ts`` : poids puis biais, couche par couche."""
        weights = [p.detach().numpy().ravel() for p in self.policy.parameters()]
        return {"sizes": self.sizes, "weights": encode(np.concatenate(weights)),
                "mean": encode(self.mean.numpy()), "std": encode(self.std.numpy())}

    def load_json(self, data: dict):
        weights, k = torch.from_numpy(decode(data["weights"]).copy()), 0
        with torch.no_grad():
            for p in self.policy.parameters():
                p.copy_(weights[k:k + p.numel()].view_as(p))
                k += p.numel()
            self.mean.copy_(torch.from_numpy(decode(data["mean"]).copy()))
            self.std.copy_(torch.from_numpy(decode(data["std"]).copy()))


class RunningStats:
    def __init__(self, size):
        self.count, self.sum, self.square = 1e-4, np.zeros(size), np.full(size, 1e-4)

    def update(self, x):
        self.count += len(x)
        self.sum += x.sum(0, dtype=np.float64)
        self.square += (x.astype(np.float64) ** 2).sum(0)

    def apply_to(self, agent: Agent):
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.square / self.count - mean ** 2, 0.05 ** 2))
        mean[TASK], std[TASK] = 0, 1
        agent.mean.copy_(torch.from_numpy(mean))
        agent.std.copy_(torch.from_numpy(std))


def gae(rewards, values, next_values, ends, gamma, lam):
    """Estimation généralisée de l'avantage, sur des tableaux [environnement, temps].

    ``next_values`` vaut 0 après une vraie fin et la valeur estimée après une coupure de temps.
    """
    advantages, running = np.zeros_like(rewards), 0.0
    for t in reversed(range(rewards.shape[1])):
        delta = rewards[:, t] + gamma * next_values[:, t] - values[:, t]
        running = delta + gamma * lam * (1 - ends[:, t]) * running
        advantages[:, t] = running
    return advantages


def prepare(results, agent: Agent, cfg: PPOConfig):
    """Assemble les trajectoires de tous les processus en un lot d'entraînement."""
    no, na = agent.sizes[0], agent.sizes[-1]
    obs = np.concatenate([decode(r["obs"]).reshape(-1, no) for r in results])
    with torch.no_grad():
        value_of = lambda x: agent.value(agent.normalize(torch.from_numpy(np.array(x)))).numpy()[:, 0]
        values = value_of(obs).reshape(-1, cfg.horizon)
        after = np.zeros_like(values)
        after[:, :-1] = values[:, 1:]
        after[:, -1] = value_of(np.concatenate([decode(r["last"]).reshape(-1, no) for r in results]))
        done, cut = (np.concatenate([decode(r[k]) for r in results]).reshape(values.shape) for k in ("done", "cut"))
        after[done > 0] = 0
        if cut.any():
            after[cut > 0] = value_of(np.concatenate([decode(r["cutObs"]).reshape(-1, no) for r in results]))
    rewards = cfg.reward_scale * np.concatenate([decode(r["rewards"]) for r in results]).reshape(values.shape)
    advantages = gae(rewards, values, after, np.maximum(done, cut), cfg.gamma, cfg.lam)
    batch = {
        "obs": obs, "actions": np.concatenate([decode(r["actions"]).reshape(-1, na) for r in results]),
        "logp": np.concatenate([decode(r["logp"]) for r in results]),
        "advantages": ((advantages - advantages.mean()) / (advantages.std() + 1e-8)).ravel(),
        "returns": (advantages + values).ravel(),
    }
    return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in batch.items()}


def update(agent: Agent, optimizer, batch, cfg: PPOConfig, generator) -> float:
    """Plusieurs passages sur le lot ; s'arrête si la politique s'éloigne trop. Renvoie la KL."""
    obs, n, kl = agent.normalize(batch["obs"]), len(batch["obs"]), 0.0
    for _ in range(cfg.epochs):
        kls = []
        for idx in torch.randperm(n, generator=generator).split(cfg.batch):
            logp = agent.log_prob(agent.policy(obs[idx]), batch["actions"][idx])
            log_ratio = logp - batch["logp"][idx]
            ratio, adv = log_ratio.exp(), batch["advantages"][idx]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            value_loss = 0.5 * (agent.value(obs[idx])[:, 0] - batch["returns"][idx]).pow(2).mean()
            loss = policy_loss + value_loss - cfg.entropy * agent.log_std.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()
            kls.append((ratio - 1 - log_ratio).mean().item())
        kl = float(np.mean(kls))
        if kl > 2 * cfg.target_kl:
            break
    return kl


def train(sim: Simulator, creature: dict, mode: str, cfg: PPOConfig, opponents=(), start: dict | None = None,
          log=print) -> tuple[dict, list[dict]]:
    """Entraîne une créature. Renvoie (politique au format JSON, courbe d'apprentissage)."""
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    body = {"genome": creature["genome"]}
    sizes = sim.call(0, {"cmd": "sizes", "creature": body})
    agent = Agent(sizes["obs"], sizes["action"], cfg.hidden, -1.3 if start else cfg.log_std)
    stats = RunningStats(sizes["obs"])
    if start:
        agent.load_json(start)
    sim.call_all(lambda i: {"cmd": "init", "mode": mode, "creature": body, "opponents": list(opponents),
                            "envs": cfg.envs, "seed": cfg.seed * 1000 + i,
                            **({"reward": cfg.reward} if cfg.reward else {})})
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    per_iteration = len(sim) * cfg.envs * cfg.horizon
    iterations, curve, score = -(-cfg.steps // per_iteration), [], None
    for it in range(1, iterations + 1):
        request = {"cmd": "collect", "policy": agent.to_json(), "logStd": agent.log_std.tolist(),
                   "horizon": cfg.horizon}
        results = sim.call_all(lambda _, r=request: r)
        batch = prepare(results, agent, cfg)
        kl = update(agent, optimizer, batch, cfg, generator)
        lr = optimizer.param_groups[0]["lr"]
        lr = lr / 1.5 if kl > 1.5 * cfg.target_kl else lr * 1.2 if kl < cfg.target_kl / 1.5 else lr
        optimizer.param_groups[0]["lr"] = min(1e-3, max(3e-5, lr))
        if not start:  # figée quand on affine une politique existante
            stats.update(batch["obs"].numpy())
            stats.apply_to(agent)
        scores = [s for r in results for s in r["scores"]]
        if scores:
            score = np.mean(scores) if score is None else 0.8 * score + 0.2 * np.mean(scores)
        reward = float(np.mean([decode(r["rewards"]).mean() for r in results]))
        curve.append({"steps": it * per_iteration, "reward": round(reward, 4), "score": round(float(score or 0), 4)})
        if it % 25 == 0 or it == iterations:
            log(f"  {it * per_iteration / 1e6:5.2f} M pas   récompense {reward:6.2f}   score {score or 0:5.2f}   kl {kl:.4f}")
    return agent.to_json(), curve
