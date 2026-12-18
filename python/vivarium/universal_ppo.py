"""PPO pour le cerveau universel : un seul Transformer, affiné par renforcement sur tous les corps à la fois.

La distillation copie des experts aux démarches sans rapport entre elles ; l'apprentissage conjoint
(comme MetaMorph, Gupta et al. 2022) cherche au contraire un contrôleur commun. On part d'un cerveau
distillé et on garde son architecture : la politique reste exactement ce que calcule
``src/core/transformer.ts``.

Choix de conception :

- Bruit d'exploration : deux écarts types appris, partagés par tous les corps, l'un pour les commandes
  d'articulation, l'autre pour le tempo. Un vecteur par action n'aurait pas de sens d'un corps à
  l'autre, et un écart type calculé par le réseau changerait le format lu par TypeScript.
- Fonction de valeur : un second petit Transformer (le « critique »), qui lit les mêmes jetons et
  répond sur le jeton global. Séparé de la politique, il n'altère pas les poids distillés et n'a pas
  besoin d'exister côté TypeScript. Il est d'abord entraîné seul quelques itérations (``warmup``),
  pour que les premiers avantages ne dégradent pas une politique déjà correcte.
- Lots de tailles variables : chaque pas est complété jusqu'au plus grand corps du mini-lot, avec un
  masque ; les log-probabilités ne comptent que les sorties réelles (tempo + articulations).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .ppo import gae
from .simulator import Simulator, decode, encode
from .universal import GLOBAL_INPUTS, JOINT_INPUTS, Block, RMSNorm, UniversalBrain


@dataclass
class FinetuneConfig:
    steps: int = 20_000_000
    envs: int = 1                   # environnements par corps
    horizon: int = 256
    epochs: int = 4
    batch: int = 512
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002
    target_kl: float = 0.012
    lr: float = 3e-5                # politique : adapté ensuite selon la KL, entre lr_min et lr_max
    lr_min: float = 3e-6
    lr_max: float = 3e-4
    critic_lr: float = 3e-4
    reward_scale: float = 0.1
    log_std: tuple[float, float] = (-1.3, -1.3)  # articulations, tempo
    warmup: int = 4                 # itérations où seul le critique apprend
    critic_dim: int = 32
    critic_layers: int = 1
    seed: int = 1


def load_brain(data: dict) -> UniversalBrain:
    """Relit le JSON de ``UniversalBrain.to_json`` (paramètres dans l'ordre de déclaration)."""
    brain = UniversalBrain(data["dim"], data["heads"], data["layers"])
    weights, k = torch.from_numpy(decode(data["weights"]).copy()), 0
    with torch.no_grad():
        for p in brain.parameters():
            p.copy_(weights[k:k + p.numel()].view_as(p))
            k += p.numel()
    if k != len(weights):
        raise ValueError("nombre de poids incohérent avec la configuration du cerveau")
    return brain


class Critic(nn.Module):
    """Estimation de la valeur d'un état : même lecture du corps que le cerveau, en plus petit."""

    def __init__(self, dim=32, heads=2, layers=1):
        super().__init__()
        self.embed_global = nn.Linear(GLOBAL_INPUTS, dim)
        self.embed_joint = nn.Linear(JOINT_INPUTS, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm, self.head = RMSNorm(dim), nn.Linear(dim, 1)

    def forward(self, globals_, joints, mask):
        x = torch.cat([self.embed_global(globals_.clamp(-5, 5))[:, None], self.embed_joint(joints)], 1)
        mask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x[:, 0]))[:, 0]

    def to_json(self) -> str:
        return encode(np.concatenate([p.detach().numpy().ravel() for p in self.parameters()]))

    def load_json(self, text: str):
        weights, k = torch.from_numpy(decode(text).copy()), 0
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(weights[k:k + p.numel()].view_as(p))
                k += p.numel()


def log_prob(brain, log_std, globals_, joints, mask, actions):
    """Log-densité gaussienne des actions (ordre PyTorch : tempo puis articulations), sur les sorties réelles.

    À une constante près, comme côté simulateur. ``log_std`` : [articulations, tempo].
    """
    mu = brain(globals_, joints, mask)
    real = torch.cat([torch.ones_like(mask[:, :1]), mask], 1).float()
    spread = torch.cat([log_std[1:2], log_std[:1].expand(mask.shape[1])])
    z = (actions - mu) / spread.exp()
    return ((-0.5 * z * z - spread) * real).sum(-1)


def padded(flat, first, counts, size):
    """Pour chaque pas, les lignes ``flat[first : first + count]``, complétées par des zéros jusqu'à ``size``."""
    slots = np.arange(size)[None]
    mask = slots < counts[:, None]
    if not len(flat):
        return np.zeros((len(counts), size, *flat.shape[1:]), np.float32), mask
    rows = flat[np.minimum(first[:, None] + slots, len(flat) - 1)]
    return rows * (mask[..., None] if rows.ndim == 3 else mask), mask


def tokens(globals_, joints, counts):
    """Entrées du réseau complétées : (globales, jetons [pas, art. max, JOINT_INPUTS], masque)."""
    globals_ = globals_.reshape(-1, GLOBAL_INPUTS)
    joints = joints.reshape(-1, JOINT_INPUTS)
    first = np.cumsum(counts) - counts
    padded_joints, mask = padded(joints, first, counts, int(counts.max(initial=1)))
    return torch.from_numpy(globals_.copy()), torch.from_numpy(padded_joints.astype(np.float32)), torch.from_numpy(mask)


def unpack(results, horizon):
    """Assemble les réponses ``collectBrain`` : entrées complétées, actions dans l'ordre PyTorch, etc."""
    cat = lambda key: np.concatenate([decode(r[key]) for r in results])
    counts = cat("counts").astype(np.int64)
    globals_, joints, mask = tokens(cat("globals"), cat("joints"), counts)
    # Actions du simulateur : articulations puis tempo ; PyTorch met le tempo d'abord.
    flat, size = cat("actions"), mask.shape[1]
    first = np.cumsum(counts + 1) - (counts + 1)
    moves, _ = padded(flat, first, counts, size)
    actions = np.concatenate([flat[first + counts][:, None], moves], 1)
    dofs = [np.asarray(r["dofs"], np.int64) for r in results]
    cut = [decode(r["cut"]) for r in results]
    # Corps de chaque épisode coupé : les pas sont rangés environnement par environnement.
    cut_counts = np.concatenate([d[np.flatnonzero(c) // horizon] for d, c in zip(dofs, cut)])
    return {
        "inputs": (globals_, joints, mask), "counts": torch.from_numpy(counts),
        "actions": torch.from_numpy(actions.astype(np.float32)), "logp": torch.from_numpy(cat("logp").copy()),
        "rewards": cat("rewards"), "done": cat("done"), "cut": np.concatenate(cut),
        "last": tokens(cat("lastGlobals"), cat("lastJoints"), np.concatenate(dofs)),
        "cutInputs": tokens(cat("cutGlobals"), cat("cutJoints"), cut_counts) if len(cut_counts) else None,
    }


@torch.no_grad()
def values_of(critic, inputs, chunk=4096):
    globals_, joints, mask = inputs
    return np.concatenate([critic(globals_[i:i + chunk], joints[i:i + chunk], mask[i:i + chunk]).numpy()
                           for i in range(0, len(globals_), chunk)])


def prepare(results, critic, cfg: FinetuneConfig):
    """Lot d'entraînement : avantages (GAE) et retours, avec amorçage après l'horizon et les coupures."""
    data = unpack(results, cfg.horizon)
    values = values_of(critic, data["inputs"]).reshape(-1, cfg.horizon)
    after = np.zeros_like(values)
    after[:, :-1] = values[:, 1:]
    after[:, -1] = values_of(critic, data["last"])
    done, cut = data["done"].reshape(values.shape), data["cut"].reshape(values.shape)
    after[done > 0] = 0
    if cut.any():
        after[cut > 0] = values_of(critic, data["cutInputs"])
    rewards = cfg.reward_scale * data["rewards"].reshape(values.shape)
    advantages = gae(rewards, values, after, np.maximum(done, cut), cfg.gamma, cfg.lam)
    data["advantages"] = torch.from_numpy(((advantages - advantages.mean()) / (advantages.std() + 1e-8))
                                          .ravel().astype(np.float32))
    data["returns"] = torch.from_numpy((advantages + values).ravel().astype(np.float32))
    return data


def minibatch(data, idx):
    """Mini-lot rogné au plus grand corps qu'il contient."""
    globals_, joints, mask = data["inputs"]
    m = int(data["counts"][idx].max())
    return globals_[idx], joints[idx, :m], mask[idx, :m], data["actions"][idx, :m + 1]


def batches(counts, size, generator, window=16):
    """Mini-lots tirés au hasard puis regroupés par taille de corps, pour limiter le remplissage.

    On mélange tout, on trie par nombre d'articulations à l'intérieur de fenêtres de ``window``
    mini-lots, puis on mélange l'ordre des mini-lots : chaque pas reste vu une fois par époque.
    """
    chunks = []
    for part in torch.randperm(len(counts), generator=generator).split(size * window):
        chunks += part[torch.argsort(counts[part], stable=True)].split(size)
    return [chunks[i] for i in torch.randperm(len(chunks), generator=generator)]


def update(brain, log_std, critic, optimizers, data, cfg: FinetuneConfig, generator, train_policy=True) -> float:
    """Plusieurs passages sur le lot. Renvoie la KL moyenne de la dernière époque.

    Comme dans ppo.py, on s'arrête quand la KL dépasse 2 × ``target_kl``, mais le test est fait après
    chaque mini-lot (moyenne courante de l'époque) : un lot multi-corps contient beaucoup de mini-lots,
    et une époque entière suffit à trop éloigner un Transformer déjà entraîné.
    """
    policy_opt, critic_opt = optimizers
    kl = 0.0
    for _ in range(cfg.epochs):
        kls = []
        for idx in batches(data["counts"], cfg.batch, generator):
            globals_, joints, mask, actions = minibatch(data, idx)
            value_loss = 0.5 * (critic(globals_, joints, mask) - data["returns"][idx]).pow(2).mean()
            critic_opt.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()
            if not train_policy:
                continue
            log_ratio = log_prob(brain, log_std, globals_, joints, mask, actions) - data["logp"][idx]
            ratio, adv = log_ratio.exp(), data["advantages"][idx]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            # Entropie de la gaussienne (à une constante près), sommée sur les sorties du pas.
            entropy = data["counts"][idx].float().mean() * log_std[0] + log_std[1]
            policy_opt.zero_grad()
            (policy_loss - cfg.entropy * entropy).backward()
            nn.utils.clip_grad_norm_([*brain.parameters(), log_std], 1.0)
            policy_opt.step()
            with torch.no_grad():
                kls.append((ratio - 1 - log_ratio).mean().item())
            kl = float(np.mean(kls))
            if kl > 2 * cfg.target_kl:
                return kl
    return kl


def finetune(sim: Simulator, bodies: list[dict], start: dict, cfg: FinetuneConfig, log=print,
             resume: dict | None = None, save=None, save_every=10):
    """Affine le cerveau ``start`` (JSON) sur tous les ``bodies``. Renvoie (cerveau JSON, courbe, log_std).

    ``resume`` : un point de reprise écrit par ``save`` (appelé toutes les ``save_every`` itérations).
    """
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    brain = load_brain(resume["policy"] if resume else start)
    log_std = nn.Parameter(torch.tensor(resume["logStd"] if resume else cfg.log_std, dtype=torch.float32))
    critic = Critic(cfg.critic_dim, layers=cfg.critic_layers)
    if resume:
        critic.load_json(resume["critic"])
    curve, done_steps = (list(resume["curve"]), resume["steps"]) if resume else ([], 0)
    policy_opt = torch.optim.Adam([*brain.parameters(), log_std], lr=resume["lr"] if resume else cfg.lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

    # Chaque processus reçoit une part des corps ; chaque corps a ``envs`` environnements.
    groups = [g for g in (bodies[i::len(sim)] for i in range(len(sim))) if g]
    sim.call_all([{"cmd": "bodies", "bodies": [{"genome": b["genome"]} for b in g], "envs": cfg.envs,
                   "seed": cfg.seed * 1000 + i + done_steps % 997} for i, g in enumerate(groups)])
    per_iteration = len(bodies) * cfg.envs * cfg.horizon
    first = done_steps // per_iteration + 1
    iterations = max(first - 1, -(-cfg.steps // per_iteration))
    score = curve[-1]["score"] if curve else None
    for it in range(first, iterations + 1):
        request = {"cmd": "collectBrain", "brain": brain.to_json(), "logStd": log_std.tolist(), "horizon": cfg.horizon}
        results = sim.call_all([request] * len(groups))
        data = prepare(results, critic, cfg)
        learning = it > cfg.warmup
        kl = update(brain, log_std, critic, (policy_opt, critic_opt), data, cfg, generator, learning)
        if learning:
            lr = policy_opt.param_groups[0]["lr"]
            lr = lr / 1.5 if kl > 1.5 * cfg.target_kl else lr * 1.2 if kl < cfg.target_kl / 1.5 else lr
            policy_opt.param_groups[0]["lr"] = min(cfg.lr_max, max(cfg.lr_min, lr))
        scores = [s for r in results for s in r["scores"]]
        if scores:
            score = np.mean(scores) if score is None else 0.8 * score + 0.2 * np.mean(scores)
        reward = float(data["rewards"].mean())
        curve.append({"steps": it * per_iteration, "reward": round(reward, 4), "score": round(float(score or 0), 4),
                      "kl": round(kl, 5), "logStd": [round(v, 3) for v in log_std.tolist()]})
        if it % 5 == 0 or it == iterations or it == cfg.warmup:
            phase = "critique seul" if not learning else f"kl {kl:.4f}   lr {policy_opt.param_groups[0]['lr']:.1e}"
            log(f"  {it * per_iteration / 1e6:6.2f} M pas   récompense {reward:6.3f}   vitesse {score or 0:5.2f}   "
                f"écart type {np.exp(log_std.tolist()).round(3).tolist()}   {phase}")
        if save and (it % save_every == 0 or it == iterations):
            save({"policy": brain.to_json(), "logStd": log_std.tolist(), "critic": critic.to_json(), "curve": curve,
                  "steps": it * per_iteration, "lr": policy_opt.param_groups[0]["lr"]})
    return brain.to_json(), curve, log_std.tolist()
