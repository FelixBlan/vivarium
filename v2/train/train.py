"""PPO sur des corps toujours nouveaux.

Chaque processus a son simulateur et sa copie du cerveau ; les gradients sont moyennés entre eux.
Un point de reprise est écrit régulierement : relancer la même commande continue l'entrainement.

    py v2/train/train.py --name essai --minutes 60
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from brain import MAX_DOFS, Brain, split, to_sim
from sim import Sim, full_speed

RUNS = Path(__file__).resolve().parents[1] / "runs"


def average(tensor):
    dist.all_reduce(tensor)
    tensor /= dist.get_world_size()
    return tensor


def log_prob(mu, log_std, actions, counts):
    n = mu.shape[1] - 1
    spread = torch.cat([log_std[:1].expand(n), log_std[1:]])
    real = torch.cat([torch.arange(n)[None] < counts[:, None], torch.ones(len(mu), 1, dtype=torch.bool)], 1)
    z = (actions - mu) * torch.exp(-spread)
    return ((-0.5 * z * z - spread) * real).sum(1)


def worker(rank, args, rendezvous):
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    full_speed()
    dist.init_process_group("gloo", init_method=f"file:///{rendezvous}", rank=rank, world_size=args.workers)
    out, path = RUNS / f"{args.name}.jsonl", RUNS / f"{args.name}.pt"
    torch.manual_seed(1)
    brain = Brain(args.dim, 4, args.layers)
    optimizer = torch.optim.Adam(brain.parameters(), lr=args.lr, eps=1e-5)
    steps, lr, it = 0, args.lr, 0
    if path.exists():
        saved = torch.load(path)
        brain.load_state_dict(saved["brain"])
        optimizer.load_state_dict(saved["optimizer"])
        steps, lr, it = saved["steps"], saved["lr"], saved["it"]
    # Moyenne glissante des poids : plus stable que le dernier cerveau, c'est elle qu'on exporte.
    smooth = {k: v.clone() for k, v in (saved.get("smooth") if path.exists() and "smooth" in saved else brain.state_dict()).items()}
    seed = 1000 + rank + 97 * it
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sim = Sim(args.envs, seed, wildness=args.wild)
    T, E = args.horizon, args.envs
    start, last_log, speeds, falls = time.time(), time.time(), [], []

    clock = [0.0] * 4
    while True:
        # --- collecte
        t0 = time.time()
        G, J = np.zeros((T, E, 20), np.float32), np.zeros((T, E, MAX_DOFS, 36), np.float32)
        A, N = np.zeros((T, E, MAX_DOFS + 1), np.float32), np.zeros((T, E), np.int64)
        L, V, R, D = (np.zeros((T, E), np.float32) for _ in range(4))
        with torch.inference_mode():
            std = brain.log_std.exp()
            for t in range(T):
                head, g, j = split(sim.frame)
                counts = head[:, 0].astype(np.int64)
                size, c = int(counts.max()), torch.from_numpy(counts)
                mu, value = brain(torch.from_numpy(g.copy()), torch.from_numpy(j[:, :size].copy()), c)
                noise = torch.randn_like(mu)
                action = mu + noise * torch.cat([std[:1].expand(size), std[1:]])
                G[t], J[t], N[t], V[t] = g, j, counts, value.numpy()
                L[t] = log_prob(mu, brain.log_std, action, c).numpy()
                a = action.numpy()
                A[t, :, :size], A[t, :, MAX_DOFS] = a[:, :size], a[:, size]
                t1 = time.time()
                head = sim.step(to_sim(a, counts))[:, :6]
                clock[0] += time.time() - t1
                done, cut = head[:, 2] > 0, head[:, 3] > 0
                # Fin par limite de temps : on complète avec la valeur estimée.
                R[t] = 0.1 * head[:, 1] + cut * args.gamma * V[t]
                D[t] = done | cut
                speeds += head[done | cut, 5].tolist()
                falls += done[done | cut].tolist()
            head, g, j = split(sim.frame)
            _, value = brain(torch.from_numpy(g.copy()), torch.from_numpy(j.copy()), torch.from_numpy(head[:, 0].astype(np.int64)))
        adv, tail, after = np.zeros((T, E), np.float32), np.zeros(E, np.float32), value.numpy()
        for t in reversed(range(T)):
            live = 1 - D[t]
            tail = R[t] + args.gamma * after * live - V[t] + args.gamma * args.lam * live * tail
            adv[t], after = tail, V[t]
        returns = adv + V
        stat = average(torch.tensor([adv.mean(), (adv ** 2).mean()], dtype=torch.float64))
        adv = (adv - stat[0].item()) / math.sqrt(max(1e-8, stat[1].item() - stat[0].item() ** 2))
        flat = [torch.from_numpy(x.reshape(T * E, *x.shape[2:]).astype(x.dtype if x is N else np.float32))
                for x in (G, J, N, A, L, returns, adv, V)]
        G, J, N, A, L, returns, adv, V = flat

        # --- apprentissage
        t1 = time.time()
        clock[1] += t1 - t0
        kls = []
        for _ in range(args.epochs):
            # Corps de tailles voisines ensemble : moins de remplissage.
            order = rng.permutation(T * E)
            order = order[np.argsort(N.numpy()[order], kind="stable")]
            chunks = order.reshape(-1, 32)
            chunks = chunks[rng.permutation(len(chunks))]
            for idx in chunks.reshape(args.batches, -1):
                optimizer.zero_grad()
                parts, kl = idx.reshape(-1, 32), 0.0
                parts = parts[np.argsort(N.numpy()[parts[:, 0]])]
                for part in np.array_split(parts, max(1, len(parts) // 4)):
                    part = torch.from_numpy(part.ravel())
                    n, size = N[part], int(N[part].max())
                    mu, value = brain(G[part], J[part, :size], n)
                    a = torch.cat([A[part, :size], A[part, MAX_DOFS:]], 1)
                    ratio = log_prob(mu, brain.log_std, a, n) - L[part]
                    r = ratio.exp()
                    policy = -torch.min(r * adv[part], r.clamp(0.8, 1.2) * adv[part]).mean()
                    clipped = V[part] + (value - V[part]).clamp(-0.3, 0.3)
                    critic = torch.max((value - returns[part]) ** 2, (clipped - returns[part]) ** 2).mean()
                    entropy = n.float().mean() * brain.log_std[0] + brain.log_std[1]
                    share = len(part) / len(idx)
                    ((policy + critic - args.entropy * entropy) * share).backward()
                    kl += share * (r - 1 - ratio).mean().item()
                grad = torch.cat([p.grad.ravel() for p in brain.parameters()] + [torch.tensor([kl])])
                t2 = time.time()
                average(grad)
                clock[3] += time.time() - t2
                k, kl = 0, grad[-1].item()
                grad = grad[:-1] * min(1.0, 1.0 / (grad[:-1].norm().item() + 1e-6))
                for p in brain.parameters():
                    p.grad.copy_(grad[k:k + p.numel()].view_as(p))
                    k += p.numel()
                optimizer.step()
                kls.append(kl)
                if kl > 0.03:
                    lr = max(2e-5, lr / 1.3)
                elif kl < 0.01:
                    lr = min(args.max_lr, lr * 1.15)
                for group in optimizer.param_groups:
                    group["lr"] = lr
        clock[2] += time.time() - t1
        steps += T * E * args.workers
        it += 1
        for k, v in brain.state_dict().items():
            smooth[k].lerp_(v, 0.01)

        stop = torch.tensor([float(time.time() - start > 60 * args.minutes)])
        dist.broadcast(stop, 0)
        if it % 20 == 0 or stop.item():
            info = average(torch.tensor([float(np.mean(speeds or [0])), float(np.mean(falls or [0])), returns.mean().item()]))
            speeds, falls = [], []
            if rank == 0:
                row = {"steps": steps, "vitesse": round(info[0].item(), 3), "chutes": round(info[1].item(), 3), "retour": round(info[2].item(), 3),
                       "kl": round(float(np.mean(kls)), 4), "lr": round(lr, 6), "bruit": [round(v, 2) for v in brain.log_std.exp().tolist()],
                       "temps": [round(v / (it % 20 or 20), 2) for v in clock], "minutes": round((time.time() - start) / 60, 1)}
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
                torch.save({"brain": brain.state_dict(), "smooth": smooth, "optimizer": optimizer.state_dict(), "steps": steps, "lr": lr, "it": it,
                            "config": brain.config}, str(path) + ".tmp")
                os.replace(str(path) + ".tmp", path)
            clock = [0.0] * 4
        if stop.item():
            break
    sim.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="cerveau")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--entropy", type=float, default=0.0)
    p.add_argument("--wild", type=float, default=0.25)
    args = p.parse_args()
    RUNS.mkdir(exist_ok=True)
    meeting = RUNS / f"{args.name}.{os.getpid()}.rdv"
    try:
        mp.spawn(worker, (args, meeting.as_posix()), args.workers)
    finally:
        meeting.unlink(missing_ok=True)
