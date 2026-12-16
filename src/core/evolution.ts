// Évolution par MAP-Elites : au lieu de garder la seule meilleure créature, on garde la
// meilleure de chaque « espèce ». Une espèce est une case d'une grille
// nombre de membres x masse. On obtient ainsi une faune variée, et les espèces étranges
// servent de tremplin vers des solutions qu'une sélection classique aurait éliminées.

import { Random } from './math.ts';
import { countLimbs, crossover, mutate, randomGenome } from './genome.ts';
import { Arena, DT } from './arena.ts';
import type { Elite, Evaluation, Genome } from './types.ts';

export const GRID = {
  nx: 8, ny: 10, xLabel: 'Nombre de membres', yLabel: 'Masse (kg)', minMass: 15, maxMass: 240,
};

export function cellOf(genome: Genome, mass: number): number {
  const x = Math.min(GRID.nx, countLimbs(genome)) - 1;
  const t = Math.log(mass / GRID.minMass) / Math.log(GRID.maxMass / GRID.minMass);
  const y = Math.min(GRID.ny - 1, Math.max(0, Math.floor(t * GRID.ny)));
  return y * GRID.nx + x;
}

// Note d'une créature : vitesse moyenne vers +X en m/s, moins des pénalités (dérive, effort,
// marche sur le dos). Une créature prometteuse repasse l'épreuve en partant d'un
// autre moment de sa foulée, et on garde le pire des deux essais : une course réussie par
// chance ne suffit pas pour entrer dans l'archive.
export function evaluate(genome: Genome, seconds = 10): Evaluation {
  const first = trial(genome, seconds, 0);
  if (first.fitness < 0.3) return first;
  const second = trial(genome, seconds, 0.37);
  return second.fitness < first.fitness ? second : first;
}

function trial(genome: Genome, seconds: number, phase: number): Evaluation {
  const arena = new Arena({ mode: 'run', creatures: [{ genome }] }), a = arena.agents[0];
  a.phase = phase;
  const cell = cellOf(genome, a.mass), warmup = 2, ticks = Math.round(seconds / DT);
  let start = a.com(), effort = 0, flipped = 0;
  for (let i = 0; i < ticks; i++) {
    if (i === Math.round(warmup / DT)) start = a.com();
    arena.step();
    if (i % 30 === 0) {
      const c = a.com();
      if (!Number.isFinite(c.x) || c.y > 1.8 || arena.world.overspeed > 20) return { fitness: -1, cell }; // non physique
      if (i === 240 && c.x < 0.2) return { fitness: Math.min(0, c.x / 10), cell };     // n'avance pas
      flipped += a.upright() < 0 ? 1 : 0;
      effort += a.effort.reduce((s, e) => s + e, 0) / Math.max(1, a.effort.length);
    }
  }
  const end = a.com(), samples = Math.ceil(ticks / 30), time = seconds - warmup;
  const speed = (end.x - start.x) / time, drift = Math.abs(end.z) / seconds;
  return { fitness: speed - 0.3 * drift - 0.1 * (effort / samples) - 0.5 * (flipped / samples), cell, speed };
}

export class Evolution {
  readonly archive: Map<number, Elite>;
  evaluations: number;
  private rng: Random;
  initial: number;

  constructor({ seed = 1, initial = 200 } = {}) {
    this.rng = new Random(seed);
    this.initial = initial;
    this.archive = new Map();
    this.evaluations = 0;
  }

  // Propose un enfant sans l'évaluer (l'entraînement évalue en parallèle).
  propose(): Genome {
    const { rng } = this;
    if (this.evaluations < this.initial || this.archive.size === 0) return randomGenome(rng);
    const all = [...this.archive.values()], parent = rng.pick(all).genome;
    return mutate(rng.chance(0.15) ? crossover(parent, rng.pick(all).genome, rng) : parent, rng);
  }

  submit(genome: Genome, { fitness, cell }: Evaluation): Elite & { accepted: boolean } {
    this.evaluations++;
    const old = this.archive.get(cell), accepted = fitness > -1 && (!old || fitness > old.fitness);
    if (accepted) this.archive.set(cell, { genome, fitness, cell });
    return { genome, fitness, cell, accepted };
  }

  step(): Elite & { accepted: boolean } {
    const genome = this.propose();
    return this.submit(genome, evaluate(genome));
  }

  best(): Elite | null {
    let best: Elite | null = null;
    for (const e of this.archive.values()) if (!best || e.fitness > best.fitness) best = e;
    return best;
  }

  stats(): { evaluations: number; best: number; mean: number; filled: number } {
    const f = [...this.archive.values()].map((e) => e.fitness);
    return {
      evaluations: this.evaluations, best: Math.max(0, ...f), filled: f.length,
      mean: f.length ? f.reduce((a, b) => a + b, 0) / f.length : 0,
    };
  }
}
