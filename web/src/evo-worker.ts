// Évolution en arrière-plan : le Web Worker fait tourner Evolution.step() en continu et
// envoie au fil de l'eau les cases modifiées de l'archive et les statistiques.

import type { EvolutionClass, EvolutionLike, Grid, HistoryPoint } from './types.ts';

export type WorkerIn =
  | { type: 'start'; restart?: boolean; seed?: number; grid?: Grid | null }
  | { type: 'pause' }
  | { type: 'genome'; cell: number };

export interface EvoEvent { type: 'record' | 'cell'; cell: number; fitness: number; evaluations: number }

export type WorkerOut =
  | { type: 'init'; grid: Grid | null; real: boolean }
  | { type: 'update'; cells: { cell: number; fitness: number }[]; events: EvoEvent[]; stats: HistoryPoint; real: boolean }
  | { type: 'genome'; cell: number; genome: Record<string, unknown> | null; fitness?: number; real: boolean };

const CORE_EVOLUTION = '../../src/core/evolution.ts';
const post = (m: WorkerOut) => (globalThis as unknown as { postMessage(m: WorkerOut): void }).postMessage(m);

let evo: EvolutionLike | null = null, running = false, lastBest = -Infinity;
let EvolutionImpl: EvolutionClass | null = null, coreGrid: Grid | null = null, real = false;

async function load(): Promise<EvolutionClass> {
  if (EvolutionImpl) return EvolutionImpl;
  try {
    const mod = await import(/* @vite-ignore */ CORE_EVOLUTION) as { Evolution?: EvolutionClass; GRID?: Grid };
    if (!mod.Evolution) throw new Error('Evolution absente');
    EvolutionImpl = mod.Evolution; coreGrid = mod.GRID ?? null; real = true;
  } catch {
    const mock = await import('./mock-core.ts');
    EvolutionImpl = mock.Evolution; real = false;
  }
  return EvolutionImpl;
}

function stats(e: EvolutionLike) {
  let best: { fitness: number; cell: number } | null = null, sum = 0;
  for (const x of e.archive.values()) { sum += x.fitness; if (!best || x.fitness > best.fitness) best = x; }
  return { best: best ? best.fitness : 0, bestCell: best ? best.cell : null, mean: e.archive.size ? sum / e.archive.size : 0, filled: e.archive.size };
}

async function loop(e: EvolutionLike): Promise<void> {
  let changed = new Map<number, { cell: number; fitness: number }>(), events: EvoEvent[] = [];
  let t0 = performance.now(), evals0 = e.evaluations, lastPost = t0;
  while (running && evo === e) {
    const sliceEnd = performance.now() + 40;
    while (performance.now() < sliceEnd) {
      const child = e.step();
      if (!child.accepted) continue;
      const isNew = !changed.has(child.cell);
      changed.set(child.cell, { cell: child.cell, fitness: child.fitness });
      if (child.fitness > lastBest) {
        lastBest = child.fitness;
        events.push({ type: 'record', cell: child.cell, fitness: child.fitness, evaluations: e.evaluations });
      } else if (isNew && events.length < 6 && Math.random() < 0.15) {
        events.push({ type: 'cell', cell: child.cell, fitness: child.fitness, evaluations: e.evaluations });
      }
    }
    const now = performance.now();
    if (now - lastPost > 200) {
      const s = stats(e);
      post({ type: 'update', cells: [...changed.values()], events, real, stats: {
        evaluations: e.evaluations, best: s.best, mean: s.mean, filled: s.filled, bestCell: s.bestCell,
        rate: (e.evaluations - evals0) / ((now - t0) / 1000) } });
      changed = new Map(); events = []; lastPost = now;
      if (now - t0 > 5000) { t0 = now; evals0 = e.evaluations; }
    }
    await new Promise(r => setTimeout(r, 0));
  }
}

onmessage = async ({ data }: MessageEvent<WorkerIn>) => {
  const Impl = await load();
  if (data.type === 'start') {
    if (!evo || data.restart) {
      evo = new Impl({ seed: data.seed ?? 1 });
      lastBest = -Infinity;
      post({ type: 'init', grid: evo.grid ?? coreGrid ?? data.grid ?? null, real });
    }
    if (!running || data.restart) { running = true; void loop(evo); }
  } else if (data.type === 'pause') {
    running = false;
  } else if (data.type === 'genome') {
    const entry = evo?.archive.get(data.cell);
    post({ type: 'genome', cell: data.cell, genome: entry?.genome ?? null, fitness: entry?.fitness, real });
  }
};
