// Évolution à grande échelle, sur tous les cœurs.
//   npm run evolve -- --evaluations 200000 --seed 1

import fs from 'node:fs';
import { parseArgs } from 'node:util';
import { isMainThread, parentPort } from 'node:worker_threads';
import { Evolution, evaluate, GRID } from '../core/evolution.ts';
import type { Elite, Evaluation, Genome } from '../core/types.ts';
import { Pool, defaultWorkers } from './pool.ts';

const round = (_: string, v: unknown) => (typeof v === 'number' ? Number(v.toFixed(5)) : v);
// On évalue exactement ce qu'on enregistre : un arrondi suffit à changer une démarche fragile.
const tidy = (genome: Genome): Genome => JSON.parse(JSON.stringify(genome, round)) as Genome;

if (!isMainThread) {
  const port = parentPort!;
  port.on('message', (genomes: Genome[]) => port.postMessage(genomes.map((g) => evaluate(g))));
} else {
  const { values } = parseArgs({ options: {
    evaluations: { type: 'string', default: '200000' }, seed: { type: 'string', default: '1' },
    workers: { type: 'string', default: String(defaultWorkers) }, out: { type: 'string', default: 'data/evolution.json' },
    resume: { type: 'string' }, // repart de l'archive d'un fichier précédent
  } });
  const total = Number(values.evaluations), evo = new Evolution({ seed: Number(values.seed), initial: 4000 });
  const pool = new Pool('./evolve.ts', Number(values.workers)), history: unknown[] = [], started = Date.now();
  let sent = 0, nextLog = 0;

  if (values.resume) {
    const cells = (JSON.parse(fs.readFileSync(values.resume, 'utf8')) as { cells: Elite[] }).cells;
    evo.initial = cells.length;
    for (const { genome } of cells) evo.submit(genome, evaluate(genome));
  }

  const save = () => fs.writeFileSync(values.out, JSON.stringify({
    grid: GRID, history,
    cells: [...evo.archive.values()].sort((a, b) => a.cell - b.cell).map((e) => ({
      cell: e.cell, x: e.cell % GRID.nx, y: Math.floor(e.cell / GRID.nx), fitness: e.fitness, genome: e.genome,
    })),
  }, round));

  await Promise.all(pool.workers.map(async (_, i) => {
    while (sent < total) {
      const genomes = Array.from({ length: 16 }, () => tidy(evo.propose()));
      sent += genomes.length;
      (await pool.run<Evaluation[]>(i, genomes)).forEach((r, k) => evo.submit(genomes[k], r));
      if (evo.evaluations >= nextLog) {
        nextLog += total / 100;
        const s = evo.stats();
        history.push(s);
        save();
        console.log(`${s.evaluations} créatures  espèces ${s.filled}  moyenne ${s.mean.toFixed(2)} m/s  record ${s.best.toFixed(2)} m/s  ${((Date.now() - started) / 1000).toFixed(0)} s`);
      }
    }
  }));
  save();
  await pool.close();
}
