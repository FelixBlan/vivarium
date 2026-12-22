// Simulateur piloté par Python : des flottants bruts sur l'entrée et la sortie standard.
//
// node worker.ts <environnements> <graine> [fichier de corps]
// Avec un fichier : chaque environnement garde son corps, on mesure. Sinon corps au hasard.

import { readFileSync, readSync, writeSync } from 'node:fs';
import { MAX_DOFS, randomBody, type Body } from './body.ts';
import { CourseEnv, EPISODE } from './env.ts';
import { Random } from './math.ts';
import { GLOBAL_INPUTS, JOINT_INPUTS } from './walker.ts';

const count = Number(process.argv[2]), rng = new Random(Number(process.argv[3]));
const bodies: Body[] | null = process.argv[4] ? JSON.parse(readFileSync(process.argv[4], 'utf8')) : null;
const wildness = Number(process.env.WILD ?? 0.25);
const envs = Array.from({ length: count }, (_, i) => new CourseEnv(rng, bodies ? () => bodies[i % bodies.length] : () => randomBody(rng, wildness), !bodies));
if (!bodies) for (const e of envs) e.steps = rng.int(EPISODE); // désynchronise les fins d'épisode

const STRIDE = MAX_DOFS + 1, HEAD = 6; // nb articulations, récompense, fini, coupé, vitesse, vitesse / allure naturelle
const input = Buffer.alloc(4 * count * STRIDE), actions = new Float32Array(input.buffer, input.byteOffset, count * STRIDE);
const width = HEAD + GLOBAL_INPUTS + MAX_DOFS * JOINT_INPUTS, out = new Float32Array(count * width);
const bytes = Buffer.from(out.buffer);

function put(e: CourseEnv, i: number): void {
  const at = i * width + HEAD;
  out[i * width] = e.walker.dofs.length;
  out.set(e.walker.globals, at);
  out.fill(0, at + GLOBAL_INPUTS, (i + 1) * width);
  out.set(e.walker.tokens, at + GLOBAL_INPUTS);
}
function send(): void { for (let n = 0; n < bytes.length;) n += writeSync(1, bytes, n); }

envs.forEach(put);
send();
for (;;) {
  for (let n = 0; n < input.length;) {
    let got = 0;
    try { got = readSync(0, input, n, input.length - n, null); } catch { process.exit(0); }
    if (!got) process.exit(0);
    n += got;
  }
  envs.forEach((e, i) => {
    const r = e.step(actions.subarray(i * STRIDE, (i + 1) * STRIDE)), at = i * width;
    out[at + 1] = r.reward; out[at + 2] = r.done ? 1 : 0; out[at + 3] = r.cut ? 1 : 0;
    const speed = Number.isFinite(e.travel) ? e.travel / (e.steps / 30) : 0;
    out[at + 4] = speed; out[at + 5] = speed / e.walker.pace;
    if (r.done || r.cut) e.reset();
    put(e, i);
  });
  send();
}
