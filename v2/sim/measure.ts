// Mesure un cerveau sur un lot de corps fixes : node measure.ts <cerveau.json> <lot> [essais]
// Lots : neufs (tirés au hasard, graine jamais utilisée ailleurs), presets, ou un fichier JSON.

import { readFileSync } from 'node:fs';
import { randomBody, type Body } from './body.ts';
import { Brain } from './brain.ts';
import { CourseEnv, EPISODE } from './env.ts';
import { Random } from './math.ts';
import { PRESETS } from './presets.ts';

const [, , file, set, tries = '4', limit = '1000'] = process.argv;
const brain = file === 'rien' ? null : new Brain(JSON.parse(readFileSync(file, 'utf8')));
const fresh = new Random(424242);
const bodies: Body[] = (set === 'neufs' ? Array.from({ length: 100 }, () => randomBody(fresh, 0))
  : set === 'bizarres' ? Array.from({ length: 100 }, () => randomBody(fresh, 1))
    : set === 'presets' ? PRESETS : JSON.parse(readFileSync(set, 'utf8'))).slice(0, Number(limit));
let speed = 0, ratio = 0, falls = 0, moving = 0, standing = 0;
bodies.forEach((body, i) => {
  let v = 0, r = 0, f = 0, up = 0;
  for (let k = 0; k < Number(tries); k++) {
    const env = new CourseEnv(new Random(9000 + 31 * i + k), () => body, false);
    for (;;) {
      const { done, cut } = env.step(brain ? brain.decide(env.walker) : new Float32Array(env.walker.dofs.length + 1));
      if (done) f++;
      if (done || cut) break;
    }
    const s = Number.isFinite(env.travel) ? env.travel / (EPISODE / 30) : 0; // une chute compte comme un arrêt
    up += env.standing / EPISODE / Number(tries);
    v += s / Number(tries); r += s / env.walker.pace / Number(tries);
  }
  if (body.name) console.log(`${body.name.padEnd(14)} ${v.toFixed(2)} m/s   debout ${(100 * up).toFixed(0)} %   chutes ${f}/${tries}`);
  speed += v; standing += up; ratio += r; falls += f / Number(tries); if (v > 0.2) moving++;
});
const n = bodies.length;
console.log(`${set} : ${(speed / n).toFixed(2)} m/s   ${(ratio / n).toFixed(2)} allure   debout ${((100 * standing) / n).toFixed(0)} % du temps   chutes ${((100 * falls) / n).toFixed(0)} %   avancent ${moving}/${n}`);
