import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { fits, randomBody } from '../sim/body.ts';
import { Brain } from '../sim/brain.ts';
import { CourseEnv } from '../sim/env.ts';
import { Random } from '../sim/math.ts';
import { World } from '../sim/physics.ts';
import { PRESETS } from '../sim/presets.ts';
import { Walker } from '../sim/walker.ts';

test('le navigateur calcule la même chose que PyTorch', () => {
  const f = JSON.parse(readFileSync(new URL('./brain.json', import.meta.url), 'utf8'));
  const fake = { dofs: { length: 7 }, globals: Float32Array.from(f.globals), tokens: Float32Array.from(f.tokens) } as unknown as Walker;
  const out = new Brain(f.brain).decide(fake);
  f.action.forEach((v: number, i: number) => assert.ok(Math.abs(v - out[i]) < 1e-4, `${i} : ${v} / ${out[i]}`));
});

test('300 corps au hasard bougent dans tout les sens sans exploser', () => {
  const rng = new Random(1);
  for (let i = 0; i < 300; i++) {
    const env = new CourseEnv(rng, () => randomBody(rng, 0.5));
    assert.ok(fits(env.walker.body));
    for (let t = 0; t < 40; t++) {
      env.step(Float32Array.from({ length: 25 }, () => rng.normal()));
      const c = env.walker.com();
      assert.ok(Number.isFinite(c[0] + c[1] + c[2]) && c[1] > 0 && c[1] < 4, `corps ${i}`);
      assert.ok(env.walker.tokens.every(Number.isFinite));
    }
  }
});

test('ce que sent le cerveau ne dépend pas du cap de départ', () => {
  for (const body of PRESETS) {
    const [a, b] = [0, 2.1].map((heading) => {
      const world = new World(), w = new Walker(world, body, { heading });
      for (let t = 0; t < 10; t++) { w.sense(heading + 0.3); w.act(new Float32Array(25).fill(0.2)); world.step(1 / 60); world.step(1 / 60); }
      w.sense(heading + 0.3);
      return w;
    });
    a.tokens.forEach((v, i) => assert.ok(Math.abs(v - b.tokens[i]) < 0.02, `${body.name} jeton ${i} : ${v} / ${b.tokens[i]}`));
    a.globals.forEach((v, i) => assert.ok(Math.abs(v - b.globals[i]) < 0.02, `${body.name} globale ${i}`));
  }
});

test('les exemples tiennent dans les limites du cerveau', () => { for (const b of PRESETS) assert.ok(fits(b), b.name); });
