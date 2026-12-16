import test from 'node:test';
import assert from 'node:assert/strict';
import { Arena } from '../src/core/arena.ts';
import { Evolution } from '../src/core/evolution.ts';
import { randomGenome, mutate, crossover, countParts, LIMITS } from '../src/core/genome.ts';
import { Random } from '../src/core/math.ts';

test('500 créatures aléatoires, mutées ou croisées restent valides et stables', () => {
  const rng = new Random(7);
  let previous = randomGenome(rng);
  for (let i = 0; i < 500; i++) {
    const g = i % 3 === 0 ? randomGenome(rng) : i % 3 === 1 ? mutate(previous, rng) : crossover(previous, randomGenome(rng), rng);
    assert.ok(countParts(g) <= LIMITS.maxParts && g.limbs.every((l) => l.seg < g.spine.length));
    const arena = new Arena({ creatures: [{ genome: g }] });
    for (let t = 0; t < 60; t++) arena.step();
    const c = arena.agents[0].com();
    assert.ok(Number.isFinite(c.x + c.y + c.z) && c.y > 0 && c.y < 4, `créature ${i} : ${JSON.stringify(c)}`);
    previous = g;
  }
});

test('même graine, même histoire', () => {
  const run = () => {
    const evo = new Evolution({ seed: 4, initial: 20 });
    for (let i = 0; i < 40; i++) evo.step();
    return JSON.stringify([...evo.archive]);
  };
  assert.equal(run(), run());
});

test('changer de cap au départ ne change pas la façon de bouger', () => {
  const genome = randomGenome(new Random(11)), turn = 1.1;
  const [a, b] = [0, turn].map((h) => new Arena({ creatures: [{ genome }], headings: [h] }));
  const [sa, sb] = [a, b].map((x) => x.agents[0].com());
  for (let i = 0; i < 20; i++) { a.step(); b.step(); }
  const [ea, eb] = [a, b].map((x) => x.agents[0].com());
  const dx = ea.x - sa.x, dz = ea.z - sa.z;
  assert.ok(Math.abs(eb.x - sb.x - (dx * Math.cos(turn) + dz * Math.sin(turn))) < 0.02);
  assert.ok(Math.abs(ea.y - eb.y) < 0.02);
});

test('le sumo se termine toujours et désigne le bon gagnant', () => {
  const rng = new Random(3);
  for (let i = 0; i < 5; i++) {
    const arena = new Arena({ mode: 'sumo', seed: i, creatures: [{ genome: randomGenome(rng) }, { genome: randomGenome(rng) }] });
    while (arena.winner === null && arena.time < 60) arena.step();
    assert.ok(arena.winner !== null);
    if (arena.winner >= 0) {
      const c = arena.agents[1 - arena.winner].com();
      assert.ok(Math.hypot(c.x, c.z) >= arena.ringRadius);
    }
  }
});

test('les ballons rebondissent et sont recyclés', () => {
  const arena = new Arena({ creatures: [{ genome: randomGenome(new Random(1)) }] });
  for (let i = 0; i < 20; i++) { arena.throwBall([0, 3, 0], [0, 0, 0]); arena.step(); }
  assert.equal(arena.balls.length, 12);
  for (let i = 0; i < 120; i++) arena.step();
  for (const b of arena.balls) assert.ok(arena.world.pos[3 * b.body + 1] > 0.1);
});
