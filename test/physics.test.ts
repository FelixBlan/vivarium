import test from 'node:test';
import assert from 'node:assert/strict';
import { World, GRAVITY } from '../src/core/physics.ts';
import { fromRotationVector, quatMul, quatFromY, rotate, toRotationVector, Random } from '../src/core/math.ts';
import type { Quat, Vec3 } from '../src/core/types.ts';

const ID: Quat = [0, 0, 0, 1];
const run = (w: World, seconds: number) => { for (let i = 0; i < seconds * 60; i++) w.step(1 / 60); };
const close = (a: number, b: number, eps: number) => assert.ok(Math.abs(a - b) < eps, `${a} devrait valoir ${b} (± ${eps})`);

// Chaîne de capsules aux formes variées, sans contact avec le sol.
function floatingChain(seed: number): World {
  const rng = new Random(seed), w = new World(), n = 5;
  for (let i = 0; i < n; i++) w.addCapsule([0, 50 + i * 0.6, 0], ID, 0.05 + 0.03 * i, 0.2);
  for (let i = 1; i < n; i++) {
    const t = fromRotationVector(rng.normal(), rng.normal(), rng.normal());
    w.addJoint(i - 1, i, [0, 0.3, 0], [0, -0.3, 0], t, 60);
  }
  return w;
}

function momentum(w: World): { p: Vec3; l: Vec3 } {
  const p: Vec3 = [0, 0, 0], l: Vec3 = [0, 0, 0];
  for (let b = 0; b < w.count; b++) {
    const i = 3 * b, m = w.mass[b], [x, y, z] = w.pos.subarray(i), [vx, vy, vz] = w.vel.subarray(i);
    const s = w.spin.subarray(i), a = w.axis.subarray(i);
    const Ix = 1 / w.ix[b], k = (1 / w.iy[b] - Ix) * (a[0] * s[0] + a[1] * s[1] + a[2] * s[2]);
    p[0] += m * vx; p[1] += m * vy; p[2] += m * vz;
    l[0] += m * (y * vz - z * vy) + Ix * s[0] + k * a[0];
    l[1] += m * (z * vx - x * vz) + Ix * s[1] + k * a[1];
    l[2] += m * (x * vy - y * vx) + Ix * s[2] + k * a[2];
  }
  return { p, l };
}

test('rotations : aller-retour et composition', () => {
  const v: Vec3 = [0.3, -0.8, 0.5];
  toRotationVector(fromRotationVector(...v)).forEach((x, i) => close(x, v[i], 1e-12));
  for (const d of [[1, 0, 0], [0, -1, 0], [0.6, 0, -0.8]]) rotate(quatFromY(d), [0, 1, 0]).forEach((x, i) => close(x, d[i], 1e-9));
  const a = fromRotationVector(0.2, 0.1, 0), b = fromRotationVector(0, 0.5, 0.3);
  const u = rotate(quatMul(a, b), v), t = rotate(a, rotate(b, v));
  u.forEach((x, i) => close(x, t[i], 1e-12));
});

test('chute libre conforme à la théorie', () => {
  const w = new World();
  w.addCapsule([0, 100, 0], ID, 0.1, 0.2);
  run(w, 2);
  close(w.pos[1], 100 - 0.5 * GRAVITY * 4, 0.05);
});

test('une capsule posée reste immobile et ne traverse pas le sol', () => {
  const w = new World();
  w.addCapsule([0, 0.5, 0], quatFromY([1, 0, 0]), 0.1, 0.3);
  run(w, 5);
  close(w.pos[1], 0.1, 1e-3);
  close(Math.hypot(...w.vel.subarray(0, 3)), 0, 1e-2);
});

test('frottement : la distance de glissade suit v² / 2µg', () => {
  const w = new World({ friction: 0.5 });
  w.addCapsule([0, 0.1, 0], quatFromY([1, 0, 0]), 0.1, 0.5);
  w.vel[0] = 3;
  run(w, 4);
  close(w.pos[0], 9 / (2 * 0.5 * GRAVITY), 0.05);
});

test("les muscles ne créent pas de quantité de mouvement (pas de vol par magie)", () => {
  for (let seed = 1; seed <= 5; seed++) {
    const w = floatingChain(seed);
    let mass = 0;
    for (let b = 0; b < w.count; b++) mass += w.mass[b];
    run(w, 1);
    const { p } = momentum(w);
    close(p[0] / mass, 0, 1e-6);
    close(p[1] / mass, -GRAVITY, 1e-6);
    close(p[2] / mass, 0, 1e-6);
  }
});

test('les articulations ne se disloquent pas', () => {
  const w = floatingChain(3);
  w.pos[1] -= 0; // la chaîne tombe au sol avec une grande vitesse
  for (let b = 0; b < w.count; b++) w.pos[3 * b + 1] -= 45;
  run(w, 3);
  for (let j = 0; j < w.joints; j++) {
    const at = (b: number, a: Float64Array) => rotate([...w.quat.subarray(4 * b, 4 * b + 4)], [...a]).map((v, i) => v + w.pos[3 * b + i]);
    const p = at(w.jointParent[j], w.anchorParent.subarray(3 * j, 3 * j + 3));
    const c = at(w.jointChild[j], w.anchorChild.subarray(3 * j, 3 * j + 3));
    assert.ok(Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) < 0.01);
  }
});

test('collision : deux boules se repoussent en conservant la quantité de mouvement', () => {
  const w = new World();
  w.addCapsule([-1, 50, 0], ID, 0.2, 0, { mass: 1, bounce: 1 });
  w.addCapsule([1, 50, 0], ID, 0.2, 0, { mass: 3, bounce: 1 });
  w.vel[0] = 4;
  w.addPair(0, 1);
  run(w, 1);
  close(w.vel[0] + 3 * w.vel[3], 4, 1e-6);
  close(w.vel[0], -2, 0.05); // choc élastique : v1 = (m1 - m2) / (m1 + m2) * v
  close(w.vel[3], 2, 0.05);
});

test('capsules croisées : elles se posent l’une sur l’autre sans s’interpénétrer', () => {
  const w = new World();
  w.addCapsule([0, 0.1, 0], quatFromY([1, 0, 0]), 0.1, 0.6);
  w.addCapsule([0, 0.5, 0], quatFromY([0, 0, 1]), 0.1, 0.6);
  w.addPair(0, 1);
  run(w, 0.8);
  close(w.pos[4], 0.3, 0.01);
});
