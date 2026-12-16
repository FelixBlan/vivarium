// Quaternions [x, y, z, w] et hasard reproductible.

import type { Quat, Vec3 } from './types.ts';

type Vec = ArrayLike<number>;

export function quatMul(a: Vec, b: Vec): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

export const quatConj = (q: Vec): Quat => [-q[0], -q[1], -q[2], q[3]];

export function rotate(q: Vec, v: Vec): Vec3 {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const ux = 2 * (y * v[2] - z * v[1]), uy = 2 * (z * v[0] - x * v[2]), uz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * ux + y * uz - z * uy, v[1] + w * uy + z * ux - x * uz, v[2] + w * uz + x * uy - y * ux];
}

export function fromRotationVector(x: number, y: number, z: number): Quat {
  const angle = Math.sqrt(x * x + y * y + z * z);
  if (angle < 1e-9) return [0, 0, 0, 1];
  const s = Math.sin(angle / 2) / angle;
  return [x * s, y * s, z * s, Math.cos(angle / 2)];
}

export function toRotationVector(q: Vec): Vec3 {
  const sign = q[3] < 0 ? -1 : 1;
  const s = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
  const k = s < 1e-9 ? 2 * sign : (sign * 2 * Math.atan2(s, sign * q[3])) / s;
  return [q[0] * k, q[1] * k, q[2] * k];
}

// Plus courte rotation amenant l'axe Y sur le vecteur unitaire d.
export function quatFromY(d: Vec): Quat {
  if (d[1] < -0.999999) return [1, 0, 0, 0];
  const n = Math.hypot(d[2], d[0], 1 + d[1]);
  return [d[2] / n, 0, -d[0] / n, (1 + d[1]) / n];
}

export const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

// Générateur mulberry32 : rapide, et identique dans Node et dans le navigateur.
export class Random {
  private state: number;
  private spare: number | null;

  constructor(seed = 1) {
    this.state = (Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
    this.spare = null;
  }

  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  range(lo: number, hi: number): number { return lo + (hi - lo) * this.next(); }
  int(n: number): number { return Math.floor(this.next() * n); }
  chance(p: number): boolean { return this.next() < p; }
  pick<T>(list: readonly T[]): T { return list[this.int(list.length)]; }

  normal(): number {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const r = Math.sqrt(-2 * Math.log(1 - this.next())), a = 2 * Math.PI * this.next();
    this.spare = r * Math.sin(a);
    return r * Math.cos(a);
  }
}
