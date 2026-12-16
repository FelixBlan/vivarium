// Doublure du cœur (src/core) qui respecte exactement docs/INTERFACE.md.
// Elle anime des créatures de façon procédurale (aucune vraie physique) pour que le
// visualiseur soit utilisable et testable avant que le moteur ne soit prêt.
// Dès que ../src/core/arena.js existe, core.js charge le vrai moteur à la place.

import type { ArchiveEntry, ArenaLike, ArenaOptions, Ball, CreatureJson, EvolutionLike, Grid, Mode, Part, Vec3 } from './types.ts';

const TAU = Math.PI * 2;

export interface MockGenome {
  mock: true; seed: number; pairs: number; segments: number; torso: number; thickness: number;
  legLength: number; freq: number; stride: number; tail: boolean; head: boolean;
  [key: string]: unknown;
}

class Rng {
  s: number;
  constructor(seed = 1) { this.s = (seed >>> 0) || 1; }
  next() { let x = this.s; x ^= x << 13; x ^= x >>> 17; x ^= x << 5; this.s = x >>> 0; return this.s / 4294967296; }
  range(a: number, b: number): number { return a + (b - a) * this.next(); }
  int(a: number, b: number): number { return Math.floor(this.range(a, b + 1)); }
}

function hashString(s: string): number {
  let h = 2166136261;
  for (const ch of String(s)) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  return h >>> 0;
}

export function mockGenome(seed: number): MockGenome {
  const r = new Rng(seed * 7919 + 13);
  return {
    mock: true, seed,
    pairs: r.int(1, 3),                 // paires de pattes
    segments: r.int(1, 3),              // segments par patte
    torso: r.range(0.35, 0.8),          // demi-longueur du tronc
    thickness: r.range(0.12, 0.2),
    legLength: r.range(0.18, 0.32),
    freq: r.range(1.2, 2.4),
    stride: r.range(0.35, 0.8),
    tail: r.next() < 0.5,
    head: r.next() < 0.7,
  };
}

// --------------------------------------------------------------- petits outils 3D
function quatFromY(d: Vec3): number[] { // rotation qui amène +Y sur la direction d (normalisée)
  const [x, y, z] = d;
  if (y < -0.99999) return [1, 0, 0, 0];
  const q = [z, 0, -x, 1 + y]; // cross(Y, d) = (z, 0, -x)
  const n = Math.hypot(...q);
  return q.map(v => v / n);
}
const rotY = (v: number[], a: number): Vec3 => [v[0] * Math.cos(a) + v[2] * Math.sin(a), v[1], -v[0] * Math.sin(a) + v[2] * Math.cos(a)];

class World {
  n = 0;
  pos = new Float64Array(0);
  quat = new Float64Array(0);
  contact = new Uint8Array(0);
  constructor() { this.n = 0; this.pos = new Float64Array(0); this.quat = new Float64Array(0); this.contact = new Uint8Array(0); }
  alloc(count: number): number {
    const id = this.n; this.n += count;
    const growF = (A: Float64Array, k: number) => { const B = new Float64Array(this.n * k); B.set(A); return B; };
    this.pos = growF(this.pos, 3); this.quat = growF(this.quat, 4);
    const C = new Uint8Array(this.n); C.set(this.contact); this.contact = C;
    for (let i = id; i < this.n; i++) this.quat[i * 4 + 3] = 1;
    return id;
  }
  setSegment(i: number, a: Vec3, b: Vec3): number {
    const d: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], len = Math.hypot(...d) || 1e-6;
    this.pos.set([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], i * 3);
    this.quat.set(quatFromY(d.map(v => v / len) as Vec3), i * 4);
    return len / 2;
  }
}

// --------------------------------------------------------------- agent
interface Leg { segs: number[]; side: number; along: number; offset: number }

class MockAgent {
  json: CreatureJson;
  genome: MockGenome;
  x: number; z: number; heading: number;
  vx = 0; vz = 0; vy = 0; lift = 0; tilt = 0; phase = 0; speed = 0; height = 0.5;
  baseSpeed: number;
  parts: Part[] = [];
  torso: number; headPart: number; tailPart: number;
  legs: Leg[] = [];
  effort: Float64Array;
  layers: number[];
  weights: number[][];
  activations: Float32Array[];

  constructor(world: World, json: CreatureJson, index: number, spawn: [number, number], heading: number) {
    this.json = json;
    this.genome = json.genome?.mock ? json.genome as MockGenome : mockGenome(hashString(json.id || json.name || JSON.stringify(json.genome || index)));
    const g = this.genome;
    this.x = spawn[0]; this.z = spawn[1]; this.heading = heading;
    this.baseSpeed = 0.6 + g.stride * g.freq * 0.9;
    const add = (kind: Part['kind'], radius: number, half: number, limb: number, depth: number) => {
      const body = world.alloc(1);
      this.parts.push({ body, radius, half, kind, limb, depth });
      return this.parts.length - 1;
    };
    this.torso = add('torso', g.thickness, g.torso, -1, 0);
    this.headPart = g.head ? add('limb', g.thickness * 1.15, 0, -2, 1) : -1;
    this.tailPart = g.tail ? add('limb', g.thickness * 0.45, 0.25, -3, 1) : -1;
    for (let p = 0; p < g.pairs; p++) for (const side of [-1, 1]) {
      const segs = [];
      for (let s = 0; s < g.segments; s++) segs.push(add('limb', g.thickness * (0.7 - s * 0.15), 0, this.legs.length, s + 1));
      const along = g.pairs === 1 ? 0 : (p / (g.pairs - 1) * 2 - 1) * g.torso * 0.9;
      this.legs.push({ segs, side, along, offset: (p % 2 ? Math.PI : 0) + (side > 0 ? Math.PI : 0) });
    }
    this.effort = new Float64Array(this.parts.length - 1);
    // Petit réseau à poids fixes : ses activations sont vraiment calculées à chaque pas.
    const r = new Rng(hashString(json.id || 'x') + 99);
    this.layers = [10, 24, 24, Math.max(4, this.legs.length * g.segments)];
    this.weights = this.layers.slice(1).map((n, i) => Array.from({ length: n * this.layers[i] }, () => r.range(-1, 1) / Math.sqrt(this.layers[i])));
    this.activations = (json.policies && Object.values(json.policies).some(Boolean)) || json.genome?.mock
      ? this.layers.map(n => new Float32Array(n)) : [];
  }

  com(): { x: number; y: number; z: number } { return { x: this.x, y: this.height || 0.5, z: this.z }; }

  think(inputs: number[]): void {
    if (!this.activations.length) return;
    this.activations[0].set(inputs);
    for (let l = 1; l < this.layers.length; l++) {
      const prev = this.activations[l - 1]!, out = this.activations[l]!, w = this.weights[l - 1]!;
      for (let j = 0; j < out.length; j++) {
        let s = 0; for (let i = 0; i < prev.length; i++) s += w[j * prev.length + i]! * prev[i]!;
        out[j] = Math.tanh(s * 1.4);
      }
    }
  }

  update(dt: number, world: World, desiredHeading: number, drive: number): void {
    const g = this.genome;
    let err = desiredHeading - this.heading;
    err = Math.atan2(Math.sin(err), Math.cos(err));
    this.heading += Math.max(-1, Math.min(1, err * 2.5)) * dt * 2;
    const target = this.baseSpeed * drive * (1 - Math.min(0.7, Math.abs(err) * 0.5));
    this.speed += (target - this.speed) * Math.min(1, dt * 3);
    this.phase += dt * g.freq * TAU * (0.3 + 0.7 * drive);
    const fx = Math.cos(this.heading), fz = -Math.sin(this.heading);
    this.x += (fx * this.speed + this.vx) * dt;
    this.z += (fz * this.speed + this.vz) * dt;
    this.vx *= 1 - dt * 2.5; this.vz *= 1 - dt * 2.5;
    this.vy -= 9.81 * dt; this.lift = Math.max(0, this.lift + this.vy * dt);
    if (this.lift === 0) this.vy = 0;
    this.tilt *= 1 - dt * 3;
    this.think([Math.sin(this.phase), Math.cos(this.phase), Math.sin(err), Math.cos(err), this.speed / 3,
      this.vx, this.vz, this.lift, Math.sin(this.phase * 2), drive]);

    // Pose : tronc horizontal, pattes en arc qui balaient d'avant en arrière.
    const legLen = g.legLength;
    const height = g.segments * legLen * 1.55 + g.thickness * 0.6 + this.lift;
    const bob = Math.sin(this.phase * 2) * 0.025 * drive;
    this.height = height + bob;
    const local = (v: Vec3): Vec3 => { const r = rotY([v[0], v[1] * Math.cos(this.tilt) - v[2] * Math.sin(this.tilt), v[1] * Math.sin(this.tilt) + v[2] * Math.cos(this.tilt)], this.heading); return [r[0] + this.x, r[1] + this.height, r[2] + this.z]; };
    const front = local([g.torso, 0, 0]), back = local([-g.torso, 0, 0]);
    const p0 = this.parts[this.torso]!;
    p0.half = world.setSegment(p0.body, back, front);
    if (this.headPart >= 0) {
      const p = this.parts[this.headPart]!;
      world.pos.set(local([g.torso + g.thickness * 1.6, 0.08, 0]), p.body * 3);
      world.quat.set([0, 0, 0, 1], p.body * 4);
    }
    if (this.tailPart >= 0) {
      const p = this.parts[this.tailPart]!, wag = Math.sin(this.phase * 1.5) * 0.4;
      const a = local([-g.torso - 0.05, 0.02, 0]), b = local([-g.torso - 0.55, 0.25, Math.sin(wag) * 0.3]);
      p.half = world.setSegment(p.body, a, b);
    }
    let e = 0;
    for (const leg of this.legs) {
      const ph = this.phase + leg.offset;
      const swing = Math.sin(ph) * g.stride * 0.8 * drive;
      const raise = Math.max(0, Math.cos(ph)) * 0.6 * drive;
      let joint = local([leg.along, -g.thickness * 0.3, leg.side * g.thickness * 0.9]);
      // Direction initiale de la patte : vers le bas et vers l'extérieur.
      let ang = -Math.PI / 2 + swing;
      for (let s = 0; s < leg.segs.length; s++) {
        const spread = s === 0 ? 0.45 : 0.1;
        const bend = s === 0 ? -raise * 0.6 : raise * 0.9 + 0.15;
        ang += s === 0 ? 0 : bend;
        const dirLocal: Vec3 = [Math.cos(ang + (s === 0 ? -raise * 0.6 : 0)), Math.sin(ang), leg.side * spread];
        const n = Math.hypot(...dirLocal);
        const dir = rotY(dirLocal.map(v => v / n), this.heading);
        const end: Vec3 = [joint[0] + dir[0] * legLen, Math.max(0.04, joint[1] + dir[1] * legLen), joint[2] + dir[2] * legLen];
        const part = this.parts[leg.segs[s]!]!;
        part.half = Math.max(0, world.setSegment(part.body, joint, end) - part.radius * 0.2);
        world.contact[part.body] = end[1] < 0.07 ? 1 : 0;
        this.effort[e++] = Math.min(1, Math.abs(Math.cos(ph)) * drive * (0.6 + 0.4 * s));
        joint = end;
      }
    }
    while (e < this.effort.length) this.effort[e++] = 0.2 * drive;
  }
}

// --------------------------------------------------------------- arène
interface BallState { p: Vec3; v: Vec3; mass: number }

export class Arena implements ArenaLike {
  options: ArenaOptions;
  mode: Mode;
  ringRadius = 3;
  world!: World;
  time = 0;
  winner: number | null = null;
  target = { x: 6, z: 0 };
  balls: Ball[] = [];
  ballState: BallState[] = [];
  agents: MockAgent[] = [];

  constructor({ mode = 'run', creatures = [], seed = 1 }: ArenaOptions) {
    this.options = { mode, creatures, seed };
    this.mode = mode;
    this.reset();
  }

  reset(): void {
    const { mode, creatures } = this.options;
    this.world = new World();
    this.time = 0; this.winner = null;
    this.target = { x: 6, z: 0 };
    this.balls = [];
    this.ballState = [];
    this.agents = creatures.map((json, i) => {
      if (mode === 'sumo') return new MockAgent(this.world, json, i, [i ? 1.4 : -1.4, 0], i ? Math.PI : 0);
      const lane = creatures.length > 1 ? (i - (creatures.length - 1) / 2) * 1.6 : 0;
      return new MockAgent(this.world, json, i, [0, lane], 0);
    });
  }

  setTarget(x: number, z: number): void { this.target = { x, z }; }

  push(i: number, v: Vec3): void {
    const a = this.agents[i]; if (!a) return;
    a.vx += v[0]; a.vz += v[2]; a.vy += v[1] * 0.6; a.lift += 0.001;
    a.tilt += (Math.random() - 0.5) * 0.8;
  }

  throwBall(p: Vec3, v: Vec3, radius = 0.15, mass = 1): Ball {
    if (this.balls.length >= 12) { this.balls.shift(); this.ballState.shift(); }
    const body = this.world.alloc(1);
    const ball = { body, radius };
    this.balls.push(ball);
    this.ballState.push({ p: [...p] as Vec3, v: [...v] as Vec3, mass });
    return ball;
  }

  step(): void {
    const dt = 1 / 60;
    this.time += dt;
    this.agents.forEach((a, i) => {
      let heading = 0, drive = 1;
      if (this.mode === 'chase') {
        const dx = this.target.x - a.x, dz = this.target.z - a.z;
        heading = Math.atan2(-dz, dx);
        drive = Math.min(1, Math.hypot(dx, dz) / 0.8);
      } else if (this.mode === 'sumo' && this.agents.length > 1) {
        const o = this.agents[1 - i]!;
        heading = Math.atan2(-(o.z - a.z), o.x - a.x);
        drive = this.winner === null ? 1 : 0.15;
      }
      a.update(dt, this.world, heading, drive);
    });
    if (this.mode === 'sumo' && this.agents.length > 1 && this.winner === null) this.sumo(dt);
    this.stepBalls(dt);
  }

  sumo(dt: number): void {
    const a = this.agents[0]!, b = this.agents[1]!;
    const dx = b.x - a.x, dz = b.z - a.z, d = Math.hypot(dx, dz) || 1e-6;
    const reach = a.genome.torso + b.genome.torso + 0.35;
    if (d < reach) {
      // Corps à corps : les deux se repoussent ; le rapport de force fluctue.
      const nx = dx / d, nz = dz / d, overlap = reach - d;
      const power = Math.sin(this.time * 1.7 + a.genome.seed) * 0.6 + (a.baseSpeed - b.baseSpeed) * 0.8;
      a.x -= nx * overlap / 2; a.z -= nz * overlap / 2; b.x += nx * overlap / 2; b.z += nz * overlap / 2;
      a.vx += nx * power * dt * 1.2; a.vz += nz * power * dt * 1.2;
      b.vx += nx * power * dt * 1.2; b.vz += nz * power * dt * 1.2;
      a.vx -= nz * 0.6 * dt; b.vz += nx * 0.6 * dt;
    }
    for (let i = 0; i < 2; i++) {
      const ag = this.agents[i]!;
      if (Math.hypot(ag.x, ag.z) > this.ringRadius + 0.1) { this.winner = 1 - i; return; }
    }
    if (this.time > 45) this.winner = -1;
  }

  stepBalls(dt: number): void {
    this.balls.forEach((ball, k) => {
      const s = this.ballState[k]!;
      s.v[1] -= 9.81 * dt;
      for (let j = 0; j < 3; j++) s.p[j]! += s.v[j]! * dt;
      if (s.p[1] < ball.radius) { s.p[1] = ball.radius; s.v[1] *= -0.55; s.v[0] *= 0.97; s.v[2] *= 0.97; }
      // Un ballon qui touche une créature la bouscule.
      this.agents.forEach((a, i) => {
        const c = a.com(), dx = c.x - s.p[0], dy = c.y - s.p[1], dz = c.z - s.p[2];
        const r = a.genome.torso + ball.radius + 0.1;
        if (dx * dx + dy * dy + dz * dz < r * r && Math.hypot(...s.v) > 1) {
          this.push(i, [s.v[0] * 0.25 * s.mass, 1, s.v[2] * 0.25 * s.mass]);
          s.v = s.v.map(v => -v * 0.3) as Vec3;
        }
      });
      this.world.pos.set(s.p, ball.body * 3);
      this.world.contact[ball.body] = s.p[1] <= ball.radius + 0.01 ? 1 : 0;
    });
  }
}

// --------------------------------------------------------------- évolution
export class Evolution implements EvolutionLike {
  rng: Rng;
  grid: Grid;
  archive: Map<number, ArchiveEntry>;
  evaluations: number;

  constructor({ seed = 1 }: { seed?: number } = {}) {
    this.rng = new Rng(seed);
    this.grid = { nx: 12, ny: 12, xLabel: 'Nombre de pattes', yLabel: 'Longueur du corps' };
    this.archive = new Map();
    this.evaluations = 0;
  }

  step(): ArchiveEntry & { accepted: boolean } {
    const r = this.rng;
    const parent = this.archive.size && r.next() < 0.9 ? [...this.archive.values()][r.int(0, this.archive.size - 1)]! : null;
    const seed = r.int(1, 1e9);
    const genome = mockGenome(seed);
    const x = Math.min(11, Math.max(0, (parent ? parent.cell % 12 : r.int(0, 11)) + r.int(-1, 1)));
    const y = Math.min(11, Math.max(0, (parent ? Math.floor(parent.cell / 12) : r.int(0, 11)) + r.int(-1, 1)));
    const cell = y * 12 + x;
    const progress = 1 - Math.exp(-this.evaluations / 1500);
    const base = parent ? parent.fitness : 0.2;
    const fitness = Math.max(0, base + r.range(-0.25, 0.3) * (1.2 - progress) + (2.6 - base) * 0.01 + Math.sin(x * 0.7) * 0.05 + y * 0.004);
    this.evaluations++;
    const old = this.archive.get(cell);
    const accepted = !old || fitness > old.fitness;
    const child = { genome, fitness, cell, accepted };
    if (accepted) this.archive.set(cell, { genome, fitness, cell });
    return child;
  }

  best(): ArchiveEntry | null {
    let b: ArchiveEntry | null = null;
    for (const e of this.archive.values()) if (!b || e.fitness > b.fitness) b = e;
    return b;
  }
}
