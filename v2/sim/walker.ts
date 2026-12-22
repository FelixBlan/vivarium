// Un corps dans le monde physique : construction, sens et muscles.
//
// L'idée importante est dans `sense` : chaque articulation est décrite par l'effet qu'elle a
// (si je tourne, mon pied part vers où ?) dans un repère commun à tous les corps, et pas par son
// nom ou son numéro. C'est ce qui permet au meme cerveau de servir sur un corps jamais vu.

import { type Body, type Quat, type Vec3 } from './body.ts';
import { clamp, fromRotationVector, quatConj, quatFromY, quatMul, rotate, toRotationVector } from './math.ts';
import type { World } from './physics.ts';

type Range = [number, number];
const SWING: Range = [-1.3, 1.3], LIFT: Range = [-0.8, 0.8], SPINE: Range = [-0.6, 0.6];
const MAX_JOINT_SPEED = 12;       // rad/s
const MUSCLE = 1e6;               // couple max = MUSCLE * rayon^3
const FORCE = 3.5;
const REACH = 0.8;                // rad pour une commande de 1
export const CONTROL_DT = 1 / 30;
export const GLOBAL_INPUTS = 20;
export const JOINT_INPUTS = 36;

interface Dof { axis: Vec3; lo: number; hi: number; target: number; angle: number; velocity: number }
interface Joint { index: number; parent: number; child: number; tip: number; rest: Quat; dofs: Dof[]; chain: number }
export interface Part { body: number; radius: number; half: number; kind: 'torso' | 'limb'; limb: number; side: number; depth: number }
interface Plan {
  start: Vec3; end: Vec3; dir: Vec3; len: number; rad: number; parent: number; kind: 'torso' | 'limb';
  limb: number; side: number; depth: number; tip: number; axes: Vec3[]; ranges: Range[];
}

const middle = (p: Plan): Vec3 => [(p.start[0] + p.end[0]) / 2, (p.start[1] + p.end[1]) / 2, (p.start[2] + p.end[2]) / 2];
const along = (s: Vec3, d: Vec3, l: number): Vec3 => [s[0] + d[0] * l, s[1] + d[1] * l, s[2] + d[2] * l];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

export class Walker {
  readonly world: World;
  readonly body: Body;
  readonly parts: Part[] = [];
  readonly joints: Joint[] = [];
  readonly dofs: Dof[] = [];
  readonly mass: number;
  readonly size: number;   // hauteur du torse au repos : l'unité de longueur du corps
  readonly stands: boolean; // ses pattes portent le torse au repos
  readonly pace: number;   // vitesse naturelle, m/s (nombre de Froude)
  readonly globals = new Float32Array(GLOBAL_INPUTS);
  readonly tokens: Float32Array;
  readonly last: Float64Array;
  phase = 0;
  clock = 0;
  heading: number;
  effort = 0;
  private _spawn: Quat;
  private _forward: Vec3;
  private _up: Vec3;

  constructor(world: World, body: Body, { x = 0, z = 0, heading = 0 } = {}) {
    this.world = world;
    this.body = body;
    this.heading = heading;
    this._spawn = fromRotationVector(0, heading, 0);
    this._develop(body, x, z);
    const inv = quatConj(this._quat(this.root));
    this._forward = rotate(inv, rotate(this._spawn, [1, 0, 0]));
    this._up = rotate(inv, [0, 1, 0]);
    this.mass = this.parts.reduce((m, p) => m + world.mass[p.body], 0);
    this.size = Math.max(0.2, world.pos[3 * this.root + 1]);
    this.stands = this.parts.every((p) => p.kind === 'limb' || world.pos[3 * p.body + 1] > p.radius + 0.05);
    this.pace = 0.55 * Math.sqrt(9.81 * this.size);
    this._strengthen();
    this.tokens = new Float32Array(this.dofs.length * JOINT_INPUTS);
    this.last = new Float64Array(this.dofs.length + 1);
    this._aim();
  }

  get root(): number { return this.parts[0].body; }

  private _develop(body: Body, originX: number, originZ: number): void {
    const { world } = this, plan: Plan[] = [];
    let x = 0;
    body.spine.forEach((s, i) => {
      plan.push({
        start: [x, 0, 0], end: [x - s.len, 0, 0], dir: [-1, 0, 0], len: s.len, rad: s.rad, parent: i - 1, kind: 'torso',
        limb: -1, side: 0, depth: i, tip: i, axes: [[0, 1, 0], [0, 0, 1]], ranges: [SPINE, SPINE],
      });
      x -= s.len;
    });
    body.limbs.forEach((l, limb) => {
      const seg = Math.min(l.seg, body.spine.length - 1), s = body.spine[seg];
      const base = plan[seg].start[0] - s.len * (0.5 - 0.45 * l.pos);
      for (const side of l.mirror ? [1, -1] : [1]) {
        const a = l.mirror ? l.azimuth : 0;
        let start: Vec3 = l.mirror ? [base, -Math.cos(a) * s.rad * 0.7, side * Math.sin(a) * s.rad * 0.9] : [base, 0, 0];
        let parent = seg;
        const tip = plan.length + l.links.length - 1;
        l.links.forEach((k, depth) => {
          const splay = l.mirror ? k.splay : 0;
          const dir: Vec3 = [Math.sin(k.pitch) * Math.cos(splay), -Math.cos(k.pitch) * Math.cos(splay), side * Math.sin(splay)];
          const second: Vec3 = l.mirror ? [side, 0, 0] : [0, 1, 0];
          plan.push({
            start, end: along(start, dir, k.len), dir, len: k.len, rad: k.rad, parent, kind: 'limb', limb, side: l.mirror ? side : 0,
            depth, tip, axes: depth === 0 ? [[0, 0, 1], second] : [[0, 0, 1]], ranges: [SWING, LIFT],
          });
          start = along(start, dir, k.len);
          parent = plan.length - 1;
        });
      }
    });

    let lowest = Infinity;
    for (const p of plan) lowest = Math.min(lowest, p.start[1] - p.rad, p.end[1] - p.rad);
    const first = world.count;
    for (const p of plan) {
      const c = rotate(this._spawn, middle(p));
      const pos: Vec3 = [originX + c[0], c[1] - lowest + 0.005, originZ + c[2]];
      const b = world.addCapsule(pos, quatMul(this._spawn, quatFromY(p.dir)), p.rad, p.len / 2);
      this.parts.push({ body: b, radius: p.rad, half: p.len / 2, kind: p.kind, limb: p.limb, side: p.side, depth: p.depth });
      if (p.parent >= 0) this._addJoint(p, plan, first, b);
    }
    // Auto-collisions, sauf entre pièces reliées ou deja en contact a la naissance.
    for (let a = 0; a < plan.length; a++) {
      for (let b = a + 1; b < plan.length; b++) {
        if (plan[b].parent === a || plan[b].parent === plan[a].parent) continue;
        if (segmentDistance(plan[a], plan[b]) < plan[a].rad + plan[b].rad + 0.01) continue;
        world.addPair(this.parts[a].body, this.parts[b].body);
      }
    }
  }

  private _addJoint(p: Plan, plan: Plan[], first: number, child: number): void {
    const { world } = this, parentPlan = plan[p.parent], parent = this.parts[p.parent];
    const qp = this._quat(parent.body), inv = quatConj(qp);
    const anchor = rotate(inv, rotate(this._spawn, sub(p.start, middle(parentPlan))));
    const rest = quatMul(inv, this._quat(child));
    const r = p.kind === 'torso' ? Math.min(p.rad, parent.radius) * 0.8 : p.rad;
    const index = world.addJoint(parent.body, child, anchor, [0, -p.len / 2, 0], rest, MUSCLE * r ** 3);
    let chain = 0;
    for (let k = plan.indexOf(p); k <= p.tip; k++) chain += plan[k].len;
    const joint: Joint = { index, parent: parent.body, child, tip: first + p.tip, rest, dofs: [], chain };
    p.axes.forEach((axis, k) => {
      const dof: Dof = { axis: rotate(inv, rotate(this._spawn, axis)), lo: p.ranges[k][0], hi: p.ranges[k][1], target: 0, angle: 0, velocity: 0 };
      joint.dofs.push(dof);
      this.dofs.push(dof);
    });
    this.joints.push(joint);
  }

  // La force vient de l'épaisseur, mais un dessin trop fin ou trop lourd ne tiendrait pas debout :
  // on garantit aux pattes de quoi porter FORCE fois le poids, toutes ensembles.
  private _strengthen(): void {
    const { world } = this, legs = this.joints.filter((j) => this.parts[j.child - this.root].side !== 0);
    const count = legs.filter((j) => this.parts[j.child - this.root].depth === 0).length;
    for (const j of legs) {
      const torque = Math.max(world.maxTorque[j.index], (FORCE * this.mass * 9.81 * this.size) / count);
      world.setStrength(j.index, torque);
    }
  }

  private _quat(b: number): Quat { const q = this.world.quat, i = 4 * b; return [q[i], q[i + 1], q[i + 2], q[i + 3]]; }

  com(): Vec3 { return this._mean(this.world.pos); }
  velocity(): Vec3 { return this._mean(this.world.vel); }
  private _mean(a: Float64Array): Vec3 {
    let x = 0, y = 0, z = 0;
    for (const { body: b } of this.parts) { const m = this.world.mass[b]; x += m * a[3 * b]; y += m * a[3 * b + 1]; z += m * a[3 * b + 2]; }
    return [x / this.mass, y / this.mass, z / this.mass];
  }

  // 1 : à l'endroit, -1 : sur le dos.
  upright(): number { return rotate(this._quat(this.root), this._up)[1]; }

  // Le ventre touche-t-il par terre ?
  belly(): boolean { return this.parts.some((p) => p.kind === 'torso' && this.world.contact[p.body] > 0); }

  // `course` : direction voulue dans le monde (radians). Remplit globals et tokens.
  sense(course: number): void {
    const { world, globals: g, tokens: t, size, pace } = this, { pos, vel, spin, axis } = world, root = this.root, i = 3 * root;
    const q = this._quat(root), f = rotate(q, this._forward), up = rotate(q, this._up);
    if (f[0] * f[0] + f[2] * f[2] > 0.04) this.heading = Math.atan2(-f[2], f[0]);
    const c = Math.cos(this.heading), s = Math.sin(this.heading);
    const v = this.velocity(), err = course - this.heading;
    let k = 0;
    g[k++] = f[1]; g[k++] = c * up[0] - s * up[2]; g[k++] = up[1]; g[k++] = s * up[0] + c * up[2];
    g[k++] = (c * v[0] - s * v[2]) / pace; g[k++] = v[1] / pace; g[k++] = (s * v[0] + c * v[2]) / pace;
    g[k++] = 0.3 * (c * spin[i] - s * spin[i + 2]); g[k++] = 0.3 * spin[i + 1]; g[k++] = 0.3 * (s * spin[i] + c * spin[i + 2]);
    g[k++] = pos[i + 1] / size;
    g[k++] = Math.sin(2 * Math.PI * this.phase); g[k++] = Math.cos(2 * Math.PI * this.phase);
    g[k++] = Math.cos(err); g[k++] = Math.sin(err);
    g[k++] = 0.5 * Math.log(this.mass / 40); g[k++] = Math.log(size / 0.45); g[k++] = this.dofs.length / 12 - 1;
    g[k++] = this.last[this.dofs.length]; g[k++] = this.body.spine.length - 2;
    for (let n = 0; n < k; n++) g[n] = g[n] > 5 ? 5 : g[n] < -5 ? -5 : g[n];

    k = 0;
    let d = 0;
    for (const j of this.joints) {
      const qp = this._quat(j.parent), child = 3 * j.child, tip = 3 * j.tip, hc = world.half[j.child], ht = world.half[j.tip];
      const r = toRotationVector(quatMul(quatMul(quatConj(qp), this._quat(j.child)), quatConj(j.rest)));
      // Articulation et bout du membre, par rapport au torse.
      const jx = pos[child] - hc * axis[child], jy = pos[child + 1] - hc * axis[child + 1], jz = pos[child + 2] - hc * axis[child + 2];
      const ex = ht * axis[tip], ey = ht * axis[tip + 1], ez = ht * axis[tip + 2];
      const fx = pos[tip] + ex, fy = pos[tip + 1] + ey, fz = pos[tip + 2] + ez;
      const vx = vel[tip] + spin[tip + 1] * ez - spin[tip + 2] * ey, vy = vel[tip + 1] + spin[tip + 2] * ex - spin[tip] * ez;
      const vz = vel[tip + 2] + spin[tip] * ey - spin[tip + 1] * ex;
      const ax = jx - pos[i], az = jz - pos[i + 2], bx = fx - pos[i], bz = fz - pos[i + 2], lx = fx - jx, ly = fy - jy, lz = fz - jz;
      const torso = j.child < this.parts[0].body + this.body.spine.length ? 1 : 0;
      j.dofs.forEach((o, n) => {
        const angle = r[0] * o.axis[0] + r[1] * o.axis[1] + r[2] * o.axis[2], start = k;
        o.velocity = this.clock > 0 ? (angle - o.angle) / CONTROL_DT : 0;
        o.angle = angle;
        const w = rotate(qp, o.axis);
        // Déplacement du bout si l'articulation tourne d'un radian.
        const mx = w[1] * lz - w[2] * ly, my = w[2] * lx - w[0] * lz, mz = w[0] * ly - w[1] * lx;
        t[k++] = angle; t[k++] = 0.1 * o.velocity; t[k++] = o.target; t[k++] = o.target - angle; t[k++] = this.last[d];
        t[k++] = world.contact[j.child]; t[k++] = world.contact[j.tip]; t[k++] = world.jointLoad[j.index];
        t[k++] = c * w[0] - s * w[2]; t[k++] = w[1]; t[k++] = s * w[0] + c * w[2];
        t[k++] = (c * mx - s * mz) / size; t[k++] = my / size; t[k++] = (s * mx + c * mz) / size;
        t[k++] = (c * ax - s * az) / size; t[k++] = (jy - pos[i + 1]) / size; t[k++] = (s * ax + c * az) / size;
        t[k++] = (c * bx - s * bz) / size; t[k++] = (fy - pos[i + 1]) / size; t[k++] = (s * bx + c * bz) / size;
        t[k++] = (fy - world.radius[j.tip]) / size;
        t[k++] = 0.5 * (c * vx - s * vz) / pace; t[k++] = 0.5 * vy / pace; t[k++] = 0.5 * (s * vx + c * vz) / pace;
        t[k++] = o.lo + 1; t[k++] = o.hi - 1; t[k++] = torso; t[k++] = n; t[k++] = j.child === j.tip ? 1 : 0;
        t[k++] = j.chain / size; t[k++] = Math.log(world.maxTorque[j.index] / (this.mass * 9.81 * size)); t[k++] = 2 * hc / size;
        t[k++] = 10 * world.radius[j.child] - 0.6; t[k++] = Math.log(size / 0.45);
        t[k++] = Math.sin(2 * Math.PI * this.phase); t[k++] = Math.cos(2 * Math.PI * this.phase);
        for (let m = start; m < k; m++) t[m] = t[m] > 5 ? 5 : t[m] < -5 ? -5 : t[m];
        d++;
      });
    }
  }

  // Une commande par degré de liberté, puis le tempo. Appelé à 30 Hz.
  act(action: ArrayLike<number>): void {
    const n = this.dofs.length, reach = MAX_JOINT_SPEED * CONTROL_DT;
    for (let i = 0; i <= n; i++) this.last[i] = clamp(action[i], -1.5, 1.5);
    this.phase = (this.phase + 0.35 * Math.sqrt(9.81 / this.size) * (1 + 0.4 * clamp(this.last[n], -1, 1)) * CONTROL_DT) % 1;
    this.clock += CONTROL_DT;
    this.dofs.forEach((o, i) => { o.target = clamp(clamp(REACH * this.last[i], o.lo, o.hi), o.target - reach, o.target + reach); });
    this._aim();
  }

  private _aim(): void {
    for (const j of this.joints) {
      let x = 0, y = 0, z = 0;
      for (const o of j.dofs) { x += o.target * o.axis[0]; y += o.target * o.axis[1]; z += o.target * o.axis[2]; }
      this.world.jointTarget.set(quatMul(fromRotationVector(x, y, z), j.rest), 4 * j.index);
    }
  }

  load(): number {
    let s = 0;
    for (const j of this.joints) s += this.world.jointLoad[j.index];
    return s / Math.max(1, this.joints.length);
  }
}

function segmentDistance(a: Plan, b: Plan): number {
  let best = Infinity;
  for (let i = 0; i <= 8; i++) {
    for (let j = 0; j <= 8; j++) {
      const d = sub(along(a.start, a.dir, (a.len * i) / 8), along(b.start, b.dir, (b.len * j) / 8));
      best = Math.min(best, Math.hypot(...d));
    }
  }
  return best;
}
