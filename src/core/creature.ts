// Une créature dans le monde physique : construction du corps, sens, et commande des muscles.

import { clamp, fromRotationVector, quatConj, quatFromY, quatMul, rotate, toRotationVector } from './math.ts';
import type { World } from './physics.ts';
import type { Genome, Oscillator, Part, Quat, Vec3 } from './types.ts';

// Ce qui décide des mouvements : perceptron (policy.ts) ou Transformer (transformer.ts).
export interface Brain { readonly activations: Float32Array[]; decide(creature: Creature): ArrayLike<number> }

type Range = [number, number];

const SWING: Range = [-1.3, 1.3], LIFT: Range = [-0.8, 0.8], SPINE: Range = [-0.6, 0.6];
const MAX_JOINT_SPEED = 12;       // rad/s : borne la puissance des muscles
const MUSCLE = 1e6;               // couple maximal = MUSCLE * rayon^3
const RESIDUAL = 0.6;             // amplitude de correction laissée au réseau, en radians
export const CONTROL_DT = 1 / 30; // le cerveau décide 30 fois par seconde
export const TASK_INPUTS = 12;
const BASE_INPUTS = 12;

// Degré de liberté : un axe de rotation commandé par un oscillateur.
export interface Dof {
  axis: Vec3; lo: number; hi: number; amp: number; phase: number; off: number; turn: number;
  target: number; angle: number; velocity: number;
}
export interface Joint { index: number; parent: number; child: number; rest: Quat; place: Vec3; dofs: Dof[] }
export interface CreatureOptions { x?: number; z?: number; heading?: number; policy?: Brain | null }

// Pièce du corps avant sa création dans le monde, dans le repère de la créature.
interface Plan {
  start: Vec3; end: Vec3; dir: Vec3; len: number; rad: number; parent: number; kind: 'torso' | 'limb';
  limb: number; depth: number; axes: Vec3[]; ranges: Range[]; osc: Oscillator[]; side: number; phase: number;
}

const middle = (p: Plan): Vec3 => [(p.start[0] + p.end[0]) / 2, (p.start[1] + p.end[1]) / 2, (p.start[2] + p.end[2]) / 2];
const along = (s: Vec3, d: Vec3, l: number): Vec3 => [s[0] + d[0] * l, s[1] + d[1] * l, s[2] + d[2] * l];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

export class Creature {
  readonly world: World;
  readonly genome: Genome;
  readonly policy: Brain | null;
  readonly parts: Part[];
  readonly joints: Joint[];
  readonly dofs: Dof[];
  readonly root: number;
  readonly mass: number;
  readonly effort: Float64Array;
  readonly task: Float64Array;
  readonly obs: Float64Array;
  readonly action: Float64Array;
  phase: number;
  clock: number;
  speed: number;
  heading: number;
  private _spawn: Quat;
  private _forward: Vec3;
  private _up: Vec3;

  constructor(world: World, genome: Genome, { x = 0, z = 0, heading = 0, policy = null }: CreatureOptions = {}) {
    this.world = world;
    this.genome = genome;
    this.policy = policy;
    this.parts = [];
    this.joints = [];
    this.dofs = [];
    this.phase = 0;
    this.clock = 0;
    this.speed = 0;
    this._spawn = fromRotationVector(0, heading, 0);
    this._develop(genome, x, z);
    this.root = this.parts[0].body;
    const q = this._quat(this.root);
    this._forward = rotate(quatConj(q), this._turn([1, 0, 0]));
    this._up = rotate(quatConj(q), [0, 1, 0]);
    this.heading = heading;
    this.mass = this.parts.reduce((m, p) => m + world.mass[p.body], 0);
    this.effort = new Float64Array(this.joints.length);
    this.task = new Float64Array(TASK_INPUTS);
    this.obs = new Float64Array(BASE_INPUTS + TASK_INPUTS + 2 * this.dofs.length + this.parts.length);
    this.action = new Float64Array(this.actionSize);
    this._apply(0, true);
  }

  get obsSize(): number { return this.obs.length; }
  get actionSize(): number { return this.dofs.length + 1; }
  get activations(): Float32Array[] { return this.policy ? this.policy.activations : []; }

  // --- construction ------------------------------------------------------------------

  private _turn(v: Vec3): Vec3 { return rotate(this._spawn, v); }

  private _develop(genome: Genome, originX: number, originZ: number): void {
    const { world } = this, plan: Plan[] = [];
    let x = 0;
    genome.spine.forEach((s, i) => {
      plan.push({
        start: [x, 0, 0], end: [x - s.len, 0, 0], dir: [-1, 0, 0], len: s.len, rad: s.rad, parent: i - 1, kind: 'torso', limb: -1, depth: i,
        axes: [[0, 1, 0], [0, 0, 1]], ranges: [SPINE, SPINE], osc: s.joint, side: 1, phase: 0,
      });
      x -= s.len;
    });
    genome.limbs.forEach((l, limb) => {
      const s = genome.spine[l.seg], base = plan[l.seg].start[0] - s.len * (0.5 - 0.45 * l.pos);
      for (const side of l.mirror ? [1, -1] : [1]) {
        const a = l.mirror ? l.azimuth : 0;
        let start: Vec3 = l.mirror ? [base, -Math.cos(a) * s.rad * 0.7, side * Math.sin(a) * s.rad * 0.9] : [base, 0, 0];
        let parent = l.seg;
        l.links.forEach((k, depth) => {
          const splay = l.mirror ? k.splay : 0;
          const dir: Vec3 = [Math.sin(k.pitch) * Math.cos(splay), -Math.cos(k.pitch) * Math.cos(splay), side * Math.sin(splay)];
          const second: Vec3 = l.mirror ? [1, 0, 0] : [0, 1, 0];
          plan.push({
            start, end: along(start, dir, k.len), dir, len: k.len, rad: k.rad, parent, kind: 'limb', limb, depth,
            axes: depth === 0 ? [[0, 0, 1], second] : [[0, 0, 1]], ranges: [SWING, LIFT],
            osc: k.joint, side, phase: side < 0 ? l.mirrorPhase : 0,
          });
          start = along(start, dir, k.len);
          parent = plan.length - 1;
        });
      }
    });

    let lowest = Infinity;
    for (const p of plan) lowest = Math.min(lowest, p.start[1] - p.rad, p.end[1] - p.rad);
    for (const p of plan) {
      const center = this._turn(middle(p));
      const pos: Vec3 = [originX + center[0], center[1] - lowest + 0.005, originZ + center[2]];
      const body = world.addCapsule(pos, quatMul(this._spawn, quatFromY(p.dir)), p.rad, p.len / 2);
      this.parts.push({ body, radius: p.rad, half: p.len / 2, kind: p.kind, limb: p.limb, depth: p.depth });
      if (p.parent >= 0) this._addJoint(p, plan[p.parent], this.parts[p.parent], body);
    }

    // Auto-collisions, sauf entre pièces reliées ou qui se chevauchent dès la naissance.
    for (let a = 0; a < plan.length; a++) {
      for (let b = a + 1; b < plan.length; b++) {
        if (plan[b].parent === a || plan[b].parent === plan[a].parent) continue;
        if (segmentDistance(plan[a], plan[b]) < plan[a].rad + plan[b].rad + 0.01) continue;
        world.addPair(this.parts[a].body, this.parts[b].body);
      }
    }
  }

  private _addJoint(p: Plan, parentPlan: Plan, parent: Part, body: number): void {
    const { world } = this;
    const qp = this._quat(parent.body), qc = this._quat(body);
    const anchor = rotate(quatConj(qp), this._turn(sub(p.start, middle(parentPlan))));
    const rest = quatMul(quatConj(qp), qc);
    const r = p.kind === 'torso' ? Math.min(p.rad, parent.radius) * 0.8 : p.rad;
    const index = world.addJoint(parent.body, body, anchor, [0, -p.len / 2, 0], rest, MUSCLE * r ** 3);
    const joint: Joint = { index, parent: parent.body, child: body, rest, place: p.start, dofs: [] };
    p.axes.forEach((axis, k) => {
      const o = p.osc[k];
      // L'axe Z balance d'avant en arrière ; les autres s'inversent d'un côté à l'autre.
      const sign = axis[2] ? 1 : p.side;
      const dof: Dof = {
        axis: rotate(quatConj(qp), this._turn(axis)), lo: sign > 0 ? p.ranges[k][0] : -p.ranges[k][1],
        hi: sign > 0 ? p.ranges[k][1] : -p.ranges[k][0], amp: sign * o.amp, phase: o.phase + p.phase,
        off: sign * o.off, turn: p.side * o.turn, target: 0, angle: 0, velocity: 0,
      };
      dof.target = clamp(dof.off, dof.lo, dof.hi);
      joint.dofs.push(dof);
      this.dofs.push(dof);
    });
    this.joints.push(joint);
  }

  // --- mesures -----------------------------------------------------------------------

  private _quat(b: number): Quat { const q = this.world.quat, i = 4 * b; return [q[i], q[i + 1], q[i + 2], q[i + 3]]; }

  com(): { x: number; y: number; z: number } {
    const { pos, mass } = this.world;
    let x = 0, y = 0, z = 0;
    for (const { body: b } of this.parts) { x += mass[b] * pos[3 * b]; y += mass[b] * pos[3 * b + 1]; z += mass[b] * pos[3 * b + 2]; }
    return { x: x / this.mass, y: y / this.mass, z: z / this.mass };
  }

  velocity(): { x: number; y: number; z: number } {
    const { vel, mass } = this.world;
    let x = 0, y = 0, z = 0;
    for (const { body: b } of this.parts) { x += mass[b] * vel[3 * b]; y += mass[b] * vel[3 * b + 1]; z += mass[b] * vel[3 * b + 2]; }
    return { x: x / this.mass, y: y / this.mass, z: z / this.mass };
  }

  partOf(body: number): number { return body - this.parts[0].body; }

  // 1 : torse à l'endroit, -1 : sur le dos.
  upright(): number { return rotate(this._quat(this.root), this._up)[1]; }

  updateHeading(): void {
    const f = rotate(this._quat(this.root), this._forward);
    if (f[0] * f[0] + f[2] * f[2] > 0.04) this.heading = Math.atan2(-f[2], f[0]);
  }

  // Exprime un vecteur horizontal du monde dans le repère de la créature : [avant, côté].
  toLocal(x: number, z: number): [number, number] {
    const c = Math.cos(this.heading), s = Math.sin(this.heading);
    return [c * x - s * z, s * x + c * z];
  }

  // Remplit et renvoie le vecteur d'observation donné au réseau.
  sense(): Float64Array {
    const { world, obs } = this, q = this._quat(this.root), inv = quatConj(q), i = 3 * this.root;
    this.updateHeading();
    for (const j of this.joints) {
      const r = toRotationVector(quatMul(quatMul(quatConj(this._quat(j.parent)), this._quat(j.child)), quatConj(j.rest)));
      for (const d of j.dofs) {
        const angle = r[0] * d.axis[0] + r[1] * d.axis[1] + r[2] * d.axis[2];
        d.velocity = this.clock > 0 ? (angle - d.angle) / CONTROL_DT : 0;
        d.angle = angle;
      }
    }
    let k = 0;
    for (const v of rotate(inv, [0, 1, 0])) obs[k++] = v;
    const [vf, vs] = this.toLocal(world.vel[i], world.vel[i + 2]);
    obs[k++] = vf; obs[k++] = world.vel[i + 1]; obs[k++] = vs;
    const [wf, ws] = this.toLocal(world.spin[i], world.spin[i + 2]);
    obs[k++] = wf; obs[k++] = world.spin[i + 1]; obs[k++] = ws;
    obs[k++] = world.pos[i + 1];
    obs[k++] = Math.sin(2 * Math.PI * this.phase); obs[k++] = Math.cos(2 * Math.PI * this.phase);
    for (const v of this.task) obs[k++] = v;
    for (const d of this.dofs) obs[k++] = d.angle;
    for (const d of this.dofs) obs[k++] = d.velocity * 0.1;
    for (const p of this.parts) obs[k++] = world.contact[p.body];
    return obs;
  }

  // --- commande ----------------------------------------------------------------------

  // `steer` : écart de cap à corriger, en radians. Appelé à 30 Hz.
  act(steer: number, action: ArrayLike<number> | null = null): void {
    if (!action) action = this.policy ? this.policy.decide(this) : null;
    for (let i = 0; i < this.action.length; i++) this.action[i] = action ? clamp(action[i], -1, 1) : 0;
    const tempo = 1 + 0.6 * this.action[this.dofs.length];
    this.phase = (this.phase + this.genome.freq * tempo * CONTROL_DT) % 1;
    this.clock += CONTROL_DT;
    this._apply(clamp(steer, -1, 1), false);
  }

  private _apply(steer: number, instant: boolean): void {
    const gain = Math.min(1, this.clock / 0.5), reach = MAX_JOINT_SPEED * CONTROL_DT;
    let k = 0;
    for (const j of this.joints) {
      let x = 0, y = 0, z = 0;
      for (const d of j.dofs) {
        const amp = d.amp * clamp(1 + d.turn * steer, 0, 2);
        const wanted = clamp(d.off + gain * amp * Math.sin(2 * Math.PI * (this.phase + d.phase))
          + RESIDUAL * this.action[k++], d.lo, d.hi);
        d.target = instant ? wanted : clamp(wanted, d.target - reach, d.target + reach);
        x += d.target * d.axis[0]; y += d.target * d.axis[1]; z += d.target * d.axis[2];
      }
      this.world.jointTarget.set(quatMul(fromRotationVector(x, y, z), j.rest), 4 * j.index);
    }
  }

  // À appeler après chaque pas du monde.
  afterStep(dt: number): void {
    for (let i = 0; i < this.joints.length; i++) this.effort[i] = this.world.jointLoad[this.joints[i].index];
    const v = this.velocity();
    this.speed += (Math.hypot(v.x, v.z) - this.speed) * Math.min(1, 2 * dt);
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
