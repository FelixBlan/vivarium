// Une scène : un monde physique, des créatures et une tâche. Voir docs/INTERFACE.md.

import { World } from './physics.ts';
import { Creature, type Brain } from './creature.ts';
import { Policy } from './policy.ts';
import { TransformerPolicy } from './transformer.ts';
import { Random } from './math.ts';
import type { Ball, BrainJSON, CreatureJSON, Mode, Vec3 } from './types.ts';

export const DT = 1 / 60;
export const RING = 3;              // rayon initial du ring
const SHRINK_START = 8, SHRINK_END = 25, RING_MIN = 0.6;
const MAX_BALLS = 12;
export const loadBrain = (json: BrainJSON): Brain => ('kind' in json ? new TransformerPolicy(json) : Policy.fromJSON(json));

const wrapAngle = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export interface ArenaOptions {
  mode?: Mode;
  creatures: CreatureJSON[];
  seed?: number;
  headings?: number[] | null;
  positions?: { x: number; z: number }[] | null;
}
export type Actions = (ArrayLike<number> | null)[];

export class Arena {
  readonly mode: Mode;
  readonly creatures: CreatureJSON[];
  readonly seed: number;
  time = 0;
  winner: number | null = null;
  ringRadius = RING;
  target = { x: 5, z: 0 };
  balls: Ball[] = [];
  agents!: Creature[];
  world!: World;
  private headings: number[] | null;
  private positions: { x: number; z: number }[] | null;
  private policies: (Brain | null)[];
  private rng!: Random;
  private tick = 0;
  private _nextBall = 0;
  private _steer: number[] = [];

  constructor({ mode = 'run', creatures, seed = 1, headings = null, positions = null }: ArenaOptions) {
    this.mode = mode;
    this.creatures = creatures;
    this.seed = seed;
    this.headings = headings;
    this.positions = positions;
    this.policies = creatures.map((c) => {
      const p = c.policies, json = p?.[mode] ?? (mode === 'sumo' ? p?.chase : null);
      return json ? loadBrain(json) : null;
    });
    this.reset();
  }

  reset(): void {
    this.rng = new Random(this.seed);
    this.time = 0;
    this.tick = 0;
    this.winner = null;
    this.ringRadius = RING;
    this.target = { x: 5, z: 0 };
    this.balls = [];
    this._nextBall = 0;
    const n = this.creatures.length;
    this.world = new World({ maxBodies: 16 * n + MAX_BALLS, maxJoints: 16 * n });
    this.agents = this.creatures.map((c, i) => {
      let x = 0, z = (i - (n - 1) / 2) * 2.5, heading = 0;
      if (this.mode === 'sumo') { x = i === 0 ? -1.5 : 1.5; z = 0; heading = (i === 0 ? 0 : Math.PI) + this.rng.range(-0.4, 0.4); }
      if (this.positions) ({ x, z } = this.positions[i]);
      if (this.headings) heading = this.headings[i];
      return new Creature(this.world, c.genome, { x, z, heading, policy: this.policies[i] });
    });
    if (this.mode === 'sumo') {
      // Chacun naît centré sur sa place, quel que soit son gabarit, avec un rythme décalé
      // au hasard : deux graines différentes donnent deux combats différents.
      for (const a of this.agents) {
        a.phase = this.rng.next();
        const c = a.com(), want = a === this.agents[0] ? -1.5 : 1.5;
        for (const p of a.parts) {
          this.world.pos[3 * p.body] += want - c.x;
          this.world.pos[3 * p.body + 2] -= c.z;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        for (const a of this.agents[i].parts) for (const b of this.agents[j].parts) this.world.addPair(a.body, b.body);
      }
    }
  }

  setTarget(x: number, z: number): void { this.target = { x, z }; }

  push(i: number, velocity: Vec3): void {
    for (const { body } of this.agents[i].parts) for (let k = 0; k < 3; k++) this.world.vel[3 * body + k] += velocity[k];
  }

  throwBall(pos: Vec3, velocity: Vec3, radius = 0.2, mass = 5): Ball {
    const { world } = this;
    let ball: Ball;
    if (this.balls.length < MAX_BALLS) {
      const body = world.addCapsule(pos, [0, 0, 0, 1], radius, 0, { mass, bounce: 0.5 });
      for (let b = 0; b < body; b++) world.addPair(b, body);
      ball = { body, radius };
      this.balls.push(ball);
    } else { // on recycle le plus ancien, en gardant sa taille et sa masse
      ball = this.balls[this._nextBall++ % MAX_BALLS];
      world.pos.set(pos, 3 * ball.body);
      world.spin.fill(0, 3 * ball.body, 3 * ball.body + 3);
    }
    world.vel.set(velocity, 3 * ball.body);
    return ball;
  }

  // Remplit les entrées de tâche d'une créature et renvoie l'écart de cap à corriger.
  //   0-2 direction du but (avant, côté) et distance   3-5 vitesse et hauteur de l'adversaire
  //   6-8 direction et distance du centre du ring      9 marge avant le bord
  //   10 marge de l'adversaire                         11 vaut 1 au sumo
  private _task(i: number): number {
    const a = this.agents[i], t = a.task, c = a.com();
    let gx = 1, gz = 0, distance = 1;
    if (this.mode !== 'run') {
      const goal = this.mode === 'sumo' ? this.agents[1 - i].com() : { ...this.target, y: 0 };
      gx = goal.x - c.x; gz = goal.z - c.z;
      distance = Math.hypot(gx, gz);
      if (this.mode === 'sumo') {
        const other = this.agents[1 - i], v = other.velocity();
        const [vf, vs] = a.toLocal(v.x, v.z), [cf, cs] = a.toLocal(-c.x, -c.z), r = Math.hypot(c.x, c.z);
        t[3] = vf; t[4] = vs; t[5] = goal.y;
        t[6] = cf / RING; t[7] = cs / RING; t[8] = r / RING;
        t[9] = this.ringRadius - r; t[10] = this.ringRadius - Math.hypot(goal.x, goal.z); t[11] = 1;
      }
    }
    const [f, s] = a.toLocal(gx, gz), n = Math.max(distance, 1e-6);
    t[0] = f / n; t[1] = s / n; t[2] = Math.min(distance, 3) / 3;
    return wrapAngle(Math.atan2(-gz, gx) - a.heading);
  }

  // Observation de chaque créature ; à appeler quand `needsControl` est vrai.
  observe(): void {
    for (const a of this.agents) a.updateHeading();
    this._steer = this.agents.map((_, i) => this._task(i));
    for (const a of this.agents) a.sense();
  }

  get needsControl(): boolean { return this.tick % 2 === 0; }

  // `actions[i]` remplace la décision du réseau de la créature i (utilisé à l'entraînement).
  step(actions: Actions | null = null): void {
    if (this.needsControl) {
      if (!actions) this.observe();
      this.agents.forEach((a, i) => a.act(this._steer[i], actions ? actions[i] : null));
    }
    this.world.step(DT);
    this.tick++;
    this.time += DT;
    for (const a of this.agents) a.afterStep(DT);
    if (this.mode === 'sumo') this._referee();
  }

  // Le ring rétrécit peu à peu : le combat a toujours une fin. Premier sorti, premier battu.
  private _referee(): void {
    const k = Math.min(1, Math.max(0, (this.time - SHRINK_START) / (SHRINK_END - SHRINK_START)));
    this.ringRadius = RING + (RING_MIN - RING) * k;
    if (this.winner !== null) return;
    const out = this.agents.map((a) => { const c = a.com(); return !(Math.hypot(c.x, c.z) < this.ringRadius); });
    if (out[0] && out[1]) this.winner = -1;
    else if (out[0]) this.winner = 1;
    else if (out[1]) this.winner = 0;
  }
}
