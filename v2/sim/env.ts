// Exercice d'entrainement : suivre un cap qui change, avec un nouveau corps à chaque essai.

import type { Body } from './body.ts';
import { Random } from './math.ts';
import { World } from './physics.ts';
import { Walker } from './walker.ts';

export const EPISODE = 300; // 10 s
export interface Result { reward: number; done: boolean; cut: boolean }

export class CourseEnv {
  walker!: Walker;
  world!: World;
  steps = 0;
  travel = 0;       // distance parcourue dans la direction demandée
  standing = 0;     // nombre de pas passés debout
  course = 0;
  private rng: Random;
  private next: () => Body;
  private hard: boolean;
  private down = 0;
  private previous = new Float64Array(0);

  constructor(rng: Random, next: () => Body, hard = true) { this.rng = rng; this.next = next; this.hard = hard; this.reset(); }

  reset(): void {
    const { rng } = this;
    this.world = new World({ maxBodies: 24, maxJoints: 24 });
    const heading = rng.range(-Math.PI, Math.PI);
    this.walker = new Walker(this.world, this.next(), { heading });
    this.walker.phase = rng.next();
    this.course = heading + (rng.chance(0.5) ? 0 : rng.range(-1.2, 1.2));
    this.steps = this.travel = this.down = this.standing = 0;
    this.previous = new Float64Array(this.walker.dofs.length);
    this.walker.sense(this.course);
  }

  step(action: ArrayLike<number>): Result {
    const { walker: w, world, rng } = this;
    if (this.steps > 0 && rng.chance(1 / 120)) this.course += rng.range(-1.5, 1.5);
    if (this.hard && rng.chance(1 / 150)) {
      const a = rng.range(-Math.PI, Math.PI), v = rng.range(0.2, 0.8);
      for (const p of w.parts) { world.vel[3 * p.body] += v * Math.cos(a); world.vel[3 * p.body + 2] += v * Math.sin(a); }
    }
    w.act(action);
    world.step(1 / 60);
    let load = w.load();
    world.step(1 / 60);
    load = (load + w.load()) / 2;
    w.sense(this.course);

    const v = w.velocity(), c = Math.cos(this.course), s = Math.sin(this.course), up = w.upright();
    const along = c * v[0] - s * v[2], aside = s * v[0] + c * v[2];
    let jerk = 0;
    for (let i = 0; i < this.previous.length; i++) { jerk += (w.last[i] - this.previous[i]) ** 2; this.previous[i] = w.last[i]; }
    jerk /= this.previous.length;
    let reward = 2.5 * Math.max(-1, Math.min(1.5, along / w.pace)) - 0.3 * Math.min(1.5, Math.abs(aside) / w.pace)
      + 0.3 * Math.cos(this.course - w.heading) + 0.3 * up - 0.2 * load - 0.08 * jerk;
    // Avancer sur le ventre n'est pas marcher.
    if (w.stands) reward += 0.6 * Math.min(1, world.pos[3 * w.root + 1] / w.size) - (w.belly() ? 1 : 0);
    this.travel += along / 30;
    if (!w.stands || !w.belly() && world.pos[3 * w.root + 1] > 0.5 * w.size) this.standing++;
    this.steps++;
    // Retournée, ou effondrée sur le ventre : l'essai s'arrête, elle repartira debout.
    const fallen = up < 0.1 || (w.stands && (w.belly() || world.pos[3 * w.root + 1] < 0.4 * w.size));
    this.down = fallen ? this.down + 1 : 0;
    const broken = !Number.isFinite(along) || world.overspeed > 400;
    const done = broken || this.down > 10;
    if (done) reward = -5;
    return { reward, done, cut: !done && this.steps >= EPISODE };
  }
}
