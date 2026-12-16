// Environnements d'apprentissage : chaque pas dure 1/30 s et renvoie { reward, done, cut }.
//   done : fin réelle (chute, sortie du ring) ; cut : fin par limite de temps.

import { Arena, type Actions } from '../core/arena.ts';
import type { Creature } from '../core/creature.ts';
import type { Random } from '../core/math.ts';
import type { CreatureJSON } from '../core/types.ts';

export interface StepResult { reward: number; done: boolean; cut: boolean; score: number }
export interface Env { readonly obs: Float64Array; reset(): void; step(action: ArrayLike<number>): StepResult }

// Récompense décrite par des données : une somme de termes pondérés sur des mesures nommées.
// C'est le format que doit produire un concepteur automatique (voir docs/INTERFACE.md).
export const FEATURES = [
  'progress', 'speed', 'forward', 'sideways', 'upright', 'effort', 'height', 'spin', 'bounce', 'contact', 'reached',
] as const;
export type Feature = (typeof FEATURES)[number];
export interface RewardTerm {
  feature: Feature;
  weight: number;
  transform?: 'linear' | 'square' | 'bell'; // bell : 1 quand la mesure vaut target, puis décroît
  target?: number;
  scale?: number;
}
export interface RewardSpec { terms: RewardTerm[]; fallPenalty?: number }

export const DEFAULT_REWARD: RewardSpec = {
  terms: [
    { feature: 'progress', weight: 1 },
    { feature: 'upright', weight: 0.2 },
    { feature: 'effort', weight: -0.3 },
    { feature: 'reached', weight: 3 },
  ],
  fallPenalty: 10,
};

export function checkReward(spec: RewardSpec): RewardSpec {
  if (!Array.isArray(spec?.terms) || !spec.terms.length) throw new Error('récompense sans terme');
  for (const t of spec.terms) {
    if (!FEATURES.includes(t.feature)) throw new Error(`mesure inconnue : ${t.feature}`);
    if (!Number.isFinite(t.weight)) throw new Error(`poids invalide pour ${t.feature}`);
    if (t.scale !== undefined && !(Number.isFinite(t.scale) && t.scale > 0)) throw new Error(`échelle invalide pour ${t.feature}`);
    if (t.target !== undefined && !Number.isFinite(t.target)) throw new Error(`cible invalide pour ${t.feature}`);
    if (t.transform && !['linear', 'square', 'bell'].includes(t.transform)) throw new Error(`transformation inconnue : ${t.transform}`);
  }
  if (spec.fallPenalty !== undefined && !Number.isFinite(spec.fallPenalty)) throw new Error('fallPenalty invalide');
  return spec;
}

export function computeReward(spec: RewardSpec, f: Record<Feature, number>): number {
  let total = 0;
  for (const t of spec.terms) {
    const x = (f[t.feature] - (t.target ?? 0)) / (t.scale ?? 1);
    total += t.weight * (t.transform === 'square' ? x * x : t.transform === 'bell' ? Math.exp(-x * x) : x);
  }
  return Math.max(-20, Math.min(20, total));
}

const mean = (a: Float64Array) => { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : 0; };

export const CHASE_STEPS = 450; // 15 s

// Poursuivre une cible qui change de place, en se faisant bousculer.
export class ChaseEnv implements Env {
  private creature: CreatureJSON;
  private rng: Random;
  private reward: RewardSpec;
  private arena!: Arena;
  agent!: Creature;
  steps = 0;
  private down = 0;
  private travel = 0;

  constructor(creature: CreatureJSON, rng: Random, reward: RewardSpec = DEFAULT_REWARD) {
    this.reward = checkReward(reward);
    this.creature = { genome: creature.genome };
    this.rng = rng;
    this.reset();
  }

  reset(): void {
    const { rng } = this;
    this.arena = new Arena({ mode: 'chase', creatures: [this.creature], headings: [rng.range(-Math.PI, Math.PI)] });
    this.agent = this.arena.agents[0];
    this.agent.phase = rng.next();
    this.steps = 0;
    this.down = 0;
    this.travel = 0;
    this._newTarget();
    this.arena.observe();
  }

  private _newTarget(): void {
    const c = this.agent.com(), a = this.rng.range(-Math.PI, Math.PI), r = this.rng.range(2, 8);
    this.arena.setTarget(c.x + r * Math.cos(a), c.z + r * Math.sin(a));
  }

  private _distance(): number {
    const c = this.agent.com(), t = this.arena.target;
    return Math.hypot(t.x - c.x, t.z - c.z);
  }

  get obs(): Float64Array { return this.agent.obs; }

  step(action: ArrayLike<number>): StepResult {
    const { arena, agent, rng } = this, before = this._distance();
    if (this.steps > 30 && rng.chance(1 / 120)) {
      const a = rng.range(-Math.PI, Math.PI), v = rng.range(0.3, 1.5);
      arena.push(0, [v * Math.cos(a), 0, v * Math.sin(a)]);
    }
    arena.step([action]); arena.step([action]);
    const after = this._distance(), progress = before - after, up = agent.upright();
    this.travel += progress;
    const reached = after < 0.6, v = agent.velocity(), [forward, sideways] = agent.toLocal(v.x, v.z);
    let touching = 0;
    for (const p of agent.parts) touching += arena.world.contact[p.body];
    let reward = computeReward(this.reward, {
      progress: Math.max(-5, Math.min(5, progress * 30)), speed: Math.hypot(v.x, v.z), forward, sideways,
      upright: up, effort: mean(agent.effort), height: agent.com().y, spin: arena.world.spin[3 * agent.root + 1],
      bounce: v.y, contact: touching / agent.parts.length, reached: reached ? 1 : 0,
    });
    if (reached) this._newTarget();
    this.steps++;
    this.down = up < 0 ? this.down + 1 : 0;
    const broken = !Number.isFinite(after) || agent.com().y > 3 || arena.world.overspeed > 40;
    const done = broken || this.down > 30;
    if (broken) reward = 0;
    if (done) reward -= this.reward.fallPenalty ?? 10;
    const cut = !done && this.steps >= CHASE_STEPS;
    const speed = this.travel / (this.steps / 30);
    arena.observe();
    return { reward, done, cut, score: speed };
  }
}

// Sumo contre un adversaire tiré au hasard dans un vivier.
export class SumoEnv implements Env {
  private creature: CreatureJSON;
  private rng: Random;
  private opponents: CreatureJSON[];
  private arena!: Arena;
  private agent!: Creature;
  private other!: Creature;
  private side = 0;
  private potential = 0;

  constructor(creature: CreatureJSON, rng: Random, opponents: CreatureJSON[]) {
    this.creature = { genome: creature.genome };
    this.rng = rng;
    this.opponents = opponents;
    this.reset();
  }

  reset(): void {
    const { rng } = this, opponent = rng.pick(this.opponents);
    this.side = rng.int(2);
    const creatures = this.side === 0 ? [this.creature, opponent] : [opponent, this.creature];
    this.arena = new Arena({ mode: 'sumo', creatures, seed: rng.int(1e9) });
    this.agent = this.arena.agents[this.side];
    this.other = this.arena.agents[1 - this.side];
    this.potential = this._potential();
    this.arena.observe();
  }

  private _potential(): number {
    const a = this.agent.com(), b = this.other.com();
    const gap = Math.hypot(a.x - b.x, a.z - b.z);
    return Math.hypot(b.x, b.z) - Math.hypot(a.x, a.z) - 0.3 * gap;
  }

  get obs(): Float64Array { return this.agent.obs; }

  step(action: ArrayLike<number>): StepResult {
    const { arena, side } = this, actions: Actions = side === 0 ? [action, null] : [null, action];
    arena.step(actions);
    if (arena.winner === null) arena.step(actions);
    const potential = this._potential(), gain = potential - this.potential;
    this.potential = potential;
    const done = arena.winner !== null;
    let reward = Number.isFinite(gain) ? 5 * Math.max(-0.3, Math.min(0.3, gain)) : 0;
    reward += 0.05 * this.agent.upright() - 0.1 * mean(this.agent.effort);
    const won = arena.winner === side;
    if (done) reward += won ? 30 : arena.winner === -1 ? -5 : -30;
    arena.observe();
    return { reward, done, cut: false, score: won ? 1 : arena.winner === -1 ? 0.5 : 0 };
  }
}
