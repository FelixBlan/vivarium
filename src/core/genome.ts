// Génome d'une créature : corps et rythme de marche, avec création aléatoire et mutations.
//
// {
//   freq                                  rythme de base, en Hz
//   spine: [{ len, rad, joint }]          segments du torse, de l'avant vers l'arrière
//   limbs: [{ seg, pos, azimuth, mirror, mirrorPhase, links: [{ len, rad, pitch, splay, joint }] }]
// }
// joint = [oscillateur, ...] avec oscillateur = { amp, phase, off, turn }
// (`turn` module l'amplitude quand la créature dévie de son cap).
// Un membre `mirror` est copié de l'autre côté du corps, décalé de `mirrorPhase` tour.

import { clamp, type Random } from './math.ts';
import type { Genome, LimbGene, LinkGene, Oscillator, SpineGene } from './types.ts';

type Range = [number, number];

export const LIMITS = {
  maxSpine: 3, maxLimbs: 4, maxLinks: 3, maxParts: 16,
  torsoLen: [0.2, 0.8] as Range, torsoRad: [0.08, 0.2] as Range,
  limbLen: [0.12, 0.65] as Range, limbRad: [0.035, 0.1] as Range,
  freq: [0.5, 3] as Range,
};

const oscillator = (rng: Random, amp: number): Oscillator => ({
  amp: rng.range(0, amp), phase: rng.next(), off: rng.range(-0.3, 0.3), turn: rng.range(-0.5, 0.5),
});

function randomLink(rng: Random, index: number, pitch: number): LinkGene {
  return {
    len: rng.range(0.2, 0.5), rad: rng.range(0.045, 0.08),
    pitch: pitch + rng.range(-0.6, 0.6), splay: rng.range(0, 0.7),
    joint: index === 0 ? [oscillator(rng, 0.8), oscillator(rng, 0.4)] : [oscillator(rng, 0.8)],
  };
}

function randomLimb(rng: Random, segments: number): LimbGene {
  const mirror = rng.chance(0.8);
  // Les membres pairs pointent vers le bas, les impairs forment cous et queues.
  const pitch = mirror ? 0 : rng.pick([-Math.PI / 2, Math.PI / 2]);
  const links: LinkGene[] = [];
  for (let i = 0, n = 1 + rng.int(LIMITS.maxLinks); i < n; i++) links.push(randomLink(rng, i, pitch));
  return {
    seg: rng.int(segments), pos: rng.range(-1, 1), azimuth: rng.range(0.4, 1.6),
    mirror, mirrorPhase: rng.chance(0.5) ? 0.5 : 0, links,
  };
}

const randomSegment = (rng: Random): SpineGene => ({
  len: rng.range(0.3, 0.6), rad: rng.range(0.09, 0.16),
  joint: [oscillator(rng, 0.3), oscillator(rng, 0.3)],
});

export function countParts(genome: Genome): number {
  return genome.spine.length + genome.limbs.reduce((n, l) => n + l.links.length * (l.mirror ? 2 : 1), 0);
}

export const countLimbs = (genome: Genome): number => genome.limbs.reduce((n, l) => n + (l.mirror ? 2 : 1), 0);

export function randomGenome(rng: Random): Genome {
  for (;;) {
    const genome: Genome = { freq: rng.range(0.8, 2), spine: [], limbs: [] };
    for (let i = 0, n = 1 + rng.int(LIMITS.maxSpine); i < n; i++) genome.spine.push(randomSegment(rng));
    for (let i = 0, n = 1 + rng.int(LIMITS.maxLimbs); i < n; i++) genome.limbs.push(randomLimb(rng, genome.spine.length));
    if (countParts(genome) <= LIMITS.maxParts) return genome;
  }
}

const wrap = (x: number) => x - Math.floor(x);

function mutateJoint(joint: Oscillator[], rng: Random, rate: number, size: number): void {
  for (const o of joint) {
    if (rng.chance(rate)) o.amp = clamp(o.amp + size * 0.3 * rng.normal(), 0, 1.2);
    if (rng.chance(rate)) o.phase = wrap(o.phase + size * 0.2 * rng.normal());
    if (rng.chance(rate)) o.off = clamp(o.off + size * 0.25 * rng.normal(), -1, 1);
    if (rng.chance(rate)) o.turn = clamp(o.turn + size * 0.4 * rng.normal(), -2, 2);
  }
}

// Les mutations de structure sont rares : elles obligent à réapprendre à marcher.
export function mutate(parent: Genome, rng: Random): Genome {
  for (;;) {
    const g = structuredClone(parent);
    const size = rng.pick([0.15, 0.4, 1]), rate = rng.pick([0.15, 0.4]);
    const shape = rng.chance(0.5) ? rate : 0;
    const grow = (v: number, [lo, hi]: Range) => (rng.chance(shape) ? clamp(v * Math.exp(size * 0.3 * rng.normal()), lo, hi) : v);

    if (rng.chance(rate)) g.freq = clamp(g.freq * Math.exp(size * 0.25 * rng.normal()), ...LIMITS.freq);
    for (const s of g.spine) {
      s.len = grow(s.len, LIMITS.torsoLen);
      s.rad = grow(s.rad, LIMITS.torsoRad);
      mutateJoint(s.joint, rng, rate, size);
    }
    for (const l of g.limbs) {
      if (rng.chance(shape)) l.pos = clamp(l.pos + size * 0.4 * rng.normal(), -1, 1);
      if (rng.chance(shape)) l.azimuth = clamp(l.azimuth + size * 0.4 * rng.normal(), 0.2, 2.6);
      if (rng.chance(rate)) l.mirrorPhase = wrap(l.mirrorPhase + size * 0.2 * rng.normal());
      for (const k of l.links) {
        k.len = grow(k.len, LIMITS.limbLen);
        k.rad = grow(k.rad, LIMITS.limbRad);
        if (rng.chance(shape)) k.pitch += size * 0.4 * rng.normal();
        if (rng.chance(shape)) k.splay = clamp(k.splay + size * 0.3 * rng.normal(), -0.5, 1.5);
        mutateJoint(k.joint, rng, rate, size);
      }
    }

    if (rng.chance(0.12)) {
      const kind = rng.int(6), limb = g.limbs.length ? rng.pick(g.limbs) : null;
      if (kind === 0 && g.limbs.length < LIMITS.maxLimbs) g.limbs.push(randomLimb(rng, g.spine.length));
      if (kind === 1 && limb && g.limbs.length < LIMITS.maxLimbs) g.limbs.push({ ...structuredClone(limb), pos: rng.range(-1, 1), seg: rng.int(g.spine.length) });
      if (kind === 2 && g.limbs.length > 1) g.limbs.splice(rng.int(g.limbs.length), 1);
      if (kind === 3 && limb && limb.links.length < LIMITS.maxLinks) limb.links.push(randomLink(rng, limb.links.length, limb.links[limb.links.length - 1].pitch));
      if (kind === 4 && limb && limb.links.length > 1) limb.links.pop();
      if (kind === 5) {
        if (rng.chance(0.5) && g.spine.length < LIMITS.maxSpine) g.spine.push(randomSegment(rng));
        else if (g.spine.length > 1) g.spine.pop();
        for (const l of g.limbs) l.seg = Math.min(l.seg, g.spine.length - 1);
      }
    }
    if (countParts(g) <= LIMITS.maxParts) return g;
  }
}

// Croisement : le corps et la tête de l'un, une partie des membres de l'autre.
export function crossover(a: Genome, b: Genome, rng: Random): Genome {
  const g = structuredClone(a);
  g.limbs = [...a.limbs, ...b.limbs].filter(() => rng.chance(0.5)).slice(0, LIMITS.maxLimbs).map((l) => structuredClone(l));
  if (!g.limbs.length) g.limbs.push(structuredClone(rng.pick(b.limbs)));
  for (const l of g.limbs) l.seg = Math.min(l.seg, g.spine.length - 1);
  return countParts(g) <= LIMITS.maxParts ? g : structuredClone(a);
}
