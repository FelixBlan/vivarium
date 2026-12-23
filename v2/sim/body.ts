// Description d'un corps, et tirage au hasard de corps d'entrainement.
//
// Un corps = une colonne (1 a 4 segments, de l'avant vers l'arrière) et des membres.
// Il ne contient aucune info de démarche : c'est au cerveau de trouver comment s'en servir.

import type { Random } from './math.ts';

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

export interface Segment { len: number; rad: number }
export interface Link { len: number; rad: number; pitch: number; splay: number }
export interface Limb {
  seg: number;       // segment de la colonne qui porte le membre
  pos: number;       // -1 : arrière du segment, 1 : avant
  azimuth: number;   // angle d'attache autour du torse (0 = dessous)
  mirror: boolean;   // copié de l'autre coté
  links: Link[];     // pitch : 0 = vers le bas, +90° = vers l'avant ; splay : écartement
}
export interface Body { name?: string; spine: Segment[]; limbs: Limb[] }

export const MAX_DOFS = 24;
export const MAX_PARTS = 24;

export const countParts = (b: Body): number => b.spine.length + b.limbs.reduce((n, l) => n + l.links.length * (l.mirror ? 2 : 1), 0);
export const countDofs = (b: Body): number => 2 * (b.spine.length - 1) + b.limbs.reduce((n, l) => n + (l.links.length + 1) * (l.mirror ? 2 : 1), 0);
export const fits = (b: Body): boolean => b.spine.length > 0 && b.limbs.length > 0 && countDofs(b) <= MAX_DOFS && countParts(b) <= MAX_PARTS;

// Hauteur gagnée vers le bas par une chaine de segments.
const drop = (links: Link[]) => links.reduce((h, k) => h + k.len * Math.cos(k.pitch) * Math.cos(k.splay), 0);

function leg(rng: Random, height: number, count: number, bend: number, splay: number, rad: number): Link[] {
  const links: Link[] = [];
  let sign = rng.chance(0.5) ? 1 : -1;
  for (let i = 0; i < count; i++) {
    links.push({
      len: rng.range(0.7, 1.3), rad: Math.max(0.03, rad * (1 - 0.15 * i)),
      pitch: sign * bend * rng.range(0.6, 1.2), splay: splay * (i ? rng.range(-0.3, 0.8) : 1),
    });
    sign = -sign;
  }
  const k = height / drop(links);
  for (const l of links) l.len = Math.min(0.75, Math.max(0.08, l.len * k));
  return links;
}

// Corps à pattes : tout les pieds touchent à peu près le sol.
function legged(rng: Random): Body {
  const spine: Segment[] = [], n = rng.pick([1, 1, 2, 2, 3]), rad = rng.range(0.08, 0.18);
  for (let i = 0; i < n; i++) spine.push({ len: rng.range(0.25, 0.7) / Math.sqrt(n) + 0.05, rad: rad * rng.range(0.8, 1.2) });
  const pairs = rng.pick([1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4]);
  const total = spine.reduce((s, x) => s + x.len, 0);
  const height = rng.range(0.22, 0.8), links = rng.pick([1, 2, 2, 2, 3]);
  const bend = rng.range(0, 0.8), splay = rng.range(0, 0.7), thick = rng.range(0.04, 0.075), limbs: Limb[] = [];
  const same = rng.chance(0.6), azimuth = rng.range(0.5, 1.5);
  let model: Link[] | null = null;
  for (let p = 0; p < pairs; p++) {
    // Place le long du corps, 0 = devant.
    const u = pairs === 1 ? rng.range(0.3, 0.7) : (p + 0.5 * rng.range(0.4, 1.6)) / pairs;
    let x = u * total, seg = 0;
    while (seg < n - 1 && x > spine[seg].len) x -= spine[seg++].len;
    const own: Link[] = !same || !model ? leg(rng, height * rng.range(0.93, 1.07), same ? links : rng.pick([1, 2, 2, 3]), bend, splay, thick) : model;
    model = own;
    limbs.push({ seg, pos: Math.max(-1, Math.min(1, 1 - (2 * x) / spine[seg].len)), azimuth, mirror: true, links: structuredClone(own) });
  }
  // Queue, cou, bras : ils ne servent pas forcément, mais il faut faire avec.
  if (rng.chance(0.35)) limbs.push(extra(rng, n - 1, -1, false));
  if (rng.chance(0.3)) limbs.push(extra(rng, 0, 1, false));
  if (rng.chance(0.12)) limbs.push(extra(rng, 0, rng.range(-0.5, 1), true));
  return { spine, limbs };
}

function extra(rng: Random, seg: number, end: number, mirror: boolean): Limb {
  const links: Link[] = [], n = 1 + rng.int(2);
  const pitch = Math.sign(end || 1) * rng.range(1.4, 2.6);
  for (let i = 0; i < n; i++) links.push({ len: rng.range(0.12, 0.35), rad: rng.range(0.03, 0.06), pitch: pitch + rng.range(-0.3, 0.3), splay: mirror ? rng.range(0.2, 0.8) : 0 });
  return { seg, pos: end, azimuth: rng.range(1.2, 2), mirror, links };
}

// N'importe quoi : rien ne garantit que ça tienne debout.
function wild(rng: Random): Body {
  const spine: Segment[] = [], limbs: Limb[] = [];
  for (let i = 0, n = 1 + rng.int(3); i < n; i++) spine.push({ len: rng.range(0.25, 0.65), rad: rng.range(0.08, 0.17) });
  for (let i = 0, n = 1 + rng.int(4); i < n; i++) {
    const mirror = rng.chance(0.8), base = mirror ? 0 : rng.pick([-Math.PI / 2, Math.PI / 2]), links: Link[] = [];
    for (let k = 0, m = 1 + rng.int(3); k < m; k++) links.push({ len: rng.range(0.15, 0.55), rad: rng.range(0.04, 0.08), pitch: base + rng.range(-0.7, 0.7), splay: mirror ? rng.range(0, 0.8) : 0 });
    limbs.push({ seg: rng.int(spine.length), pos: rng.range(-1, 1), azimuth: rng.range(0.4, 1.7), mirror, links });
  }
  return { spine, limbs };
}

export function randomBody(rng: Random, wildness = 0.25): Body {
  for (;;) {
    const b = rng.chance(wildness) ? wild(rng) : legged(rng);
    if (fits(b)) return b;
  }
}
