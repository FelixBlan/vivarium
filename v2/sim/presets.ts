// Quelques corps faits à la main. Le cerveau ne les a jamais vus pendant l'entrainement.

import type { Body, Limb, Link } from './body.ts';

const link = (len: number, rad: number, pitch: number, splay = 0): Link => ({ len, rad, pitch, splay });
const pair = (seg: number, pos: number, azimuth: number, ...links: Link[]): Limb => ({ seg, pos, azimuth, mirror: true, links });
const single = (seg: number, pos: number, ...links: Link[]): Limb => ({ seg, pos, azimuth: 0, mirror: false, links });

export const PRESETS: Body[] = [
  { name: 'Chien', spine: [{ len: 0.35, rad: 0.12 }, { len: 0.35, rad: 0.11 }], limbs: [
    pair(0, 0.6, 0.9, link(0.28, 0.055, -0.4, 0.08), link(0.27, 0.045, 0.35)), pair(1, -0.6, 0.9, link(0.28, 0.06, 0.4, 0.08), link(0.29, 0.045, -0.4)),
    single(0, 1, link(0.24, 0.06, 2.3)), single(1, -1, link(0.3, 0.03, -2))] },
  { name: 'Girafe', spine: [{ len: 0.55, rad: 0.14 }], limbs: [
    pair(0, 0.8, 0.8, link(0.42, 0.065, -0.1, 0.1), link(0.42, 0.05, 0.1)), pair(0, -0.8, 0.8, link(0.4, 0.065, 0.2, 0.1), link(0.43, 0.05, -0.2)),
    single(0, 1, link(0.45, 0.06, 2.7), link(0.35, 0.045, 2.6))] },
  { name: 'Araignée', spine: [{ len: 0.3, rad: 0.15 }], limbs: [0.9, 0.3, -0.3, -0.9].map((p, i) =>
    pair(0, p, 1.5, link(0.3, 0.04, [0.6, 0.2, -0.2, -0.6][i], 1.35), link(0.38, 0.035, 0, 0.25))) },
  { name: 'Fourmi', spine: [{ len: 0.25, rad: 0.09 }, { len: 0.25, rad: 0.08 }, { len: 0.3, rad: 0.13 }], limbs: [
    pair(0, 0, 1.3, link(0.25, 0.04, 0.5, 0.9), link(0.25, 0.035, 0, 0.3)), pair(1, 0, 1.3, link(0.25, 0.04, 0, 0.9), link(0.25, 0.035, 0, 0.3)),
    pair(2, 0.4, 1.3, link(0.25, 0.04, -0.5, 0.9), link(0.25, 0.035, 0, 0.3))] },
  { name: 'Autruche', spine: [{ len: 0.4, rad: 0.15 }], limbs: [
    pair(0, 0, 1, link(0.32, 0.07, 0.6, 0.05), link(0.34, 0.06, -0.6), link(0.16, 0.05, 1)), single(0, 1, link(0.4, 0.045, 2.8))] },
  { name: 'Table', spine: [{ len: 0.8, rad: 0.1 }], limbs: [pair(0, 0.9, 1.4, link(0.5, 0.06, 0, 0.35)), pair(0, -0.9, 1.4, link(0.5, 0.06, 0, 0.35))] },
  { name: 'Lézard', spine: [{ len: 0.35, rad: 0.09 }, { len: 0.35, rad: 0.09 }], limbs: [
    pair(0, 0.4, 1.4, link(0.2, 0.045, 0.2, 1.2), link(0.2, 0.04, 0, 0.2)), pair(1, -0.3, 1.4, link(0.2, 0.045, -0.2, 1.2), link(0.2, 0.04, 0, 0.2)),
    single(1, -1, link(0.35, 0.05, -1.6), link(0.3, 0.035, -1.6))] },
  { name: 'Mille-pattes', spine: [{ len: 0.35, rad: 0.09 }, { len: 0.35, rad: 0.09 }, { len: 0.35, rad: 0.09 }], limbs: [
    pair(0, 0, 1.2, link(0.3, 0.045, 0, 0.4)), pair(1, 0.4, 1.2, link(0.3, 0.045, 0, 0.4)), pair(1, -0.6, 1.2, link(0.3, 0.045, 0, 0.4)), pair(2, -0.5, 1.2, link(0.3, 0.045, 0, 0.4))] },
];
