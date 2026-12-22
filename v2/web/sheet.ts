// La planche : on y dessine la créature de profil, l'avant à droite.
//
// Un trait qui part du corps devient un membre (3 segments au plus). Les points se déplacent à la
// souris. Le membre est montré déplié : l'écartement se règle à part, on le voit en 3D.

import { fits, type Body, type Limb, type Link } from '../sim/body.ts';

type Point = [number, number];
type Handle = { kind: 'joint'; limb: number; link: number } | { kind: 'root'; limb: number } | { kind: 'tail' } | { kind: 'head' };

const NS = 'http://www.w3.org/2000/svg';
const WIDTH = 460, HEIGHT = 380, SCALE = 190; // pixels par mètre
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

export class Sheet {
  body: Body;
  selected = -1;
  onChange: (body: Body) => void = () => {};
  onSelect: () => void = () => {};
  onRefuse: (why: string) => void = () => {};
  private svg: SVGSVGElement;
  private stroke: Point[] | null = null;
  private dragged: Handle | null = null;
  private past: string[] = [];
  private before = '';

  constructor(svg: SVGSVGElement, body: Body) {
    this.svg = svg;
    this.body = structuredClone(body);
    svg.setAttribute('viewBox', `0 0 ${WIDTH} ${HEIGHT}`);
    svg.addEventListener('pointerdown', (e) => this._down(e));
    svg.addEventListener('pointermove', (e) => this._move(e));
    svg.addEventListener('pointerup', () => this._up());
    svg.addEventListener('pointercancel', () => { this.stroke = null; this._up(); });
    this.draw();
  }

  load(body: Body): void { this._remember(); this.body = structuredClone(body); this.selected = -1; this._changed(); }
  get limb(): Limb | null { return this.body.limbs[this.selected] ?? null; }
  get canUndo(): boolean { return this.past.length > 0; }

  undo(): void {
    const last = this.past.pop();
    if (!last) return;
    this.body = JSON.parse(last);
    this.selected = -1;
    this._changed();
  }

  // Applique une modification, ou la refuse si le corps devient trop gros pour le cerveau.
  edit(change: (body: Body) => void, remember = true): boolean {
    const next = structuredClone(this.body);
    change(next);
    if (next.limbs.length && !fits(next)) { this.onRefuse('Trop d\'articulations : le cerveau en accepte 24 au plus.'); return false; }
    if (remember) this._remember();
    next.name = undefined;
    this.body = next;
    if (this.selected >= next.limbs.length) this.selected = -1;
    this._changed();
    return true;
  }

  remember(): void { this._remember(); }
  private _remember(): void { this.past.push(JSON.stringify(this.body)); if (this.past.length > 60) this.past.shift(); }
  private _changed(): void { this.draw(); this.onSelect(); this.onChange(this.body); }

  // --- géométrie : mètres (x vers l'avant, y vers le haut, origine à la tête) <-> pixels
  private get length(): number { return this.body.spine.reduce((s, x) => s + x.len, 0); }
  private get origin(): Point { return [WIDTH / 2 + (this.length * SCALE) / 2, 150]; }
  private _screen(x: number, y: number): Point { const o = this.origin; return [o[0] + x * SCALE, o[1] - y * SCALE]; }
  private _meters(p: Point): Point { const o = this.origin; return [(p[0] - o[0]) / SCALE, (o[1] - p[1]) / SCALE]; }

  private _root(l: Limb): number {
    let x = 0;
    for (let i = 0; i < l.seg; i++) x -= this.body.spine[i].len;
    return x - this.body.spine[l.seg].len * (0.5 - 0.45 * l.pos);
  }

  private _place(x: number): { seg: number; pos: number } {
    const { spine } = this.body;
    let seg = 0, left = clamp(-x, 0, this.length);
    while (seg < spine.length - 1 && left > spine[seg].len) left -= spine[seg++].len;
    return { seg, pos: clamp((0.5 - left / spine[seg].len) / 0.45, -1, 1) };
  }

  private _points(l: Limb): Point[] {
    let x = this._root(l), y = 0;
    const out: Point[] = [[x, y]];
    for (const k of l.links) { x += Math.sin(k.pitch) * k.len; y -= Math.cos(k.pitch) * k.len; out.push([x, y]); }
    return out;
  }

  // --- souris
  private _pointer(e: PointerEvent): Point {
    const m = this.svg.getScreenCTM()!.inverse(), p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return [p.x, p.y];
  }

  private _down(e: PointerEvent): void {
    if (e.button) return;
    const p = this._pointer(e);
    this.svg.setPointerCapture(e.pointerId);
    this.before = JSON.stringify(this.body);
    const near = (x: number, y: number, r = 11) => { const s = this._screen(x, y); return Math.hypot(s[0] - p[0], s[1] - p[1]) < r; };
    // Les poignées du membre choisi passent avant les autres.
    const order = this.body.limbs.map((_, i) => i).sort((a, b) => Number(b === this.selected) - Number(a === this.selected));
    for (const i of order) {
      const pts = this._points(this.body.limbs[i]);
      for (let k = pts.length - 1; k > 0; k--) if (near(...pts[k])) { this._choose(i); this.dragged = { kind: 'joint', limb: i, link: k - 1 }; return; }
      if (i === this.selected && near(...pts[0], 8)) { this.dragged = { kind: 'root', limb: i }; return; }
    }
    if (near(0, 0, 9)) { this.dragged = { kind: 'head' }; return; }
    if (near(-this.length, 0, 9)) { this.dragged = { kind: 'tail' }; return; }
    const m = this._meters(p), thick = Math.max(...this.body.spine.map((s) => s.rad)) + 0.04;
    if (Math.abs(m[1]) < thick && m[0] < 0.08 && m[0] > -this.length - 0.08) { this.stroke = [p]; return; }
    for (const i of order) {
      const pts = this._points(this.body.limbs[i]);
      for (let k = 1; k < pts.length; k++) if (toSegment(m, pts[k - 1], pts[k]) < this.body.limbs[i].links[k - 1].rad + 0.02) { this._choose(i); return; }
    }
    this._choose(-1);
  }

  private _choose(i: number): void { this.selected = i; this.draw(); this.onSelect(); }

  private _move(e: PointerEvent): void {
    const p = this._pointer(e), h = this.dragged;
    if (this.stroke) { this.stroke.push(p); this.draw(); return; }
    if (!h) return;
    const m = this._meters(p), b = this.body;
    if (h.kind === 'joint') {
      const l = b.limbs[h.limb], pts = this._points(l);
      pts[h.link + 1] = m;
      // Bouger un genou garde le pied en place.
      l.links.forEach((k, i) => Object.assign(k, toLink(pts[i], pts[i + 1])));
    } else if (h.kind === 'root') Object.assign(b.limbs[h.limb], this._place(m[0]));
    else {
      const wanted = h.kind === 'tail' ? -m[0] : this.length + m[0], n = b.spine.length;
      const ratio = clamp(wanted, 0.22 * n, 0.8 * n) / this.length;
      for (const s of b.spine) s.len = clamp(s.len * ratio, 0.2, 0.8);
    }
    b.name = undefined;
    this.draw();
  }

  private _up(): void {
    const s = this.stroke, changed = this.dragged && this.before !== JSON.stringify(this.body);
    this.stroke = this.dragged = null;
    if (changed) { this.past.push(this.before); this._changed(); return; }
    if (!s) return;
    const end = this._meters(s[s.length - 1]), start = this._meters(s[0]);
    if (Math.hypot(end[0] - start[0], end[1] - start[1]) < 0.13) { this._choose(-1); return; }
    // Départ à un bout et trait qui ne descend pas : un cou ou une queue, sur l'axe du corps.
    const atEnd = start[0] > -0.12 || start[0] < -this.length + 0.12, axial = atEnd && end[1] > -0.12;
    const place = this._place(axial ? (start[0] > -this.length / 2 ? 0 : -this.length) : start[0]);
    const root = this._root({ ...place, azimuth: 1, mirror: true, links: [] });
    const pts = simplify([[root, 0], ...s.slice(1).map((q) => this._meters(q))]);
    const links = pts.slice(1).map((q, i): Link => ({ rad: Math.max(0.035, 0.055 - 0.007 * i), splay: axial ? 0 : i ? 0.05 : 0.2, ...toLink(pts[i], q) }));
    if (this.edit((b) => { b.limbs.push({ ...place, azimuth: 1.1, mirror: !axial, links }); })) this._choose(this.body.limbs.length - 1);
    else this.draw();
  }

  // --- dessin
  draw(): void {
    const parts: string[] = [], o = this.origin, { spine, limbs } = this.body;
    for (let x = o[0] % 19; x < WIDTH; x += 19) parts.push(`<path class="grid" d="M${x.toFixed(1)} 0V${HEIGHT}"/>`);
    for (let y = o[1] % 19; y < HEIGHT; y += 19) parts.push(`<path class="grid" d="M0 ${y.toFixed(1)}H${WIDTH}"/>`);
    let low = -Math.max(...spine.map((s) => s.rad));
    for (const l of limbs) this._points(l).forEach((p, i) => { if (i) low = Math.min(low, p[1] - l.links[i - 1].rad); });
    const floor = this._screen(0, low)[1];
    parts.push(`<path class="floor" d="M14 ${floor}H${WIDTH - 14}"/>`);
    const bone = (a: Point, b: Point, r: number, c: string) => { const p = this._screen(...a), q = this._screen(...b); parts.push(`<path class="${c}" stroke-width="${(2 * r * SCALE).toFixed(1)}" d="M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${(q[1] + 0.01).toFixed(1)}"/>`); };
    const dot = (p: Point, r: number, c: string) => { const s = this._screen(...p); parts.push(`<circle class="${c}" cx="${s[0].toFixed(1)}" cy="${s[1].toFixed(1)}" r="${r}"/>`); };
    limbs.forEach((l, i) => { const p = this._points(l); l.links.forEach((k, n) => bone(p[n], p[n + 1], k.rad, i === this.selected ? 'bone on' : 'bone')); });
    let x = 0;
    for (const s of spine) { bone([x, 0], [x - s.len, 0], s.rad, 'bone torso'); x -= s.len; }
    limbs.forEach((l, i) => this._points(l).forEach((p, n) => { if (n || i === this.selected) dot(p, n ? 5 : 4, i === this.selected ? 'knob on' : 'knob'); }));
    x = 0;
    for (const s of spine.slice(0, -1)) { x -= s.len; dot([x, 0], 3, 'knob fixed'); }
    dot([0, 0], 5, 'knob end'); dot([-this.length, 0], 5, 'knob end');
    if (this.stroke) parts.push(`<path class="stroke" d="M${this.stroke.map((p) => p.map((v) => v.toFixed(1)).join(' ')).join('L')}"/>`);
    parts.push(`<text x="${WIDTH - 14}" y="22" text-anchor="end">avant →</text>`);
    const g = document.createElementNS(NS, 'g');
    g.innerHTML = parts.join('');
    this.svg.replaceChildren(g);
  }
}

function toLink(a: Point, b: Point): { len: number; pitch: number } {
  const x = b[0] - a[0], y = b[1] - a[1];
  return { len: clamp(Math.hypot(x, y), 0.08, 0.75), pitch: Math.atan2(x, -y) };
}

function toSegment(p: Point, a: Point, b: Point): number {
  const x = b[0] - a[0], y = b[1] - a[1], t = clamp(((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1), 0, 1);
  return Math.hypot(p[0] - a[0] - t * x, p[1] - a[1] - t * y);
}

// Garde les 2 coudes les plus marqués d'un trait à main levée.
function simplify(p: Point[]): Point[] {
  const keep = [0, p.length - 1];
  while (keep.length < 4) {
    let far = 0.045, at = -1;
    for (let k = 0; k < keep.length - 1; k++) {
      for (let i = keep[k] + 1; i < keep[k + 1]; i++) {
        const d = toSegment(p[i], p[keep[k]], p[keep[k + 1]]);
        const room = Math.min(Math.hypot(p[i][0] - p[keep[k]][0], p[i][1] - p[keep[k]][1]), Math.hypot(p[i][0] - p[keep[k + 1]][0], p[i][1] - p[keep[k + 1]][1]));
        if (d > far && room > 0.1) { far = d; at = i; }
      }
    }
    if (at < 0) break;
    keep.push(at);
    keep.sort((a, b) => a - b);
  }
  return keep.map((i) => p[i]);
}
