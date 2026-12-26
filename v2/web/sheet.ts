// La planche : on y dessine la créature de profil, l'avant à droite.
//
// Un trait qui part du corps devient un membre (3 segments au plus). Les points se déplacent à la
// souris. Le membre est montré déplié : l'écartement se règle à part, on le voit en 3D.

import { countDofs, fits, MAX_DOFS, type Body, type Limb, type Link } from '../sim/body.ts';

type Point = [number, number];
type Handle = { kind: 'joint'; limb: number; link: number } | { kind: 'root'; limb: number } | { kind: 'tail' } | { kind: 'head' };

const NS = 'http://www.w3.org/2000/svg';
const WIDTH = 460, HEIGHT = 380, SCALE = 190, MARGIN = 20; // SCALE : pixels par mètre, au plus
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));

export class Sheet {
  body: Body;
  selected = -1;
  onChange: (body: Body) => void = () => {};
  onSelect: () => void = () => {};
  onRefuse: (why: string) => void = () => {};
  private svg: SVGSVGElement;
  private stroke: Point[] | null = null;
  private idle = false; // rien n'était choisi au début du geste
  private dragged: Handle | null = null;
  private past: string[] = [];
  private before = '';
  private pointer = -1;
  private unsure: Point | null = null; // départ d'un geste sur un bout du corps, pas encore interprété
  private view = { x: 0, y: 0, k: SCALE }; // position de la tête et échelle, figées pendant un geste

  constructor(svg: SVGSVGElement, body: Body) {
    this.svg = svg;
    this.body = structuredClone(body);
    svg.setAttribute('viewBox', `0 0 ${WIDTH} ${HEIGHT}`);
    svg.addEventListener('pointerdown', (e) => this._down(e));
    svg.addEventListener('pointermove', (e) => { if (e.pointerId === this.pointer) this._move(e); });
    svg.addEventListener('pointerup', (e) => { if (e.pointerId === this.pointer) this._up(); });
    svg.addEventListener('pointercancel', (e) => { if (e.pointerId === this.pointer) { this.stroke = null; this._up(); } });
    this.draw();
  }

  load(body: Body): void { if (this.busy) return; this._remember(); this.body = structuredClone(body); this.selected = -1; this._changed(); }
  get limb(): Limb | null { return this.body.limbs[this.selected] ?? null; }
  get busy(): boolean { return Boolean(this.stroke || this.dragged); }
  get canUndo(): boolean { return this.past.length > 0; }

  undo(): void {
    if (this.busy) return;
    const last = this.past.pop();
    if (!last) return;
    this.body = JSON.parse(last);
    this.selected = -1;
    this._changed();
  }

  // Applique une modification, ou la refuse si le corps devient trop gros pour le cerveau.
  edit(change: (body: Body) => void, remember = true): boolean {
    if (this.busy) return false;
    const next = structuredClone(this.body);
    change(next);
    if (next.limbs.length && !fits(next)) { this.onRefuse(`Cela ferait ${countDofs(next)} articulations, et le cerveau en accepte ${MAX_DOFS} au plus. Supprime un membre ou une vertèbre.`); return false; }
    if (remember) this._remember();
    next.name = undefined;
    this.body = next;
    if (this.selected >= next.limbs.length) this.selected = -1;
    this._changed();
    return true;
  }

  // Copie le membre choisi là où il y a le plus de place le long du corps.
  duplicate(): void {
    const l = this.limb;
    if (!l) return;
    const taken = this.body.limbs.filter((o) => o.mirror === l.mirror).map((o) => this._root(o));
    let best = 0, room = -1;
    for (let i = 1; i < 20; i++) {
      const x = (-this.length * i) / 20, d = Math.min(...taken.map((t) => Math.abs(t - x)));
      if (d > room + 1e-6) { room = d; best = x; }
    }
    if (this.edit((b) => { b.limbs.push({ ...structuredClone(l), ...this._place(best) }); })) this._choose(this.body.limbs.length - 1);
  }

  private _remember(state = JSON.stringify(this.body)): void { this.past.push(state); if (this.past.length > 60) this.past.shift(); }
  private _changed(): void { this.draw(); this.onSelect(); this.onChange(this.body); }

  // --- géométrie : mètres (x vers l'avant, y vers le haut, origine à la tête) <-> pixels
  private get length(): number { return this.body.spine.reduce((s, x) => s + x.len, 0); }
  private _screen(x: number, y: number): Point { const v = this.view; return [v.x + x * v.k, v.y - y * v.k]; }
  private _meters(p: Point): Point { const v = this.view; return [(p[0] - v.x) / v.k, (v.y - p[1]) / v.k]; }

  // Corps centré à l'échelle normale ; s'il dépasse, on recule juste assez pour tout voir.
  private _frame(): void {
    const thick = Math.max(...this.body.spine.map((s) => s.rad));
    let left = -this.length - thick, right = thick, low = -thick, high = thick;
    for (const l of this.body.limbs) this._points(l).forEach((p, i) => {
      const r = l.links[Math.max(0, i - 1)].rad;
      left = Math.min(left, p[0] - r); right = Math.max(right, p[0] + r); low = Math.min(low, p[1] - r); high = Math.max(high, p[1] + r);
    });
    const k = Math.min(SCALE, (WIDTH - 2 * MARGIN) / (right - left), (HEIGHT - 2 * MARGIN) / (high - low));
    this.view = {
      k,
      x: clamp(WIDTH / 2 + (this.length * k) / 2, MARGIN - left * k, WIDTH - MARGIN - right * k),
      y: clamp(150, MARGIN + high * k, HEIGHT - MARGIN + low * k),
    };
  }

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
    if (e.button || this.busy) return;
    const p = this._pointer(e);
    this.svg.setPointerCapture(e.pointerId);
    this.pointer = e.pointerId;
    this.before = JSON.stringify(this.body);
    this.idle = this.selected < 0;
    const near = (x: number, y: number, r = 11) => { const s = this._screen(x, y); return Math.hypot(s[0] - p[0], s[1] - p[1]) < r; };
    // Les poignées du membre choisi passent avant les autres.
    const order = this.body.limbs.map((_, i) => i).sort((a, b) => Number(b === this.selected) - Number(a === this.selected));
    for (const i of order) {
      const pts = this._points(this.body.limbs[i]);
      for (let k = pts.length - 1; k > 0; k--) if (near(...pts[k])) { this._choose(i); this.dragged = { kind: 'joint', limb: i, link: k - 1 }; return; }
      if (i === this.selected && near(...pts[0], 8)) { this.dragged = { kind: 'root', limb: i }; return; }
    }
    if (near(0, 0, 9)) { this.dragged = { kind: 'head' }; this.unsure = p; return; }
    if (near(-this.length, 0, 9)) { this.dragged = { kind: 'tail' }; this.unsure = p; return; }
    const m = this._meters(p), thick = Math.max(...this.body.spine.map((s) => s.rad)) + 0.04;
    if (toSegment(m, [0, 0], [-this.length, 0]) < thick) { this.stroke = [p]; return; }
    for (const i of order) {
      const pts = this._points(this.body.limbs[i]);
      for (let k = 1; k < pts.length; k++) if (toSegment(m, pts[k - 1], pts[k]) < this.body.limbs[i].links[k - 1].rad + 0.02) { this._choose(i); return; }
    }
    // A coté du corps : le trait y sera raccroché s'il passe assez près.
    this._choose(-1);
    this.stroke = [p];
  }

  private _choose(i: number): void { this.selected = i; this.draw(); this.onSelect(); }

  private _move(e: PointerEvent): void {
    const p = this._pointer(e);
    // Sur un bout du corps : à l'horizontale on l'allonge, en biais on dessine un cou ou une queue.
    if (this.unsure) {
      const x = Math.abs(p[0] - this.unsure[0]), y = Math.abs(p[1] - this.unsure[1]);
      if (x + y < 10) return;
      if (y > 0.35 * x) { this.stroke = [this.unsure]; this.dragged = null; }
      this.unsure = null;
    }
    const h = this.dragged;
    if (this.stroke) { this.stroke.push(p); this.draw(); return; }
    if (!h) return;
    const m = this._meters(p), b = this.body;
    if (h.kind === 'joint') {
      const l = b.limbs[h.limb], pts = this._points(l);
      pts[h.link + 1] = m;
      // Bouger un genou garde le pied en place, tant que les longueurs le permettent.
      let at = pts[0];
      l.links.forEach((k, i) => {
        if (i >= h.link) Object.assign(k, toLink(at, pts[i + 1]));
        at = [at[0] + Math.sin(k.pitch) * k.len, at[1] - Math.cos(k.pitch) * k.len];
      });
    } else if (h.kind === 'root') Object.assign(b.limbs[h.limb], this._place(m[0]));
    else {
      // L'autre bout du corps ne bouge pas.
      const tail = this.view.x - this.length * this.view.k;
      const wanted = h.kind === 'tail' ? -m[0] : this.length + m[0], n = b.spine.length;
      const ratio = clamp(wanted, 0.22 * n, 0.8 * n) / this.length;
      for (const s of b.spine) s.len = clamp(s.len * ratio, 0.2, 0.8);
      if (h.kind === 'head') this.view.x = tail + this.length * this.view.k;
    }
    b.name = undefined;
    this.draw();
  }

  private _up(): void {
    const s = this.stroke, changed = this.dragged && this.before !== JSON.stringify(this.body);
    this.stroke = this.dragged = this.unsure = null;
    if (changed) { this._remember(this.before); this._changed(); return; }
    if (!s) { this.draw(); return; }
    const thick = Math.max(...this.body.spine.map((x) => x.rad)), away = (q: Point) => toSegment(this._meters(q), [0, 0], [-this.length, 0]);
    const still = s.every((q) => Math.hypot(q[0] - s[0][0], q[1] - s[0][1]) <= 6);
    if (still) {
      // Un simple clic sur le corps ajoute une patte toute faite, ou désélectionne.
      if (this.idle && away(s[0]) < thick + 0.04) this._leg(this._meters(s[0])[0]); else this._choose(-1);
      return;
    }
    // Le trait peut être tiré dans les deux sens : le bout le plus proche du corps est l'attache.
    if (away(s[0]) > thick + 0.04 && away(s[s.length - 1]) < away(s[0])) s.reverse();
    if (away(s[0]) > thick + 0.2) { this._choose(-1); this.onRefuse('Trait trop loin du corps : commence-le sur le corps bleu.'); return; }
    const end = this._meters(s[s.length - 1]), start = this._meters(s[0]);
    const inside = away(s[s.length - 1]) < thick;
    if (inside || Math.hypot(end[0] - start[0], end[1] - start[1]) < 0.13) {
      this._choose(-1);
      this.onRefuse('Trait trop court : termine-le plus loin du corps.');
      return;
    }
    // Départ à un bout et trait qui ne descend pas : un cou ou une queue, sur l'axe du corps.
    const atEnd = start[0] > -0.12 || start[0] < -this.length + 0.12, axial = atEnd && end[1] > -0.12;
    const place = this._place(axial ? (start[0] > -this.length / 2 ? 0 : -this.length) : start[0]);
    const root = this._root({ ...place, azimuth: 1, mirror: true, links: [] });
    const pts = simplify([[root, 0], ...s.slice(1).map((q) => this._meters(q))]);
    const links = pts.slice(1).map((q, i): Link => ({ rad: Math.max(0.035, 0.055 - 0.007 * i), splay: axial ? 0 : i ? 0.05 : 0.2, ...toLink(pts[i], q) }));
    if (this.edit((b) => { b.limbs.push({ ...place, azimuth: 1.1, mirror: !axial, links }); })) this._choose(this.body.limbs.length - 1);
    else this.draw();
  }

  // Patte à deux segments, aussi haute que les autres pour que tout les pieds touchent le sol.
  private _leg(x: number): void {
    const lows = this.body.limbs.filter((l) => l.mirror).map((l) => Math.min(...this._points(l).map((p) => p[1])));
    const height = clamp(-Math.min(...lows, lows.length ? 0 : -0.5), 0.25, 1.2), bend = 0.35, len = height / 2 / Math.cos(bend);
    const links: Link[] = [{ len, rad: 0.055, pitch: bend, splay: 0.15 }, { len, rad: 0.045, pitch: -bend, splay: 0 }];
    if (this.edit((b) => { b.limbs.push({ ...this._place(x), azimuth: 1.1, mirror: true, links }); })) this._choose(-1);
  }

  // --- dessin
  draw(): void {
    if (!this.busy) this._frame();
    const parts: string[] = [], { x: ox, y: oy, k: zoom } = this.view, step = zoom / 10, { spine, limbs } = this.body;
    for (let x = ox % step; x < WIDTH; x += step) parts.push(`<path class="grid" d="M${x.toFixed(1)} 0V${HEIGHT}"/>`);
    for (let y = oy % step; y < HEIGHT; y += step) parts.push(`<path class="grid" d="M0 ${y.toFixed(1)}H${WIDTH}"/>`);
    let low = -Math.max(...spine.map((s) => s.rad));
    for (const l of limbs) this._points(l).forEach((p, i) => { if (i) low = Math.min(low, p[1] - l.links[i - 1].rad); });
    const floor = this._screen(0, low)[1];
    parts.push(`<path class="floor" d="M14 ${floor}H${WIDTH - 14}"/>`);
    const bone = (a: Point, b: Point, r: number, c: string) => { const p = this._screen(...a), q = this._screen(...b); parts.push(`<path class="${c}" stroke-width="${(2 * r * zoom).toFixed(1)}" d="M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${(q[1] + 0.01).toFixed(1)}"/>`); };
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

// Garde les 2 coudes les plus marqués d'un trait à main levée, puis coupe ce qui est trop long pour un segment.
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
  const cuts = keep.slice(1).map(() => 1), piece = (k: number) => Math.hypot(p[keep[k + 1]][0] - p[keep[k]][0], p[keep[k + 1]][1] - p[keep[k]][1]) / cuts[k];
  for (let n = cuts.length; n < 3; n++) {
    const k = cuts.reduce((best, _, i) => (piece(i) > piece(best) ? i : best), 0);
    if (piece(k) > 0.75) cuts[k]++;
  }
  const out = [p[0]];
  cuts.forEach((n, k) => {
    const a = p[keep[k]], b = p[keep[k + 1]];
    for (let i = 1; i <= n; i++) out.push([a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n]);
  });
  return out;
}
