// Graphiques sur canevas 2D, sans bibliothèque : courbes, carte de chaleur, matrice,
// visualisation d'un réseau de neurones et petites jauges.

export interface Series { name: string; color: string; data: [number, number][]; fill?: boolean; dash?: number[]; width?: number; points?: boolean }
type Format = (v: number) => string;

// Axe horizontal : pas de décimales inutiles (« 2 », pas « 2.00 »).
const formatX: Format = v => (Math.abs(v) >= 100 ? formatNumber(v) : String(+v.toFixed(1)));

const FONT = '11px "Segoe UI", system-ui, -apple-system, sans-serif';
export const PALETTE = { grid: 'rgba(34,38,42,0.09)', axis: 'rgba(34,38,42,0.6)', text: '#55595d', ink: '#22262a', blue: '31,95,168', orange: '200,68,26' };

export function setupCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceTicks(min: number, max: number, count = 5): number[] {
  const span = max - min || 1, step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0)), r = step0 / mag;
  const step = (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * mag;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

export function formatNumber(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + ' M';
  if (a >= 1e4) return (v / 1e3).toFixed(0) + ' k';
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

// Courbes : series = [{ name, color, data: [[x, y], ...], fill?: bool, dash?: [] }]
export class LineChart {
  canvas: HTMLCanvasElement;
  xLabel: string;
  yLabel: string;
  yMin: number | null;
  yMax: number | null;
  format: Format;
  series: Series[] = [];
  hover: number | null = null;

  constructor(canvas: HTMLCanvasElement, { xLabel = '', yLabel = '', yMin = null as number | null, yMax = null as number | null, format = formatNumber as Format } = {}) {
    this.canvas = canvas; this.xLabel = xLabel; this.yLabel = yLabel; this.yMin = yMin; this.yMax = yMax; this.format = format;
    canvas.addEventListener('mousemove', e => { const r = canvas.getBoundingClientRect(); this.hover = e.clientX - r.left; this.draw(); });
    canvas.addEventListener('mouseleave', () => { this.hover = null; this.draw(); });
  }

  setSeries(series: Series[]): void { this.series = series; this.draw(); }

  draw() {
    const { ctx, w, h } = setupCanvas(this.canvas);
    const pad = { l: 44, r: 22, t: 12, b: 26 };
    const pts = this.series.flatMap(s => s.data);
    ctx.font = FONT;
    if (!pts.length) {
      ctx.fillStyle = PALETTE.text; ctx.textAlign = 'center';
      ctx.fillText('Pas encore de données.', w / 2, h / 2);
      return;
    }
    let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
    let y0 = this.yMin ?? Math.min(...pts.map(p => p[1])), y1 = this.yMax ?? Math.max(...pts.map(p => p[1]));
    if (x1 === x0) x1 = x0 + 1;
    if (y1 === y0) y1 = y0 + 1;
    const padY = (y1 - y0) * 0.08;
    if (this.yMin == null) y0 -= padY;
    if (this.yMax == null) y1 += padY;
    const X = (x: number) => pad.l + (x - x0) / (x1 - x0) * (w - pad.l - pad.r);
    const Y = (y: number) => h - pad.b - (y - y0) / (y1 - y0) * (h - pad.t - pad.b);

    ctx.strokeStyle = PALETTE.grid; ctx.fillStyle = PALETTE.text; ctx.lineWidth = 1;
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const t of niceTicks(y0, y1, 4)) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(t)); ctx.lineTo(w - pad.r, Y(t)); ctx.stroke();
      ctx.fillText(this.format(t), pad.l - 6, Y(t));
    }
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (const t of niceTicks(x0, x1, 5)) ctx.fillText(formatX(t), X(t), h - pad.b + 6);
    if (this.yLabel) { ctx.save(); ctx.translate(10, pad.t + (h - pad.t - pad.b) / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'middle'; ctx.fillText(this.yLabel, 0, 0); ctx.restore(); }

    for (const s of this.series) {
      if (!s.data.length) continue;
      if (s.points) {
        ctx.fillStyle = s.color;
        for (const [x, y] of s.data) { ctx.beginPath(); ctx.arc(X(x), Y(y), 4, 0, Math.PI * 2); ctx.fill(); }
        continue;
      }
      ctx.beginPath();
      s.data.forEach(([x, y], i) => i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)));
      if (s.fill) {
        const grad = ctx.createLinearGradient(0, pad.t, 0, h - pad.b);
        grad.addColorStop(0, s.color + '2e'); grad.addColorStop(1, s.color + '08');
        ctx.save();
        ctx.lineTo(X(s.data[s.data.length - 1][0]), h - pad.b); ctx.lineTo(X(s.data[0][0]), h - pad.b); ctx.closePath();
        ctx.fillStyle = grad; ctx.fill(); ctx.restore();
        ctx.beginPath();
        s.data.forEach(([x, y], i) => i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)));
      }
      ctx.setLineDash(s.dash || []);
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.75; ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Légende.
    let lx = pad.l + 6;
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    for (const s of this.series) {
      if (!s.name) continue;
      ctx.fillStyle = s.color; ctx.fillRect(lx, pad.t + 3, 10, 2);
      ctx.fillStyle = PALETTE.text; ctx.fillText(s.name, lx + 14, pad.t - 3);
      lx += ctx.measureText(s.name).width + 30;
    }

    if (this.hover != null && this.hover > pad.l && this.hover < w - pad.r) {
      const x = x0 + (this.hover - pad.l) / (w - pad.l - pad.r) * (x1 - x0);
      ctx.strokeStyle = 'rgba(34,38,42,0.3)';
      ctx.beginPath(); ctx.moveTo(this.hover, pad.t); ctx.lineTo(this.hover, h - pad.b); ctx.stroke();
      const lines: (string | [string, string])[] = [`${this.xLabel} ${formatX(x)}`];
      for (const s of this.series) {
        if (!s.data.length || !s.name) continue;
        let best = s.data[0];
        for (const p of s.data) if (Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
        lines.push([s.color, `${s.name} : ${this.format(best[1])}`]);
        ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(best[0]), Y(best[1]), 3.5, 0, Math.PI * 2); ctx.fill();
      }
      const bw = Math.max(...lines.map(l => ctx.measureText(typeof l === 'string' ? l : l[1]).width)) + 16;
      const bx = this.hover + bw + 12 > w ? this.hover - bw - 8 : this.hover + 8;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = PALETTE.ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.rect(bx + 0.5, pad.t + 14.5, bw, lines.length * 15 + 8); ctx.fill(); ctx.stroke();
      lines.forEach((l, i) => {
        ctx.fillStyle = typeof l === 'string' ? PALETTE.text : l[0];
        ctx.fillText(typeof l === 'string' ? l : l[1], bx + 8, pad.t + 19 + i * 15);
      });
    }
  }
}

export function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  if (w <= 0 || h <= 0) return;
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

// Palette séquentielle claire → foncée (jaune paille vers bleu encre), lisible sur fond clair.
export function heatColor(t: number, alpha = 1): string {
  t = Math.max(0, Math.min(1, t));
  const stops = [[240, 228, 170], [184, 210, 160], [96, 165, 160], [42, 108, 160], [26, 48, 98]];
  const f = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(f)), k = f - i;
  const c = stops[i].map((v, j) => Math.round(v + (stops[i + 1][j] - v) * k));
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}

// Grille d'espèces (MAP-Elites) : cells = Map(cell -> {fitness}), nx * ny cases.
type CellHandler = (cell: number | null, e: MouseEvent) => void;

export class GridMap {
  canvas: HTMLCanvasElement;
  onPick?: (cell: number) => void;
  onHover?: CellHandler;
  cells: Map<number, { fitness: number }> = new Map();
  nx = 10;
  ny = 10;
  flash: Map<number, number> = new Map();
  selected: number | null = null;
  hoverCell: number | null = null;

  constructor(canvas: HTMLCanvasElement, { onPick, onHover }: { onPick?: (cell: number) => void; onHover?: CellHandler } = {}) {
    this.canvas = canvas; this.onPick = onPick; this.onHover = onHover;
    canvas.addEventListener('mousemove', e => { this.hoverCell = this.cellAt(e); this.onHover?.(this.hoverCell, e); });
    canvas.addEventListener('mouseleave', e => { this.hoverCell = null; this.onHover?.(null, e); });
    canvas.addEventListener('click', e => { const c = this.cellAt(e); if (c != null && this.cells.has(c)) { this.selected = c; this.onPick?.(c); } });
  }

  layout() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight, pad = 26;
    const size = Math.min((w - pad - 8) / this.nx, (h - pad - 8) / this.ny);
    return { size, ox: pad + (w - pad - 8 - size * this.nx) / 2, oy: 6 };
  }

  cellAt(e: MouseEvent): number | null {
    const r = this.canvas.getBoundingClientRect(), { size, ox, oy } = this.layout();
    const x = Math.floor((e.clientX - r.left - ox) / size), y = this.ny - 1 - Math.floor((e.clientY - r.top - oy) / size);
    return x >= 0 && x < this.nx && y >= 0 && y < this.ny ? y * this.nx + x : null;
  }

  draw(labels: { x?: string; y?: string } = {}): void {
    const { ctx } = setupCanvas(this.canvas);
    const { size, ox, oy } = this.layout();
    // Échelle à partir de 0 m/s et d'au moins 1 m/s : au début d'une évolution, tout est encore « lent ».
    let max = 1;
    for (const c of this.cells.values()) max = Math.max(max, c.fitness);
    const now = performance.now();
    for (let y = 0; y < this.ny; y++) for (let x = 0; x < this.nx; x++) {
      const id = y * this.nx + x, c = this.cells.get(id);
      const px = ox + x * size, py = oy + (this.ny - 1 - y) * size;
      ctx.fillStyle = c ? heatColor(c.fitness / max) : 'rgba(34,38,42,0.05)';
      ctx.beginPath(); ctx.rect(px + 0.5, py + 0.5, size - 1, size - 1); ctx.fill();
      const f = this.flash.get(id);
      if (f && now - f < 900) {
        ctx.strokeStyle = `rgba(200,68,26,${1 - (now - f) / 900})`; ctx.lineWidth = 2; ctx.stroke();
      }
      if (id === this.selected || id === this.hoverCell) {
        ctx.strokeStyle = id === this.selected ? PALETTE.ink : 'rgba(34,38,42,0.45)'; ctx.lineWidth = id === this.selected ? 2.5 : 1.5; ctx.stroke();
      }
    }
    ctx.font = FONT; ctx.fillStyle = PALETTE.text; ctx.textAlign = 'center';
    ctx.fillText(labels.x || '', ox + size * this.nx / 2, oy + size * this.ny + 14);
    ctx.save(); ctx.translate(12, oy + size * this.ny / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(labels.y || '', 0, 0); ctx.restore();
  }
}

// Matrice de victoires du tournoi.
export function drawMatrix(canvas: HTMLCanvasElement, names: string[], wins: (number | null)[][], onHover?: (ij: [number, number] | null, e: MouseEvent) => void): void {
  const { ctx, w, h } = setupCanvas(canvas);
  const n = names.length, pad = 86;
  const size = Math.min((w - pad - 36) / n, (h - pad - 6) / n); // à droite, place pour les noms inclinés
  ctx.font = FONT;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const v = i === j ? null : wins[i]![j] ?? null;
    ctx.fillStyle = v == null ? 'rgba(34,38,42,0.04)' : v >= 0.5 ? `rgba(${PALETTE.blue},${0.08 + (v - 0.5) * 1.6})` : `rgba(${PALETTE.orange},${0.08 + (0.5 - v) * 1.6})`;
    ctx.beginPath(); ctx.rect(pad + j * size + 0.5, pad + i * size + 0.5, size - 1, size - 1); ctx.fill();
    if (size > 26 && v != null) {
      ctx.fillStyle = Math.abs(v - 0.5) > 0.3 ? '#ffffff' : PALETTE.ink; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(Math.round(v * 100)), pad + (j + 0.5) * size, pad + (i + 0.5) * size);
    }
  }
  ctx.fillStyle = PALETTE.text;
  names.forEach((name, i) => {
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(name.slice(0, 12), pad - 6, pad + (i + 0.5) * size);
    ctx.save(); ctx.translate(pad + (i + 0.5) * size, pad - 6); ctx.rotate(-Math.PI / 3); ctx.textAlign = 'left';
    ctx.fillText(name.slice(0, 12), 0, 0); ctx.restore();
  });
  canvas.onmousemove = e => {
    const r = canvas.getBoundingClientRect();
    const j = Math.floor((e.clientX - r.left - pad) / size), i = Math.floor((e.clientY - r.top - pad) / size);
    onHover?.(i >= 0 && j >= 0 && i < n && j < n ? [i, j] : null, e);
  };
}

// Réseau de neurones : une colonne par couche, intensité = activation, liaisons animées.
export function drawNetwork(canvas: HTMLCanvasElement, layers: number[][], labels: string[] = []): void {
  const { ctx, w, h } = setupCanvas(canvas);
  if (!layers || !layers.length) {
    ctx.font = FONT; ctx.fillStyle = PALETTE.text; ctx.textAlign = 'center';
    ctx.fillText('Pas de réseau de neurones ici :', w / 2, h / 2 - 8);
    ctx.fillText('la démarche vient d\'oscillateurs évolués.', w / 2, h / 2 + 8);
    return;
  }
  const L = layers.length, padX = 22, padY = 14;
  const pos = layers.map((layer, l) => {
    const n = Math.min(layer.length, 32), x = padX + (l / (L - 1 || 1)) * (w - 2 * padX);
    return Array.from({ length: n }, (_, i): [number, number, number] => [x, padY + (n === 1 ? 0.5 : i / (n - 1)) * (h - 2 * padY), layer[Math.floor(i * layer.length / n)]]);
  });
  ctx.lineWidth = 1;
  for (let l = 0; l < L - 1; l++) {
    for (const [x0, y0, a] of pos[l]) {
      if (Math.abs(a) < 0.25) continue;
      for (const [x1, y1, b] of pos[l + 1]) {
        const s = a * b;
        if (Math.abs(s) < 0.12) continue;
        ctx.strokeStyle = s > 0 ? `rgba(${PALETTE.blue},${Math.min(0.45, Math.abs(s) * 0.35)})` : `rgba(${PALETTE.orange},${Math.min(0.45, Math.abs(s) * 0.35)})`;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }
  }
  for (const layer of pos) for (const [x, y, a] of layer) {
    const v = Math.max(-1, Math.min(1, a || 0)), r = 2.2 + Math.abs(v) * 2.6;
    ctx.fillStyle = v >= 0 ? `rgba(${PALETTE.blue},${0.2 + v * 0.8})` : `rgba(${PALETTE.orange},${0.2 - v * 0.8})`;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }
  ctx.font = '10px "Segoe UI", system-ui, sans-serif'; ctx.fillStyle = PALETTE.text; ctx.textAlign = 'center';
  labels.forEach((t, l) => pos[l] && ctx.fillText(t, pos[l][0][0], h - 2));
}

// Barres verticales (effort des articulations).
export function drawBars(canvas: HTMLCanvasElement, values: number[], color: number[] = [200, 68, 26]): void {
  const { ctx, w, h } = setupCanvas(canvas);
  const n = values.length || 1, bw = w / n;
  for (let i = 0; i < values.length; i++) {
    const v = Math.max(0, Math.min(1, values[i]));
    ctx.fillStyle = `rgba(${color},${0.35 + v * 0.6})`;
    ctx.fillRect(i * bw + 1, h - v * h, Math.max(1, bw - 2), v * h);
    ctx.fillStyle = 'rgba(34,38,42,0.25)'; ctx.fillRect(i * bw + 1, h - 1, Math.max(1, bw - 2), 1);
  }
}
