import { Random } from '../sim/math.ts';
import { randomBody, type Body } from '../sim/body.ts';
import { Brain } from '../sim/brain.ts';
import { PRESETS } from '../sim/presets.ts';
import { Sheet } from './sheet.ts';
import { Stage } from './stage.ts';

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const number = (v: number, digits = 2) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(digits).replace('.', ',');

// La créature en cours est gardée dans l'adresse : copier le lien suffit pour la partager.
function fromLink(): Body | null {
  try { return location.hash ? JSON.parse(decodeURIComponent(location.hash.slice(1))) : null; } catch { return null; }
}

const first = fromLink() ?? PRESETS[0];
const sheet = new Sheet($<SVGSVGElement>('sheet'), first), stage = new Stage($<HTMLCanvasElement>('scene'), first);
const note = $('note');
let timer = 0;
const say = (text: string) => { note.textContent = text; clearTimeout(timer); timer = window.setTimeout(() => { note.textContent = ''; }, 5000); };

function refresh(): void {
  const l = sheet.limb;
  $('limb').hidden = !l;
  $('hint').hidden = Boolean(l);
  $<HTMLButtonElement>('undo').disabled = !sheet.canUndo;
  if (l) {
    $<HTMLInputElement>('pair').checked = l.mirror;
    $<HTMLInputElement>('splay').value = String(l.links[0].splay);
    $<HTMLInputElement>('splay').disabled = !l.mirror;
    $<HTMLInputElement>('thick').value = String(l.links[0].rad);
  }
  $<HTMLInputElement>('girth').value = String(sheet.body.spine[0].rad);
  $('count').textContent = String(sheet.body.spine.length);
  for (const b of $('presets').querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.textContent === sheet.body.name));
}

sheet.onSelect = refresh;
sheet.onRefuse = say;
sheet.onChange = (body) => {
  refresh();
  history.replaceState(null, '', `#${encodeURIComponent(JSON.stringify(body, (_, v) => (typeof v === 'number' ? Math.round(v * 1e3) / 1e3 : v)))}`);
  stage.reset(structuredClone(body));
};

for (const p of PRESETS) {
  const b = document.createElement('button');
  b.textContent = p.name!;
  b.onclick = () => sheet.load(p);
  $('presets').append(b);
}
$('random').onclick = () => sheet.load(randomBody(new Random(Math.floor(Math.random() * 1e9)), 0.15));
$('blank').onclick = () => { sheet.load({ spine: [{ len: 0.6, rad: 0.12 }], limbs: [] }); say('Tire un trait depuis le corps pour lui faire une patte.'); };
$('undo').onclick = () => sheet.undo();

// Un curseur ne crée qu'une étape d'annulation par geste.
function slider(id: string, change: (body: Body, value: number) => void): void {
  const el = $<HTMLInputElement>(id);
  let fresh = true;
  el.oninput = () => { sheet.edit((b) => change(b, Number(el.value)), fresh); fresh = false; };
  el.onchange = () => { fresh = true; };
}
slider('splay', (b, v) => { const { links } = b.limbs[sheet.selected]; links.forEach((k, i) => { k.splay = i ? v * 0.25 : v; }); });
slider('thick', (b, v) => { const { links } = b.limbs[sheet.selected], r = v / links[0].rad; for (const k of links) k.rad = Math.min(0.1, Math.max(0.03, k.rad * r)); });
slider('girth', (b, v) => { for (const s of b.spine) s.rad = v; });
$<HTMLInputElement>('pair').onchange = (e) => { const on = (e.target as HTMLInputElement).checked; if (!sheet.edit((b) => { b.limbs[sheet.selected].mirror = on; })) refresh(); };
$('copy').onclick = () => {
  const at = sheet.selected;
  if (sheet.edit((b) => { const l = structuredClone(b.limbs[at]); l.pos = l.pos > 0 ? l.pos - 0.8 : l.pos + 0.8; b.limbs.push(l); })) { sheet.selected = sheet.body.limbs.length - 1; sheet.draw(); refresh(); }
};
$('remove').onclick = () => { const at = sheet.selected; sheet.edit((b) => { b.limbs.splice(at, 1); }); sheet.selected = -1; sheet.draw(); refresh(); };
$('more').onclick = () => segments(1);
$('less').onclick = () => segments(-1);
function segments(d: number): void {
  const n = sheet.body.spine.length + d;
  if (n < 1 || n > 4) return;
  sheet.edit((b) => {
    // Les pattes gardent leur place le long du corps.
    const total = b.spine.reduce((s, x) => s + x.len, 0), len = Math.min(0.8, Math.max(0.2, total / n));
    const where = b.limbs.map((l) => (b.spine.slice(0, l.seg).reduce((s, x) => s + x.len, 0) + b.spine[l.seg].len * (0.5 - 0.45 * l.pos)) / total);
    b.spine = Array.from({ length: n }, () => ({ len, rad: b.spine[0].rad }));
    b.limbs.forEach((l, i) => { const x = where[i] * n; l.seg = Math.min(n - 1, Math.floor(x)); l.pos = Math.max(-1, Math.min(1, (0.5 - (x - l.seg)) / 0.45)); });
  });
}

$('pause').onclick = () => { stage.paused = !stage.paused; $('pause').textContent = stage.paused ? 'Reprendre' : 'Pause'; };
$('restart').onclick = () => stage.reset(undefined, true);
addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (e.key === ' ') { e.preventDefault(); $('pause').click(); }
  if ((e.key === 'Delete' || e.key === 'Backspace') && sheet.limb) $('remove').click();
  if (e.key === 'z' && (e.ctrlKey || e.metaKey)) sheet.undo();
});

refresh();
let last = performance.now(), shown = 0;
function loop(now: number): void {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  stage.frame(dt);
  if (now - shown > 150) {
    shown = now;
    $('speed').textContent = number(stage.speed);
    $('distance').textContent = number(stage.distance, 1);
    $('joints').textContent = String(stage.walker.dofs.length);
  }
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);

fetch('brain.json').then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
  .then((json) => { stage.brain = new Brain(json); stage.reset(undefined, true); })
  .catch(() => { note.textContent = 'Le cerveau n\'a pas pu être chargé.'; });
