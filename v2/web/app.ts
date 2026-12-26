import { Random } from '../sim/math.ts';
import { fits, randomBody, type Body } from '../sim/body.ts';
import { Brain } from '../sim/brain.ts';
import { PRESETS } from '../sim/presets.ts';
import { Sheet } from './sheet.ts';
import { Stage } from './stage.ts';

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const number = (v: number, digits = 2) => v.toFixed(digits).replace(/^-(?=[0.]+$)/, '').replace('.', ',').replace('-', '−');

// La créature en cours est gardée dans l'adresse : copier le lien suffit pour la partager.
function fromLink(): Body | null {
  try { return checked(JSON.parse(decodeURIComponent(location.hash.slice(1)))); } catch { return null; }
}

// Un lien peut contenir n'importe quoi : le corps est reconstruit champ par champ, avec des nombres bornés.
function checked(raw: any): Body | null {
  const num = (v: unknown, lo: number, hi: number): number => {
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('nombre attendu');
    return Math.max(lo, Math.min(hi, v));
  };
  const list = (v: unknown, lo: number, hi: number): any[] => {
    if (!Array.isArray(v) || v.length < lo || v.length > hi) throw new Error('liste attendue');
    return v;
  };
  const spine = list(raw.spine, 1, 4).map((s) => ({ len: num(s.len, 0.15, 0.8), rad: num(s.rad, 0.05, 0.25) }));
  const limbs = list(raw.limbs, 0, 12).map((l) => ({
    seg: Math.round(num(l.seg, 0, spine.length - 1)), pos: num(l.pos, -1, 1), azimuth: num(l.azimuth, 0, Math.PI), mirror: l.mirror === true,
    links: list(l.links, 1, 3).map((k) => ({ len: num(k.len, 0.08, 0.75), rad: num(k.rad, 0.03, 0.1), pitch: num(k.pitch, -7, 7), splay: num(k.splay, -1.5, 1.5) })),
  }));
  const body: Body = { name: PRESETS.find((p) => p.name === raw.name)?.name, spine, limbs };
  return limbs.length && !fits(body) ? null : body;
}

const linked = fromLink(), first = linked ?? PRESETS[0];
const sheet = new Sheet($<SVGSVGElement>('sheet'), first), note = $('note'), tip = $('tip');
let timer = 0;
const hush = () => { if (timer) { clearTimeout(timer); timer = 0; note.textContent = ''; } };
const say = (text: string) => { hush(); note.textContent = text; timer = window.setTimeout(hush, 5000); };
let stage: Stage;
try { stage = new Stage($<HTMLCanvasElement>('scene'), first); } catch (e) {
  note.textContent = 'Impossible d\'afficher la scène 3D : ce navigateur ne propose pas WebGL 2.';
  throw e;
}
function writeLink(body: Body): void {
  history.replaceState(null, '', `#${encodeURIComponent(JSON.stringify(body, (_, v) => (typeof v === 'number' ? Math.round(v * 1e3) / 1e3 : v)))}`);
}
const unreadable = () => { writeLink(sheet.body); say('Ce lien ne contient pas de créature lisible.'); };
if (location.hash.length > 1 && !linked) unreadable();
stage.onFall = () => say('Elle est tombée : on la remet debout.');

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
  $<HTMLButtonElement>('less').disabled = sheet.body.spine.length <= 1;
  $<HTMLButtonElement>('more').disabled = sheet.body.spine.length >= 4;
  for (const b of $('presets').querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.textContent === sheet.body.name));
}

sheet.onSelect = refresh;
// Ce qui concerne le dessin s'affiche sous la planche.
let tipTimer = 0;
const advise = (text: string) => { clearTimeout(tipTimer); tip.textContent = text; tipTimer = window.setTimeout(() => { tip.textContent = ''; }, 8000); };
sheet.onRefuse = advise;
sheet.onChange = (body) => {
  hush();
  tip.textContent = '';
  refresh();
  writeLink(body);
  stage.reset(structuredClone(body));
};

for (const p of PRESETS) {
  const b = document.createElement('button');
  b.textContent = p.name!;
  b.onclick = () => sheet.load(p);
  $('presets').append(b);
}
$('random').onclick = () => sheet.load(randomBody(new Random(Math.floor(Math.random() * 1e9)), 0.15));
$('blank').onclick = () => { sheet.load({ spine: [{ len: 0.6, rad: 0.12 }], limbs: [] }); advise('Clique ici, sur le corps bleu du dessin : chaque clic ajoute une paire de pattes.'); };
$('undo').onclick = () => sheet.undo();

// Un curseur ne crée qu'une étape d'annulation par geste.
function slider(id: string, change: (body: Body, value: number) => void): void {
  const el = $<HTMLInputElement>(id);
  let fresh = true;
  el.oninput = () => { sheet.edit((b) => change(b, Number(el.value)), fresh); fresh = false; };
  el.onchange = el.onpointerdown = () => { fresh = true; };
}
slider('splay', (b, v) => { const { links } = b.limbs[sheet.selected]; links.forEach((k, i) => { k.splay = i ? v * 0.25 : v; }); });
slider('thick', (b, v) => { const { links } = b.limbs[sheet.selected], r = v / links[0].rad; for (const k of links) k.rad = Math.min(0.1, Math.max(0.03, k.rad * r)); });
slider('girth', (b, v) => { for (const s of b.spine) s.rad = v; });
$<HTMLInputElement>('pair').onchange = (e) => { const on = (e.target as HTMLInputElement).checked; if (!sheet.edit((b) => { const l = b.limbs[sheet.selected]; l.mirror = on; if (on) spread(l); })) refresh(); };
// Un membre central qu'on dédouble : sans écart, les deux copies seraient l'une dans l'autre.
function spread(l: Body['limbs'][number]): void {
  if (l.azimuth < 0.5) l.azimuth = 1.1;
  if (l.links[0].splay < 0.05) l.links[0].splay = 0.2;
}
$('copy').onclick = () => sheet.duplicate();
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
// Espace met en pause, sauf si on parcourt les boutons au clavier : il doit alors les actionner.
let tabbing = false;
addEventListener('pointerdown', () => { tabbing = false; }, true);
addEventListener('keydown', (e) => {
  if (e.key === 'Tab') tabbing = true;
  const at = e.target, own = (at instanceof HTMLButtonElement && tabbing) || (at instanceof HTMLInputElement && at.type === 'checkbox');
  if (e.key === ' ' && !own) { e.preventDefault(); if (!e.repeat) $('pause').click(); }
  if ((e.key === 'Delete' || e.key === 'Backspace') && sheet.limb) $('remove').click();
  if (e.key.toLowerCase() === 'z' && !e.shiftKey && (e.ctrlKey || e.metaKey)) { e.preventDefault(); sheet.undo(); }
});
// Un autre lien collé dans le même onglet.
addEventListener('hashchange', () => { const b = fromLink(); if (b) sheet.load(b); else if (location.hash.length > 1) unreadable(); });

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
