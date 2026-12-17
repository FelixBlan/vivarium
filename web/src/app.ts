// Application : trois pages (Arène, Évolution, Laboratoire) branchées sur le cœur.

import { loadCore, loadIndex, loadCreature, loadEvolution, loadTraining, loadLeague, loadUniversal, status } from './core.ts';
import * as mock from './mock-core.ts';
import { SceneView } from './scene.ts';
import { LineChart, GridMap, drawMatrix, drawNetwork, drawBars, formatNumber } from './charts.ts';
import { hashHue, normalize, sub } from './math.ts';
import type { Core } from './core.ts';
import type { CameraMode } from './scene.ts';
import type { WorkerIn, WorkerOut, EvoEvent } from './evo-worker.ts';
import { initStudio, refreshCreatureSelect } from './studio.ts';
import type { DesignedCreature } from './llm.ts';
import type { ArenaLike, CreatureJson, Genome, Grid, HistoryPoint, IndexEntry, IndexFile, LeagueFile, Mode, UniversalFile } from './types.ts';

type Tool = 'aim' | 'push' | 'ball';
type Tab = 'arena' | 'studio' | 'evo' | 'lab';

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => {
  const el = document.querySelector<T>(s);
  if (!el) throw new Error(`élément introuvable : ${s}`);
  return el;
};
const $$ = <T extends HTMLElement = HTMLElement>(s: string): T[] => [...document.querySelectorAll<T>(s)];
const STEP = 1 / 60;
const SUMO_HUES = [196, 18];

const MODE_HELP: Record<Mode, string> = {
  run: 'Les créatures courent tout droit. Sélectionnez-en plusieurs (Maj + clic) pour une course.',
  chase: 'La créature poursuit la cible rouge. Cliquez sur le sol pour la déplacer.',
  sumo: 'Deux créatures, un ring : la première qui en sort a perdu. Choisissez les deux combattants.',
};

interface AppState {
  core: Core; index: IndexFile; entries: IndexEntry[];
  mode: Mode; tool: Tool; paused: boolean; speed: number;
  racers: IndexEntry[]; fighters: [IndexEntry | null, IndexEntry | null]; slot: number;
  arena: ArenaLike | null; view: SceneView; acc: number; record: number;
  speedHistory: [number, number][]; bannerShown: boolean; tab: Tab;
  entriesLive: IndexEntry[]; startX: number[]; buildToken: number; sparkChart: LineChart | null;
  seed: number; universal: UniversalFile | null;
}

// `core`, `index` et `view` sont remplis par main() avant toute utilisation.
const app: AppState = {
  core: undefined!, index: undefined!, entries: [],
  mode: 'run', tool: 'aim', paused: false, speed: 1,
  racers: [], fighters: [null, null], slot: 0,
  arena: null, view: undefined!, acc: 0, record: 0,
  speedHistory: [], bannerShown: false, tab: 'arena',
  entriesLive: [], startX: [], buildToken: 0, sparkChart: null,
  seed: 1, universal: null,
};

// ===================================================================== démarrage
async function main() {
  try {
    app.view = new SceneView($('#arena-canvas'), { onClick: onArenaClick, onHoverAgent: () => {} });
  } catch (err) {
    fatal(`Impossible d'initialiser la 3D : ${(err as Error).message}. Utilisez un navigateur récent (Chrome, Edge, Firefox) avec WebGL2.`);
    return;
  }
  app.view.onCameraMode = (m: CameraMode) => setActive('#cam-switch', 'cam', m);
  [app.core, app.index, app.universal] = await Promise.all([loadCore(), loadIndex(), loadUniversal()]);
  app.entries = app.index.creatures;
  setChip('#chip-core', app.core.real ? 'moteur réel' : 'moteur de démo', app.core.real ? 'ok' : 'demo');
  setChip('#chip-data', status.data === 'real' ? `${app.entries.length} créatures entraînées` : 'données de démo', status.data === 'real' ? 'ok' : 'demo');

  const best = [...app.entries].sort((a, b) => (b.runSpeed || 0) - (a.runSpeed || 0));
  app.racers = [best[0]!];
  const elo = [...app.entries].filter(e => e.elo != null).sort((a, b) => b.elo! - a.elo!);
  app.fighters = [elo[0] ?? best[0]!, elo[1] ?? best[1] ?? best[0]!];

  bindUi();
  renderRoster();
  await setMode('run');
  requestAnimationFrame(frame);
  void initStudio({
    addDesigned,
    spawn: spawnCreature,
    creatures: () => app.entries.map(e => ({ id: e.id, name: e.name, load: () => loadCreature(e) })),
    toast,
  });
  void initEvolution();
  void initLab();
}

function fatal(msg: string): void { const f = $('#fatal'); f.textContent = msg; f.classList.remove('hidden'); }
function setChip(sel: string, text: string, cls: string): void { const c = $(sel); c.textContent = text; c.className = `chip ${cls}`; }
function setActive(group: string, attr: string, value: string): void { $$(`${group} button`).forEach(b => b.classList.toggle('active', b.dataset[attr] === value)); }
let toastTimer: ReturnType<typeof setTimeout> | undefined;
function toast(msg: string): void { const t = $('#toast'); t.textContent = msg; t.classList.remove('hidden'); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add('hidden'), 2200); }
function showTip(html: string, e: MouseEvent): void { const t = $('#tooltip'); t.innerHTML = html; t.classList.remove('hidden'); t.style.left = `${e.clientX + 14}px`; t.style.top = `${e.clientY + 14}px`; }
function hideTip(): void { $('#tooltip').classList.add('hidden'); }
const hueOf = (entry: IndexEntry | null | undefined): number => (hashHue(entry?.id ?? '') * 137.5) % 360;
const esc = (s: unknown): string => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

// ===================================================================== interface
function bindUi(): void {
  $$('.tab-btn').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab as Tab)));
  $$('#mode-switch button').forEach(b => b.addEventListener('click', () => void setMode(b.dataset.mode as Mode)));
  $$('#tools button').forEach(b => b.addEventListener('click', () => { app.tool = b.dataset.tool as Tool; setActive('#tools', 'tool', app.tool); }));
  $$('#cam-switch button').forEach(b => b.addEventListener('click', () => setCamera(b.dataset.cam as CameraMode)));
  $('#btn-play').addEventListener('click', togglePause);
  $('#btn-reset').addEventListener('click', resetArena);
  $('#btn-photo').addEventListener('click', takePhoto);
  $('#btn-gp').addEventListener('click', grandPrix);
  $('#banner-btn').addEventListener('click', () => { app.seed++; void buildArena(); });
  $('#speed').addEventListener('input', e => {
    app.speed = 2 ** Number((e.target as HTMLInputElement).value);
    $('#speed-val').textContent = app.speed < 1 ? `×1/${1 / app.speed}` : `×${app.speed}`;
  });
  $('#roster-search').addEventListener('input', renderRoster);
  $('#universal-brain').addEventListener('change', () => void buildArena());
  window.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement).matches('input:not([type=checkbox], [type=range]), select, textarea')) return;
    if (e.code === 'Space') { e.preventDefault(); togglePause(); }
    else if (e.key === 'r' || e.key === 'R') resetArena();
    else if (e.key === 'b' || e.key === 'B') throwBallAtFocus();
    else if (e.key === 'p' || e.key === 'P') takePhoto();
    else if (e.key === 'c' || e.key === 'C') setCamera(({ follow: 'cinematic', cinematic: 'free', free: 'follow' } as const)[app.view.cam.mode]);
    else if (['1', '2', '3', '4'].includes(e.key)) showTab((['arena', 'studio', 'evo', 'lab'] as const)[Number(e.key) - 1]!);
    else if (e.key === '/') { e.preventDefault(); showTab('arena'); $('#genesis-input').focus(); }
  });
}

function showTab(tab: Tab): void {
  app.tab = tab;
  $$('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.tab-page').forEach(p => p.classList.toggle('active', p.id === `tab-${tab}`));
  if (tab === 'lab') void drawLab();
  if (tab === 'evo') evo.dirty = true;
}

function setCamera(mode: CameraMode): void {
  app.view.cam.mode = mode;
  setActive('#cam-switch', 'cam', mode);
}

// Grand prix : les six créatures les plus rapides, côte à côte sur la piste.
function grandPrix(): void {
  app.racers = [...app.entries].sort((a, b) => (b.runSpeed ?? 0) - (a.runSpeed ?? 0)).slice(0, 6);
  app.view.followAll = true;
  if (app.mode !== 'run') void setMode('run'); else { renderRoster(); void buildArena(); }
  toast('Grand prix : les 6 plus rapides au départ');
}

// Photo : le canevas est lu juste après un rendu, dans la même tâche.
function takePhoto(): void {
  if (!app.arena) return;
  const mode = app.view.mode;
  app.view.draw(0, { ring: mode === 'sumo' ? app.arena.ringRadius : 0, targetMarker: mode === 'chase' ? app.arena.target : null, lane: mode === 'run' });
  app.view.canvas.toBlob(blob => {
    if (!blob) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `vivarium-${app.mode}-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, 'image/png');
  toast('Photo enregistrée');
}

// ===================================================================== créatures de l'IA
function entryFromDesign(c: DesignedCreature): IndexEntry {
  const s = c.stats;
  return { id: c.id, name: c.name, file: null, limbs: s?.limbs ?? 0, parts: s?.parts ?? 0, mass: s?.mass ?? 0,
    runSpeed: s?.runSpeed ?? null, chaseSpeed: null, elo: null, creature: c, source: 'llm' };
}

function ensureEntry(c: CreatureJson & { id?: string; name?: string }): IndexEntry {
  const id = c.id ?? `ia-${Date.now()}`;
  let entry = app.entries.find(e => e.id === id);
  if (!entry) {
    entry = entryFromDesign({ ...c, id, name: c.name ?? 'Créature sans nom' } as DesignedCreature);
    app.entries.unshift(entry);
    renderRoster();
    refreshCreatureSelect();
  }
  return entry;
}

function addDesigned(c: DesignedCreature, spawn: boolean): void {
  // Même nom, même identifiant : la nouvelle version remplace l'ancienne.
  const entry = Object.assign(ensureEntry(c), entryFromDesign(c));
  renderRoster();
  if (spawn) { spawnCreature(entry.creature!, 'run'); toast(`${entry.name} entre dans l'arène`); }
}

// Fait apparaître une créature dans l'arène, dans le mode demandé.
function spawnCreature(c: CreatureJson, mode: Mode): void {
  const entry = ensureEntry(c);
  if (mode === 'sumo') {
    // Adversaire : une autre vraie créature si possible (même moteur), sinon son double.
    const rivals = app.entries.filter(e => e.id !== entry.id && !e.genome?.mock && (e.source === 'llm' || e.file));
    const rival = rivals.sort((a, b) => (b.elo ?? 0) - (a.elo ?? 0))[0] ?? entry;
    app.fighters = [entry, rival];
  } else {
    app.racers = [entry];
  }
  app.view.followAll = false;
  showTab('arena');
  void setMode(mode);
}

function togglePause(): void {
  app.paused = !app.paused;
  $('#btn-play').textContent = app.paused ? 'Reprendre' : 'Pause';
}

async function setMode(mode: Mode): Promise<void> {
  app.mode = mode;
  setActive('#mode-switch', 'mode', mode);
  $('#mode-help').textContent = MODE_HELP[mode];
  $('#hud-mode').textContent = { run: 'Course', chase: 'Poursuite', sumo: 'Sumo' }[mode];
  $('#versus').classList.toggle('hidden', mode !== 'sumo');
  $('#auto-target').parentElement!.classList.toggle('hidden', mode !== 'chase');
  $('#universal').classList.toggle('hidden', mode !== 'chase' || !app.universal || !app.core.real);
  app.slot = 0;
  renderSlots();
  renderRoster();
  await buildArena();
}

function currentEntries(): (IndexEntry | null)[] {
  if (app.mode === 'sumo') return app.fighters;
  if (app.mode === 'chase') return [app.racers[0] ?? null];
  return app.racers;
}

// Cerveau universel : un seul réseau pour tous les corps, à comparer au réseau propre de la créature.
function useUniversal(entry: IndexEntry | undefined): boolean {
  return app.mode === 'chase' && app.core.real && !!app.universal && !entry?.genome?.mock && $<HTMLInputElement>('#universal-brain').checked;
}

function renderUniversalNote(entry: IndexEntry | undefined): void {
  const known = app.universal?.known.find(k => k.id === entry?.id);
  const ms = (v: number): string => v.toFixed(2).replace('.', ',');
  $('#universal-note').textContent = known
    ? `Un seul réseau pour les ${app.universal!.known.length} créatures entraînées. Ici : ${ms(known.universalSpeed)} m/s, contre ${ms(known.expertSpeed)} avec son propre réseau.`
    : "Corps absent de l'entraînement : ce cerveau s'y débrouille en général moins bien que la démarche évoluée, et chute souvent.";
}

function renderSlots(): void {
  const box = $('#slots');
  if (app.mode !== 'sumo') { box.innerHTML = ''; return; }
  box.innerHTML = app.fighters.map((f, i) => `
    <div class="slot ${app.slot === i ? 'active' : ''}" data-slot="${i}" title="Cliquez puis choisissez une créature">
      <span class="dot" style="color:hsl(${SUMO_HUES[i]} 60% 45%)"></span><span>${i ? 'Coin rouge' : 'Coin bleu'} : ${esc(f?.name ?? '—')}</span>
    </div>`).join('');
  box.querySelectorAll<HTMLElement>('.slot').forEach(s => s.addEventListener('click', () => { app.slot = Number(s.dataset.slot); renderSlots(); }));
}

// Les créatures issues d'une récompense n'ont pas de fiche : on n'affiche alors rien.
const bodyFacts = (e: IndexEntry): string[] => e.parts ? [`${e.limbs} patte${e.limbs > 1 ? 's' : ''}`, `${e.parts} pièces`, `${e.mass} kg`] : [];

function renderRoster(): void {
  const q = $<HTMLInputElement>('#roster-search').value.trim().toLowerCase();
  const list = app.entries.filter(e => !q || e.name.toLowerCase().includes(q) || e.id.toLowerCase().includes(q));
  const chosen = new Set(currentEntries().map(e => e?.id));
  $('#roster-count').textContent = `${list.length}`;
  const box = $('#roster');
  box.innerHTML = list.map(e => {
    const speed = app.mode === 'chase' ? e.chaseSpeed ?? e.runSpeed : e.runSpeed;
    return `<div class="card-c ${chosen.has(e.id) ? 'selected' : ''}" data-id="${esc(e.id)}">
      <span class="dot" style="color:hsl(${hueOf(e)} 50% 45%)"></span>
      <span class="name">${esc(e.name)}</span>
      <span class="speed">${speed != null ? speed.toFixed(2) + ' m/s' : ''}</span>
      <span class="tags">
        ${bodyFacts(e).map(t => `<span class="tag">${t}</span>`).join('')}
        ${e.source === 'llm' ? '<span class="tag llm">fabriquée par le modèle</span>' : ''}
        ${e.chaseSpeed != null ? '<span class="tag rl">apprentissage</span>' : ''}
        ${e.elo != null ? `<span class="tag">Elo ${Math.round(e.elo)}</span>` : ''}
      </span></div>`;
  }).join('');
  box.querySelectorAll<HTMLElement>('.card-c').forEach(el => el.addEventListener('click', (ev) => pickEntry(el.dataset.id!, ev.shiftKey)));
}

function pickEntry(id: string, add: boolean): void {
  const entry = app.entries.find(e => e.id === id);
  if (!entry) return;
  if (app.mode === 'sumo') {
    app.fighters[app.slot] = entry;
    app.slot = 1 - app.slot;
    renderSlots();
  } else if (add && app.mode === 'run') {
    const i = app.racers.findIndex(r => r.id === id);
    if (i >= 0 && app.racers.length > 1) app.racers.splice(i, 1);
    else if (i < 0 && app.racers.length < 6) app.racers.push(entry);
  } else {
    app.racers = [entry];
  }
  renderRoster();
  void buildArena();
}

// ===================================================================== arène
async function buildArena(): Promise<void> {
  const entries = currentEntries().filter((e): e is IndexEntry => e !== null);
  const token = ++app.buildToken;
  let jsons;
  try {
    jsons = await Promise.all(entries.map(loadCreature));
  } catch (err) {
    toast(`Chargement impossible : ${(err as Error).message}`);
    return;
  }
  if (token !== app.buildToken) return;
  // Génomes de démonstration : toujours la doublure, même si le vrai moteur est là.
  const ArenaClass = jsons.some(j => j.genome?.mock) ? mock.Arena : app.core.Arena;
  const universal = useUniversal(entries[0]);
  if (universal) jsons = jsons.map(j => ({ ...j, policies: { chase: app.universal!.policy } }));
  if (app.mode === 'chase') renderUniversalNote(entries[0]);
  try {
    app.arena = new ArenaClass({ mode: app.mode, creatures: jsons, seed: app.seed });
  } catch (err) {
    toast(`Arène : ${(err as Error).message}`);
    console.error(err);
    return;
  }
  app.entriesLive = entries;
  if (app.mode === 'chase') $('#hud-mode').textContent = universal ? 'Poursuite, cerveau universel' : 'Poursuite';
  app.view.mode = app.mode;
  app.view.followAll = app.mode === 'sumo' || (app.mode === 'run' && entries.length > 2 && app.view.followAll);
  app.view.focusAgent = 0;
  app.view.setArena(app.arena, {
    hues: app.mode === 'sumo' ? SUMO_HUES : entries.map(hueOf),
    names: entries.map(e => e.name),
  });
  if (app.mode === 'sumo') { app.view.cam.dist = 9; app.view.cam.pitch = 0.6; }
  else if (app.mode === 'chase') { app.view.cam.dist = 8; app.view.cam.pitch = 0.55; }
  else { app.view.cam.dist = 6.5; app.view.cam.pitch = 0.35; }
  const arena = app.arena;
  if (app.mode === 'chase') arena.setTarget(4, 2);
  app.speedHistory = [];
  app.startX = arena.agents.map(a => a.com().x);
  app.bannerShown = false;
  $('#banner').classList.add('hidden');
  $('#vs-a').textContent = entries[0]?.name ?? '—';
  $('#vs-b').textContent = entries[1]?.name ?? '—';
  updateLivePanel(true);
}

function resetArena(): void {
  if (!app.arena) return;
  app.arena.reset();
  app.view.setArena(app.arena, app.view.meta);
  app.speedHistory = [];
  app.bannerShown = false;
  $('#banner').classList.add('hidden');
  if (app.view.mode === 'chase') app.arena.setTarget(4, 2);
}

function onArenaClick(e: PointerEvent, view: SceneView): void {
  const arena = app.arena;
  if (!arena) return;
  if (app.tool === 'ball') return throwBall(e.clientX, e.clientY);
  const hit = view.pick(e.clientX, e.clientY);
  if (app.tool === 'push') {
    if (!hit) return;
    const dir = normalize([hit.point[0] - view.renderer.eye[0], 0, hit.point[2] - view.renderer.eye[2]]);
    arena.push(hit.agent, [dir[0] * 3, 2.2, dir[2] * 3]);
    toast(`Vous bousculez ${app.entriesLive[hit.agent]?.name ?? 'la créature'}`);
    return;
  }
  if (view.mode === 'chase' && !hit) {
    const p = view.groundPoint(e.clientX, e.clientY);
    if (p) { arena.setTarget(p[0], p[2]); $<HTMLInputElement>('#auto-target').checked = false; }
    return;
  }
  if (hit) {
    view.focusAgent = hit.agent;
    view.followAll = false;
    setCamera('follow');
    updateLivePanel(true);
  }
}

function throwBall(px: number, py: number): void {
  if (!app.arena) return;
  const view = app.view;
  const { origin, dir } = view.renderer.ray(px, py);
  const start: [number, number, number] = [origin[0] + dir[0] * 0.8, Math.max(0.4, origin[1] + dir[1] * 0.8), origin[2] + dir[2] * 0.8];
  const speed = 13;
  app.arena.throwBall(start, [dir[0] * speed, dir[1] * speed + 2.5, dir[2] * speed], 0.16, 1.5);
}

function throwBallAtFocus(): void {
  if (!app.arena) return;
  const f = app.view.focusPoint(), eye = app.view.renderer.eye;
  const d = normalize(sub(f, eye));
  const start: [number, number, number] = [eye[0] + d[0], Math.max(0.5, eye[1] + d[1]), eye[2] + d[2]];
  const dist = Math.hypot(f[0] - start[0], f[2] - start[2]), speed = 12, t = dist / speed;
  const h = normalize([f[0] - start[0], 0, f[2] - start[2]]);
  app.arena.throwBall(start, [h[0] * speed, (f[1] - start[1]) / t + 4.9 * t, h[2] * speed], 0.16, 1.5);
}

// Cible automatique : quand la créature l'atteint, la cible saute ailleurs.
function autoTarget(arena: ArenaLike): void {
  if (app.view.mode !== 'chase' || !$<HTMLInputElement>('#auto-target').checked) return;
  const a = arena.agents[0];
  if (!a) return;
  const c = a.com(), t = arena.target;
  if (Math.hypot(c.x - t.x, c.z - t.z) < 0.6) {
    const ang = Math.random() * Math.PI * 2, r = 3 + Math.random() * 3;
    arena.setTarget(c.x + Math.cos(ang) * r, c.z + Math.sin(ang) * r);
  }
}

// ===================================================================== boucle
let last = performance.now(), fpsCount = 0, fpsTime = 0, panelTimer = 0;
function frame(now: number): void {
  requestAnimationFrame(frame); // en premier : une erreur ponctuelle n'arrête pas la boucle
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  fpsCount++; fpsTime += dt;
  if (fpsTime > 0.5) { $('#chip-fps').textContent = `${Math.round(fpsCount / fpsTime)} ips`; fpsCount = 0; fpsTime = 0; }

  const arena = app.arena;
  if (app.tab === 'arena' && arena) {
    if (!app.paused) {
      app.acc += dt * app.speed;
      let n = 0;
      while (app.acc >= STEP && n < 12) {
        arena.step();
        app.view.afterStep();
        autoTarget(arena);
        app.acc -= STEP; n++;
      }
      if (n === 12) app.acc = 0;
    }
    const mode = app.view.mode; // celui de l'arène affichée : app.mode change avant la fin du chargement
    const extra = {
      ring: mode === 'sumo' ? arena.ringRadius : 0,
      targetMarker: mode === 'chase' ? arena.target : null,
      finish: mode === 'run' && app.record > 1 ? app.record : 0,
      lane: mode === 'run',
    };
    app.view.draw(app.paused ? 0 : dt, extra);
    panelTimer += dt;
    if (panelTimer > 1 / 20) { panelTimer = 0; updateLivePanel(); }
    checkWinner(arena);
  }
  if (app.tab === 'evo') evoFrame(dt);
}

function updateLivePanel(force = false): void {
  const a = app.arena;
  if (!a || !a.agents.length) return;
  const i = Math.min(app.view.focusAgent, a.agents.length - 1);
  const agent = a.agents[i]!, entry = app.entriesLive?.[i];
  const c = agent.com(), mode = app.view.mode;
  $('#hud-clock').textContent = `${a.time.toFixed(1)} s`;
  if (force) {
    const hue = mode === 'sumo' ? SUMO_HUES[i]! : hueOf(entry);
    $('#live-dot').style.color = `hsl(${hue} 50% 45%)`;
    $('#live-name').textContent = entry?.name ?? '—';
    $('#live-sub').textContent = entry ? bodyFacts(entry).join(', ') : '';
    app.sparkChart ??= new LineChart($<HTMLCanvasElement>('#live-spark'), { yMin: 0, format: (v: number) => v.toFixed(1) });
  }
  const speed = agent.speed ?? 0;
  $('#live-speed').textContent = speed.toFixed(2);
  if (mode === 'chase') {
    $('#live-dist-label').textContent = 'Distance à la cible';
    $('#live-dist').textContent = Math.hypot(c.x - a.target.x, c.z - a.target.z).toFixed(1);
  } else if (mode === 'sumo') {
    $('#live-dist-label').textContent = 'Marge avant le bord';
    $('#live-dist').textContent = Math.max(0, a.ringRadius - Math.hypot(c.x, c.z)).toFixed(2);
  } else {
    const d = c.x - (app.startX?.[i] ?? 0);
    $('#live-dist-label').textContent = 'Distance parcourue';
    $('#live-dist').textContent = (Math.round(d * 10) / 10 + 0).toFixed(1);
    if (d > app.record) app.record = d;
  }
  app.speedHistory.push([a.time, speed]);
  if (app.speedHistory.length > 300) app.speedHistory.shift();
  const hue = mode === 'sumo' ? SUMO_HUES[i]! : hueOf(entry);
  app.sparkChart?.setSeries([{ name: '', color: hslHex(hue), data: app.speedHistory, fill: true }]);
  drawBars($<HTMLCanvasElement>('#live-effort'), agent.effort ? Array.from(agent.effort) : []);
  const acts = agent.activations || [];
  $('#net-info').textContent = acts.length ? acts.map(l => l.length).join(' → ') : '';
  drawNetwork($<HTMLCanvasElement>('#live-net'), acts.map(l => Array.from(l)), acts.map((_, k) => k === 0 ? 'capteurs' : k === acts.length - 1 ? 'muscles' : `c${k}`));

  if (mode === 'sumo' && a.agents.length > 1) {
    a.agents.forEach((ag, k) => {
      const cc = ag.com(), margin = Math.max(0, 1 - Math.hypot(cc.x, cc.z) / a.ringRadius);
      $(k ? '#vs-b-bar' : '#vs-a-bar').style.width = `${Math.round(margin * 100)}%`;
    });
  }
}

function checkWinner(a: ArenaLike): void {
  if (app.view.mode !== 'sumo' || a.winner == null || app.bannerShown) return;
  app.bannerShown = true;
  const names = app.entriesLive.map(e => e.name);
  const w = a.winner;
  $('#banner-title').textContent = w === -1 ? 'Match nul' : `${names[w]} gagne !`;
  $('#banner-sub').textContent = w === -1 ? `Aucun vainqueur après ${a.time.toFixed(1)} s` : `${names[1 - w]} est sorti du ring après ${a.time.toFixed(1)} s`;
  $('#banner').classList.remove('hidden');
}

function hslHex(h: number, s = 50, l = 42): string {
  const k = (n: number) => (n + h / 30) % 12, A = s / 100 * Math.min(l / 100, 1 - l / 100);
  const f = (n: number) => Math.round(255 * (l / 100 - A * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return '#' + [f(0), f(8), f(4)].map(v => v.toString(16).padStart(2, '0')).join('');
}

// ===================================================================== évolution
interface EvoCell { cell: number; fitness: number; genome?: Genome }
interface EvoState {
  worker: Worker | null; running: boolean; cells: Map<number, EvoCell>; history: HistoryPoint[]; grid: Grid;
  recorded: EvolutionFileLike | null; view: SceneView | null; arena: ArenaLike | null; dirty: boolean; acc: number;
  selectedCell: number | null; lastPick: number; userPicked: boolean; gridMap: GridMap; chart: LineChart;
}
type EvolutionFileLike = Awaited<ReturnType<typeof loadEvolution>> & object;

const evo: EvoState = { worker: null, running: false, cells: new Map(), history: [], grid: { nx: 10, ny: 10, xLabel: '', yLabel: '' },
  recorded: null, view: null, arena: null, dirty: true, acc: 0, selectedCell: null, lastPick: 0, userPicked: false,
  gridMap: undefined!, chart: undefined! };

async function initEvolution(): Promise<void> {
  try { evo.view = new SceneView($<HTMLCanvasElement>('#evo-canvas')); } catch { return; }
  evo.view.cam.dist = 5; evo.view.cam.pitch = 0.3;
  evo.gridMap = new GridMap($<HTMLCanvasElement>('#grid-canvas'), {
    onPick: cell => selectCell(cell),
    onHover: (cell, e) => {
      const c = cell == null ? undefined : evo.cells.get(cell), g = evo.grid;
      if (cell == null || !c) return hideTip();
      const [x, y] = cellValues(cell, g);
      showTip(`<b>Niche ${cell % g.nx}, ${Math.floor(cell / g.nx)}</b><br>${esc(g.xLabel || 'x')} : ${x}<br>${esc(g.yLabel || 'y')} : ${y}<br>Fitness <b>${c.fitness.toFixed(3)}</b>`, e);
    },
  });
  evo.chart = new LineChart($<HTMLCanvasElement>('#evo-chart'), { xLabel: 'évaluations' });
  $('#evo-start').addEventListener('click', toggleLiveEvolution);
  $('#evo-restart').addEventListener('click', () => startLive(true));

  evo.recorded = await loadEvolution();
  if (evo.recorded) {
    const r = evo.recorded;
    evo.grid = r.grid;
    for (const c of r.cells) evo.cells.set(c.cell, c);
    evo.history = r.history;
    $('#evo-source').textContent = 'archive enregistrée';
    updateEvoStats({ evaluations: r.history.at(-1)?.evaluations ?? 0, filled: r.cells.length, best: Math.max(...r.cells.map(c => c.fitness)) });
    if (r.cells.length) selectCell(r.cells.reduce((a, b) => (b.fitness > a.fitness ? b : a)).cell, true);
  } else {
    $('#evo-source').textContent = 'aucune archive';
    startLive(false);
  }
  drawEvo();
}

// Valeurs réelles d'une case (voir cellOf dans src/core/evolution.ts), ou ses indices à défaut.
function cellValues(cell: number, g: Grid): [string, string] {
  const x = cell % g.nx, y = Math.floor(cell / g.nx), { minMass: lo, maxMass: hi } = g;
  if (!lo || !hi) return [String(x), String(y)];
  const mass = (k: number): number => Math.round(lo * (hi / lo) ** (k / g.ny));
  return [x === g.nx - 1 ? `${g.nx} ou plus` : String(x + 1), `${mass(y)} à ${mass(y + 1)}`];
}

function send(msg: WorkerIn): void { evo.worker?.postMessage(msg); }

function toggleLiveEvolution(): void {
  if (evo.running) {
    send({ type: 'pause' });
    evo.running = false;
    $('#evo-start').textContent = 'Reprendre';
  } else startLive(false);
}

function startLive(restart: boolean): void {
  if (!evo.worker) {
    evo.worker = new Worker(new URL('./evo-worker.ts', import.meta.url), { type: 'module' });
    evo.worker.onmessage = onWorker;
    restart = true;
  }
  if (restart) { clearEvo(); evo.userPicked = false; }
  send({ type: 'start', restart, seed: Math.floor(Math.random() * 1e6), grid: evo.recorded?.grid ?? app.core.grid });
  evo.running = true;
  $('#evo-start').textContent = 'Pause';
}

function clearEvo(): void {
  evo.cells = new Map(); evo.history = []; evo.selectedCell = null; evo.gridMap.selected = null;
  $('#evo-log').innerHTML = '';
}

function onWorker({ data }: MessageEvent<WorkerOut>): void {
  if (data.type === 'init') {
    clearEvo(); // un dernier envoi de l'évolution précédente a pu arriver entre-temps
    if (data.grid) evo.grid = data.grid;
    $('#evo-source').textContent = data.real ? 'en direct · moteur réel' : 'en direct · démo';
  } else if (data.type === 'update') {
    for (const c of data.cells) { evo.cells.set(c.cell, c); evo.gridMap.flash.set(c.cell, performance.now()); }
    if (!evo.grid.nx || evo.grid.auto) inferGrid();
    evo.history.push(data.stats);
    updateEvoStats(data.stats);
    for (const ev of data.events) logEvent(ev);
    // Suivre automatiquement le record tant que l'utilisateur n'a rien choisi.
    if (!evo.userPicked && data.stats.bestCell != null && data.stats.bestCell !== evo.selectedCell && performance.now() - evo.lastPick > 4000) selectCell(data.stats.bestCell, true);
    evo.dirty = true;
  } else if (data.type === 'genome' && data.genome) {
    showGenome(data.genome as Genome, data.fitness, data.cell);
  }
}

function inferGrid(): void {
  const max = Math.max(...evo.cells.keys());
  const n = Math.ceil(Math.sqrt(max + 1));
  evo.grid = { nx: n, ny: n, xLabel: '', yLabel: '', auto: true };
}

function updateEvoStats(s: Partial<HistoryPoint>): void {
  $('#kpi-evals').textContent = formatNumber(s.evaluations ?? 0);
  const total = (evo.grid.nx || 1) * (evo.grid.ny || 1);
  $('#kpi-filled').textContent = `${s.filled ?? evo.cells.size} / ${total}`;
  $('#kpi-best').textContent = (s.best ?? 0).toFixed(2);
  $('#kpi-rate').textContent = s.rate ? String(Math.round(s.rate)) : '—';
}

function logEvent(ev: EvoEvent): void {
  const g = evo.grid, li = document.createElement('li');
  const where = `niche (${ev.cell % g.nx}, ${Math.floor(ev.cell / g.nx)})`;
  li.className = ev.type;
  li.innerHTML = ev.type === 'record'
    ? `Nouveau record : <b>${ev.fitness.toFixed(3)}</b> dans la ${where} · éval. ${formatNumber(ev.evaluations)}`
    : `Nouvelle forme de vie dans la ${where} (${ev.fitness.toFixed(2)})`;
  const log = $('#evo-log');
  log.prepend(li);
  while (log.children.length > 60) log.lastElementChild?.remove();
}

function selectCell(cell: number, auto = false): void {
  evo.selectedCell = cell; evo.gridMap.selected = cell; evo.lastPick = performance.now();
  if (!auto) evo.userPicked = true;
  const c = evo.cells.get(cell);
  if (c?.genome) showGenome(c.genome, c.fitness, cell);
  else send({ type: 'genome', cell });
  evo.dirty = true;
}

function showGenome(genome: Genome, fitness: number | undefined, cell: number): void {
  if (!evo.view) return;
  const ArenaClass = genome.mock || !app.core.real ? mock.Arena : app.core.Arena;
  try {
    evo.arena = new ArenaClass({ mode: 'run', creatures: [{ id: `cell${cell}`, name: `Niche ${cell}`, genome }], seed: 1 });
  } catch (err) { console.error(err); return; }
  evo.view.setArena(evo.arena, { hues: [hashHue(`cell${cell}`)], names: [''] });
  const g = evo.grid;
  $('#evo-sel-name').textContent = `Niche (${cell % g.nx}, ${Math.floor(cell / g.nx)})`;
  $('#evo-sel-sub').textContent = `fitness ${fitness?.toFixed(3) ?? '?'} · ${evo.arena.agents[0]?.parts.length ?? 0} pièces`;
}

let evoDrawTimer = 0;
function evoFrame(dt: number): void {
  if (evo.arena && evo.view) {
    evo.acc += dt;
    let n = 0;
    while (evo.acc >= STEP && n < 6) { evo.arena.step(); evo.view.afterStep(); evo.acc -= STEP; n++; }
    if (evo.arena.time > 12) { evo.arena.reset(); evo.view.setArena(evo.arena, evo.view.meta); }
    evo.view.draw(dt, { finish: 0 });
    $('#evo-sel-speed').textContent = `${(evo.arena.agents[0]?.speed ?? 0).toFixed(2)} m/s`;
  }
  evoDrawTimer += dt;
  if (evo.dirty || evoDrawTimer > 0.1) { drawEvo(); evo.dirty = false; evoDrawTimer = 0; }
}

function drawEvo(): void {
  if (!evo.gridMap) return;
  evo.gridMap.nx = evo.grid.nx || 10; evo.gridMap.ny = evo.grid.ny || 10;
  evo.gridMap.cells = evo.cells;
  evo.gridMap.draw({ x: evo.grid.xLabel, y: evo.grid.yLabel });
  if (evo.history.length) {
    evo.chart.setSeries([
      { name: 'record', color: '#1f5fa8', data: evo.history.map(h => [h.evaluations, h.best]) },
      { name: 'moyenne', color: '#9a9690', data: evo.history.map(h => [h.evaluations, h.mean]), fill: true },
    ]);
  } else evo.chart.draw();
}

// ===================================================================== laboratoire
const lab: { charts: { reward: LineChart; speed: LineChart; sumo: LineChart } | null; league: LeagueFile | null } = { charts: null, league: null };

async function initLab(): Promise<void> {
  const sel = $<HTMLSelectElement>('#lab-creature');
  const trained = app.entries.filter(e => e.chaseSpeed != null || e.elo != null);
  sel.innerHTML = (trained.length ? trained : app.entries).map(e => `<option value="${esc(e.id)}">${esc(e.name)}</option>`).join('');
  sel.addEventListener('change', () => void drawLab());
  lab.charts = {
    reward: new LineChart($<HTMLCanvasElement>('#lab-reward'), { xLabel: 'pas' }),
    speed: new LineChart($<HTMLCanvasElement>('#lab-speed'), { xLabel: 'pas', yMin: 0 }),
    sumo: new LineChart($<HTMLCanvasElement>('#lab-sumo'), { xLabel: 'pas', yMin: 0, yMax: 1, format: (v: number) => `${Math.round(v * 100)} %` }),
  };
  lab.league = await loadLeague(app.index);
  if (app.tab === 'lab') void drawLab();
}

let labToken = 0;
async function drawLab(): Promise<void> {
  if (!lab.charts) return;
  const token = ++labToken;
  const entry = app.entries.find(e => e.id === $<HTMLSelectElement>('#lab-creature').value) ?? app.entries[0];
  if (!entry) return;
  const data = await loadTraining(entry, app.index);
  if (token !== labToken) return;
  const chase = data?.chase || [], sumo = data?.sumo || [];
  lab.charts.reward.setSeries([{ name: 'récompense', color: '#1f5fa8', data: chase.map(p => [p.steps, p.reward]), fill: true }]);
  lab.charts.speed.setSeries([{ name: 'vitesse (m/s)', color: '#2f7d4f', data: chase.map(p => [p.steps, p.speed]), fill: true }]);
  lab.charts.sumo.setSeries([{ name: 'victoires', color: '#c8441a', data: sumo.map(p => [p.steps, p.winRate]), fill: true }]);
  $('#lab-note').textContent = !data ? 'Pas encore de courbe d\'apprentissage pour cette créature.' : data.demo ? 'Courbes de démonstration : elles seront remplacées par data/training/ après l\'entraînement.' : '';

  const L = lab.league;
  if (!L) { $('#elo-list').innerHTML = '<li class="muted">Tournoi pas encore joué.</li>'; return; }
  const name = (id: string): string => app.entries.find(e => e.id === id)?.name ?? id;
  const order = L.ids.map((id, i) => ({ id, elo: L.elo[i] })).sort((a, b) => b.elo - a.elo);
  const lo = Math.min(...L.elo), hi = Math.max(...L.elo);
  $('#elo-list').innerHTML = order.map((o, r) => `<li><i class="bar" style="width:${20 + 80 * (o.elo - lo) / ((hi - lo) || 1)}%"></i>
    <span class="rank">${r + 1}</span><span>${esc(name(o.id))}</span><span class="mono">${Math.round(o.elo)}</span></li>`).join('')
    + (L.demo ? '<li class="note muted small">Données de démonstration</li>' : '');
  const names = L.ids.map(name);
  drawMatrix($<HTMLCanvasElement>('#league-matrix'), names, L.wins, (ij, e) => {
    const v = ij && ij[0] !== ij[1] ? L.wins[ij[0]]?.[ij[1]] : null;
    if (!ij || v == null) return hideTip();
    showTip(`<b>${esc(names[ij[0]])}</b> bat <b>${esc(names[ij[1]])}</b><br>dans ${Math.round(v * 100)} % des combats`, e);
  });
  $('#league-matrix').onmouseleave = hideTip;
}

window.addEventListener('resize', () => { if (app.tab === 'lab') void drawLab(); evo.dirty = true; });
main().catch((err: unknown) => { console.error(err); fatal(`Erreur au démarrage : ${(err as Error).message}`); });
