// Atelier : créatures dessinées par un LLM à partir d'une phrase, et Eureka, où le LLM
// écrit lui-même les fonctions de récompense, les voit échouer et les corrige.

import { LineChart } from './charts.ts';
import { checkHealth, design, getJob, highlightJs, listDesigned, llmState, LLM_URL, startEureka } from './llm.ts';
import type { DesignedCreature, EurekaReport } from './llm.ts';
import type { CreatureJson, Mode } from './types.ts';

export interface StudioHost {
  addDesigned(c: DesignedCreature, spawn: boolean): void;
  spawn(c: CreatureJson, mode: Mode): void;
  creatures(): { id: string; name: string; load(): Promise<CreatureJson> }[];
  toast(msg: string): void;
}

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => document.querySelector<T>(s)!;
const esc = (s: unknown): string => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

export const DESIGN_IDEAS = [
  'une araignée rapide à huit pattes',
  'un scarabée trapu qui pousse fort',
  'un serpent qui ondule',
  'une gazelle élancée',
  'un crabe qui marche de côté',
  'un tank à six roues… enfin, pattes',
];
const EUREKA_IDEAS: [string, Mode][] = [
  ['sauter le plus haut possible', 'run'],
  ['pivoter sur place comme une toupie', 'run'],
  ['avancer à reculons', 'run'],
  ["pousser l'adversaire hors du ring", 'sumo'],
];
const DESIGN_STEPS = ['Le modèle imagine un plan de corps…', 'Vérification de la structure…', 'Auto-réparation des erreurs…', 'Test de stabilité dans le moteur physique…', 'Réglage de la démarche par évolution…'];

let host: StudioHost;
let designed: DesignedCreature[] = [];
let chart: LineChart;
let report: EurekaReport | null = null;
let reportId = '';
let codeTab: 'best' | 'metric' | 'baseline' = 'best';

export async function initStudio(h: StudioHost): Promise<void> {
  host = h;
  chart = new LineChart($<HTMLCanvasElement>('#eureka-chart'), { xLabel: 'itération', format: v => v.toFixed(2) });

  // Idées cliquables.
  for (const box of [$('#genesis-ideas'), $('#studio-ideas')]) {
    box.innerHTML = DESIGN_IDEAS.slice(0, box.id === 'genesis-ideas' ? 3 : 6).map(t => `<button type="button" class="idea">${esc(t)}</button>`).join('');
  }
  document.querySelectorAll<HTMLButtonElement>('#genesis-ideas .idea').forEach(b => b.addEventListener('click', () => { $<HTMLInputElement>('#genesis-input').value = b.textContent!; }));
  document.querySelectorAll<HTMLButtonElement>('#studio-ideas .idea').forEach(b => b.addEventListener('click', () => { $<HTMLTextAreaElement>('#studio-prompt').value = b.textContent!; }));
  $('#eureka-ideas').innerHTML = EUREKA_IDEAS.map(([t, m]) => `<button type="button" class="idea" data-mode="${m}">${esc(t)}</button>`).join('');
  document.querySelectorAll<HTMLButtonElement>('#eureka-ideas .idea').forEach(b => b.addEventListener('click', () => {
    $<HTMLInputElement>('#eureka-objective').value = b.textContent!;
    $<HTMLSelectElement>('#eureka-mode').value = b.dataset.mode!;
  }));

  $('#genesis').addEventListener('submit', e => { e.preventDefault(); void runDesign($<HTMLInputElement>('#genesis-input').value, 'genesis'); });
  $('#studio-form').addEventListener('submit', e => { e.preventDefault(); void runDesign($<HTMLTextAreaElement>('#studio-prompt').value, 'studio'); });
  $('#eureka-form').addEventListener('submit', e => { e.preventDefault(); void runEureka(); });
  $('#llm-retry').addEventListener('click', () => void refresh(true));
  document.querySelectorAll<HTMLButtonElement>('#code-tabs button').forEach(b => b.addEventListener('click', () => { codeTab = b.dataset.code as typeof codeTab; renderCode(); }));
  $('#eureka-spawn').addEventListener('click', () => {
    if (report?.creature) host.spawn({ id: reportId, ...report.creature }, report.mode);
  });
  $('#llm-url').textContent = LLM_URL;
  await refresh(false);
  setInterval(() => void refresh(false), 15_000);
}

export function refreshCreatureSelect(): void {
  const sel = $<HTMLSelectElement>('#eureka-creature');
  const keep = sel.value;
  sel.innerHTML = '<option value="">Créature par défaut du serveur</option>' +
    host.creatures().map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('');
  sel.value = keep;
}

async function refresh(manual: boolean): Promise<void> {
  const wasOnline = llmState.online;
  await checkHealth();
  const h = llmState.health;
  const chip = $('#chip-llm');
  chip.textContent = llmState.online ? (h?.provider === 'mock' ? 'modèle de langage simulé' : `modèle : ${h?.model}`) : 'modèle de langage arrêté';
  chip.className = `chip ${llmState.online ? (h?.provider === 'mock' ? 'demo' : 'ok') : 'off'}`;
  chip.title = llmState.online ? `${h?.provider} · ${h?.stats.calls ?? 0} appels · ${(h?.stats.prompt_tokens ?? 0) + (h?.stats.completion_tokens ?? 0)} jetons` : `Aucune réponse de ${LLM_URL}`;
  document.body.classList.toggle('llm-offline', !llmState.online);
  if (llmState.online && (!wasOnline || manual)) {
    try {
      designed = await listDesigned();
      designed.forEach(c => host.addDesigned(c, false));
      renderGallery();
    } catch { /* la galerie restera vide */ }
  }
  refreshCreatureSelect();
  if (manual) host.toast(llmState.online ? 'Modèle de langage connecté' : 'Toujours pas de réponse du serveur');
}

// ------------------------------------------------------------------ création par la parole
let designBusy = false;
async function runDesign(prompt: string, from: 'genesis' | 'studio'): Promise<void> {
  prompt = prompt.trim();
  if (!prompt || designBusy) return;
  if (!llmState.online) { host.toast('Serveur arrêté : lancez « npm run llm »'); return; }
  designBusy = true;
  const status = $(from === 'genesis' ? '#genesis-status' : '#studio-status');
  const forms = [$('#genesis'), $('#studio-form')];
  forms.forEach(f => f.classList.add('busy'));
  let step = 0;
  status.textContent = DESIGN_STEPS[0]!;
  status.classList.remove('hidden', 'error');
  const timer = setInterval(() => { step = Math.min(step + 1, DESIGN_STEPS.length - 1); status.textContent = DESIGN_STEPS[step]!; }, 2200);
  try {
    const c = await design(prompt);
    designed = [c, ...designed.filter(d => d.id !== c.id)];
    host.addDesigned(c, true);
    renderGallery();
    refreshCreatureSelect();
    const s = c.stats;
    status.innerHTML = `<b>${esc(c.name)}</b> est née : ${s ? `${s.limbs} membres, ${s.mass} kg, ${s.runSpeed.toFixed(2)} m/s` : ''}${s?.repairs ? ` · ${s.repairs} réparation(s) par le modèle` : ''}`;
    setTimeout(() => status.classList.add('hidden'), 7000);
  } catch (err) {
    status.textContent = `Échec : ${(err as Error).message}`;
    status.classList.add('error');
  } finally {
    clearInterval(timer);
    forms.forEach(f => f.classList.remove('busy'));
    designBusy = false;
  }
}

function renderGallery(): void {
  const box = $('#gallery');
  if (!designed.length) {
    box.innerHTML = '<p class="muted small">Aucune créature pour l\'instant : décrivez-en une !</p>';
    return;
  }
  box.innerHTML = designed.map(c => {
    const s = c.stats;
    return `<div class="gcard" data-id="${esc(c.id)}">
      <div class="gname">${esc(c.name)}</div>
      <div class="gprompt">« ${esc(c.prompt ?? c.description ?? '')} »</div>
      <div class="tags">${s ? `<span class="tag">${s.limbs} membres</span><span class="tag">${s.mass} kg</span><span class="tag">${s.runSpeed.toFixed(2)} m/s</span>` : ''}
        ${s?.repairs ? `<span class="tag">${s.repairs} réparation(s)</span>` : ''}${c.model ? `<span class="tag">${esc(c.model)}</span>` : ''}</div>
      <div class="gactions"><button class="btn small" data-act="run">Course</button><button class="btn small" data-act="sumo">Sumo</button></div>
    </div>`;
  }).join('');
  box.querySelectorAll<HTMLElement>('.gcard').forEach(card => card.querySelectorAll<HTMLButtonElement>('button').forEach(b => b.addEventListener('click', () => {
    const c = designed.find(d => d.id === card.dataset.id);
    if (c) host.spawn(c, b.dataset.act as Mode);
  })));
}

// ------------------------------------------------------------------ Eureka
let eurekaBusy = false;
async function runEureka(): Promise<void> {
  if (eurekaBusy) return;
  const objective = $<HTMLInputElement>('#eureka-objective').value.trim();
  if (!objective) return;
  if (!llmState.online) { host.toast('Serveur arrêté : lancez « npm run llm »'); return; }
  eurekaBusy = true;
  const btn = $<HTMLButtonElement>('#eureka-go');
  btn.disabled = true; btn.textContent = 'En cours…';
  const log = $('#eureka-log');
  log.textContent = '';
  $('#eureka-result').classList.add('hidden');
  try {
    const mode = $<HTMLSelectElement>('#eureka-mode').value as Mode;
    const pick = host.creatures().find(c => c.id === $<HTMLSelectElement>('#eureka-creature').value);
    const creature = pick ? await pick.load() : undefined;
    const job = await startEureka({ objective, creature, mode, iterations: Number($<HTMLSelectElement>('#eureka-iters').value), samples: 2, evaluations: 120 });
    for (;;) {
      await new Promise(r => setTimeout(r, 800));
      const j = await getJob(job);
      log.textContent = j.log.join('\n');
      log.scrollTop = log.scrollHeight;
      if (j.status === 'failed') throw new Error(j.error ?? 'échec');
      if (j.status === 'done' && j.result) { showReport(j.result); break; }
    }
  } catch (err) {
    log.textContent += `\n✗ ${(err as Error).message}`;
  } finally {
    eurekaBusy = false;
    btn.disabled = false; btn.textContent = 'Lancer';
  }
}

function showReport(r: EurekaReport): void {
  report = r;
  reportId = `eureka-${Date.now()}`;
  $('#eureka-result').classList.remove('hidden');
  const best = r.best?.score ?? null, base = r.baseline.score;
  $('#eureka-best').textContent = best == null ? '—' : best.toFixed(3);
  $('#eureka-base').textContent = base == null ? '—' : base.toFixed(3);
  const gain = best == null || base == null ? null : best - base;
  const g = $('#eureka-gain');
  g.textContent = gain == null ? '—' : `${gain >= 0 ? '+' : ''}${gain.toFixed(3)}`;
  g.className = `mono ${gain != null && gain >= 0 ? 'good' : 'bad'}`;
  $('#eureka-expl').textContent = r.best?.explanation ?? '';
  const its = r.iterations;
  const xs = [0, ...its.map(i => i.iteration)];
  chart.setSeries([
    { name: 'modèle', color: '#1f5fa8', data: [...(base == null ? [] : [[0, base] as [number, number]]), ...its.flatMap(i => { const v = i.best ?? base; return v == null ? [] : [[i.iteration, v] as [number, number]]; })], fill: true },
    { name: 'essais', color: '#8fa3bf', data: its.flatMap(i => i.scores.filter((s): s is number => s != null).map(s => [i.iteration, s] as [number, number])), points: true },
    { name: 'à la main', color: '#c8441a', data: base == null ? [] : [[xs[0]!, base], [xs[xs.length - 1]!, base]], dash: [6, 5] },
  ]);
  const comps = r.best?.components ?? {};
  const max = Math.max(1e-9, ...Object.values(comps).map(Math.abs));
  $('#eureka-comps').innerHTML = Object.entries(comps).map(([k, v]) => `<div class="comp"><span>${esc(k)}</span><i style="width:${Math.abs(v) / max * 100}%" class="${v < 0 ? 'neg' : ''}"></i><b class="mono">${v.toFixed(2)}</b></div>`).join('');
  $<HTMLButtonElement>('#eureka-spawn').disabled = !r.creature;
  renderCode();
}

function renderCode(): void {
  document.querySelectorAll<HTMLButtonElement>('#code-tabs button').forEach(b => b.classList.toggle('active', b.dataset.code === codeTab));
  if (!report) return;
  const code = codeTab === 'best' ? report.best?.code ?? '// aucune récompense valide' : codeTab === 'metric' ? report.metric : report.baseline.code;
  $('#eureka-code').innerHTML = highlightJs(code);
}
