// Client de l'API du modèle de langage (llm/server.py, lancé par `npm run llm`).
// Toutes les fonctions échouent proprement : l'interface reste utilisable sans le serveur.

import type { CreatureJson, Genome, Mode } from './types.ts';

const params = new URLSearchParams(location.search);
export const LLM_URL = (params.get('llm') || localStorage.getItem('vivarium.llm') || 'http://127.0.0.1:8765').replace(/\/$/, '');

export interface Health { provider: string; model: string; stats: { calls: number; cached: number; prompt_tokens: number; completion_tokens: number; seconds: number } }

export interface DesignedCreature extends CreatureJson {
  id: string;
  name: string;
  description?: string;
  prompt?: string;
  task?: { mode: Mode; objective: string };
  plan?: Record<string, unknown>;
  genome: Genome;
  stats?: { mass: number; parts: number; limbs: number; runSpeedBefore?: number; runSpeed: number; repairs: number; warnings: string[] };
  model?: string;
}


export interface EurekaCandidate { label: string; score: number | null; error: string | null; code: string; components?: Record<string, number> }
export interface EurekaReport {
  objective: string;
  mode: Mode;
  model: string;
  settings: { iterations: number; samples: number; evaluations: number };
  metric: string;
  baseline: { code: string; score: number | null; metrics: Record<string, number | boolean> };
  iterations: { iteration: number; scores: (number | null)[]; best: number | null }[];
  best: { label: string; code: string; explanation?: string; score: number | null; metrics: Record<string, number | boolean>; components: Record<string, number> } | null;
  creature: { name: string; genome: Genome; policies: Record<string, unknown> } | null;
  candidates: EurekaCandidate[];
  seconds: number;
}
export interface Job { id: string; status: 'running' | 'done' | 'failed'; log: string[]; result: EurekaReport | null; error: string | null }

export const llmState: { online: boolean; health: Health | null } = { online: false, health: null };

// Python écrit NaN et Infinity tels quels, ce que JSON interdit : on les lit comme null.
function parseJson(text: string): unknown {
  try {
    return JSON.parse(text.replace(/"(?:[^"\\]|\\.)*"|-?Infinity|NaN/g, m => (m[0] === '"' ? m : 'null')));
  } catch { return null; }
}

async function call<T>(path: string, body?: unknown, timeoutMs = 120_000): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(LLM_URL + path, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: ctrl.signal,
    });
    const data = parseJson(await res.text()) as (T & { error?: string }) | null;
    if (!res.ok) throw new Error(data?.error || `erreur ${res.status}`);
    if (data === null) throw new Error('réponse illisible du serveur');
    return data;
  } catch (err) {
    if ((err as Error).name === 'AbortError') throw new Error('le modèle met trop de temps à répondre');
    if (err instanceof TypeError) { llmState.online = false; throw new Error('serveur du modèle de langage injoignable (lancez « npm run llm »)'); }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkHealth(): Promise<boolean> {
  try {
    llmState.health = await call<Health>('/api/health', undefined, 2500);
    llmState.online = true;
  } catch {
    llmState.online = false; llmState.health = null;
  }
  return llmState.online;
}

export const listDesigned = () => call<{ creatures: DesignedCreature[] }>('/api/creatures', undefined, 5000).then(r => r.creatures);
export const design = (prompt: string) => call<DesignedCreature>('/api/design', { prompt, tune: 100 }, 240_000);
export const startEureka = (body: { objective: string; creature?: CreatureJson; mode: Mode; iterations: number; samples: number; evaluations: number }) =>
  call<{ job: string }>('/api/eureka', body, 20_000).then(r => r.job);
export const getJob = (id: string) => call<Job>(`/api/jobs/${encodeURIComponent(id)}`, undefined, 10_000);

// Coloration syntaxique minimale pour le code JavaScript des récompenses.
export function highlightJs(code: string): string {
  const esc = code.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]!));
  return esc.replace(
    /(\/\/[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`[^`]*`)|\b(function|return|const|let|var|if|else|for|while|of|in|new|true|false|null|undefined|Math)\b|\b(\d+(?:\.\d+)?)\b/g,
    (_m, comment: string | undefined, str: string | undefined, kw: string | undefined, num: string | undefined) =>
      comment ? `<span class="tok-c">${comment}</span>` : str ? `<span class="tok-s">${str}</span>`
        : kw ? `<span class="tok-k">${kw}</span>` : `<span class="tok-n">${num}</span>`);
}
