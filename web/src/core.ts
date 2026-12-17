// Chargement du cœur : le vrai moteur (src/core) s'il est présent, sinon la doublure.
// Même chose pour les données précalculées de data/ : sans elles, on génère des données
// de démonstration clairement signalées dans l'interface.

import * as mock from './mock-core.ts';
import type { ArenaClass, CreatureJson, EvolutionClass, EvolutionFile, Grid, IndexEntry, IndexFile, LeagueFile, TrainingFile, UniversalFile } from './types.ts';

export const status: { core: 'mock' | 'real'; data: 'demo' | 'real' } = { core: 'mock', data: 'demo' };

export interface Core { Arena: ArenaClass; Evolution: EvolutionClass; real: boolean; realEvolution: boolean; grid: Grid | null }

// Chemins du cœur dans le dépôt. Spécificateurs dynamiques : le visualiseur reste
// utilisable (avec la doublure) si le cœur est absent ou en cours de modification.
export const CORE_ARENA = '../../src/core/arena.ts';
export const CORE_EVOLUTION = '../../src/core/evolution.ts';

export async function loadCore(): Promise<Core> {
  try {
    const [arena, evolution] = await Promise.all([
      import(/* @vite-ignore */ CORE_ARENA) as Promise<{ Arena?: ArenaClass }>,
      (import(/* @vite-ignore */ CORE_EVOLUTION) as Promise<{ Evolution?: EvolutionClass; GRID?: Grid }>).catch(() => null),
    ]);
    if (!arena.Arena) throw new Error('Arena absente');
    status.core = 'real';
    return { Arena: arena.Arena, Evolution: evolution?.Evolution || mock.Evolution, real: true,
      realEvolution: !!evolution?.Evolution, grid: evolution?.GRID ?? null };
  } catch (err) {
    console.info('[core] moteur réel indisponible, doublure utilisée :', (err as Error).message);
    return { Arena: mock.Arena, Evolution: mock.Evolution, real: false, realEvolution: false, grid: null };
  }
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${path} : ${res.status}`);
  return res.json() as Promise<T>;
}

const DATA = '../data/';
const NAMES = ['Ondine', 'Brisecaille', 'Arpenteur', 'Voltige', 'Mantis', 'Taurus', 'Zéphyr', 'Grappin', 'Kraken', 'Sprinteur', 'Hélix', 'Basilic'];

function demoIndex(): IndexFile {
  const creatures = NAMES.map((name, i): IndexEntry => {
    const g = mock.mockGenome(i * 977 + 31);
    return {
      id: `demo${String(i + 1).padStart(2, '0')}`, name, file: null,
      limbs: g.pairs * 2, parts: 1 + g.pairs * 2 * g.segments + (g.head ? 1 : 0) + (g.tail ? 1 : 0),
      mass: Math.round((8 + g.torso * 30 + g.pairs * g.segments * 3) * 10) / 10,
      runSpeed: Math.round((0.6 + g.stride * g.freq * 0.9) * 100) / 100,
      chaseSpeed: i % 4 === 3 ? null : Math.round((0.7 + g.stride * g.freq) * 100) / 100,
      elo: i % 5 === 4 ? null : Math.round(1000 + (g.torso * 300) + g.pairs * 40 - i * 7),
      genome: { ...g },
    };
  });
  return { creatures, demo: true };
}

export async function loadIndex(): Promise<IndexFile> {
  try {
    const index = await getJson<IndexFile>(DATA + 'index.json');
    if (!index.creatures?.length) throw new Error('index vide');
    status.data = 'real';
    return index;
  } catch {
    status.data = 'demo';
    return demoIndex();
  }
}

export async function loadCreature(entry: IndexEntry): Promise<CreatureJson> {
  if (entry.creature) return entry.creature;
  if (entry.genome && !entry.file) return { id: entry.id, name: entry.name, genome: entry.genome, policies: { chase: {}, sumo: {} } };
  return getJson<CreatureJson>(DATA + entry.file);
}

export async function loadEvolution(): Promise<EvolutionFile | null> {
  try { return await getJson<EvolutionFile>(DATA + 'evolution.json'); } catch { return null; }
}

export async function loadUniversal(): Promise<UniversalFile | null> {
  try { return await getJson<UniversalFile>(DATA + 'universal.json'); } catch { return null; }
}

export async function loadTraining(entry: IndexEntry, index: IndexFile): Promise<TrainingFile | null> {
  try { return await getJson<TrainingFile>(`${DATA}training/${entry.id}.json`); } catch {
    if (!index.demo) return null;
    // Courbes de démonstration plausibles.
    let seed = entry.id.length * 31 + entry.name.length;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const chase: TrainingFile['chase'] = [], sumo: TrainingFile['sumo'] = [];
    for (let k = 0; k <= 60; k++) {
      const steps = k * 50_000, p = 1 - Math.exp(-k / 18);
      chase.push({ steps, reward: -40 + 260 * p + (rnd() - 0.5) * 25, speed: (entry.chaseSpeed || 2) * p + (rnd() - 0.5) * 0.15 });
      sumo.push({ steps, winRate: Math.min(1, 0.1 + 0.75 * (1 - Math.exp(-k / 25)) + (rnd() - 0.5) * 0.08) });
    }
    return { chase, sumo, demo: true };
  }
}

export async function loadLeague(index: IndexFile): Promise<LeagueFile | null> {
  try { return await getJson<LeagueFile>(DATA + 'league.json'); } catch {
    if (!index.demo) return null;
    const ranked = index.creatures.filter(c => c.elo != null);
    const ids = ranked.map(c => c.id), elo = ranked.map(c => c.elo as number);
    const wins = elo.map((a, i) => elo.map((b, j) => i === j ? null : 1 / (1 + 10 ** ((b - a) / 400))));
    return { ids, elo, wins, demo: true };
  }
}
