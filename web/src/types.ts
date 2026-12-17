// Types du contrat entre le cœur et l'affichage (docs/INTERFACE.md).
// Le visualiseur ne dépend que de ces formes : vrai moteur et doublure s'y conforment.

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export type Mode = 'run' | 'chase' | 'sumo';

export interface Part {
  body: number;
  radius: number;
  half: number;
  kind: 'torso' | 'limb';
  limb: number;
  depth: number;
}

export interface Agent {
  parts: Part[];
  com(): { x: number; y: number; z: number };
  speed: number;
  effort: ArrayLike<number>;
  activations: ArrayLike<number>[];
}

export interface Ball { body: number; radius: number }

export interface World {
  pos: Float64Array;
  quat: Float64Array;
  contact: Uint8Array;
}

export interface CreatureJson {
  id?: string;
  name?: string;
  genome: Genome;
  policies?: { chase?: unknown; sumo?: unknown } | null;
}

// Le génome est opaque pour l'affichage ; la doublure ajoute `mock: true` aux siens.
export type Genome = { mock?: boolean } & Record<string, unknown>;

export interface ArenaOptions { mode: Mode; creatures: CreatureJson[]; seed?: number }

export interface ArenaLike {
  time: number;
  target: { x: number; z: number };
  ringRadius: number;
  winner: number | null;
  agents: Agent[];
  balls: Ball[];
  world: World;
  step(): void;
  reset(): void;
  setTarget(x: number, z: number): void;
  push(i: number, velocity: Vec3): void;
  throwBall(pos: Vec3, velocity: Vec3, radius?: number, mass?: number): Ball;
}

export type ArenaClass = new (options: ArenaOptions) => ArenaLike;

export interface ArchiveEntry { genome: Genome; fitness: number; cell: number }
export interface Grid { nx: number; ny: number; xLabel: string; yLabel: string; minMass?: number; maxMass?: number; auto?: boolean }

export interface EvolutionLike {
  step(): ArchiveEntry & { accepted: boolean };
  archive: Map<number, ArchiveEntry>;
  evaluations: number;
  best(): ArchiveEntry | null;
  grid?: Grid;
}

export type EvolutionClass = new (options: { seed?: number }) => EvolutionLike;

// ------------------------------------------------------------------ fichiers data/
export interface IndexEntry {
  id: string;
  name: string;
  file: string | null;
  limbs: number;
  parts: number;
  mass: number;
  runSpeed: number | null;
  chaseSpeed: number | null;
  elo: number | null;
  genome?: Genome; // créatures de démonstration seulement
  creature?: CreatureJson; // créatures dessinées par le LLM, déjà chargées
  source?: 'llm';
}

export interface IndexFile { creatures: IndexEntry[]; demo?: boolean }

export interface HistoryPoint { evaluations: number; best: number; mean: number; filled: number; rate?: number; bestCell?: number | null }

export interface EvolutionFile {
  grid: Grid;
  history: HistoryPoint[];
  cells: (ArchiveEntry & { x: number; y: number })[];
}

export interface TrainingFile {
  chase: { steps: number; reward: number; speed: number }[];
  sumo: { steps: number; winRate: number }[];
  demo?: boolean;
}

export interface UniversalFile {
  policy: unknown;
  known: { id: string; evolvedSpeed: number; expertSpeed: number; universalSpeed: number; universalFalls: number }[];
}

export interface LeagueFile { ids: string[]; elo: number[]; wins: (number | null)[][]; demo?: boolean }
