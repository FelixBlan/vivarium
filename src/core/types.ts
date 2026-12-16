// Types partagés entre le cœur, l'entraînement et l'affichage.

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

export interface Oscillator { amp: number; phase: number; off: number; turn: number }
export interface SpineGene { len: number; rad: number; joint: Oscillator[] }
export interface LinkGene { len: number; rad: number; pitch: number; splay: number; joint: Oscillator[] }
export interface LimbGene {
  seg: number; pos: number; azimuth: number; mirror: boolean; mirrorPhase: number; links: LinkGene[];
}
export interface Genome { freq: number; spine: SpineGene[]; limbs: LimbGene[] }

export interface PolicyJSON { sizes: number[]; weights: string; mean: string; std: string }
// Cerveau universel (Transformer), accepté partout où une politique l'est.
export interface TransformerJSON { kind: 'transformer'; dim: number; heads: number; layers: number; weights: string }
export type BrainJSON = PolicyJSON | TransformerJSON;
export type Mode = 'run' | 'chase' | 'sumo';
export interface CreatureJSON {
  id?: string;
  name?: string;
  genome: Genome;
  policies?: { [mode in Mode]?: BrainJSON | null };
}

export interface Part {
  body: number; radius: number; half: number; kind: 'torso' | 'limb'; limb: number; depth: number;
}
export interface Ball { body: number; radius: number }
export interface Evaluation { fitness: number; cell: number; speed?: number }
export interface Elite extends Evaluation { genome: Genome }
