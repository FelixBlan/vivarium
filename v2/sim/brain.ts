// Passe avant du cerveau, pour le navigateur. Le meme calcul que train/brain.py (voir test/).

import type { Walker } from './walker.ts';

export interface BrainJSON { dim: number; heads: number; layers: number; weights: Record<string, { shape: number[]; data: string }> }
interface Layer { w: Float32Array; b: Float32Array; nin: number; nout: number }
interface Block { norm1: Float32Array; qkv: Layer; out: Layer; norm2: Float32Array; up: Layer; down: Layer }

function floats(text: string): Float32Array {
  const s = atob(text), bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export class Brain {
  readonly dim: number;
  readonly heads: number;
  attention = new Float32Array(0); // moyenne sur les têtes de la derniere couche, [jeton][jeton]
  private embedGlobal: Layer;
  private embedJoint: Layer;
  private blocks: Block[] = [];
  private norm: Float32Array;
  private head: Layer;
  private tempo: Layer;

  constructor(json: BrainJSON) {
    this.dim = json.dim;
    this.heads = json.heads;
    const raw = (name: string) => floats(json.weights[name].data);
    const layer = (name: string): Layer => {
      const [nout, nin] = json.weights[`${name}.weight`].shape;
      return { w: raw(`${name}.weight`), b: raw(`${name}.bias`), nin, nout };
    };
    this.embedGlobal = layer('embed_global');
    this.embedJoint = layer('embed_joint');
    for (let l = 0; l < json.layers; l++) {
      const p = `blocks.${l}.`;
      this.blocks.push({ norm1: raw(`${p}norm1.gain`), qkv: layer(`${p}qkv`), out: layer(`${p}out`), norm2: raw(`${p}norm2.gain`), up: layer(`${p}up`), down: layer(`${p}down`) });
    }
    this.norm = raw('norm.gain');
    this.head = layer('head');
    this.tempo = layer('head_tempo');
  }

  // Commandes des articulations puis tempo, à passer telles quelles à walker.act().
  decide(walker: Walker): Float32Array {
    const { dim, heads } = this, n = walker.dofs.length + 1, size = dim / heads;
    const x = new Float32Array(n * dim);
    x.set(apply(this.embedGlobal, walker.globals, 1));
    x.set(apply(this.embedJoint, walker.tokens, n - 1), dim);
    if (this.attention.length !== n * n) this.attention = new Float32Array(n * n);
    const score = new Float64Array(n);
    for (const b of this.blocks) {
      const qkv = apply(b.qkv, normalize(x, b.norm1), n), mixed = new Float32Array(n * dim);
      this.attention.fill(0);
      for (let h = 0; h < heads; h++) {
        for (let i = 0; i < n; i++) {
          const q = i * 3 * dim + h * size;
          let top = -Infinity, sum = 0;
          for (let j = 0; j < n; j++) {
            const k = j * 3 * dim + dim + h * size;
            let s = 0;
            for (let c = 0; c < size; c++) s += qkv[q + c] * qkv[k + c];
            score[j] = s / Math.sqrt(size);
            if (score[j] > top) top = score[j];
          }
          for (let j = 0; j < n; j++) { score[j] = Math.exp(score[j] - top); sum += score[j]; }
          for (let j = 0; j < n; j++) {
            const a = score[j] / sum, v = j * 3 * dim + 2 * dim + h * size, o = i * dim + h * size;
            this.attention[i * n + j] += a / heads;
            for (let c = 0; c < size; c++) mixed[o + c] += a * qkv[v + c];
          }
        }
      }
      add(x, apply(b.out, mixed, n));
      const hidden = apply(b.up, normalize(x, b.norm2), n);
      for (let i = 0; i < hidden.length; i++) if (hidden[i] < 0) hidden[i] = 0;
      add(x, apply(b.down, hidden, n));
    }
    const y = normalize(x, this.norm), out = new Float32Array(n);
    out.set(apply(this.head, y.subarray(dim), n - 1));
    out[n - 1] = apply(this.tempo, y, 1)[0];
    return out;
  }
}

function add(x: Float32Array, y: Float32Array): void { for (let i = 0; i < x.length; i++) x[i] += y[i]; }

function apply({ w, b, nin, nout }: Layer, x: Float32Array, rows: number): Float32Array {
  const y = new Float32Array(rows * nout);
  for (let r = 0; r < rows; r++) {
    for (let o = 0; o < nout; o++) {
      let s = b[o];
      for (let i = 0, k = o * nin, m = r * nin; i < nin; i++) s += w[k + i] * x[m + i];
      y[r * nout + o] = s;
    }
  }
  return y;
}

function normalize(x: Float32Array, gain: Float32Array): Float32Array {
  const d = gain.length, y = new Float32Array(x.length);
  for (let r = 0; r < x.length; r += d) {
    let s = 0;
    for (let i = 0; i < d; i++) s += x[r + i] ** 2;
    const k = 1 / Math.sqrt(s / d + 1e-6);
    for (let i = 0; i < d; i++) y[r + i] = x[r + i] * k * gain[i];
  }
  return y;
}

