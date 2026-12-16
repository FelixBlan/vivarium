// Cerveau universel : un petit Transformer capable de piloter n'importe quel corps.
//
// Le perceptron de policy.ts a une taille d'entrée figée, donc un réseau par créature. Ici,
// chaque degré de liberté devient un « mot » : le réseau lit la phrase décrivant le corps et son
// état, les articulations échangent de l'information par attention, et chacune reçoit sa
// commande. Un seul jeu de poids sert à toutes les morphologies.
//
// Passe avant seulement, vérifiée contre la version PyTorch (python/vivarium/universal.py).

import type { Creature } from './creature.ts';
import { decodeFloats } from './policy.ts';
import type { TransformerJSON } from './types.ts';

export const GLOBAL_INPUTS = 24; // état du torse et tâche : début du vecteur d'observation
export const JOINT_INPUTS = 22;

// Description d'un degré de liberté : mesures en direct puis anatomie.
export function jointTokens(creature: Creature, out: Float32Array = new Float32Array(creature.dofs.length * JOINT_INPUTS)): Float32Array {
  const { world, phase } = creature;
  let k = 0;
  for (const joint of creature.joints) {
    const child = creature.parts[creature.partOf(joint.child)], parent = creature.parts[creature.partOf(joint.parent)];
    joint.dofs.forEach((d, index) => {
      const a = 2 * Math.PI * (phase + d.phase);
      out[k++] = d.angle; out[k++] = d.velocity * 0.1; out[k++] = d.target;
      out[k++] = Math.sin(a); out[k++] = Math.cos(a);
      out[k++] = world.contact[child.body]; out[k++] = world.contact[parent.body];
      out[k++] = d.amp; out[k++] = d.off; out[k++] = d.lo; out[k++] = d.hi; out[k++] = d.turn * 0.5;
      out[k++] = index; out[k++] = child.kind === 'torso' ? 1 : 0; out[k++] = child.depth * 0.5;
      out[k++] = child.radius * 10; out[k++] = child.half * 5; out[k++] = parent.radius * 10;
      out[k++] = joint.place[0]; out[k++] = joint.place[1] * 2; out[k++] = joint.place[2] * 2;
      out[k++] = Math.log(creature.mass / 60);
    });
  }
  return out;
}

export class TransformerPolicy {
  readonly activations: Float32Array[];
  private dim: number;
  private heads: number;
  private layers: number;
  private weights: Float32Array;
  private cursor = 0;
  private tokens: Float32Array | null = null;

  constructor(json: TransformerJSON) {
    this.dim = json.dim;
    this.heads = json.heads;
    this.layers = json.layers;
    this.weights = decodeFloats(json.weights);
    // Pour l'affichage : entrées globales, puis l'état du jeton global après chaque couche.
    this.activations = [new Float32Array(GLOBAL_INPUTS), ...Array.from({ length: this.layers }, () => new Float32Array(this.dim))];
  }

  decide(creature: Creature): Float32Array {
    const { dim, heads } = this, n = creature.dofs.length + 1;
    this.cursor = 0;
    const globals = this.activations[0];
    for (let i = 0; i < GLOBAL_INPUTS; i++) globals[i] = Math.max(-5, Math.min(5, creature.obs[i]));
    if (!this.tokens || this.tokens.length !== (n - 1) * JOINT_INPUTS) this.tokens = new Float32Array((n - 1) * JOINT_INPUTS);
    jointTokens(creature, this.tokens);

    // Plongement : une matrice pour le jeton global, une autre pour les articulations.
    const x = new Float32Array(n * dim);
    x.set(this.linear(globals, 1, GLOBAL_INPUTS, dim));
    x.set(this.linear(this.tokens, n - 1, JOINT_INPUTS, dim), dim);

    for (let l = 0; l < this.layers; l++) {
      const qkv = this.linear(this.norm(x, n), n, dim, 3 * dim), size = dim / heads, mixed = new Float32Array(n * dim);
      const score = new Float64Array(n);
      for (let h = 0; h < heads; h++) {
        for (let i = 0; i < n; i++) {
          let top = -Infinity, sum = 0;
          for (let j = 0; j < n; j++) {
            let s = 0;
            for (let c = 0; c < size; c++) s += qkv[i * 3 * dim + h * size + c] * qkv[j * 3 * dim + dim + h * size + c];
            score[j] = s / Math.sqrt(size);
            top = Math.max(top, score[j]);
          }
          for (let j = 0; j < n; j++) { score[j] = Math.exp(score[j] - top); sum += score[j]; }
          for (let j = 0; j < n; j++) {
            const a = score[j] / sum;
            for (let c = 0; c < size; c++) mixed[i * dim + h * size + c] += a * qkv[j * 3 * dim + 2 * dim + h * size + c];
          }
        }
      }
      const attended = this.linear(mixed, n, dim, dim);
      for (let i = 0; i < x.length; i++) x[i] += attended[i];
      const hidden = this.linear(this.norm(x, n), n, dim, 2 * dim);
      for (let i = 0; i < hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
      const out = this.linear(hidden, n, 2 * dim, dim);
      for (let i = 0; i < x.length; i++) x[i] += out[i];
      for (let c = 0; c < dim; c++) this.activations[l + 1][c] = Math.tanh(x[c]);
    }

    // Une commande par articulation, puis le tempo lu sur le jeton global.
    const y = this.linear(this.norm(x, n), n, dim, 1), action = new Float32Array(n);
    for (let i = 1; i < n; i++) action[i - 1] = y[i];
    action[n - 1] = y[0];
    return action;
  }

  // Poids [sortie][entrée] puis biais, lus à la suite dans le même ordre que côté PyTorch.
  private linear(x: Float32Array, rows: number, nin: number, nout: number): Float32Array {
    const w = this.weights, at = this.cursor, bias = at + nin * nout, y = new Float32Array(rows * nout);
    for (let r = 0; r < rows; r++) {
      for (let o = 0; o < nout; o++) {
        let s = w[bias + o];
        const row = at + o * nin;
        for (let i = 0; i < nin; i++) s += w[row + i] * x[r * nin + i];
        y[r * nout + o] = s;
      }
    }
    this.cursor = bias + nout;
    return y;
  }

  // Normalisation RMS avec gain appris.
  private norm(x: Float32Array, rows: number): Float32Array {
    const { dim } = this, gain = this.cursor, y = new Float32Array(x.length);
    for (let r = 0; r < rows; r++) {
      let s = 0;
      for (let i = 0; i < dim; i++) s += x[r * dim + i] ** 2;
      const k = 1 / Math.sqrt(s / dim + 1e-6);
      for (let i = 0; i < dim; i++) y[r * dim + i] = x[r * dim + i] * k * this.weights[gain + i];
    }
    this.cursor += dim;
    return y;
  }
}
