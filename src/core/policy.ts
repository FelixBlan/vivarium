// Réseau de neurones (perceptron tanh) exécuté par une créature. L'entraînement est dans
// src/train/ ; ici on ne fait que la passe avant, pour Node comme pour le navigateur.

import type { Creature } from './creature.ts';
import type { PolicyJSON } from './types.ts';

export function encodeFloats(array: ArrayLike<number>): string {
  const bytes = new Uint8Array(Float32Array.from(array).buffer);
  let s = '';
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s);
}

export function decodeFloats(text: string): Float32Array {
  const s = atob(text), bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export const countWeights = (sizes: number[]): number => sizes.slice(1).reduce((n, out, i) => n + out * (sizes[i] + 1), 0);

// Disposition des poids : pour chaque couche, matrice [sortie][entrée] puis biais.
export class Policy {
  readonly sizes: number[];
  readonly weights: Float32Array;
  readonly mean: Float32Array;
  readonly std: Float32Array;
  readonly activations: Float32Array[];

  constructor(sizes: number[], weights: Float32Array, mean: Float32Array, std: Float32Array) {
    this.sizes = sizes;
    this.weights = weights;
    this.mean = mean;
    this.std = std;
    this.activations = sizes.map((n) => new Float32Array(n));
  }

  static fromJSON(json: PolicyJSON): Policy {
    return new Policy(json.sizes, decodeFloats(json.weights), decodeFloats(json.mean), decodeFloats(json.std));
  }

  toJSON(): PolicyJSON {
    return {
      sizes: this.sizes, weights: encodeFloats(this.weights),
      mean: encodeFloats(this.mean), std: encodeFloats(this.std),
    };
  }

  decide(creature: Creature): Float32Array { return this.forward(creature.obs); }

  forward(obs: ArrayLike<number>): Float32Array {
    const { sizes, weights: w, activations } = this;
    const input = activations[0];
    for (let i = 0; i < input.length; i++) {
      const v = (obs[i] - this.mean[i]) / this.std[i];
      input[i] = v > 5 ? 5 : v < -5 ? -5 : v;
    }
    let k = 0;
    for (let l = 1; l < sizes.length; l++) {
      const x = activations[l - 1], y = activations[l], n = sizes[l - 1], last = l === sizes.length - 1;
      const bias = k + n * sizes[l];
      for (let j = 0; j < sizes[l]; j++) {
        let s = w[bias + j];
        for (let i = 0; i < n; i++) s += w[k++] * x[i];
        y[j] = last ? s : Math.tanh(s);
      }
      k = bias + sizes[l];
    }
    return activations[sizes.length - 1];
  }
}
