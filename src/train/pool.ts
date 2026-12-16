// Petit groupe de threads : `run(i, message)` envoie une tâche au thread i et attend sa réponse.

import os from 'node:os';
import { Worker } from 'node:worker_threads';

interface Slot { worker: Worker; resolve: (value: unknown) => void; reject: ((e: Error) => void) | null }

export const defaultWorkers = Math.max(1, os.cpus().length - 2);

export class Pool {
  readonly workers: Slot[];

  constructor(file: string, count = defaultWorkers) {
    this.workers = Array.from({ length: count }, () => {
      const worker = new Worker(new URL(file, import.meta.url));
      const slot: Slot = { worker, resolve: () => {}, reject: null };
      worker.on('message', (m) => slot.resolve(m));
      worker.on('error', (e: Error) => { if (slot.reject) slot.reject(e); else throw e; });
      return slot;
    });
  }

  run<T>(i: number, message: unknown): Promise<T> {
    const slot = this.workers[i];
    return new Promise((resolve, reject) => {
      slot.resolve = resolve as (value: unknown) => void;
      slot.reject = reject;
      slot.worker.postMessage(message);
    });
  }

  close(): Promise<number[]> { return Promise.all(this.workers.map((s) => s.worker.terminate())); }
}
