// Commentateur : le serveur LLM rejoue le même match (moteur déterministe, même graine) et
// renvoie des répliques horodatées, affichées ici en sous-titres au fil du temps simulé.
// Sans serveur, un petit commentateur à règles prend le relais sur les faits mesurés en direct.

import { commentary, llmState } from './llm.ts';
import type { CommentaryLine } from './llm.ts';
import type { ArenaLike, CreatureJson, Mode } from './types.ts';

export class Commentator {
  el: HTMLElement;
  textEl: HTMLElement;
  sourceEl: HTMLElement;
  lines: CommentaryLine[] = [];
  next = 0;
  shownAt = -Infinity;
  token = 0;
  source: 'llm' | 'local' | 'loading' = 'local';
  enabled = true;
  style = 'sport';
  names: string[] = [];
  // Faits déjà commentés par le commentateur local.
  said = new Set<string>();
  typing: ReturnType<typeof setInterval> | undefined;

  constructor(root: HTMLElement) {
    this.el = root;
    this.textEl = root.querySelector('.sub-text')!;
    this.sourceEl = root.querySelector('.sub-source')!;
  }

  // Appelé à chaque nouvelle arène. `replayable` : vrai moteur et vraies créatures.
  async prepare(creatures: CreatureJson[], mode: Mode, seed: number, replayable: boolean): Promise<void> {
    const token = ++this.token;
    this.lines = []; this.next = 0; this.said.clear(); this.hide();
    this.names = creatures.map(c => c.name ?? 'Créature');
    if (!this.enabled) return;
    if (!replayable || !llmState.online) { this.source = 'local'; return; }
    this.source = 'loading';
    this.show('Le commentateur regarde le match…', 'IA', true);
    try {
      const res = await commentary(creatures, mode, seed, this.style);
      if (token !== this.token) return;
      this.lines = res.lines.slice().sort((a, b) => a.t - b.t);
      this.source = 'llm';
      this.hide();
    } catch {
      if (token === this.token) { this.source = 'local'; this.hide(); }
    }
  }

  update(arena: ArenaLike, mode: Mode): void {
    if (!this.enabled) return;
    const t = arena.time;
    if (this.source === 'llm') {
      while (this.next < this.lines.length && this.lines[this.next]!.t <= t) {
        this.show(this.lines[this.next]!.text, 'IA');
        this.next++;
      }
    } else if (this.source === 'local') {
      this.localRules(arena, mode);
    }
    if (this.source !== 'loading' && performance.now() - this.shownAt > 6500) this.hide();
  }

  private localRules(a: ArenaLike, mode: Mode): void {
    const say = (key: string, text: string) => { if (!this.said.has(key)) { this.said.add(key); this.show(text, 'règles'); } };
    const [n0 = 'A', n1 = 'B'] = this.names;
    if (a.time > 0.3) say('start', mode === 'sumo' ? `${n0} contre ${n1} : que le meilleur pousseur gagne !` : `Départ ! ${n0} s'élance.`);
    if (mode === 'sumo' && a.agents.length > 1) {
      a.agents.forEach((ag, i) => {
        const c = ag.com(), margin = a.ringRadius - Math.hypot(c.x, c.z);
        if (margin < 0.5 && a.winner === null) say(`edge${i}-${Math.floor(a.time / 4)}`, `${this.names[i]} est au bord du ring, plus que ${Math.max(0, margin).toFixed(1)} m !`);
      });
      if (a.time > 8.2) say('shrink', 'Le ring commence à rétrécir : il va falloir conclure.');
      if (a.winner !== null) say('end', a.winner === -1 ? 'Égalité, les deux sortent ensemble !' : `${this.names[a.winner]} remporte le combat !`);
    } else if (mode === 'run' && a.agents[0]) {
      const speed = a.agents[0].speed;
      if (a.time > 3) say('pace', `${n0} trouve son rythme : ${speed.toFixed(1)} m/s.`);
      if (a.time > 10) say('ten', `Dix secondes de course, ${n0} tient la cadence.`);
    }
  }

  show(text: string, source: string, pending = false): void {
    clearInterval(this.typing);
    this.shownAt = performance.now();
    this.sourceEl.textContent = source === 'IA' ? 'Commentaire (modèle de langage)' : 'Commentaire';
    this.el.classList.toggle('pending', pending);
    this.el.classList.remove('hidden');
    // Effet machine à écrire.
    let i = 0;
    this.textEl.textContent = '';
    this.typing = setInterval(() => {
      i += 2;
      this.textEl.textContent = text.slice(0, i);
      if (i >= text.length) clearInterval(this.typing);
    }, 16);
  }

  hide(): void { this.el.classList.add('hidden'); }
}
