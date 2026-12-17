// Vue 3D d'une arène : transforme l'état du cœur (world.pos / world.quat / parts) en
// instances de capsules, gère la caméra (suivi, libre, cinématique), les traces au sol,
// la poussière soulevée par les appuis et la sélection à la souris.

import { Renderer, FLOATS_PER_INSTANCE } from './renderer.ts';
import { add, clamp, hsl, lerp, raySegment, quatRotate, scale } from './math.ts';
import type { ArenaLike, Mode, Part, Vec3 } from './types.ts';

export type CameraMode = 'follow' | 'free' | 'cinematic';
export interface Camera { yaw: number; pitch: number; dist: number; target: Vec3; mode: CameraMode; fov: number }
export interface SceneMeta { hues: number[]; names: string[] }
export interface Hit { agent: number; part: Part; s: number; point: Vec3 }
interface Particle { p: Vec3; v: Vec3; life: number; r: number }
interface Drag { x: number; y: number; moved: number; button: number; shift: boolean }
export interface DrawExtra { ring?: number; targetMarker?: { x: number; z: number } | null; finish?: number; lane?: boolean; trails?: boolean }

const MAX_PARTICLES = 220;

export class SceneView {
  canvas: HTMLCanvasElement;
  renderer: Renderer;
  onClick?: (e: PointerEvent, view: SceneView) => void;
  onHoverAgent?: (agent: number) => void;
  onCameraMode?: (mode: CameraMode) => void;
  arena: ArenaLike | null;
  meta: SceneMeta;
  cam: Camera;
  focusAgent: number;
  followAll = false;
  mode: Mode = 'run';
  instances: Float32Array;
  trails: [number, number][][];
  particles: Particle[];
  prevContact: Uint8Array | null;
  time: number;
  highlight: number;

  constructor(canvas: HTMLCanvasElement, { onClick, onHoverAgent }: { onClick?: (e: PointerEvent, view: SceneView) => void; onHoverAgent?: (agent: number) => void } = {}) {
    this.canvas = canvas;
    this.renderer = new Renderer(canvas);
    this.onClick = onClick;
    this.onHoverAgent = onHoverAgent;
    this.arena = null;
    this.meta = { hues: [], names: [] };
    this.cam = { yaw: -0.9, pitch: 0.38, dist: 6.5, target: [0, 0.5, 0], mode: 'follow', fov: 0.85 };
    this.focusAgent = 0;
    this.instances = new Float32Array(FLOATS_PER_INSTANCE * 256);
    this.trails = [];
    this.particles = [];
    this.prevContact = null;
    this.time = 0;
    this.highlight = -1;
    this.bindInput();
  }

  setArena(arena: ArenaLike, meta: SceneMeta): void {
    this.arena = arena;
    this.meta = meta;
    this.trails = arena.agents.map(() => []);
    this.particles = [];
    this.prevContact = null;
    this.focusAgent = Math.min(this.focusAgent, arena.agents.length - 1);
    const c = this.focusPoint();
    this.cam.target = [c[0], c[1], c[2]];
  }

  // ------------------------------------------------------------------ entrées
  bindInput() {
    const el = this.canvas;
    let drag: Drag | null = null;
    el.addEventListener('contextmenu', e => e.preventDefault());
    el.addEventListener('pointerdown', e => {
      drag = { x: e.clientX, y: e.clientY, moved: 0, button: e.button, shift: e.shiftKey };
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener('pointermove', e => {
      if (!drag) { this.hover(e); return; }
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.moved += Math.abs(dx) + Math.abs(dy);
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.moved < 4) return;
      if (drag.button === 2 || drag.shift) {
        // Translation dans le plan du sol : la caméra passe en mode libre.
        this.cam.mode = 'free';
        const s = this.cam.dist * 0.0022, cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
        this.cam.target[0] -= (dx * cy + dy * sy) * s;
        this.cam.target[2] -= (-dx * sy + dy * cy) * s;
        this.onCameraMode?.('free');
      } else {
        this.cam.yaw -= dx * 0.006;
        this.cam.pitch = clamp(this.cam.pitch + dy * 0.005, 0.05, 1.45);
      }
    });
    el.addEventListener('pointerup', e => {
      if (drag && drag.moved < 5 && drag.button === 0) this.onClick?.(e, this);
      drag = null;
    });
    el.addEventListener('pointercancel', () => { drag = null; });
    el.addEventListener('wheel', e => {
      e.preventDefault();
      this.cam.dist = clamp(this.cam.dist * Math.exp(e.deltaY * 0.0012), 1.5, 60);
    }, { passive: false });
  }

  hover(e: PointerEvent): void {
    if (!this.arena) return;
    const hit = this.pick(e.clientX, e.clientY);
    const idx = hit ? hit.agent : -1;
    if (idx !== this.highlight) { this.highlight = idx; this.onHoverAgent?.(idx); }
    this.canvas.style.cursor = idx >= 0 ? 'pointer' : '';
  }

  // Capsule la plus proche sous le pointeur.
  pick(px: number, py: number): Hit | null {
    if (!this.renderer.invViewProj || !this.arena) return null;
    const { origin, dir } = this.renderer.ray(px, py);
    const { pos, quat } = this.arena.world;
    let best: Hit | null = null;
    this.arena.agents.forEach((agent, a) => agent.parts.forEach(part => {
      const i = part.body, c = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
      const axis = quatRotate([quat[i * 4], quat[i * 4 + 1], quat[i * 4 + 2], quat[i * 4 + 3]], [0, part.half, 0]);
      const hit = raySegment(origin, dir, add(c, scale(axis, -1)), add(c, axis));
      if (hit.dist < part.radius * 1.3 && (!best || hit.s < (best as Hit).s)) best = { agent: a, part, s: hit.s, point: add(origin, scale(dir, hit.s)) };
    }));
    return best;
  }

  groundPoint(px: number, py: number): Vec3 | null {
    if (!this.renderer.invViewProj) return null;
    const { origin, dir } = this.renderer.ray(px, py);
    if (dir[1] >= -1e-4) return null;
    const t = -origin[1] / dir[1];
    return add(origin, scale(dir, t));
  }

  // ------------------------------------------------------------------ caméra
  focusPoint(): Vec3 {
    const a = this.arena;
    if (!a || !a.agents.length) return [0, 0.5, 0];
    // Au sumo, le ring reste au centre de l'image : on voit qui pousse qui.
    if (this.mode === 'sumo') return [0, 0.4, 0];
    if (a.agents.length > 1 && (this.followAll)) {
      let x = 0, y = 0, z = 0;
      for (const ag of a.agents) { const c = ag.com(); x += c.x; y += c.y; z += c.z; }
      const n = a.agents.length;
      return [x / n, y / n, z / n];
    }
    const c = a.agents[Math.min(this.focusAgent, a.agents.length - 1)].com();
    return [c.x, c.y, c.z];
  }

  updateCamera(dt: number): Vec3 {
    const cam = this.cam;
    if (cam.mode !== 'free') {
      const f = this.focusPoint();
      const k = 1 - Math.exp(-dt * 4);
      cam.target = cam.target.map((v, i) => lerp(v, f[i]! * (i === 1 ? 0.6 : 1) + (i === 1 ? 0.2 : 0), k)) as Vec3;
    }
    if (cam.mode === 'cinematic') {
      cam.yaw += dt * 0.18;
      cam.pitch = 0.32 + Math.sin(this.time * 0.13) * 0.18;
      cam.dist = 6.5 + Math.sin(this.time * 0.09) * 2.5;
    }
    const cp = Math.cos(cam.pitch);
    return [cam.target[0] + Math.sin(cam.yaw) * cp * cam.dist, cam.target[1] + Math.sin(cam.pitch) * cam.dist,
      cam.target[2] + Math.cos(cam.yaw) * cp * cam.dist];
  }

  // ------------------------------------------------------------------ rendu
  ensure(n: number): void {
    if (this.instances.length < n * FLOATS_PER_INSTANCE) {
      const bigger = new Float32Array(Math.max(n, this.instances.length / FLOATS_PER_INSTANCE * 2) * FLOATS_PER_INSTANCE);
      bigger.set(this.instances); this.instances = bigger;
    }
  }

  put(k: number, p: ArrayLike<number>, q: ArrayLike<number>, radius: number, half: number, color: ArrayLike<number>, emissive = 0, alpha = 1): void {
    this.ensure(k + 1);
    const o = k * FLOATS_PER_INSTANCE, d = this.instances;
    d[o] = p[0]; d[o + 1] = p[1]; d[o + 2] = p[2];
    d[o + 3] = q[0]; d[o + 4] = q[1]; d[o + 5] = q[2]; d[o + 6] = q[3];
    d[o + 7] = radius; d[o + 8] = half;
    d[o + 9] = color[0]; d[o + 10] = color[1]; d[o + 11] = color[2];
    d[o + 12] = emissive; d[o + 13] = alpha;
  }

  // Appelé après chaque pas de simulation : traces et poussière.
  afterStep(): void {
    const a = this.arena;
    if (!a) return;
    const { pos, contact } = a.world;
    if (!this.prevContact || this.prevContact.length !== contact.length) this.prevContact = new Uint8Array(contact.length);
    a.agents.forEach((ag, i) => {
      for (const part of ag.parts) {
        const b = part.body;
        if (contact[b] && !this.prevContact![b] && this.particles.length < MAX_PARTICLES) {
          for (let k = 0; k < 3; k++) this.particles.push({
            p: [pos[b * 3] + (Math.random() - 0.5) * 0.1, 0.03, pos[b * 3 + 2] + (Math.random() - 0.5) * 0.1],
            v: [(Math.random() - 0.5) * 0.6, Math.random() * 0.5 + 0.2, (Math.random() - 0.5) * 0.6], life: 1, r: 0.03 + Math.random() * 0.03,
          });
        }
      }
      const trail = this.trails[i];
      const c = ag.com();
      const last = trail[trail.length - 1];
      if (!last || Math.hypot(c.x - last[0], c.z - last[1]) > 0.12) {
        trail.push([c.x, c.z]);
        if (trail.length > 120) trail.shift();
      }
    });
    this.prevContact.set(contact);
  }

  draw(dt: number, extra: DrawExtra = {}): void {
    this.time += dt;
    const eye = this.updateCamera(dt);
    const a = this.arena;
    let k = 0;
    if (a) {
      const { pos, quat, contact } = a.world;
      a.agents.forEach((ag, i) => {
        const hue = this.meta.hues[i] ?? 200;
        const effort = ag.effort || [];
        const hl = i === this.highlight ? 0.06 : 0;
        ag.parts.forEach((part, j) => {
          const b = part.body;
          const e = j > 0 ? (effort[j - 1] || 0) : 0;
          const torso = part.kind === 'torso';
          let col = torso ? hsl(hue, 0.5, 0.5) : hsl((hue + (part.depth || 1) * 10) % 360, 0.38, Math.max(0.3, 0.46 - (part.depth || 1) * 0.04));
          if (e > 0) { const hot = hsl(14, 0.7, 0.48); col = col.map((v, c) => lerp(v, hot[c]!, e * 0.3)) as Vec3; }
          const emissive = (contact[b] ? 0.04 : 0) + hl;
          this.put(k++, [pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], [quat[b * 4], quat[b * 4 + 1], quat[b * 4 + 2], quat[b * 4 + 3]],
            part.radius, part.half, col, emissive);
        });
      });
      for (const ball of a.balls || []) {
        const b = ball.body;
        this.put(k++, [pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], [quat[b * 4], quat[b * 4 + 1], quat[b * 4 + 2], quat[b * 4 + 3]],
          ball.radius, 0, hsl(44, 0.75, 0.55), 0);
      }
    }
    const opaque = k;
    // Transparents : traces au sol puis poussière.
    if (a && extra.trails !== false) {
      this.trails.forEach((trail, i) => {
        const col = hsl(this.meta.hues[i] ?? 200, 0.45, 0.32);
        trail.forEach((p, j) => {
          const t = j / trail.length;
          this.put(k++, [p[0], 0.005, p[1]], [0, 0, 0, 1], 0.03 + t * 0.015, 0, col, 0, t * 0.4);
        });
      });
    }
    this.particles = this.particles.filter(p => (p.life -= dt * 1.4) > 0);
    for (const p of this.particles) {
      p.v[1] -= dt * 0.6;
      for (let j = 0; j < 3; j++) p.p[j] += p.v[j] * dt;
      this.put(k++, p.p, [0, 0, 0, 1], p.r * (1.1 - p.life * 0.4), 0, [0.42, 0.39, 0.34], 0, p.life * 0.18);
    }
    const focus = this.cam.target;
    this.renderer.render({
      instances: this.instances, opaque, transparent: k - opaque, eye, target: this.cam.target, fov: this.cam.fov,
      focus: [focus[0], 0, focus[2]], ring: extra.ring || 0, targetMarker: extra.targetMarker || null,
      finish: extra.finish || 0, lane: extra.lane ?? false, time: this.time, shadowExtent: Math.max(6, this.cam.dist * 0.9),
    });
  }
}
