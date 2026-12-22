// La scène 3D : simulation, cerveau, caméra et souris.

import type { Body, Vec3 } from '../sim/body.ts';
import type { Brain } from '../sim/brain.ts';
import { World } from '../sim/physics.ts';
import { Walker } from '../sim/walker.ts';
import { add, clamp, hsl, quatRotate, raySegment, scale } from './gl-math.ts';
import { FLOATS_PER_INSTANCE, Renderer } from './renderer.ts';

const STEP = 1 / 60;

export class Stage {
  walker!: Walker;
  brain: Brain | null = null;
  target: { x: number; z: number } | null = null;
  paused = false;
  speed = 0;       // vitesse vers l'avant, moyennée sur 1 s environ
  distance = 0;
  time = 0;
  private body: Body;
  private world!: World;
  private renderer: Renderer;
  private canvas: HTMLCanvasElement;
  private data = new Float32Array(FLOATS_PER_INSTANCE * 200);
  private yaw = 0.35;
  private pitch = 0.3;
  private dist = 4;
  private look: Vec3 = [0, 0.4, 0];
  private debt = 0;
  private tick = 0;
  private lying = 0;
  private trail: [number, number][] = [];

  constructor(canvas: HTMLCanvasElement, body: Body) {
    this.canvas = canvas;
    this.renderer = new Renderer(canvas);
    this.body = body;
    this.reset(body);
    this._bind();
  }

  // Nouveau corps, ou le même remis debout, à l'endroit où il se trouve.
  reset(body = this.body, home = false): void {
    const c = this.walker && !home ? this.walker.com() : [0, 0, 0], heading = this.walker && !home ? this.walker.heading : 0;
    this.body = body;
    this.world = new World({ maxBodies: 32, maxJoints: 32 });
    this.walker = new Walker(this.world, body, { x: c[0], z: c[2], heading });
    this.speed = this.time = this.distance = this.lying = this.tick = 0;
    this.trail = [];
    if (home) this.target = null;
  }

  // Sans destination, elle va droit devant elle, vers les x positifs.
  private _course(): number {
    if (!this.target) return 0;
    const c = this.walker.com();
    return Math.atan2(-(this.target.z - c[2]), this.target.x - c[0]);
  }

  private _step(): void {
    const w = this.walker;
    if (this.tick++ % 2 === 0 && w.dofs.length) {
      w.sense(this._course());
      const c = w.com();
      if (this.target && Math.hypot(this.target.x - c[0], this.target.z - c[2]) < 0.5) this.target = null;
      if (this.brain) w.act(this.brain.decide(w));
    }
    this.world.step(STEP);
    const v = w.velocity(), a = this._course(), along = Math.cos(a) * v[0] - Math.sin(a) * v[2];
    this.speed += (along - this.speed) * 0.03;
    this.distance += along * STEP;
    this.time += STEP;
    this.lying = w.upright() < 0.1 ? this.lying + STEP : 0;
    if (this.lying > 2.5 || !Number.isFinite(v[0])) this.reset();
    const c = w.com(), last = this.trail[this.trail.length - 1];
    if (!last || Math.hypot(c[0] - last[0], c[2] - last[1]) > 0.15) { this.trail.push([c[0], c[2]]); if (this.trail.length > 90) this.trail.shift(); }
  }

  frame(dt: number): void {
    if (!this.paused) {
      this.debt = Math.min(this.debt + dt, 0.1);
      while (this.debt >= STEP) { this.debt -= STEP; this._step(); }
    }
    this._draw(dt);
  }

  private _bind(): void {
    const el = this.canvas;
    let drag: { x: number; y: number; moved: number } | null = null;
    el.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, moved: 0 }; el.setPointerCapture(e.pointerId); });
    el.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag = { x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
      if (drag.moved < 5) return;
      this.yaw -= dx * 0.006;
      this.pitch = clamp(this.pitch + dy * 0.005, 0.04, 1.4);
    });
    el.addEventListener('pointerup', (e) => { if (drag && drag.moved < 5) this._click(e.clientX, e.clientY); drag = null; });
    el.addEventListener('pointercancel', () => { drag = null; });
    el.addEventListener('wheel', (e) => { e.preventDefault(); this.dist = clamp(this.dist * Math.exp(e.deltaY * 0.0012), 1.5, 20); }, { passive: false });
  }

  // Sur la créature : une bourrade. Sur le sol : une destination.
  private _click(x: number, y: number): void {
    const { origin, dir } = this.renderer.ray(x, y), { pos, quat, vel } = this.world;
    for (const p of this.walker.parts) {
      const b = p.body, c = [pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]];
      const axis = quatRotate(quat.subarray(4 * b, 4 * b + 4), [0, p.half, 0]);
      if (raySegment(origin, dir, add(c, scale(axis, -1)), add(c, axis)).dist > p.radius * 1.3) continue;
      for (const q of this.walker.parts) { vel[3 * q.body] += 1.4 * dir[0]; vel[3 * q.body + 2] += 1.4 * dir[2]; }
      return;
    }
    if (dir[1] > -1e-3) return;
    const g = add(origin, scale(dir, -origin[1] / dir[1]));
    this.target = { x: g[0], z: g[2] };
  }

  private _draw(dt: number): void {
    const { pos, quat, jointLoad } = this.world, c = this.walker.com(), k = 1 - Math.exp(-4 * dt), d = this.data;
    this.look = [this.look[0] + (c[0] - this.look[0]) * k, this.look[1] + (0.7 * c[1] + 0.1 - this.look[1]) * k, this.look[2] + (c[2] - this.look[2]) * k];
    let n = 0;
    const put = (p: ArrayLike<number>, q: ArrayLike<number>, r: number, h: number, col: Vec3, alpha: number) => {
      d.set([p[0], p[1], p[2], q[0], q[1], q[2], q[3], r, h, col[0], col[1], col[2], 0, alpha], FLOATS_PER_INSTANCE * n++);
    };
    this.walker.parts.forEach((p, i) => {
      const b = p.body, load = i >= this.body.spine.length ? jointLoad[i - 1] : 0;
      // Les membres rougissent avec l'effort.
      const col = p.kind === 'torso' ? hsl(211, 0.5, 0.42) : hsl(211, 0.3, 0.5), hot = hsl(15, 0.7, 0.48);
      put(pos.subarray(3 * b, 3 * b + 3), quat.subarray(4 * b, 4 * b + 4), p.radius, p.half, col.map((v, j) => v + (hot[j] - v) * 0.55 * load) as Vec3, 1);
    });
    const opaque = n;
    this.trail.forEach((p, i) => put([p[0], 0.004, p[1]], [0, 0, 0, 1], 0.022, 0, [0.03, 0.09, 0.25], (0.4 * i) / this.trail.length));
    const cp = Math.cos(this.pitch), eye: Vec3 = [this.look[0] + Math.sin(this.yaw) * cp * this.dist, this.look[1] + Math.sin(this.pitch) * this.dist, this.look[2] + Math.cos(this.yaw) * cp * this.dist];
    this.renderer.render({ instances: d, opaque, transparent: n - opaque, eye, target: this.look, fov: 0.75, focus: [this.look[0], 0, this.look[2]], targetMarker: this.target, shadowExtent: Math.max(4, this.dist) });
  }
}
