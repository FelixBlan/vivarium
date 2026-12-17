// Pont entre la couche LLM (Python) et le moteur physique (src/core).
//
// Le processus lit une requête JSON par ligne sur stdin et répond une ligne JSON sur stdout :
//   -> {"id": 1, "cmd": "evaluate", "genome": {...}}
//   <- {"id": 1, "ok": true, "result": {...}}
//
// Commandes : limits, check, rollout, optimize, match, compileReward.
// Les fonctions de récompense écrites par le LLM tournent dans un bac à sable `node:vm`
// (pas de require, pas de process, pas de réseau), avec une limite de temps à la compilation.

import readline from 'node:readline';
import vm from 'node:vm';
import { Arena, DT } from '../../src/core/arena.ts';
import { LIMITS, countLimbs, countParts, mutate } from '../../src/core/genome.ts';
import { GRID, cellOf, evaluate } from '../../src/core/evolution.ts';
import { Random, clamp, rotate } from '../../src/core/math.ts';

const CONTROL = 2;                 // un pas de contrôle = 2 pas physiques = 1/30 s
const wrap = (x) => x - Math.floor(x);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const mean = (a) => { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : 0; };
const finite = (v) => typeof v === 'number' && Number.isFinite(v);

// ---------------------------------------------------------------------------------------
// Récompenses écrites par le LLM

const REWARD_TIMEOUT_MS = 200;

export function compileReward(code) {
  const sandbox = Object.create(null);
  sandbox.Math = Math;
  sandbox.Number = Number;
  sandbox.isFinite = isFinite;
  const context = vm.createContext(sandbox, { codeGeneration: { strings: false, wasm: false } });
  new vm.Script(`"use strict";\n${code}\n;globalThis.__reward = typeof reward === 'function' ? reward : null;`)
    .runInContext(context, { timeout: REWARD_TIMEOUT_MS });
  const fn = context.__reward;
  if (typeof fn !== 'function') throw new Error('le code doit définir une fonction `reward(s, prev)`');
  // Essai sur des états synthétiques, sous limite de temps, pour attraper boucles et fautes de frappe.
  context.__probe = [fakeState(0), fakeState(1)];
  const probe = new vm.Script('__probe.map((s, i) => __reward(s, i ? __probe[0] : null))')
    .runInContext(context, { timeout: REWARD_TIMEOUT_MS });
  for (const out of probe) components(out);
  return fn;
}

// Scénario écrit par le LLM : `scenario(s, api)` est appelé à chaque pas de contrôle et peut
// lancer des ballons, bousculer la créature ou déplacer la cible (environnement « en code »).
export function compileScenario(code) {
  const context = vm.createContext(Object.assign(Object.create(null), { Math, Number, isFinite }), { codeGeneration: { strings: false, wasm: false } });
  new vm.Script(`"use strict";\n${code}\n;globalThis.__scenario = typeof scenario === 'function' ? scenario : null;`)
    .runInContext(context, { timeout: REWARD_TIMEOUT_MS });
  if (typeof context.__scenario !== 'function') throw new Error('le code doit définir une fonction `scenario(s, api)`');
  context.__probe = fakeState(0);
  context.__api = { throwBall() {}, push() {}, setTarget() {}, random: () => 0.5 };
  new vm.Script('__scenario(__probe, __api)').runInContext(context, { timeout: REWARD_TIMEOUT_MS });
  return context.__scenario;
}

function scenarioApi(arena, rng, counters) {
  const vec = (v, lim) => [0, 1, 2].map((i) => clamp(Number(v?.[i]) || 0, -lim, lim));
  return Object.freeze({
    throwBall(pos, velocity, radius = 0.2, mass = 5) {
      if (counters.balls >= 60) return;
      counters.balls++;
      const p = vec(pos, 50); p[1] = clamp(p[1], 0.1, 10);
      arena.throwBall(p, vec(velocity, 15), clamp(Number(radius) || 0.2, 0.05, 0.6), clamp(Number(mass) || 5, 0.1, 50));
    },
    push(velocity) { if (counters.pushes++ < 60) arena.push(0, vec(velocity, 4)); },
    setTarget(x, z) { arena.setTarget(clamp(Number(x) || 0, -50, 50), clamp(Number(z) || 0, -50, 50)); },
    random: () => rng.next(),
  });
}

// Normalise la sortie d'une récompense : un nombre, ou un objet { composante: valeur }.
function components(out) {
  if (finite(out)) return { total: out };
  if (out && typeof out === 'object') {
    const c = {};
    for (const [k, v] of Object.entries(out)) {
      if (!finite(v)) throw new Error(`la composante "${k}" vaut ${v} (nombre fini attendu)`);
      c[k] = v;
    }
    if (!Object.keys(c).length) throw new Error('la récompense ne renvoie aucune composante');
    return c;
  }
  throw new Error(`la récompense doit renvoyer un nombre ou un objet de composantes, pas ${JSON.stringify(out)}`);
}

function fakeState(i) {
  return {
    t: i / 30, step: i, dt: 1 / 30, mode: 'run', x: 0.01 * i, y: 0.4, z: 0, vx: 0.3, vy: 0, vz: 0,
    speed: 0.3, forward: 0.3, heading: 0, turnRate: 0, upright: 1, height: 0.4, effort: 0.2, contacts: 2,
    parts: 5, limbs: 4, mass: 30, startX: 0, startZ: 0, dx: 0.01 * i, dz: 0, distance: 0.01 * i,
    airborne: false, fallen: false, target: { x: 5, z: 0, distance: 5, ahead: 1, side: 0 },
    ring: { radius: 3, margin: 3 }, opponent: null, balls: [],
  };
}

// ---------------------------------------------------------------------------------------
// État lisible par une récompense, à chaque pas de contrôle

function makeState(arena, i, start, step, prevHeading) {
  const a = arena.agents[i], c = a.com(), v = a.velocity(), up = a.upright();
  const h = a.heading ?? 0, contacts = a.parts.reduce((n, p) => n + arena.world.contact[p.body], 0);
  const s = {
    t: arena.time, step, dt: DT * CONTROL, mode: arena.mode,
    x: c.x, y: c.y, z: c.z, vx: v.x, vy: v.y, vz: v.z,
    speed: Math.hypot(v.x, v.z), forward: v.x * Math.cos(h) - v.z * Math.sin(h),
    heading: h, turnRate: prevHeading === null ? 0 : wrapAngle(h - prevHeading) / (DT * CONTROL),
    upright: up, height: c.y, effort: mean(a.effort), contacts, parts: a.parts.length,
    limbs: countLimbs(a.genome), mass: a.mass, startX: start.x, startZ: start.z,
    dx: c.x - start.x, dz: c.z - start.z, distance: Math.hypot(c.x - start.x, c.z - start.z),
    airborne: contacts === 0, fallen: up < 0,
    target: null, ring: null, opponent: null,
    balls: arena.balls.map((b) => {
      const k = 3 * b.body, p = arena.world.pos, v = arena.world.vel;
      return { x: p[k], y: p[k + 1], z: p[k + 2], vx: v[k], vy: v[k + 1], vz: v[k + 2], distance: Math.hypot(p[k] - c.x, p[k + 1] - c.y, p[k + 2] - c.z) };
    }),
  };
  if (arena.mode === 'chase') {
    const t = arena.target, gx = t.x - c.x, gz = t.z - c.z, d = Math.hypot(gx, gz) || 1e-6;
    s.target = { x: t.x, z: t.z, distance: d, ahead: (gx * Math.cos(h) - gz * Math.sin(h)) / d, side: (gx * Math.sin(h) + gz * Math.cos(h)) / d };
  }
  if (arena.mode === 'sumo') {
    const o = arena.agents[1 - i].com(), r = Math.hypot(c.x, c.z);
    s.ring = { radius: arena.ringRadius, margin: arena.ringRadius - r };
    s.opponent = { x: o.x, y: o.y, z: o.z, distance: Math.hypot(o.x - c.x, o.z - c.z), margin: arena.ringRadius - Math.hypot(o.x, o.z) };
  }
  return s;
}

// ---------------------------------------------------------------------------------------
// Une épisode : la créature joue sa démarche ; la récompense (facultative) est cumulée.

function rollout({ creature, reward = null, scenario = null, mode = 'run', seconds = 8, seed = 1, opponent = null, trace = 0 }) {
  const creatures = mode === 'sumo' ? [creature, opponent ?? creature] : [creature];
  const arena = new Arena({ mode, creatures, seed });
  const rng = new Random(seed);
  const a = arena.agents[0], start = a.com();
  const steps = Math.round(seconds / (DT * CONTROL));
  const totals = {}, series = {}, traceEvery = trace ? Math.max(1, Math.round(trace / (DT * CONTROL))) : 0;
  const frames = [];
  let prev = null, prevHeading = null, ret = 0, rewardErrors = 0, firstError = null;
  let minBall = Infinity, closeBall = 0, reached = 0;
  // La hauteur de saut se mesure après la mise en place (1 s) : avant, la créature tombe de sa
  // hauteur d'apparition. restHeight = hauteur moyenne entre 0,5 et 1 s.
  const SETTLE = 1;
  let restSum = 0, restN = 0;
  let maxHeight = -Infinity, sumHeight = 0, fallen = 0, airborne = 0, effort = 0, turn = 0, broken = false;
  if (mode === 'chase') arena.setTarget(start.x + 4, start.z + 2);
  const api = scenario ? scenarioApi(arena, new Random(seed * 7919 + 1), { balls: 0, pushes: 0 }) : null;
  let scenarioError = null;

  for (let k = 0; k < steps; k++) {
    for (let j = 0; j < CONTROL; j++) arena.step();
    const c = a.com();
    if (!Number.isFinite(c.x + c.y + c.z) || c.y > 6) { broken = true; break; }
    if (mode === 'chase') {
      const t = arena.target;
      if (Math.hypot(t.x - c.x, t.z - c.z) < 0.6) {
        reached++;
        const ang = rng.range(-Math.PI, Math.PI), r = rng.range(2, 6);
        arena.setTarget(c.x + r * Math.cos(ang), c.z + r * Math.sin(ang));
      }
    }
    const s = makeState(arena, 0, start, k, prevHeading);
    if (scenario && !scenarioError) {
      try { scenario(s, api); } catch (e) { scenarioError = String(e.message ?? e); }
    }
    if (prevHeading !== null) turn += s.turnRate * s.dt;
    prevHeading = s.heading;
    if (s.t >= SETTLE / 2 && s.t < SETTLE) { restSum += s.height; restN++; }
    if (s.t >= SETTLE) maxHeight = Math.max(maxHeight, s.height);
    sumHeight += s.height;
    if (s.balls.length) {
      const d = Math.min(...s.balls.map((b) => b.distance));
      minBall = Math.min(minBall, d); closeBall += d < 0.6 ? 1 : 0;
    }
    fallen += s.fallen ? 1 : 0; airborne += s.airborne ? 1 : 0; effort += s.effort;
    if (reward) {
      let comp;
      try { comp = components(reward(s, prev)); } catch (e) { rewardErrors++; firstError ??= String(e.message ?? e); comp = {}; }
      for (const [name, v] of Object.entries(comp)) {
        totals[name] = (totals[name] ?? 0) + v;
        (series[name] ??= []).push(v);
        ret += v;
      }
    }
    if (traceEvery && k % traceEvery === 0) frames.push({ t: +s.t.toFixed(2), x: +s.x.toFixed(3), y: +s.y.toFixed(3), z: +s.z.toFixed(3), upright: +s.upright.toFixed(2) });
    prev = s;
    if (mode === 'sumo' && arena.winner !== null) break;
  }

  const end = a.com(), n = Math.max(1, prev ? prev.step + 1 : 1), time = n * DT * CONTROL;
  const metrics = {
    seconds: time, distanceX: end.x - start.x, distanceZ: end.z - start.z,
    distance: Math.hypot(end.x - start.x, end.z - start.z), meanSpeed: (end.x - start.x) / time,
    maxHeight, restHeight: restN ? restSum / restN : null,
    jumpHeight: restN && Number.isFinite(maxHeight) ? maxHeight - restSum / restN : null, meanHeight: sumHeight / n, fallenFrac: fallen / n, airborneFrac: airborne / n,
    meanEffort: effort / n, totalTurn: turn, broken, mass: a.mass, parts: a.parts.length,
    winner: arena.winner ?? null, ballsThrown: arena.balls.length,
    minBallDistance: Number.isFinite(minBall) ? minBall : null, closeBallFrac: closeBall / n,
    targetsReached: reached, finalTargetDistance: mode === 'chase' ? Math.hypot(arena.target.x - end.x, arena.target.z - end.z) : null,
  };
  for (const [k, v] of Object.entries(metrics)) if (typeof v === 'number' && !Number.isFinite(v)) metrics[k] = null;
  const componentStats = {};
  for (const [name, list] of Object.entries(series)) {
    const m = mean(list), sd = Math.sqrt(mean(list.map((v) => (v - m) ** 2)));
    componentStats[name] = { sum: totals[name], mean: m, std: sd, min: Math.min(...list), max: Math.max(...list) };
  }
  return {
    return: broken ? -1e3 : ret, metrics, components: componentStats,
    rewardErrors, firstError, scenarioError, frames: traceEvery ? frames : undefined,
  };
}

// ---------------------------------------------------------------------------------------
// Optimisation de la démarche sous une récompense donnée : stratégie (1 + λ) élitiste.
// morphology = 'fixed' : seuls rythme et oscillateurs bougent (le corps dessiné est gardé).
// morphology = 'free'  : mutations du cœur, corps compris.

function mutateGait(g, rng, size) {
  const c = structuredClone(g);
  const rate = rng.pick([0.15, 0.3, 0.6]);
  const joints = [...c.spine.map((s) => s.joint), ...c.limbs.flatMap((l) => l.links.map((k) => k.joint))];
  if (rng.chance(0.3)) c.freq = clamp(c.freq * Math.exp(size * 0.2 * rng.normal()), LIMITS.freq[0], LIMITS.freq[1]);
  for (const joint of joints) {
    for (const o of joint) {
      if (rng.chance(rate)) o.amp = clamp(o.amp + size * 0.2 * rng.normal(), 0, 1.2);
      if (rng.chance(rate)) o.phase = wrap(o.phase + size * 0.15 * rng.normal());
      if (rng.chance(rate)) o.off = clamp(o.off + size * 0.2 * rng.normal(), -1, 1);
      if (rng.chance(rate)) o.turn = clamp(o.turn + size * 0.3 * rng.normal(), -2, 2);
    }
  }
  for (const l of c.limbs) if (rng.chance(rate)) l.mirrorPhase = wrap(l.mirrorPhase + size * 0.15 * rng.normal());
  return c;
}

function optimize({ genome, code, scenario = null, evaluations = 200, lambda = 8, mode = 'run', seconds = 8, seed = 1, morphology = 'fixed', opponent = null }) {
  const reward = compileReward(code), rng = new Random(seed), scen = scenario ? compileScenario(scenario) : null;
  const run = (g) => rollout({ creature: { genome: g }, reward, scenario: scen, mode, seconds, seed, opponent });
  let best = { genome, result: run(genome) }, used = 1;
  const history = [{ evaluations: used, return: best.result.return, metrics: best.result.metrics, components: best.result.components }];
  const checkpoints = 6, every = Math.max(1, Math.floor(evaluations / checkpoints));
  let nextCheckpoint = every;
  while (used < evaluations) {
    for (let i = 0; i < lambda && used < evaluations; i++) {
      const size = rng.pick([0.3, 1, 2]);
      const child = morphology === 'free' && rng.chance(0.5) ? mutate(best.genome, rng) : mutateGait(best.genome, rng, size);
      const result = run(child);
      used++;
      if (result.return >= best.result.return) best = { genome: child, result };
    }
    if (used >= nextCheckpoint || used >= evaluations) {
      nextCheckpoint += every;
      history.push({ evaluations: used, return: best.result.return, metrics: best.result.metrics, components: best.result.components });
    }
  }
  return { genome: best.genome, ...best.result, history, evaluations: used };
}

// ---------------------------------------------------------------------------------------
// Match complet, échantillonné pour le commentateur (et rejouable à l'identique dans web/).

function match({ creatures, mode = 'sumo', seed = 1, seconds = 30, every = 0.25 }) {
  const arena = new Arena({ mode, creatures, seed });
  const ticks = Math.round(seconds / DT), sample = Math.max(1, Math.round(every / DT));
  const starts = arena.agents.map((a) => a.com());
  const frames = [];
  let endTick = ticks;
  for (let k = 0; k <= ticks; k++) {
    if (k % sample === 0) {
      const agents = arena.agents.map((a, i) => {
        const c = a.com(), v = a.velocity(), r = Math.hypot(c.x, c.z);
        return {
          x: +c.x.toFixed(3), y: +c.y.toFixed(3), z: +c.z.toFixed(3), speed: +Math.hypot(v.x, v.z).toFixed(3),
          upright: +a.upright().toFixed(3), effort: +mean(a.effort).toFixed(3),
          progress: +(c.x - starts[i].x).toFixed(3), margin: mode === 'sumo' ? +(arena.ringRadius - r).toFixed(3) : null,
        };
      });
      const gap = agents.length > 1 ? Math.hypot(agents[0].x - agents[1].x, agents[0].z - agents[1].z) : null;
      frames.push({ t: +arena.time.toFixed(2), ring: mode === 'sumo' ? +arena.ringRadius.toFixed(3) : null, gap: gap === null ? null : +gap.toFixed(3), agents });
    }
    if (k === ticks) break;
    if (arena.winner !== null) { endTick = k; break; }
    arena.step();
  }
  let winner = arena.winner;
  if (mode !== 'sumo') {
    const last = frames.at(-1).agents;
    winner = last.reduce((b, a, i) => (a.progress > last[b].progress ? i : b), 0);
  }
  return {
    mode, seed, seconds: +(endTick * DT).toFixed(2), winner, frames,
    creatures: creatures.map((c, i) => ({ id: c.id ?? `c${i}`, name: c.name ?? `Créature ${i + 1}`, mass: +arena.agents[i].mass.toFixed(1), limbs: countLimbs(c.genome), parts: arena.agents[i].parts.length })),
  };
}

// ---------------------------------------------------------------------------------------
// Vérification d'un génome (structure + quelques secondes de simulation)

function check({ genome, seconds = 3 }) {
  const errors = [];
  if (countParts(genome) > LIMITS.maxParts) errors.push(`trop de pièces : ${countParts(genome)} > ${LIMITS.maxParts}`);
  if (genome.limbs.some((l) => l.seg >= genome.spine.length)) errors.push('un membre est accroché à un segment qui n\'existe pas');
  let mass = null, cell = null, stable = false, height = null;
  if (!errors.length) {
    const arena = new Arena({ mode: 'run', creatures: [{ genome }] }), a = arena.agents[0];
    mass = a.mass; cell = cellOf(genome, mass);
    for (let i = 0; i < Math.round(seconds / DT); i++) arena.step();
    const c = a.com();
    stable = Number.isFinite(c.x + c.y + c.z) && c.y > 0 && c.y < 4;
    height = c.y;
    if (!stable) errors.push('la simulation diverge avec ce corps');
  }
  return { ok: !errors.length, errors, parts: countParts(genome), limbs: countLimbs(genome), mass, cell, height };
}

// Score de réussite écrit par le LLM (fonction `score(m)` des mesures de fin d'épisode).
function scoreMetrics({ code, metrics }) {
  const context = vm.createContext(Object.assign(Object.create(null), { Math, Number, isFinite }), { codeGeneration: { strings: false, wasm: false } });
  context.__metrics = metrics;
  const out = new vm.Script(`"use strict";\n${code}\n;if (typeof score !== 'function') throw new Error('le code doit définir score(m)');\n__metrics.map((m) => score(m));`)
    .runInContext(context, { timeout: REWARD_TIMEOUT_MS });
  return Array.from(out, (v) => (finite(v) ? v : null));
}

// Capsules de chaque créature à intervalles réguliers, pour dessiner des images (juge visuel).
function film({ creatures, mode = 'run', seed = 1, seconds = 4, frames = 6 }) {
  const arena = new Arena({ mode, creatures, seed }), out = [];
  const ticks = Math.round(seconds / DT), every = Math.max(1, Math.floor(ticks / Math.max(1, frames - 1)));
  for (let k = 0; k <= ticks; k++) {
    if (k % every === 0 && out.length < frames) {
      const { pos, quat } = arena.world;
      out.push({
        t: +arena.time.toFixed(2),
        agents: arena.agents.map((a) => ({
          com: a.com(),
          parts: a.parts.map((p) => {
            const b = p.body, c = [pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]];
            const q = [quat[4 * b], quat[4 * b + 1], quat[4 * b + 2], quat[4 * b + 3]], d = rotate(q, [0, p.half, 0]);
            return { a: c.map((v, i) => +(v - d[i]).toFixed(4)), b: c.map((v, i) => +(v + d[i]).toFixed(4)), r: p.radius, kind: p.kind };
          }),
        })),
      });
    }
    arena.step();
  }
  return { frames: out };
}

const commands = {
  film,
  score: scoreMetrics,
  mutate: ({ genome, seed = 1 }) => mutate(genome, new Random(seed)),
  limits: () => ({ limits: LIMITS, grid: GRID, controlDt: DT * CONTROL }),
  check,
  evaluate: ({ genome, seconds = 10 }) => evaluate(genome, seconds),
  compileReward: ({ code }) => { compileReward(code); return { ok: true }; },
  rollout: ({ genome, creature, code = null, scenario = null, ...rest }) => rollout({ creature: creature ?? { genome }, reward: code ? compileReward(code) : null, scenario: scenario ? compileScenario(scenario) : null, ...rest }),
  compileScenario: ({ code }) => { compileScenario(code); return { ok: true }; },
  optimize,
  match,
};

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let id = null;
  try {
    const req = JSON.parse(line);
    id = req.id ?? null;
    const fn = commands[req.cmd];
    if (!fn) throw new Error(`commande inconnue : ${req.cmd}`);
    const result = fn(req);
    process.stdout.write(JSON.stringify({ id, ok: true, result }) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ id, ok: false, error: String(e && e.message ? e.message : e) }) + '\n');
  }
});
