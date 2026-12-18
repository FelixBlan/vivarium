// Simulateur piloté par Python (python/vivarium/simulator.py).
// Une requête JSON par ligne sur l'entrée standard, une réponse JSON par ligne en sortie.
// Les grands tableaux voyagent en float32 encodés en base64.

import readline from 'node:readline';
import { Arena, loadBrain } from '../core/arena.ts';
import { evaluate as evaluateGenome } from '../core/evolution.ts';
import { Random } from '../core/math.ts';
import { encodeFloats, Policy } from '../core/policy.ts';
import { GLOBAL_INPUTS, JOINT_INPUTS, jointTokens, TransformerPolicy } from '../core/transformer.ts';
import type { BrainJSON, CreatureJSON, PolicyJSON, TransformerJSON } from '../core/types.ts';
import { CHASE_STEPS, ChaseEnv, SumoEnv, type Env, type RewardSpec } from './envs.ts';

interface Init {
  cmd: 'init'; mode: 'chase' | 'sumo'; creature: CreatureJSON; opponents?: CreatureJSON[];
  envs: number; seed: number; reward?: RewardSpec;
}
interface Collect { cmd: 'collect'; policy: PolicyJSON; logStd: number[]; horizon: number }
// Cerveau universel sur plusieurs corps à la fois (python/vivarium/universal_ppo.py).
interface Bodies { cmd: 'bodies'; bodies: CreatureJSON[]; envs: number; seed: number; reward?: RewardSpec }
// logStd : [articulations, tempo], deux écarts types partagés par tous les corps.
interface CollectBrain { cmd: 'collectBrain'; brain: TransformerJSON; logStd: [number, number]; horizon: number }
interface Evaluate { cmd: 'evaluate'; policy: BrainJSON | null; episodes: number }
interface Distill { cmd: 'distill'; creature: CreatureJSON; expert: BrainJSON; student: BrainJSON | null; steps: number; seed: number }
interface Match { cmd: 'match'; a: CreatureJSON; b: CreatureJSON; seeds: number[] }
interface Sizes { cmd: 'sizes'; creature: CreatureJSON }
interface Run { cmd: 'run'; creature: CreatureJSON }
type Request = Init | Collect | Bodies | CollectBrain | Evaluate | Distill | Match | Run | Sizes;

let envs: Env[] = [], setup: Init | null = null, rng = new Random(1);
let team: ChaseEnv[] = [], teamRng = new Random(1); // environnements de `bodies`, gardés d'un appel à l'autre

function makeEnv(init: Init): Env {
  return init.mode === 'sumo'
    ? new SumoEnv(init.creature, rng, init.opponents ?? [])
    : new ChaseEnv(init.creature, rng, init.reward);
}

// Joue `horizon` pas dans chaque environnement avec une politique gaussienne.
function collect({ policy: json, logStd, horizon }: Collect): object {
  const policy = Policy.fromJSON(json), no = policy.sizes[0], na = logStd.length, n = envs.length * horizon;
  const obs = new Float32Array(n * no), actions = new Float32Array(n * na), logp = new Float32Array(n);
  const rewards = new Float32Array(n), done = new Float32Array(n), cut = new Float32Array(n);
  const last = new Float32Array(envs.length * no); // observation qui suit le dernier pas
  const cutObs: number[] = [], scores: number[] = []; // observation finale des épisodes coupés
  const std = logStd.map(Math.exp);
  envs.forEach((env, e) => {
    for (let t = 0; t < horizon; t++) {
      const k = e * horizon + t;
      obs.set(env.obs, k * no);
      const mu = policy.forward(env.obs), action = new Float64Array(na);
      for (let i = 0; i < na; i++) {
        const noise = rng.normal();
        action[i] = mu[i] + std[i] * noise;
        logp[k] -= 0.5 * noise * noise + logStd[i];
      }
      actions.set(action, k * na);
      const r = env.step(action);
      rewards[k] = r.reward;
      if (r.done || r.cut) {
        done[k] = r.done ? 1 : 0;
        cut[k] = r.cut ? 1 : 0;
        if (r.cut) cutObs.push(...env.obs);
        scores.push(r.score);
        env.reset();
      }
    }
    last.set(env.obs, e * no);
  });
  return {
    obs: encodeFloats(obs), actions: encodeFloats(actions), logp: encodeFloats(logp), rewards: encodeFloats(rewards),
    done: encodeFloats(done), cut: encodeFloats(cut), last: encodeFloats(last), cutObs: encodeFloats(cutObs), scores,
  };
}

// Même chose pour le Transformer, sur des corps de tailles différentes. Les pas sont rangés
// environnement par environnement ; chaque pas a 1 + n sorties (n articulations) dans l'ordre du
// simulateur : articulations puis tempo. Les entrées du réseau sont renvoyées telles quelles :
// globales (GLOBAL_INPUTS par pas) et jetons d'articulation (JOINT_INPUTS par articulation, bout à bout).
function collectBrain({ brain: json, logStd, horizon }: CollectBrain): object {
  if (!team.length) throw new Error('bodies manquant');
  const brain = new TransformerPolicy(json), n = team.length * horizon;
  const globals: number[] = [], joints: number[] = [], counts: number[] = [], actions: number[] = [];
  const logp = new Float32Array(n), rewards = new Float32Array(n), done = new Float32Array(n), cut = new Float32Array(n);
  // État qui suit le dernier pas de chaque environnement, et état final des épisodes coupés.
  const lastGlobals: number[] = [], lastJoints: number[] = [], cutGlobals: number[] = [], cutJoints: number[] = [];
  const scores: number[] = [], std = logStd.map(Math.exp);
  const read = (env: ChaseEnv, g: number[], j: number[]) => {
    g.push(...env.obs.subarray(0, GLOBAL_INPUTS));
    j.push(...jointTokens(env.agent));
  };
  team.forEach((env, e) => {
    for (let t = 0; t < horizon; t++) {
      const k = e * horizon + t, mu = brain.decide(env.agent), last = mu.length - 1, action = new Float64Array(mu.length);
      read(env, globals, joints);
      counts.push(last);
      for (let i = 0; i <= last; i++) {
        const s = i === last ? 1 : 0, noise = teamRng.normal();
        action[i] = mu[i] + std[s] * noise;
        logp[k] -= 0.5 * noise * noise + logStd[s];
      }
      actions.push(...action);
      const r = env.step(action);
      rewards[k] = r.reward;
      if (r.done || r.cut) {
        done[k] = r.done ? 1 : 0;
        cut[k] = r.cut ? 1 : 0;
        if (r.cut) read(env, cutGlobals, cutJoints);
        scores.push(r.score);
        env.reset();
      }
    }
    read(env, lastGlobals, lastJoints);
  });
  if (joints.length !== counts.reduce((a, b) => a + b, 0) * JOINT_INPUTS) throw new Error('jetons incohérents');
  return {
    globals: encodeFloats(globals), joints: encodeFloats(joints), counts: encodeFloats(counts),
    actions: encodeFloats(actions), logp: encodeFloats(logp), rewards: encodeFloats(rewards),
    done: encodeFloats(done), cut: encodeFloats(cut), lastGlobals: encodeFloats(lastGlobals),
    lastJoints: encodeFloats(lastJoints), cutGlobals: encodeFloats(cutGlobals), cutJoints: encodeFloats(cutJoints),
    dofs: team.map((env) => env.agent.dofs.length), scores,
  };
}

// Épisodes complets sans bruit d'exploration. Sans politique : le contrôleur évolué seul.
function evaluate({ policy: json, episodes }: Evaluate): object {
  if (!setup) throw new Error('init manquant');
  const policy = json ? loadBrain(json) : null, scores: number[] = [];
  let falls = 0;
  for (let i = 0; i < episodes; i++) {
    const env = makeEnv(setup) as ChaseEnv, zero = new Float64Array(64);
    for (;;) {
      const r = env.step(policy ? policy.decide(env.agent) : zero);
      // Vitesse rapportée à la durée complète : le temps perdu après une chute compte.
      if (r.done || r.cut) { scores.push((r.score * env.steps) / CHASE_STEPS); falls += r.done ? 1 : 0; break; }
    }
  }
  return { scores, falls };
}

// Données d'imitation (DAgger) : l'élève agit, l'expert dit à chaque instant ce qu'il aurait fait.
// Sans élève, c'est l'expert qui agit, avec un peu de bruit pour visiter des états variés.
function distill({ creature, expert: e, student: s, steps, seed }: Distill): object {
  const random = new Random(seed), env = new ChaseEnv(creature, random), expert = loadBrain(e), student = s ? loadBrain(s) : null;
  const globals: number[] = [], joints: number[] = [], targets: number[] = [];
  for (let t = 0; t < steps; t++) {
    const advice = Float32Array.from(expert.decide(env.agent), (v) => Math.max(-1, Math.min(1, v)));
    globals.push(...env.agent.obs.subarray(0, GLOBAL_INPUTS));
    joints.push(...jointTokens(env.agent));
    targets.push(...advice);
    const action = student ? student.decide(env.agent) : advice.map((v) => v + 0.15 * random.normal());
    const r = env.step(action);
    if (r.done || r.cut) env.reset();
  }
  return { globals: encodeFloats(globals), joints: encodeFloats(joints), targets: encodeFloats(targets) };
}

function match({ a, b, seeds }: Match): object {
  return { winners: seeds.map((seed) => {
    const arena = new Arena({ mode: 'sumo', creatures: [a, b], seed });
    while (arena.winner === null && arena.time < 40) arena.step();
    return arena.winner ?? -1;
  }) };
}

function handle(request: Request): object {
  switch (request.cmd) {
    case 'init':
      setup = request;
      rng = new Random(request.seed);
      envs = Array.from({ length: request.envs }, () => makeEnv(request));
      return {};
    case 'sizes': {
      const agent = new Arena({ creatures: [{ genome: request.creature.genome }] }).agents[0];
      return { obs: agent.obsSize, action: agent.actionSize, mass: agent.mass, parts: agent.parts.length };
    }
    case 'run': return { speed: evaluateGenome(request.creature.genome).speed ?? 0 };
    case 'collect': return collect(request);
    case 'bodies':
      teamRng = new Random(request.seed);
      team = request.bodies.flatMap((body) =>
        Array.from({ length: request.envs }, () => new ChaseEnv(body, teamRng, request.reward)));
      return { dofs: team.map((env) => env.agent.dofs.length) };
    case 'collectBrain': return collectBrain(request);
    case 'evaluate': return evaluate(request);
    case 'distill': return distill(request);
    case 'match': return match(request);
  }
}

for await (const line of readline.createInterface({ input: process.stdin })) {
  let response: object;
  try {
    response = handle(JSON.parse(line) as Request);
  } catch (e) {
    response = { error: e instanceof Error ? e.message : String(e) };
  }
  process.stdout.write(`${JSON.stringify(response)}\n`);
}
