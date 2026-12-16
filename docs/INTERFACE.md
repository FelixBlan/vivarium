# Interface entre le cœur et l'affichage

Le cœur (`src/core/`) est en TypeScript strict, sans dépendance, et tourne à l'identique dans
Node (entraînement) et dans le navigateur (affichage). `web/` n'a donc aucune physique à
réécrire : il importe les modules, appelle `step()` et dessine des capsules.

Tout est servi depuis la racine du dépôt par `npm start` (http://localhost:8080/web/).
Le serveur retire les types à la volée : aucune étape de compilation. `web/` importe le cœur par
chemin relatif, extension comprise : `import { Arena } from '../src/core/arena.ts'`. Les types
partagés sont dans `src/core/types.ts`.

## Conventions

- Repère main droite, **Y vers le haut**, sol en `y = 0`, mètres, kilogrammes, secondes.
- Une créature regarde vers **+X** quand elle apparaît avec `heading = 0`.
- Chaque partie du corps est une **capsule** dont l'axe est l'**axe Y local** : rayon `radius`,
  demi-longueur du cylindre `half` (longueur totale `2 * (half + radius)`). Une boule est une
  capsule avec `half = 0`.
- Quaternions dans l'ordre `[x, y, z, w]` (celui de three.js).

## `Arena` (`src/core/arena.ts`)

```js
const arena = new Arena({
  mode: 'run',            // 'run'   : court tout droit vers +X
                          // 'chase' : poursuit arena.target (pilotable en direct)
                          // 'sumo'  : deux créatures, ring circulaire de rayon arena.ringRadius
  creatures: [json, json],// 1 ou plusieurs créatures (contenu d'un fichier data/creatures/*.json)
  seed: 1,
  // facultatif : headings: [angle, ...] et positions: [{ x, z }, ...], une valeur par créature
});
arena.step();             // avance de 1/60 s ; à appeler 60 fois par seconde
```

Lecture pour l'affichage, après chaque `step()` :

```js
arena.time                           // secondes simulées
arena.target                         // { x, z } cible du mode 'chase'
arena.ringRadius                     // rayon du ring en mode 'sumo'
arena.winner                         // null en cours, 0 ou 1 = indice du gagnant, -1 = nul
arena.agents[i].parts                // [{ body, radius, half, kind, limb, depth }]
                                     // kind : 'torso' | 'limb' ; body : indice dans world
arena.agents[i].com()                // { x, y, z } centre de masse
arena.agents[i].speed                // vitesse horizontale lissée, m/s
arena.agents[i].effort               // Float64Array, effort de chaque articulation (0 à 1)
arena.agents[i].activations          // [Float32Array, ...] couches du réseau, entrées comprises
                                     // (tableau vide si la créature n'a pas de réseau)
arena.balls                          // [{ body, radius }] ballons lancés
arena.world.pos                      // Float64Array, 3 valeurs par corps : x, y, z
arena.world.quat                     // Float64Array, 4 valeurs par corps : x, y, z, w
arena.world.contact                  // Uint8Array, 1 si le corps touche le sol
```

Actions en direct :

```js
arena.setTarget(x, z)                              // mode 'chase'
arena.push(i, [vx, vy, vz])                        // bouscule : ajoute cette vitesse (m/s) au corps
arena.throwBall([x,y,z], [vx,vy,vz], radius, mass) // renvoie { body, radius } ; 12 ballons maximum
arena.reset()                                      // relance avec les mêmes créatures
```

## `Evolution` (`src/core/evolution.ts`)

L'évolution peut aussi tourner en direct dans la page, de préférence dans un Web Worker.

```js
const evo = new Evolution({ seed: 1 });
const child = evo.step();     // crée et évalue une créature (quelques dizaines de ms)
// child = { genome, fitness, cell, accepted }  accepted : elle entre dans l'archive
evo.archive                   // Map : numéro de case -> { genome, fitness, cell }
evo.evaluations               // nombre de créatures évaluées
evo.best()                    // meilleure entrée de l'archive
// Pour l'afficher : new Arena({ mode: 'run', creatures: [{ genome }] })
```

## Fichiers de données (`data/`)

`data/index.json`

```js
{ "creatures": [ {
    "id": "c01", "name": "...", "file": "creatures/c01.json",
    "limbs": 4, "parts": 9, "mass": 31.2,
    "runSpeed": 2.1,        // vitesse en ligne droite, m/s, après l'évolution seule
    "chaseSpeedBefore": 0.6, "fallsBefore": 0.9, // poursuite avant apprentissage : m/s, part de chutes
    "falls": 0.05,          // part de chutes après apprentissage
    "chaseSpeed": 2.6,      // m/s vers la cible, après apprentissage (null si non entraînée)
    "elo": 1080             // niveau au sumo (null si non classée)
} ] }
```

`data/creatures/<id>.json` : à passer tel quel à `Arena`.

```js
{ "id", "name", "genome": {...}, "policies": { "chase": {...} | null, "sumo": {...} | null } }
```

Au sumo, la politique `chase` remplace une politique `sumo` absente. Sinon, si la politique demandée
manque, la créature utilise son contrôleur évolué (elle corrige à peine son cap). Une créature `{ genome }` seule est donc toujours valide.

`data/evolution.json` : historique de l'évolution, pour un graphique et une grille d'espèces.

```js
{ "grid": { "xLabel", "yLabel", "nx", "ny" },
  "history": [ { "evaluations", "best", "mean", "filled" } ],
  "cells": [ { "cell", "x", "y", "fitness", "genome" } ] }
```

`data/training/<id>.json` : courbes d'apprentissage.

```js
{ "chase": [ { "steps", "reward", "speed" } ], "sumo": [ { "steps", "reward", "winRate" } ] }
```

`data/league.json` : résultats du tournoi de sumo.

```js
{ "ids": ["c01", ...], "elo": [...], "wins": [[...]] }  // wins[i][j] : part de victoires de i sur j
```

`data/universal.json` : cerveau universel. `policy` s'utilise comme n'importe quelle politique, avec
n'importe quel corps : `{ genome, policies: { chase: policy } }`.

```js
{ "policy": { "kind": "transformer", "dim", "heads", "layers", "weights" },
  "curve": [ { "samples", "loss" } ],
  "known": [ { "id", "evolvedSpeed", "expertSpeed", "universalSpeed", "universalFalls" } ],
  "unseen": [ { "cell", "evolvedSpeed", "universalSpeed", "evolvedFalls", "universalFalls" } ] }
```

## Génome : décrire un corps

Type complet dans `src/core/types.ts`, limites dans `LIMITS` (`src/core/genome.ts`). Un concepteur
automatique (modèle de langage par exemple) peut produire ce JSON directement.

```js
{
  "freq": 1.5,                       // rythme de marche en Hz, 0.5 à 3
  "spine": [                         // 1 à 3 segments de torse, de l'avant vers l'arrière
    { "len": 0.6, "rad": 0.12,       // longueur 0.2 à 0.8, rayon 0.08 à 0.2 (mètres)
      "joint": [osc, osc] }          // lacet puis tangage (ignorés pour le premier segment)
  ],
  "limbs": [                         // 1 à 4 membres ou paires de membres
    { "seg": 0, "pos": 0.8,          // segment porteur ; position dessus, -1 arrière à 1 avant
      "azimuth": 1.2,                // hauteur d'attache : 0 sous le ventre, 1.57 sur le flanc
      "mirror": true,                // true : une paire gauche-droite ; false : cou ou queue
      "mirrorPhase": 0.5,            // décalage entre les deux côtés, en tours (0.5 : alternés)
      "links": [                     // 1 à 3 segments
        { "len": 0.35, "rad": 0.06,  // longueur 0.12 à 0.65, rayon 0.035 à 0.1
          "pitch": 0,                // direction au repos : 0 vers le bas, 1.57 avant, -1.57 arrière
          "splay": 0.1,              // écartement vers l'extérieur, -0.5 à 1.5
          "joint": [osc, osc] }      // premier segment : balancier + levée ; suivants : [osc]
      ] }
  ]
}
// osc = { "amp": 0 à 1.2 rad, "phase": 0 à 1 tour, "off": -1 à 1 rad, "turn": -2 à 2 }
```

16 pièces au maximum (une paire compte double). La force d'un muscle croît avec le cube du rayon.

## Récompense : décrire ce que la créature doit apprendre

Des données, jamais du code à exécuter : somme de termes `poids * transformation((mesure - target) / scale)`.
Validation dans `checkReward` (`src/train/envs.ts`).

```js
{ "terms": [ { "feature": "progress", "weight": 1 },
             { "feature": "height", "weight": 0.5, "transform": "bell", "target": 0.6, "scale": 0.2 } ],
  "fallPenalty": 10 }
```

Transformations : `linear` (défaut), `square`, `bell` (1 à la cible, décroît autour).
Mesures : `progress` (m/s vers la cible), `speed`, `forward`, `sideways` (m/s), `upright` (-1 à 1),
`effort` (0 à 1), `height` (centre de masse, m), `spin` (lacet, rad/s), `bounce` (vitesse verticale, m/s),
`contact` (part des pièces au sol), `reached` (1 quand la cible est atteinte).

## Pont Python

`src/train/rollout.ts` est un simulateur piloté par des lignes JSON (entrée et sortie standard). Le paquet
`python/vivarium` l'utilise pour entraîner les politiques avec PyTorch.
