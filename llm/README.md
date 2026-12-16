# `llm/` : des modèles de langage dans la boucle de l'évolution

Cette couche met des LLM au cœur du projet, à quatre endroits :

| Module | Ce que fait le LLM | Idée de recherche |
|---|---|---|
| `designer.py` | Transforme une phrase (« un scarabée trapu qui pousse fort ») en créature valide et jouable | génération structurée + auto-réparation |
| `eureka.py` | Écrit des fonctions de récompense en JavaScript, les voit échouer, les corrige | Eureka (Ma et al., 2023) : *reward design* par LLM avec *reward reflection* |
| `llm_evolution.py` | Sert d'opérateur de mutation : lit les meilleures créatures et en propose une meilleure | ELM (Lehman et al., 2022), OPRO (Yang et al., 2023) |
| `commentator.py` | Commente les combats et les courses, dans la peau d'un personnage | génération ancrée sur des faits mesurés |

Tout est en Python standard (aucun `pip install`), et parle au moteur physique de `src/core`
par un petit pont Node (`bridge/sim.mjs`). Le fournisseur LLM est interchangeable.

```mermaid
flowchart LR
  P[Phrase] --> D[designer] --> C[(créature JSON)]
  C --> E[eureka] --> R[(récompense + créature entraînée)]
  A[(archive MAP-Elites)] --> V[llm_evolution] --> C
  C --> M[match] --> K[commentator] --> S[(répliques horodatées)]
  subgraph Node
    B[bridge/sim.mjs] --- core[src/core]
  end
  D & E & V & M -. requêtes JSON .-> B
```

## Installation

1. Node 22 ou plus récent (déjà requis par le projet) et Python 3.10 ou plus récent.
2. Une clé d'API pour un modèle. La plus simple : une clé gratuite
   [Google AI Studio](https://aistudio.google.com/apikey) (Gemini, compatible OpenAI).
3. `cp llm/.env.example llm/.env` puis remplir `LLM_API_KEY`. Le fichier `.env` n'est jamais commité.

```bash
python -m llm doctor          # vérifie Node, le moteur et le modèle
python -m llm --provider mock doctor   # tout hors ligne, sans clé
```

Fournisseurs prêts à l'emploi (`LLM_PROVIDER`) : `gemini`, `groq`, `openrouter`, `mistral`,
`openai`, `lmstudio`, `ollama` (modèle local), `mock` (hors ligne, déterministe). Tout serveur
compatible « chat completions » marche avec `LLM_BASE_URL` et `LLM_MODEL`.

## 1. Du texte à la créature

```bash
python -m llm design "une araignée rapide" "un scarabée trapu qui pousse fort"
```

Le modèle écrit un **plan de corps** sémantique (torse, paires de pattes, cou, queue, amplitude
des foulées...) plutôt que le génome brut, plus facile à raisonner pour lui. Le plan passe ensuite
par trois filets :

1. **validation de structure** (nombre de pièces, indices de segments, types de membres) : les
   erreurs sont renvoyées au modèle mot pour mot, qui corrige (boucle d'auto-réparation) ;
2. **bornes** du cœur (`LIMITS` de `genome.ts`, lues en direct) : valeurs ramenées et signalées ;
3. **simulation** : le corps doit tenir debout sans faire diverger la physique.

La démarche est enfin réglée par évolution, corps figé. Le fichier produit
(`llm/out/creatures/*.json`) a le format de `data/creatures/<id>.json` : l'arène le charge tel quel.

## 2. Récompenses écrites par le LLM (Eureka)

```bash
python -m llm eureka "sauter le plus haut possible" --creature llm/out/creatures/xxx.json
python -m llm eureka "pivoter sur place comme une toupie" --iterations 4 --samples 4
python -m llm eureka "pousser l'adversaire hors du ring" --mode sumo
```

1. Le LLM écrit d'abord un **juge** `score(m)` de l'objectif à partir des mesures de fin
   d'épisode. Il reste fixe pendant toute la recherche.
2. Il propose plusieurs récompenses denses `reward(s, prev)` en JavaScript, qui reçoivent
   l'état de la créature 30 fois par seconde (position, vitesse, cap, redressement, contacts,
   effort, cible, ring, adversaire...).
3. Chaque récompense est compilée dans un **bac à sable** (`node:vm` : ni `require`, ni réseau,
   limite de temps, sorties non finies refusées), puis la démarche est optimisée sous cette
   récompense (stratégie évolutionnaire (1+λ)).
4. Le juge note le comportement sur une graine jamais vue pendant l'optimisation.
5. **Réflexion** : le LLM reçoit l'évolution de chaque composante pendant l'optimisation, les
   mesures finales et les échecs des autres candidates, diagnostique (composante dominante,
   faille exploitée...) et réécrit. On garde la meilleure, on recommence.

Une récompense écrite à la main sert de **référence** : le rapport (`llm/out/eureka/<objectif>/`)
dit combien le LLM fait mieux ou moins bien qu'un humain, itération par itération.

La signature `reward(s, prev) -> { composante: valeur }` est volontairement celle d'un
environnement d'apprentissage par renforcement : les mêmes récompenses peuvent servir à
entraîner les réseaux de neurones (PPO) au lieu de l'optimiseur de démarche.

## 3. Évolution guidée par LLM

```bash
python -m llm evolve --generations 12
```

On part de quelques espèces de l'archive MAP-Elites (`data/evolution.json`). À chaque
génération, le LLM lit les cinq meilleures (plan + score) et propose une nouvelle créature avec
son raisonnement. La même boucle tourne avec les mutations aléatoires du cœur et le même budget :
`llm/out/llm-evolution.json` contient les deux courbes de record, pour une comparaison honnête.

## 4. Commentateur

```bash
python -m llm comment a.json b.json --seed 3 --style sport   # ou docu, science
python -m llm comment a.json b.json --mode run               # course
```

Un détecteur à règles extrait les moments forts du match (premier contact, créature au bord
du ring, chute, changement de tête, ring qui rétrécit, fin). Le LLM ne reçoit que ces **faits
mesurés** : il habille, il n'invente pas l'issue. Sans réseau, des phrases types prennent le relais.

Le moteur est déterministe : l'arène web peut rejouer exactement le même match (mêmes créatures,
même graine) et afficher chaque réplique à son horodatage.

## API pour l'arène web

```bash
python -m llm serve            # http://127.0.0.1:8765, CORS ouvert
```

| Route | Corps | Réponse |
|---|---|---|
| `GET /api/health` | | fournisseur, modèle, compteurs |
| `GET /api/creatures` | | créatures dessinées par le LLM |
| `POST /api/design` | `{prompt, tune?}` | créature (format `data/creatures`) |
| `POST /api/commentary` | `{creatures: [c, c], mode?, seed?, seconds?, style?}` | `{lines: [{t, text, kind}], events, winner}` |
| `POST /api/live` | `{frames, creatures, mode?, style?, said?}` | `{line}` : une réplique sur les dernières images |
| `POST /api/eureka` | `{objective, creature?, mode?, iterations?, samples?, evaluations?}` | `{job}` |
| `GET /api/jobs/<id>` | | `{status, log, result}` |

Une image (`frames[i]`) a la forme renvoyée par le pont :
`{t, ring, gap, agents: [{x, y, z, speed, upright, effort, progress, margin}]}`.

## Tests

```bash
python -m unittest discover -s llm/tests -t .
```

Ils tournent hors ligne avec le fournisseur `mock` et le vrai moteur : auto-réparation du JSON,
bornes du plan de corps, bac à sable des récompenses (accès interdits, boucle infinie, `NaN`),
boucle Eureka complète, détection des moments d'un match.

## Fichiers

```
llm/
  bridge/sim.mjs     pont Node : check, evaluate, rollout, optimize, match, score, mutate
  config.py          réglages (.env), préréglages des fournisseurs
  providers.py       clients OpenAI-compatible, Ollama ; reprises, cache, comptage des jetons
  mock.py            fournisseur factice déterministe
  jsonio.py          extraction du JSON, boucle d'auto-correction
  morphology.py      plan de corps <-> génome
  prompts.py         consignes des modèles
  designer.py        texte -> créature
  eureka.py          récompenses écrites par LLM, réflexion
  llm_evolution.py   LLM comme opérateur de mutation
  commentator.py     moments forts + répliques
  server.py          API HTTP
  cli.py             ligne de commande (python -m llm ...)
```

## Pistes

- Entraîner les politiques PPO du projet avec les récompenses Eureka, et comparer à la main.
- Pilotage en langage naturel : « va chercher la balle puis reviens », traduit par le LLM en
  suite de cibles pour le mode `chase`.
- Juge visuel : un modèle multimodal note des captures du match plutôt que des mesures.
- Petit modèle local affiné (LoRA) sur les plans de corps qui ont le mieux marché.
