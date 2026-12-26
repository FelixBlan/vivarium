# `llm/` : des modèles de langage dans la boucle de l'évolution

Cette couche met des LLM au cœur du projet, à cinq endroits :

| Module | Ce que fait le LLM | Idée de recherche |
|---|---|---|
| `designer.py` | Transforme une phrase (« un scarabée trapu qui pousse fort ») en créature valide et jouable | génération structurée + auto-réparation |
| `eureka.py` | Écrit des fonctions de récompense en JavaScript, les voit échouer, les corrige | Eureka (Ma et al., 2023) : *reward design* par LLM avec *reward reflection* |
| `llm_evolution.py` | Sert d'opérateur de mutation : lit les meilleures créatures et en propose une meilleure | ELM (Lehman et al., 2022), OPRO (Yang et al., 2023) |
| `curriculum.py` | Invente lui-même les tâches suivantes (en code : environnement, récompense, critère de réussite) | OMNI-EPIC (Faldor et al., 2024) : apprentissage ouvert |
| `vision_elites.py` | Regarde les créatures bouger et les classe sur des axes en langage naturel (« rampe ↔ galope ») | QDAIF / QDHF : qualité-diversité guidée par un modèle |

Tout est en Python standard (aucun `pip install`), et parle au moteur physique de `src/core`
par un petit pont Node (`bridge/sim.mjs`). Le fournisseur LLM est interchangeable.

```mermaid
flowchart LR
  P[Phrase] --> D[designer] --> C[(créature JSON)]
  C --> E[eureka] --> R[(récompense + créature entraînée)]
  A[(archive MAP-Elites)] --> V[llm_evolution] --> C
  C --> U[curriculum] --> T[(arbre de compétences)]
  C --> W[vision_elites] --> G[(grille d'espèces jugée à l'œil)]
  subgraph Node
    B[bridge/sim.mjs] --- core[src/core]
  end
  D & E & V & U & W -. requêtes JSON .-> B
```

## Installation

1. Python : sous Windows, installe-le depuis [python.org](https://www.python.org/downloads/) en cochant
   « Add python.exe to PATH » (la commande `python` du Microsoft Store n'est qu'un raccourci vide).
   Node 22 ou plus récent (déjà requis par le projet) et Python 3.10 ou plus récent.
2. Une clé d'API pour un modèle. La plus simple : une clé gratuite
   [Google AI Studio](https://aistudio.google.com/apikey) (Gemini, compatible OpenAI). Modèle par défaut `gemini-3.5-flash`, avec bascule automatique
   sur des modèles de secours si Google est saturé.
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

## 4. Curriculum ouvert (OMNI-EPIC)

```bash
python -m llm curriculum --creature llm/out/creatures/xxx.json --tasks 6
```

Le LLM lit l'archive des tâches déjà apprises ou ratées et invente la suivante, **en code** :
un scénario d'environnement (`scenario(s, api)` : lancer des ballons, bousculer, déplacer la
cible), une récompense, un score de réussite et un seuil. Un second appel joue le « modèle
d'intérêt » et rejette les simples variations. La créature repart du comportement appris sur la
tâche parente ; en cas d'échec, une passe de réflexion façon Eureka réécrit la récompense.
Le rapport (`llm/out/curriculum/`) dessine l'arbre des compétences.

## 5. MAP-Elites jugé par un modèle de vision

```bash
python -m llm vision --axis "rampe au sol:galope en bondissant" --axis "trapu et bas:élancé et haut"
# un axe peut aussi être mesuré par la physique : metric:<mesure>:<min>:<max>:<pôle gauche>:<pôle droit>
python -m llm vision --axis "metric:airborneFrac:0:0.4:au sol:en l'air" --axis "trapu et bas:élancé et haut"
```

Chaque créature est filmée (planche PNG : vue de côté et de dessus sur 4 s, rendue en Python pur),
puis le modèle de vision la place sur chaque axe décrit en langage naturel. L'archive garde la
plus rapide de chaque case : une faune variée selon des critères qu'aucune formule ne capture
simplement. Sortie : `llm/out/vision-elites/` (grille en image + descriptions du modèle).

## Premiers résultats (Gemini 3.5 Flash)

Eureka « sauter le plus haut possible, comme une puce », sur Scarabattant, refait avec une mesure
corrigée : le gain de hauteur est compté **après 1 s de mise en place** (avant, la créature tombe de
sa hauteur d'apparition, ce qui faussait la hauteur maximale), la référence est une **récompense de
saut écrite à la main** (`llm/baselines/saut_recompense.js`), les récompenses sont choisies par un
**juge humain fixe** (`llm/baselines/saut_juge.js` : gain de hauteur × part du temps debout), et la
comparaison finale réentraîne chaque récompense avec **3 graines d'optimisation**.

| Moyenne ± écart-type sur 3 graines | Récompense humaine | Récompense du LLM |
|---|---|---|
| Gain de hauteur (m), le juge humain | 0,151 ± 0,089 | 0,147 ± 0,077 |
| Part du temps en l'air | 2,1 % | 5,4 % |
| Part du temps sur le dos | 0 % | 0 % |

**Résultat : pas de différence mesurable.** Pendant la recherche (graine 1), la réflexion faisait
passer le meilleur score de 0,099 à 0,249 m contre 0,064 m pour la récompense humaine ; sur d'autres
graines, cet avantage disparaît. La boucle a donc surtout choisi la récompense qui avait de la chance
sur la graine de sélection : il faudra sélectionner sur plusieurs graines et donner plus de budget
d'optimisation. Le juge écrit par le LLM (rapporté, non utilisé pour choisir) note les deux à
égalité lui aussi. La version précédente de cette expérience (« 1,112 contre 0,552 ») mesurait le
temps passé en l'air, pas la hauteur, et est remplacée par celle-ci.

Données : `llm/out/eureka/sauter-le-plus-haut-possible-comme-une-p/report.json` (récompenses
candidates, scores des deux juges, mesures par graine, modèle `gemini-3.5-flash`, budget). Commande :
`python -m llm eureka "sauter le plus haut possible, comme une puce" --creature llm/out/creatures/llm-scarabattant-1.json
--iterations 3 --samples 3 --evaluations 150 --baseline llm/baselines/saut_recompense.js --judge llm/baselines/saut_juge.js`
(8 s par épisode, graine de recherche 1, comparaison sur les graines 1, 2, 3).

Curriculum ouvert sur Scarabattant (créature dessinée par Gemini) : Gemini a inventé 4 tâches,
2 apprises (« Marche avant fondamentale », puis « Marche avec obstacles balistiques », où des
ballons sont lancés sur la créature), 2 encore trop dures (« Course rapide », « Premier virage
guidé »), qui orientent la suite. Voir `llm/out/curriculum/archive.json` (réglages, code de chaque tâche,
scores et seuils). Les quatre créatures dessinées par Gemini sont dans `llm/out/creatures/`.

MAP-Elites et modèle de vision (`gemini-3.5-flash`). Trois essais, données dans
`llm/out/vision-elites/`, `-v2/` et `-v3/` (`archive.json` : réglages, notes, mesures, descriptions,
contrôles ; `mosaic.png` : la grille).

| | Essai 1 | Essai 2 | Essai 3 |
|---|---|---|---|
| Axe « galop » | vision | vision | **mesuré** : part du temps sans contact au sol, 0 à 40 % |
| Axe « trapu ↔ élancé » | vision | vision | vision |
| Grille | 5×5 | 3×3 | 3×3 |
| Notations moyennées par créature | 1 | 2 | 2 |
| Créatures de départ | 8 meilleures de l'archive + 2 dessinées par Gemini | 12 réparties sur l'archive + 3 dessinées | idem essai 2 |
| Générations × enfants | 10 × 4 | 12 × 4, dont 1 créature dessinée par Gemini pour une case vide toutes les 3 générations | idem essai 2 |
| Créatures notées / appels au modèle | 40 / 15 | 58 / 45 | 62 / 46 |
| Cases remplies | 7 / 25 | 7 / 9 | **8 / 9** |
| Re-notation : même case | 0 % (~4 % au hasard) | 29 % (~11 % au hasard) | 38 % (~33 % au hasard : seul l'axe vision peut bouger) |

Ce que ça montre :
- **Mesurer le galop au lieu de le juger à l'œil règle le problème de cet axe** : il est exact et
  reproductible par construction, et la grille se remplit mieux (8 cases sur 9). Le coin « souvent
  en l'air et élancé », vide avant, est occupé par une créature qui avance vraiment (« Echassier »,
  1,53 m/s, en l'air 46 % du temps). Limite : « sans contact au sol » compte aussi les créatures qui
  basculent en rebondissant (« Bascule », en l'air 57 % du temps, oscille sur place).
- **L'axe jugé par Gemini reste peu fiable.** À l'essai 3, refaire noter les élites ne les replace
  dans la même case guère plus souvent que le hasard, et l'axe « élancé » suit moins bien la hauteur
  réelle qu'avant (+0,53 avec la hauteur au repos, −0,05 avec la hauteur moyenne, 8 élites). À
  l'essai 2 il la suivait mieux (+0,68) : avec si peu d'élites, ces corrélations varient beaucoup.
- **Gemini sait décrire et nommer** (« Echassier : marche sur ses longues pattes en restant
  verticale », « Glisseur : glisse sur le ventre en poussant des pattes ») : c'est le rôle qu'on lui
  garde.
- **Gemini ne sait pas encore dessiner pour une case** : 0 créature dans la case visée sur 3 à
  l'essai 2 et 0 sur 3 à l'essai 3 (une demande par essai a échoué, Google était surchargé).

Conclusion pratique : axes de diversité mesurés par la physique, modèle de vision pour décrire et
nommer. Pour qu'un axe jugé à l'œil devienne fiable, il faudrait des images de référence notées
(ancres) ou plusieurs juges. Commande de l'essai 3 (graine 1) : `python -m llm vision --axis
"metric:airborneFrac:0:0.4:toujours au sol:souvent en l'air (galop, bonds)" --axis "trapu et
bas:élancé et haut" --bins 3 --ratings 2 --seeds 12 --generations 12 --design-every 3 --creature
llm/out/creatures/llm-scarabattant-1.json --creature llm/out/creatures/llm-arachnida-veloce-2.json
--creature llm/out/creatures/llm-girafeau-4.json --out llm/out/vision-elites-v3`.

## API pour l'arène web

```bash
python -m llm serve            # http://127.0.0.1:8765, CORS limité à localhost
```

| Route | Corps | Réponse |
|---|---|---|
| `GET /api/health` | | fournisseur, modèle, compteurs |
| `GET /api/creatures` | | créatures dessinées par le LLM |
| `POST /api/design` | `{prompt, tune?}` | créature (format `data/creatures`) |
| `POST /api/eureka` | `{objective, creature?, mode?, iterations?, samples?, evaluations?}` | `{job}` |
| `GET /api/jobs/<id>` | | `{status, log, result}` |

## Tests

```bash
python -m unittest discover -s llm/tests -t .
```

Ils tournent hors ligne avec le fournisseur `mock` et le vrai moteur : auto-réparation du JSON,
bornes du plan de corps, bac à sable des récompenses (accès interdits, boucle infinie, `NaN`),
boucle Eureka complète.

## Fichiers

```
llm/
  bridge/sim.mjs     pont Node : check, evaluate, rollout, optimize, match, film, score, mutate
  config.py          réglages (.env), préréglages des fournisseurs
  providers.py       clients OpenAI-compatible, Ollama ; reprises, cache, comptage des jetons
  mock.py            fournisseur factice déterministe
  jsonio.py          extraction du JSON, boucle d'auto-correction
  morphology.py      plan de corps <-> génome
  prompts.py         consignes des modèles
  designer.py        texte -> créature
  eureka.py          récompenses écrites par LLM, réflexion
  llm_evolution.py   LLM comme opérateur de mutation
  curriculum.py      curriculum ouvert (OMNI-EPIC)
  vision_elites.py   MAP-Elites à axes notés par un modèle de vision
  render.py          rendu PNG sans dépendance
  server.py          API HTTP
  cli.py             ligne de commande (python -m llm ...)
```

## Pistes

- Entraîner les politiques PPO du projet avec les récompenses Eureka, et comparer à la main.
- Pilotage en langage naturel : « va chercher la balle puis reviens », traduit par le LLM en
  suite de cibles pour le mode `chase`.
- Juge visuel : un modèle multimodal note des captures du match plutôt que des mesures.
- Petit modèle local affiné (LoRA) sur les plans de corps qui ont le mieux marché.
