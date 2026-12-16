# Vivarium


**Décrivez une créature en une phrase : un LLM dessine son corps, d'autres appels au LLM écrivent ses fonctions de récompense, proposent des mutations et commentent ses matchs, dans un moteur physique 3D écrit de zéro.**

Autour de cette couche LLM, des créatures virtuelles évoluent, apprennent à poursuivre une cible par renforcement et s'affrontent au sumo. Le même code de simulation sert à l'entraînement et à l'affichage dans le navigateur.

## Ce qu'on peut faire

- **Créer par la parole** : « un scarabée trapu qui pousse fort » devient une créature jouable. Les erreurs du modèle lui sont renvoyées pour qu'il les corrige, puis le corps est vérifié en simulation.
- **Faire écrire des récompenses** : le LLM écrit des fonctions de récompense en JavaScript, lit les mesures obtenues et les réécrit, dans l'esprit d'Eureka (Ma et al., 2023). Une récompense écrite à la main sert de référence.
- **Guider l'évolution** : le LLM lit les meilleures créatures et en propose une nouvelle. La même boucle tourne avec des mutations aléatoires, à budget égal, pour comparer.
- **Commenter un match** : le LLM reçoit uniquement des faits mesurés (contact, chute, sortie du ring) et rédige les répliques.
- **Jouer dans l'arène** : course, poursuite d'une cible déplacée au clic, sumo, bousculades et lancers de ballons.
- **Explorer** : carte des espèces, évolution en direct dans la page, courbes d'apprentissage et classement du tournoi.

## Démarrage rapide

Il faut Node 22.18 ou plus récent. Python 3.10 ou plus récent est nécessaire pour les LLM et l'entraînement.

```bash
npm start
```

Ouvrez ensuite l'adresse affichée. Le port par défaut est 8080, et le serveur en choisit un autre s'il est occupé. Aucune installation n'est requise : le projet n'a pas de dépendance npm à l'exécution.

Pour activer les fonctions LLM, lancez l'API dans un second terminal :

```bash
npm run llm -- --provider mock serve   # hors ligne, sans clé, réponses factices
npm run llm                            # avec un vrai modèle
```

Pour un vrai modèle, copiez [`llm/.env.example`](llm/.env.example) vers `llm/.env` et renseignez la clé. Les fournisseurs, les commandes et l'API sont décrits dans [`llm/README.md`](llm/README.md). Sans cette API, le reste de l'interface fonctionne.

## Comment ça marche

```mermaid
flowchart LR
  LLM["Couche LLM (Python)<br/>corps, récompenses, mutations, commentaires"]
  EVO["Évolution<br/>MAP-Elites"]
  RL["Renforcement (PyTorch)<br/>PPO, ligue de sumo"]
  TR["Distillation<br/>Transformer universel"]
  CORE["Cœur physique partagé<br/>TypeScript"]
  WEB["Navigateur<br/>WebGL2"]
  EVO -->|espèces| RL -->|experts| TR
  EVO -->|archive| LLM
  LLM <--> CORE
  EVO <--> CORE
  RL <--> CORE
  TR <--> CORE
  CORE --> WEB
  LLM -->|API HTTP| WEB
```

Le cœur (`src/core/`) est du TypeScript strict sans dépendance. Node l'exécute pour l'entraînement et le navigateur pour l'affichage. Python pilote des processus Node par des messages JSON. Le contrat entre les parties est dans [`docs/INTERFACE.md`](docs/INTERFACE.md).

## Les techniques

### MAP-Elites

L'évolution conserve la meilleure créature de chaque espèce, et non une seule championne. Une espèce est une case d'une grille de 8 × 10 : nombre de membres et masse. Le score est la vitesse vers l'avant, diminuée de pénalités pour la dérive, l'effort et le retournement. Une créature prometteuse passe deux essais, et seul le moins bon compte. Code : [`src/core/evolution.ts`](src/core/evolution.ts).

### PPO

Chaque créature sélectionnée reçoit un petit réseau (deux couches de 64 neurones) qui corrige sa démarche évoluée 30 fois par seconde. Il apprend à suivre une cible mobile malgré des bousculades aléatoires. PPO est écrit directement avec PyTorch, sans bibliothèque de renforcement. Code : [`python/vivarium/ppo.py`](python/vivarium/ppo.py).

### Ligue de sumo et Elo

Les créatures s'entraînent contre les versions actuelles et passées des autres. Un tournoi entre toutes les paires donne ensuite un classement Elo, estimé par maximum de vraisemblance et centré sur 1000. Code : [`python/vivarium/league.py`](python/vivarium/league.py).

### Transformer universel

Un perceptron a une entrée de taille fixe, donc il faut un réseau par corps. Ici, chaque degré de liberté devient un jeton, ce qui permet à un seul jeu de poids de piloter des morphologies différentes. Le Transformer (2 couches, 4 têtes, dimension 64) imite les experts PPO avec DAgger : l'élève agit, l'expert indique ce qu'il aurait fait. La passe avant est réécrite en TypeScript pour le navigateur, et un test vérifie qu'elle donne les mêmes sorties que PyTorch à 10⁻⁴ près. Code : [`universal.py`](python/vivarium/universal.py) et [`transformer.ts`](src/core/transformer.ts).

### Physique XPBD

Le moteur simule des capsules rigides reliées par des articulations, avec contacts, frottement et muscles à couple borné. Les contraintes sont résolues sur les positions, en 8 sous-pas par pas de 1/60 s. Code : [`src/core/physics.ts`](src/core/physics.ts).

## Résultats

**Évolution.** Sur 120 000 évaluations, les 80 cases de la grille sont remplies. Le meilleur score atteint 4,29 et la moyenne de l'archive 1,96 (en m/s, pénalités déduites). Ces valeurs viennent de `data/evolution.json`.

**Poursuite.** On mesure la vitesse moyenne vers une cible mobile et la part de chutes, avant et après PPO, sans bruit d'exploration.

*Mesures en cours : entraînement non terminé.*

**Sumo.** On mesure la part de victoires de chaque créature contre chaque autre et le classement Elo qui en découle.

*Mesures en cours : entraînement non terminé.*

**Transformer universel.** On compare sa vitesse de poursuite à celle du contrôleur évolué et de l'expert PPO sur les corps d'entraînement, puis à celle du seul contrôleur évolué sur des corps jamais vus.

*Mesures en cours : entraînement non terminé.*

Le dépôt ne contient pas encore de mesure comparative pour la couche LLM.

## Limites

- **Le modèle de muscle est simplifié.** Un muscle est un couple de rappel vers un angle visé, dont la force maximale croît avec le cube du rayon du membre. Il n'y a ni tendon, ni fatigue. Les résultats ne se transfèrent pas tels quels à un robot.
- **L'évolution a exploité deux fois des failles de la physique.** Nous les avons corrigées par trois mécanismes : une loi force-vitesse (un muscle qui se contracte vite tire moins fort), des butées qui empêchent une articulation de faire un tour complet, et une garde de rotation qui plafonne la vitesse angulaire et élimine les créatures qui la dépassent trop souvent. D'autres failles peuvent subsister.
- **Le juge d'Eureka est lui aussi écrit par le LLM.** Il reste fixe pendant la recherche, mais il peut mal traduire l'objectif demandé.
- **Les récompenses d'Eureka n'entraînent pas encore les réseaux PPO.** Elles optimisent la démarche par une stratégie évolutionnaire. PPO accepte un autre format de récompense, déclaratif, avec l'option `--reward`.
- **La page peut afficher des données de démonstration.** Elle le fait quand un fichier de `data/` manque, et le signale dans la barre du haut.

## Reproduire l'entraînement

Les étapes se lancent dans cet ordre. Elles utilisent presque tous les cœurs du processeur et réécrivent les fichiers de `data/`.

```bash
npm run evolve -- --evaluations 120000

cd python
pip install -e .
python -m vivarium select      # choisit des espèces rapides et variées
python -m vivarium chase       # PPO : poursuite
python -m vivarium sumo        # entraînement contre les autres créatures
python -m vivarium league      # tournoi et Elo
python -m vivarium universal   # distillation dans le Transformer
```

Sous Windows, si `python` ouvre le Microsoft Store, utilisez `py -m pip` et `py -m vivarium`. Une créature déjà entraînée à la poursuite est ignorée, sauf avec `chase --force`. `python -m vivarium chase --help` liste les réglages.

## Organisation du dépôt

```
src/core/          physique, créatures, génome, évolution, réseaux (Node et navigateur)
src/train/         évolution parallèle, environnements, simulateur piloté par Python
python/vivarium/   PPO, ligue de sumo, Transformer universel
llm/               création, récompenses, mutation et commentaires par LLM, API HTTP
web/               interface 3D WebGL2, sans framework
data/              archive de l'évolution, créatures et courbes d'apprentissage
test/              tests du cœur
docs/              contrat entre les parties
```

L'interface est détaillée dans [`web/README.md`](web/README.md).

## Tests

```bash
npm install          # TypeScript et types de Node, pour la vérification des types
npm run check        # types
npm test             # physique et créatures
npm run build        # site statique dans dist/

python -m unittest discover -s llm/tests -t .       # couche LLM, hors ligne
cd python && pip install -e ".[dev]" && python -m pytest -q
```

Les tests de physique comparent le moteur à la théorie : chute libre, distance de glissade, conservation de la quantité de mouvement. Les tests Python couvrent PPO, l'Elo et l'accord entre les réseaux TypeScript et PyTorch. L'intégration continue lance tous ces contrôles ([`ci.yml`](.github/workflows/ci.yml)).
