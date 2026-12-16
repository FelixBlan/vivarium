# Visualiseur web de Vivarium

Interface 3D en direct : les créatures du cœur (`src/core/`) courent, poursuivent une cible et
se battent au sumo, l'évolution tourne en arrière-plan et les résultats d'entraînement sont tracés.

Écrit en **TypeScript strict**, sans framework ni bibliothèque : moteur de rendu WebGL2 maison
(capsules instanciées, ombres portées, ciel procédural), graphiques sur canevas, Web Worker.

## Lancer

```bash
npm start            # depuis la racine du dépôt, puis http://localhost:8080/web/
npx tsc -p web       # vérification des types du visualiseur
```

Le serveur retire les types à la volée : aucune étape de compilation.

## Pages

| Page | Contenu |
| --- | --- |
| **Atelier** | Créatures dessinées par un LLM à partir d'une phrase, et Eureka : récompenses écrites et corrigées par le LLM, comparées à une récompense humaine. |
| **Arène** | Course, poursuite (cible déplaçable au clic) et sumo. Outils : suivre une créature, la bousculer, lui lancer des ballons. Grand prix des six plus rapides, ralenti et accéléré, caméra suivie, libre ou cinéma, photo PNG. Panneau en direct : vitesse, effort de chaque articulation, activations du réseau de neurones. |
| **Évolution** | Carte MAP-Elites des espèces (cliquer une case pour voir la créature courir), évolution en direct dans un Web Worker, courbes record et moyenne, journal des records. |
| **Laboratoire** | Courbes d'apprentissage par renforcement (poursuite, sumo) et tournoi de sumo : classement Elo et matrice des victoires. |

## Fonctions IA (modèles de langage)

Elles parlent au serveur de `llm/` (`npm run llm`, port 8765 ; sans clé : `npm run llm -- --provider mock serve` ; autre adresse : `?llm=http://hôte:port`).

- **Décrire une créature** (barre en haut de l'arène, ou Atelier) : une phrase devient une créature jouable qui apparaît aussitôt dans l'arène.
- **Commentateur** : le serveur rejoue le même match (moteur déterministe, même graine) et ses répliques s'affichent en sous-titres au bon moment. Trois tons : sport, documentaire, scientifique.
- **Eureka** (Atelier) : le modèle écrit le juge et les fonctions de récompense, les corrige par réflexion ; la page montre le journal en direct, le score par itération face à la récompense humaine, les composantes et le code.

Si le serveur est arrêté, la page le signale, désactive ces fonctions et un commentateur à règles prend le relais : tout le reste fonctionne.

Raccourcis : `/` décrire une créature, `Espace` pause, `R` relancer, `B` ballon, `P` photo, `C` caméra, `1` à `4` pages.

## Architecture

```
web/
├── index.html
├── css/style.css
└── src/
    ├── app.ts          interface et boucle principale (pas fixe de 1/60 s)
    ├── studio.ts       Atelier : création par la parole, Eureka
    ├── commentary.ts   sous-titres du commentateur (LLM ou règles)
    ├── llm.ts          client de l'API LLM, avec repli si le serveur est absent
    ├── renderer.ts     WebGL2 : capsules instanciées, carte d'ombre, sol, ciel, tone mapping
    ├── scene.ts        état du cœur -> instances, caméra, sélection au rayon, traces, poussière
    ├── charts.ts       courbes, carte de chaleur, matrice, réseau de neurones
    ├── core.ts         chargement du cœur et des fichiers data/
    ├── evo-worker.ts   évolution en arrière-plan
    ├── mock-core.ts    doublure du cœur conforme à docs/INTERFACE.md
    ├── math.ts         vecteurs, quaternions, matrices
    └── types.ts        types du contrat cœur / affichage
```

Le visualiseur ne dépend que du contrat de `docs/INTERFACE.md`. Si le cœur ou les fichiers de
`data/` manquent, il bascule sur une doublure et des données de démonstration, signalées dans la
barre du haut : la page reste toujours utilisable.

## Choix graphiques

L'interface est volontairement sobre, façon carnet de laboratoire : fond papier clair, encre presque noire, un rouge-orangé pour signaler et un bleu pour les données. Pas d'effets de verre, de halos ni de dégradés décoratifs. Les titres sont en serif, le reste dans la police du système, et la scène 3D est éclairée en plein jour avec des couleurs mates.
