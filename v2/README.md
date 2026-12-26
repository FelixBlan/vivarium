# Vivarium v2

**On dessine une créature dans le navigateur. Un cerveau unique, qui n'a jamais été entraîné sur ce corps, essaie de la faire marcher.**

Pas d'apprentissage au moment du dessin, pas de réglage par créature : le même petit réseau de neurones pilote un chien, une araignée ou un gribouillis à trois pattes.

## Lancer

Il faut Node 22.18 ou plus récent. Rien d'autre à installer.

```sh
node v2/serve.ts
```

Puis ouvrir http://localhost:4321/ (si le port est pris, l'adresse réelle s'affiche dans le terminal).

- **À gauche, la planche** : tirer un trait depuis le corps ajoute un membre, les points se déplacent à la souris. Des exemples et un tirage au hasard sont proposés.
- **À droite, la simulation** : cliquer au sol donne une destination, cliquer sur la créature la bouscule.
- La créature est enregistrée dans l'adresse de la page : copier le lien suffit pour la partager.

`node v2/serve.ts --build` écrit un site statique dans `v2/dist`.

## Résultats

Le cerveau fourni a été entraîné sur 85 millions de pas de simulation, sur un PC portable, sans carte graphique. Mesures sur des corps qu'il n'a jamais vus :

| Lot | Vitesse | Essais avec chute | Corps qui avancent |
| --- | --- | --- | --- |
| Test final (36 corps, 12 essais chacun) | 1,53 m/s | 4 % | 35 / 36 |
| Les mêmes, avec des commandes nulles | 0,00 m/s | 61 % | 0 / 36 |
| Corps neufs (100, 4 essais) | 1,90 m/s | 21 % | 99 / 100 |
| Validation (16, 12 essais) | 1,13 m/s | 34 % | 12 / 16 |

Le lot de test a été mesuré une seule fois, à la fin, et n'a servi à aucun réglage. Celui de validation a servi à comparer les versions du cerveau.

Le point faible, ce sont les corps à deux pattes : l'autruche des exemples tombe à chaque fois.

## Comment ça marche

**Un nouveau corps à chaque épisode.** L'entraînement ne revoit pas une liste de créatures : chaque essai de 10 s tire un corps au hasard (`sim/body.ts`), le plus souvent à pattes, parfois franchement bizarre. La créature doit suivre un cap qui change et encaisser des bousculades. Mémoriser une démarche ne sert donc à rien. Les exemples de la page ne font pas partie de l'entraînement.

**Une articulation est décrite par son effet, pas par son nom.** Le cerveau ne reçoit jamais « genou avant gauche ». Pour chaque axe d'articulation, il reçoit surtout : si je tourne, dans quelle direction part le bout de mon membre ? S'y ajoutent l'angle, la vitesse, le contact au sol, la force disponible, etc. Tout est exprimé dans un repère lié au cap de la créature, et les longueurs sont rapportées à sa taille : la description a le même sens sur tous les corps (`sim/walker.ts`).

**Un petit Transformer.** Un jeton par axe d'articulation, plus un pour le corps entier. L'attention laisse les articulations se coordonner, quel que soit leur nombre (24 axes au plus). Il a environ 70 000 paramètres avec les réglages par défaut et décide 30 fois par seconde de l'angle visé par chaque articulation et du tempo d'une horloge interne.

**PPO sur plusieurs processus.** Chaque processus a son simulateur Node et sa copie du cerveau ; PyTorch calcule les gradients, qui sont moyennés entre eux (`train/train.py`).

**Une physique maison.** Moteur 3D de corps rigides par contraintes de position (XPBD), écrit sans bibliothèque : capsules, articulations, contacts avec frottement, muscles à couple limité (`sim/physics.ts`).

**Le même code des deux côtés.** La physique et les sens de la créature sont les mêmes fichiers TypeScript à l'entraînement et dans le navigateur. Seul le réseau existe en deux versions, PyTorch et TypeScript ; un test vérifie qu'elles donnent les mêmes sorties.

| Dossier | Contenu |
| --- | --- |
| `sim/` | corps, physique, sens, exercice d'entraînement, passe avant du cerveau, mesure |
| `train/` | réseau, PPO, export |
| `web/` | planche à dessin, scène 3D (WebGL2), `brain.json` (le cerveau utilisé par la page) |
| `test/` | tests |

## Réentraîner

Il faut Python 3.10 ou plus récent, avec `numpy` et `torch`. Tout se passe sur le processeur. Sous Windows, remplacer `python` par `py` si besoin.

```sh
python v2/train/train.py --name essai --minutes 60 --workers 8
python v2/train/export.py essai v2/web/brain.json
```

La première commande enregistre régulièrement un point de reprise dans `v2/runs/` ; la relancer continue l'entraînement. La seconde remplace le cerveau de la page. Sans second argument, elle écrit `v2/runs/essai.json`.

## Mesurer

```sh
node v2/sim/measure.ts v2/web/brain.json neufs
```

Lots de corps disponibles :

- `neufs` : 100 corps à pattes, tirés par le générateur d'entraînement avec une graine réservée à la mesure ;
- `v2/data/validation.json` et `v2/data/test.json` : 16 et 36 corps venus d'une évolution, d'une autre famille que ceux de l'entraînement. Le second ne sert qu'à la mesure finale ;
- `bizarres` : 100 corps sans aucune garantie de tenir debout ;
- `presets` : les exemples de la page ;
- ou le chemin d'un fichier JSON contenant une liste de corps.

Chaque corps fait 4 essais de 10 s (troisième argument pour changer), sans bousculade. Après une chute, le reste de l'essai compte comme immobile. Le script affiche la vitesse moyenne dans la direction demandée, cette vitesse rapportée à l'allure naturelle du corps (calculée d'après sa taille), le taux de chutes et le nombre de corps qui avancent à plus de 0,2 m/s. Mettre `rien` à la place du cerveau mesure des commandes nulles, comme point de comparaison.

## Tester

```sh
npm run v2:test
npm ci && npm run v2:check
```

La seconde ligne vérifie les types ; c'est la seule à demander l'installation des dépendances de développement.

## Limites

- Rien ne garantit qu'un dessin marche : certains corps tombent, se traînent ou n'avancent pas. Dans la page, une créature restée renversée est remise debout.
- « Jamais vu » veut dire un corps nouveau, pas n'importe quoi : les corps d'entraînement viennent d'un générateur écrit à la main, et le cerveau est moins préparé à ce qui s'en éloigne.
- 24 axes d'articulation et 24 pièces au plus, membres de 3 segments au plus sur la planche.
- Sol plat uniquement, sans obstacle ni relief.
- La physique est simplifiée : effet gyroscopique négligé, muscles idéalisés dont la force dépend de l'épaisseur du membre, avec un minimum garanti pour que les pattes puissent porter le corps. Rien n'a été essayé sur un vrai robot.
