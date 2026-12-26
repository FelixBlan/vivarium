# MAP-Elites jugé par un modèle de vision

Axes : **rampe au sol ↔ galope en bondissant** (horizontal), **trapu et bas ↔ élancé et haut** (vertical, bas → haut)
Modèle `gemini-3.5-flash` · 58 créatures notées · 7 cases remplies

![élites](mosaic.png)

| case | vitesse (m/s) | description du modèle |
|---|---|---|
| (1, 1) | 2.32 | Béquillage ondulant et bas avec appui sur pattes courtes. |
| (0, 0) | 2.28 | Oscille et rampe au sol de manière rigide. |
| (1, 0) | 2.27 | Avance en rampant par vagues successives |
| (2, 1) | 1.77 | Bipède rebondissant haut sur ses jambes |
| (0, 1) | 0.83 | Rampe maladroitement en glissant sur le ventre. |
| (1, 2) | 0.41 | Créature allongée basculant et pivotant de manière erratique. |
| (2, 0) | -0.57 | Chute en avant avec des mouvements amples et désordonnés. |

## Contrôles

Re-notation de 7 élites dans un autre ordre : écart moyen par axe 0.11, 0.17 (échelle 0-1), même case dans 29 % des cas.

Corrélation de Spearman entre chaque axe et des mesures physiques (7 élites) :

| axe | meanHeight | restHeight | airborneFrac | meanSpeed | meanEffort | fallenFrac | parts | mass |
|---|---|---|---|---|---|---|---|---|
| rampe au sol ↔ galope en bondissant | +0.36 | +0.79 | +0.07 | -0.32 | +0.11 | +0.61 | +0.22 | -0.66 |
| trapu et bas ↔ élancé et haut | +0.68 | +0.57 | -0.64 | -0.32 | +0.43 | -0.20 | +0.38 | +0.16 |

## Créatures dessinées par le LLM pour les cases vides

4 demandes, 3 créatures valides, 0 tombées dans la case visée.

| case visée | case obtenue | créature |
|---|---|---|
| (2, 2) | (0, 0) | Gallopius |
| (2, 0) | (0, 1) | Bounder |
| (2, 0) | (1, 1) | Bonds-ras |
| (0, 2) | échec | HTTP 503 sur https://generativelanguage.googleapis.com/v1bet |

Réglages : graine 1, 15 graines de départ, 12 générations de 4 enfants, grille 3×3, 2 notation(s) moyennée(s) par créature, dessin LLM toutes les 3 générations.
