# MAP-Elites jugé par un modèle de vision

Axes : **rampe au sol ↔ galope en bondissant** (horizontal), **trapu et bas ↔ élancé et haut** (vertical, bas → haut)
Modèle `gemini-3.5-flash` · 40 créatures notées · 7 cases remplies

![élites](mosaic.png)

| case | vitesse (m/s) | description du modèle |
|---|---|---|
| (3, 2) | 4.29 | Bipulsion ondulante de créature allongée à pattes multiples |
| (2, 2) | 4.25 | Déplacement quadrupède bas avec flexions dorsales légères |
| (0, 1) | 1.00 | Avance à plat ventre par poussées courtes. |
| (1, 1) | 0.90 | Rampe maladroitement au ras du sol |
| (1, 2) | 0.80 | Rampe maladroitement en glissant sur le ventre. |
| (2, 1) | -0.07 | Se redresse puis se traîne et bascule sur le sol. |
| (0, 2) | -0.10 | Roulade chaotique au sol |

## Contrôles

Re-notation de 7 élites dans un autre ordre : écart moyen par axe 0.20, 0.10 (échelle 0-1), même case dans 0 % des cas.

Corrélation de Spearman entre chaque axe et des mesures physiques (7 élites) :

| axe | meanHeight | restHeight | airborneFrac | meanSpeed | meanEffort | fallenFrac | parts | mass |
|---|---|---|---|---|---|---|---|---|
| rampe au sol ↔ galope en bondissant | +0.73 | +0.71 | +0.24 | +0.60 | -0.71 | -0.52 | +0.77 | +0.35 |
| trapu et bas ↔ élancé et haut | +0.48 | +0.89 | +0.61 | +0.22 | -0.78 | +0.21 | +0.49 | -0.26 |

Réglages : graine 1, 10 graines de départ, 10 générations de 4 enfants, grille 5×5.
