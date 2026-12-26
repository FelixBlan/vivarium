# MAP-Elites jugé par un modèle de vision

Axes : **toujours au sol ↔ souvent en l'air (galop, bonds)** (horizontal), **trapu et bas ↔ élancé et haut** (vertical, bas → haut)
Modèle `gemini-3.5-flash` · 62 créatures notées · 8 cases remplies

![élites](mosaic.png)

| case | vitesse (m/s) | nom donné par le modèle | description du modèle |
|---|---|---|---|
| (1, 0) | 2.39 | Basculeur | Rampe en basculant le corps d'avant en arrière. |
| (1, 1) | 2.32 | Pulsar | Poussée latérale saccadée à l'aide de membres courts. |
| (2, 0) | 2.28 | Bascule | Oscille sur place en basculant le torse. |
| (2, 1) | 2.08 | Bipède | Marche sur ses membres avec une allure sautillante |
| (2, 2) | 1.53 | Echassier | Marche sur ses longues pattes en restant verticale. |
| (0, 1) | 0.80 | Glisseur | Glisse sur le ventre en poussant des pattes |
| (0, 0) | 0.63 | Glisseur | Rampe lentement en glissant sur le sol |
| (1, 2) | -0.44 | Gigant | Bascule violemment en avant avec des membres rigides. |

## Contrôles

Re-notation de 8 élites dans un autre ordre : écart moyen par axe —, 0.19 (échelle 0-1), même case dans 38 % des cas.

Corrélation de Spearman entre chaque axe et des mesures physiques (8 élites) :

| axe | meanHeight | restHeight | airborneFrac | meanSpeed | meanEffort | fallenFrac | parts | mass |
|---|---|---|---|---|---|---|---|---|
| toujours au sol ↔ souvent en l'air (galop, bonds) | -0.12 | +0.20 | +0.98 | +0.49 | -0.44 | -0.49 | -0.22 | -0.43 |
| trapu et bas ↔ élancé et haut | -0.05 | +0.53 | +0.19 | -0.47 | +0.07 | +0.15 | +0.40 | -0.01 |

## Créatures dessinées par le LLM pour les cases vides

4 demandes, 3 créatures valides, 0 tombées dans la case visée.

| case visée | case obtenue | créature |
|---|---|---|
| (1, 2) | échec | HTTP 503 sur https://generativelanguage.googleapis.com/v1bet |
| (2, 2) | (0, 1) | Leaping Stride |
| (0, 2) | (0, 1) | Stiltstrider |
| (0, 2) | (0, 1) | Stiltstrider |

Réglages : graine 1, 15 graines de départ, 12 générations de 4 enfants, grille 3×3, 2 notation(s) moyennée(s) par créature, dessin LLM toutes les 3 générations.
