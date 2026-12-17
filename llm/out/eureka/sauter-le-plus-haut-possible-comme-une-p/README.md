# Eureka : sauter le plus haut possible, comme une puce

Modèle : `gemini-3.5-flash` · mode `run` · 3 itérations × 3 récompenses × 150 essais · 792.5 s

## Score de réussite (écrit par le LLM, fixe)

```javascript
function score(m) {
  if (m.broken) return -1000;

  // Hauteur de saut nette (maxHeight - restHeight) est le critère principal
  const jump = Math.max(0, m.jumpHeight);

  // Score principal basé sur la hauteur de saut
  let s = jump * 100;

  // Bonus supplémentaire sur la hauteur maximale absolue atteinte
  s += Math.max(0, m.maxHeight) * 10;

  // Bonus pour le temps passé dans les airs (caractéristique d'une puce)
  s += m.airborneFrac * 15;

  // Pénalité importante pour le temps passé renversé/sur le dos
  s -= m.fallenFrac * 20;

  // Légère pénalité d'effort pour favoriser la nervosité et l'efficacité du saut
  if (m.meanEffort !== undefined) {
    s -= m.meanEffort * 0.1;
  }

  return s;
}
```

## Progression

| itération | scores des candidates | meilleur |
|---|---|---|
| 1 | 0.099, 0.092, 0.080 | 0.099 |
| 2 | 0.249, 0.249, 0.088 | 0.249 |
| 3 | 0.022, 0.249, 0.009 | 0.249 |

Sélection des récompenses : juge humain.

## Juge humain (fixe)

```javascript
// Juge humain fixe de l'objectif « sauter haut » : gain de hauteur réel du centre de masse
// (après 1 s de mise en place), réduit par la part du temps passée sur le dos.
function score(m) {
  if (m.broken || m.jumpHeight === null) return -1;
  return m.jumpHeight * (1 - m.fallenFrac);
}

```

## Comparaison sur 3 graines d'optimisation (1, 2, 3)

| | récompense humaine | récompense du LLM |
|---|---|---|
| juge humain | 0.151 ± 0.089 | 0.147 ± 0.077 |
| juge écrit par le LLM | 20.370 ± 9.119 | 20.671 ± 8.146 |
| gain de hauteur (m) | 0.151 ± 0.089 | 0.147 ± 0.076 |
| hauteur max après 1 s (m) | 0.501 ± 0.051 | 0.519 ± 0.022 |
| part du temps en l'air | 0.021 ± 0.021 | 0.054 ± 0.021 |
| part du temps sur le dos | 0.000 ± 0.000 | 0.000 ± 0.000 |
| vitesse vers +X (m/s) | 0.309 ± 0.140 | -0.071 ± 0.125 |

Récompense humaine :

```javascript
// Récompense de saut écrite à la main : la référence humaine pour l'objectif « sauter haut ».
// Monter vite, être haut une fois la mise en place passée, sans finir sur le dos.
function reward(s, prev) {
  const settled = s.t >= 1 ? 1 : 0;
  return {
    elan: 2 * Math.max(0, s.vy) * settled * s.dt,
    hauteur: 4 * s.height * settled * s.dt,
    debout: 0.5 * s.upright * s.dt,
  };
}

```

Meilleure récompense du LLM (it2.1) :

### Analyse des résultats

1. **Échec du seuil d'altitude** : La composante `hauteur` est restée à `0.00` tout au long de l'entraînement. Le seuil `s.height - 0.6` était trop élevé (la créature a une hauteur de repos d'environ `0.30 m`). N'obtenant aucun signal pour cette composante, l'agent ne cherchait pas à s'élever.
2. **Exploitation locale de `vy`** : L'agent s'est contenté d'osciller pour maximiser les petits pics de vitesse verticale `vy` (obtenant `impulsion` = 8.35) sans jamais décoller franchement (`jumpHeight` plafonne à 9.9 cm).
3. **Stratégie de correction** : 
   - Baisser le seu

```javascript
function reward(s, prev) {
  // 1. Altitude relative au sol (hauteur de repos de ~0.30m)
  const heightBonus = Math.max(0, s.height - 0.30) * 15.0 * s.dt;

  // 2. Vitesse verticale dynamique quand la créature s'élève
  const upVelocity = Math.max(0, s.vy) * 8.0 * s.dt;

  // 3. Bonus net d'extension / phase aérienne (contacts == 0)
  const airborneBonus = (s.contacts === 0 ? 1.0 : 0.0) * Math.max(0, s.height - 0.35) * 20.0 * s.dt;

  // 4. Pénalité de dérive horizontale et maintien de l'orientation du dos
  const stability = (Math.max(0, s.upright) * 1.5 - s.speed * 0.5) * s.dt;

  return {
    altitude: heightBonus,
    impulsion: upVelocity,
    en_l_air: airborneBonus,
    stabilite: stability
  };
}
```

