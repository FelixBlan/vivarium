# Curriculum ouvert : Scarabattant

Modèle `gemini-3.5-flash` · 2 tâches apprises sur 4 · 480.1 s

```mermaid
flowchart TD
  t0["Marche avant fondamentale ✓"]
  t1["Course rapide ✗"]
  t0 --> t1
  t2["Premier virage guidé ✗"]
  t0 --> t2
  t3["Marche avec obstacles balistiques ✓"]
  t0 --> t3
```

## ✓ Marche avant fondamentale

Apprendre à avancer de manière stable et continue vers l'avant sur le plat.

*Pourquoi :* C'est la première tâche de l'archive pour cette nouvelle créature. Elle permet d'établir une marche de base stable en utilisant ses 3 membres.

Score 6.954 / seuil 5.0 · 1 essai(s)

```javascript
function reward(s, prev) { return s.forward - Math.abs(s.vz) * 0.2 - (s.fallen ? 2.0 : 0.0); }
```

## ✗ Course rapide

Maximiser la vitesse de déplacement vers l'avant sur le plat.

*Pourquoi :* Après avoir maîtrisé la marche avant fondamentale (score de 6.95), la créature doit maintenant apprendre à pousser sa dynamique pour atteindre des vitesses supérieures sans perdre l'équilibre.

Score 0.939 / seuil 2.5 · 2 essai(s) · part de « Marche avant fondamentale »

```javascript
function reward(s, prev) {
  let r_forward = Math.max(0, s.vx) * s.dt;
  let r_upright = Math.max(0, s.upright) * 0.2 * s.dt;
  let p_effort = s.effort * 0.05 * s.dt;
  let p_drift = Math.abs(s.vz) * 0.1 * s.dt;
  
  return {
    avancement: r_forward,
    posture: r_upright,
    effort: -p_effort,
    derive_laterale: -p_drift
  };
}
```

## ✗ Premier virage guidé

Apprendre à orienter la créature vers une cible placée légèrement sur le côté en mode poursuite.

*Pourquoi :* La créature sait avancer droit, mais pas encore changer de direction. Introduire le mode chase avec une cible légèrement décalée force l'apprentissage du pivot et du contrôle directionnel tout en s'appuyant sur les compétences de marche.

Score 7.410 / seuil 8.0 · 2 essai(s) · part de « Marche avant fondamentale »

```javascript
function scenario(s, api) { if (s.step === 1) api.setTarget(s.x + 4, s.z + 2); }
```

```javascript
function reward(s, prev) {
  let r = 0;
  if (s.target) {
    // Récompense forte pour avancer directement vers la cible
    r += s.forward * 2.0 * s.dt;
    // Incitation à regarder et se diriger vers la cible (ahead proche de 1)
    r += s.target.ahead * 1.0 * s.dt;
    // Pénalité si la créature s'éloigne de la cible
    r -= Math.max(0, -s.target.distance) * 0.5 * s.dt;
  }
  // Encourager la posture verticale
  let posture = s.upright > 0.5 ? 0.2 : -0.5;
  r += posture * s.dt;
  
  return {
    progres_cible: s.target ? s.target.ahead * 1.0 * s.dt : 0,
    vitesse_avant: s.forward * 2.0 * s.dt,
    posture: posture * s.dt
  };
}
```

## ✓ Marche avec obstacles balistiques

Avancer tout en subissant de légers projectiles lancés périodiquement.

*Pourquoi :* Fait suite à la marche fondamentale en introduisant une perturbation externe modérée pour tester la robustesse de la locomotion.

Score 7.705 / seuil 4.0 · 1 essai(s) · part de « Marche avant fondamentale »

```javascript
function scenario(s, api) { if (s.step > 30 && s.step % 120 === 0) { api.throwBall([s.x + 5, 0.4, s.z + (api.random() - 0.5) * 2], [-4, 0.5, 0], 0.2, 2); } }
```

```javascript
function reward(s, prev) { return s.forward; }
```
