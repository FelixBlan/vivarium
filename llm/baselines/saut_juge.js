// Juge humain fixe de l'objectif « sauter haut » : gain de hauteur réel du centre de masse
// (après 1 s de mise en place), réduit par la part du temps passée sur le dos.
function score(m) {
  if (m.broken || m.jumpHeight === null) return -1;
  return m.jumpHeight * (1 - m.fallenFrac);
}
