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
