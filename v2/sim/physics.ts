// Moteur physique 3D de corps rigides, par contraintes de position (XPBD).
//
// Principe : on découpe chaque pas en petits sous-pas. À chaque sous-pas on avance les corps
// librement, on corrige leurs positions pour respecter articulations et contacts, puis on
// déduit les vitesses du déplacement réellement obtenu. Les muscles sont des contraintes
// souples à couple borné : ils restent stables même très raides.
//
// Toutes les formes sont des capsules d'axe Y local (une boule = capsule de demi-longueur 0).
// Leur inertie est symétrique autour de l'axe, ce qui évite toute matrice 3x3 :
//   I^-1 v = ix v + (iy - ix)(a.v) a      avec a = axe de la capsule dans le monde.
//
// Approximation assumée : le terme gyroscopique est négligé, donc le moment cinétique d'un corps
// qui tournoie en l'air n'est pas exactement conservé. La quantité de mouvement, elle, l'est.

import type { Quat, Vec3 } from './body.ts';

export const GRAVITY = 9.81;
const DENSITY = 1000;
const MAX_SPIN = 40;
const JOINT_STOP = 2;    // rad : butée mécanique, une articulation ne peut pas faire un tour complet
const MUSCLE_SPEED = 16; // rad/s : vitesse à laquelle un muscle ne tire plus
const MAX_CONTACTS = 512;
const ARMATURE = 0.01;   // kg.m2

export interface WorldOptions { maxBodies?: number; maxJoints?: number; substeps?: number; friction?: number }
export interface CapsuleOptions { density?: number; mass?: number | null; bounce?: number }

export class World {
  readonly substeps: number;
  readonly friction: number;
  count: number;
  joints: number;
  overspeed = 0; // nombre de fois où un corps a dépassé MAX_SPIN : signe d'un mouvement non physique
  readonly pos: Float64Array;
  readonly quat: Float64Array;
  readonly vel: Float64Array;
  readonly spin: Float64Array;
  readonly radius: Float64Array;
  readonly half: Float64Array;
  readonly invMass: Float64Array;
  readonly mass: Float64Array;
  readonly ix: Float64Array;
  readonly iy: Float64Array;
  readonly bounce: Float64Array;
  readonly axis: Float64Array;
  readonly anchorParent: Float64Array;
  readonly anchorChild: Float64Array;
  readonly jointTarget: Float64Array;
  readonly maxTorque: Float64Array;
  readonly stiffness: Float64Array;
  readonly jointDamping: Float64Array;
  readonly jointLoad: Float64Array;
  readonly contact: Uint8Array;
  readonly jointParent: Int32Array;
  readonly jointChild: Int32Array;
  readonly pairs: number[];
  private _prevPos: Float64Array;
  private _prevQuat: Float64Array;
  private _near: Int32Array;
  private _nearCount: number;
  private _contacts: number;
  private _cBody: Int32Array;
  private _cData: Float64Array;
  private _motion = new Float64Array(3);

  constructor({ maxBodies = 64, maxJoints = 64, substeps = 8, friction = 1.0 }: WorldOptions = {}) {
    this.substeps = substeps;
    this.friction = friction;
    this.count = 0;
    this.pos = new Float64Array(3 * maxBodies);
    this.quat = new Float64Array(4 * maxBodies);
    this.vel = new Float64Array(3 * maxBodies);
    this.spin = new Float64Array(3 * maxBodies);
    this.radius = new Float64Array(maxBodies);
    this.half = new Float64Array(maxBodies);
    this.invMass = new Float64Array(maxBodies);
    this.mass = new Float64Array(maxBodies);
    this.ix = new Float64Array(maxBodies); // inertie inverse, axes transverses
    this.iy = new Float64Array(maxBodies); // inertie inverse, axe de la capsule
    this.bounce = new Float64Array(maxBodies);
    this.contact = new Uint8Array(maxBodies);
    this.axis = new Float64Array(3 * maxBodies);
    this._prevPos = new Float64Array(3 * maxBodies);
    this._prevQuat = new Float64Array(4 * maxBodies);

    this.joints = 0;
    this.jointParent = new Int32Array(maxJoints);
    this.jointChild = new Int32Array(maxJoints);
    this.anchorParent = new Float64Array(3 * maxJoints);
    this.anchorChild = new Float64Array(3 * maxJoints);
    this.jointTarget = new Float64Array(4 * maxJoints); // orientation relative visée
    this.maxTorque = new Float64Array(maxJoints);
    this.stiffness = new Float64Array(maxJoints);
    this.jointDamping = new Float64Array(maxJoints);
    this.jointLoad = new Float64Array(maxJoints); // couple appliqué / couple max, moyenné sur step()

    this.pairs = [];        // [a, b, ...] corps susceptibles de se toucher
    this._near = new Int32Array(0);
    this._nearCount = 0;

    // Contacts du sous-pas en cours : corps (b = -1 pour le sol), bras de levier, normale.
    this._contacts = 0;
    this._cBody = new Int32Array(2 * MAX_CONTACTS);
    this._cData = new Float64Array(11 * MAX_CONTACTS);
  }

  addCapsule(pos: Vec3, quat: Quat, radius: number, half: number,
    { density = DENSITY, mass = null, bounce = 0 }: CapsuleOptions = {}): number {
    const b = this.count++;
    if (b >= this.radius.length) throw new Error('trop de corps dans le monde');
    const cylinder = Math.PI * radius * radius * 2 * half;
    const ball = (4 / 3) * Math.PI * radius ** 3;
    const rho = mass === null ? density : mass / (cylinder + ball);
    const mc = rho * cylinder, mb = rho * ball;
    const r2 = radius * radius, len = 2 * half;
    // ARMATURE : inertie du moteur de l'articulation, sans elle les pattes fines vibrent.
    const iy = (mc * r2) / 2 + (2 * mb * r2) / 5 + ARMATURE;
    const ix = mc * (r2 / 4 + (len * len) / 12)
      + mb * ((2 * r2) / 5 + half * half + (3 * half * radius) / 4) + ARMATURE;
    this.pos.set(pos, 3 * b);
    this.quat.set(quat, 4 * b);
    this.vel.fill(0, 3 * b, 3 * b + 3);
    this.spin.fill(0, 3 * b, 3 * b + 3);
    this.radius[b] = radius;
    this.half[b] = half;
    this.mass[b] = mc + mb;
    this.invMass[b] = 1 / (mc + mb);
    this.ix[b] = 1 / ix;
    this.iy[b] = 1 / iy;
    this.bounce[b] = bounce;
    this._updateAxis(b);
    return b;
  }

  addJoint(parent: number, child: number, anchorParent: Vec3, anchorChild: Vec3, target: Quat, maxTorque: number): number {
    const j = this.joints++;
    if (j >= this.jointParent.length) throw new Error("trop d'articulations dans le monde");
    this.jointParent[j] = parent;
    this.jointChild[j] = child;
    this.anchorParent.set(anchorParent, 3 * j);
    this.anchorChild.set(anchorChild, 3 * j);
    this.jointTarget.set(target, 4 * j);
    this.setStrength(j, maxTorque);
    return j;
  }

  setStrength(j: number, maxTorque: number): void {
    this.maxTorque[j] = maxTorque;
    this.stiffness[j] = maxTorque / 0.25; // couple maximal atteint à 0,25 rad d'écart
    this.jointDamping[j] = maxTorque * 0.03;
  }

  addPair(a: number, b: number): void {
    this.pairs.push(a, b);
  }

  step(dt: number): void {
    const h = dt / this.substeps;
    this.contact.fill(0);
    this.jointLoad.fill(0, 0, this.joints);
    this._broadPhase(dt);
    for (let s = 0; s < this.substeps; s++) {
      this._integrate(h);
      this._solveJoints(h);
      this._contacts = 0;
      this._solveGround(h);
      this._solvePairs(h);
      this._deriveVelocities(h);
      this._solveContactVelocities();
      this._dampJoints(h);
    }
    for (let j = 0; j < this.joints; j++) this.jointLoad[j] /= this.substeps;
  }

  private _updateAxis(b: number): void {
    const q = this.quat, i = 4 * b, x = q[i], y = q[i + 1], z = q[i + 2], w = q[i + 3];
    this.axis[3 * b] = 2 * (x * y - w * z);
    this.axis[3 * b + 1] = 1 - 2 * (x * x + z * z);
    this.axis[3 * b + 2] = 2 * (y * z + w * x);
  }

  // Tourne le corps b du petit vecteur rotation (x, y, z).
  private _rotate(b: number, x: number, y: number, z: number): void {
    const q = this.quat, i = 4 * b;
    const qx = q[i], qy = q[i + 1], qz = q[i + 2], qw = q[i + 3];
    const nx = qx + 0.5 * (x * qw + y * qz - z * qy);
    const ny = qy + 0.5 * (y * qw + z * qx - x * qz);
    const nz = qz + 0.5 * (z * qw + x * qy - y * qx);
    const nw = qw - 0.5 * (x * qx + y * qy + z * qz);
    const s = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
    q[i] = nx * s; q[i + 1] = ny * s; q[i + 2] = nz * s; q[i + 3] = nw * s;
    this._updateAxis(b);
  }

  // Tourne b de s * I^-1 (x, y, z).
  private _angularImpulse(b: number, x: number, y: number, z: number, s: number): void {
    const a = this.axis, i = 3 * b, ix = this.ix[b];
    const k = (this.iy[b] - ix) * (a[i] * x + a[i + 1] * y + a[i + 2] * z);
    this._rotate(b, s * (ix * x + k * a[i]), s * (ix * y + k * a[i + 1]), s * (ix * z + k * a[i + 2]));
  }

  // n . I^-1 n
  private _angularWeight(b: number, x: number, y: number, z: number): number {
    const a = this.axis, i = 3 * b, d = a[i] * x + a[i + 1] * y + a[i + 2] * z;
    return this.ix[b] * (x * x + y * y + z * z) + (this.iy[b] - this.ix[b]) * d * d;
  }

  // Masse inverse effective d'un point situé à r du centre, dans la direction n.
  private _pointWeight(
    b: number, rx: number, ry: number, rz: number, nx: number, ny: number, nz: number,
  ): number {
    return this.invMass[b]
      + this._angularWeight(b, ry * nz - rz * ny, rz * nx - rx * nz, rx * ny - ry * nx);
  }

  // Applique la correction de position p (impulsion x temps) au point r du corps b.
  private _applyPosition(
    b: number, rx: number, ry: number, rz: number, px: number, py: number, pz: number,
  ): void {
    const i = 3 * b, m = this.invMass[b];
    this.pos[i] += m * px; this.pos[i + 1] += m * py; this.pos[i + 2] += m * pz;
    this._angularImpulse(b, ry * pz - rz * py, rz * px - rx * pz, rx * py - ry * px, 1);
  }

  private _applyVelocity(
    b: number, rx: number, ry: number, rz: number, px: number, py: number, pz: number,
  ): void {
    const i = 3 * b, m = this.invMass[b], a = this.axis, ix = this.ix[b];
    this.vel[i] += m * px; this.vel[i + 1] += m * py; this.vel[i + 2] += m * pz;
    const tx = ry * pz - rz * py, ty = rz * px - rx * pz, tz = rx * py - ry * px;
    const k = (this.iy[b] - ix) * (a[i] * tx + a[i + 1] * ty + a[i + 2] * tz);
    this.spin[i] += ix * tx + k * a[i];
    this.spin[i + 1] += ix * ty + k * a[i + 1];
    this.spin[i + 2] += ix * tz + k * a[i + 2];
  }

  private _integrate(h: number): void {
    const { pos, vel, spin, quat } = this;
    this._prevPos.set(pos);
    this._prevQuat.set(quat);
    for (let b = 0; b < this.count; b++) {
      const i = 3 * b;
      vel[i + 1] -= GRAVITY * h;
      pos[i] += h * vel[i]; pos[i + 1] += h * vel[i + 1]; pos[i + 2] += h * vel[i + 2];
      this._rotate(b, h * spin[i], h * spin[i + 1], h * spin[i + 2]);
    }
  }

  private _solveJoints(h: number): void {
    const { pos, quat } = this, h2 = h * h;
    for (let j = 0; j < this.joints; j++) {
      const p = this.jointParent[j], c = this.jointChild[j];
      const ip = 4 * p, ic = 4 * c, it = 4 * j, t = this.jointTarget;

      // Muscle : couple de rappel vers l'orientation visée. g = q_parent * cible
      let px = quat[ip], py = quat[ip + 1], pz = quat[ip + 2], pw = quat[ip + 3];
      const tx = t[it], ty = t[it + 1], tz = t[it + 2], tw = t[it + 3];
      const gx = pw * tx + px * tw + py * tz - pz * ty;
      const gy = pw * ty - px * tz + py * tw + pz * tx;
      const gz = pw * tz + px * ty - py * tx + pz * tw;
      const gw = pw * tw - px * tx - py * ty - pz * tz;
      let cx = quat[ic], cy = quat[ic + 1], cz = quat[ic + 2], cw = quat[ic + 3];
      // erreur = q_enfant * conj(g), convertie en vecteur rotation
      let ex = -cw * gx + cx * gw - cy * gz + cz * gy;
      let ey = -cw * gy + cx * gz + cy * gw - cz * gx;
      let ez = -cw * gz - cx * gy + cy * gx + cz * gw;
      let ew = cw * gw + cx * gx + cy * gy + cz * gz;
      if (ew < 0) { ex = -ex; ey = -ey; ez = -ez; ew = -ew; }
      const s = Math.sqrt(ex * ex + ey * ey + ez * ez);
      if (s > 1e-9) {
        const angle = 2 * Math.atan2(s, ew), nx = ex / s, ny = ey / s, nz = ez / s;
        const w = this._angularWeight(p, nx, ny, nz) + this._angularWeight(c, nx, ny, nz);
        // Comme un vrai muscle, il faiblit à mesure qu'il se contracte vite (loi de Hill
        // simplifiée). Sa puissance est donc bornée : sans cela, l'évolution triche.
        const sp = 3 * p, sc = 3 * c, v = this.spin;
        const closing = -(nx * (v[sc] - v[sp]) + ny * (v[sc + 1] - v[sp + 1]) + nz * (v[sc + 2] - v[sp + 2]));
        const vigor = closing <= 0 ? 1 : Math.max(0.02, 1 - closing / MUSCLE_SPEED);
        const full = this.maxTorque[j] * h2, limit = full * vigor;
        let lambda = angle / (w + 1 / (this.stiffness[j] * h2));
        if (lambda > limit) lambda = limit;
        this.jointLoad[j] += lambda / full;
        if (angle > JOINT_STOP) lambda = Math.max(lambda, (angle - JOINT_STOP) / w);
        this._angularImpulse(p, nx, ny, nz, lambda);
        this._angularImpulse(c, nx, ny, nz, -lambda);
      }

      // Attache : les deux points d'ancrage doivent coïncider.
      const ja = 3 * j, ap = this.anchorParent, ac = this.anchorChild;
      px = quat[ip]; py = quat[ip + 1]; pz = quat[ip + 2]; pw = quat[ip + 3];
      cx = quat[ic]; cy = quat[ic + 1]; cz = quat[ic + 2]; cw = quat[ic + 3];
      let vx = ap[ja], vy = ap[ja + 1], vz = ap[ja + 2];
      let ux = 2 * (py * vz - pz * vy), uy = 2 * (pz * vx - px * vz), uz = 2 * (px * vy - py * vx);
      const rx = vx + pw * ux + py * uz - pz * uy;
      const ry = vy + pw * uy + pz * ux - px * uz;
      const rz = vz + pw * uz + px * uy - py * ux;
      vx = ac[ja]; vy = ac[ja + 1]; vz = ac[ja + 2];
      ux = 2 * (cy * vz - cz * vy); uy = 2 * (cz * vx - cx * vz); uz = 2 * (cx * vy - cy * vx);
      const qx = vx + cw * ux + cy * uz - cz * uy;
      const qy = vy + cw * uy + cz * ux - cx * uz;
      const qz = vz + cw * uz + cx * uy - cy * ux;
      const bp = 3 * p, bc = 3 * c;
      const dx = pos[bp] + rx - pos[bc] - qx;
      const dy = pos[bp + 1] + ry - pos[bc + 1] - qy;
      const dz = pos[bp + 2] + rz - pos[bc + 2] - qz;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > 1e-12) {
        const nx = dx / d, ny = dy / d, nz = dz / d;
        const l = d / (this._pointWeight(p, rx, ry, rz, nx, ny, nz)
          + this._pointWeight(c, qx, qy, qz, nx, ny, nz));
        this._applyPosition(p, rx, ry, rz, -l * nx, -l * ny, -l * nz);
        this._applyPosition(c, qx, qy, qz, l * nx, l * ny, l * nz);
      }
    }
  }

  // Déplacement, depuis le début du sous-pas, du point matériel situé à r du centre de b.
  private _pointMotion(b: number, rx: number, ry: number, rz: number, out: Float64Array): void {
    const i = 4 * b, q = this.quat, p = this._prevQuat;
    // d = q_prev * conj(q) ramène r dans l'orientation précédente
    const ax = p[i], ay = p[i + 1], az = p[i + 2], aw = p[i + 3];
    const bx = -q[i], by = -q[i + 1], bz = -q[i + 2], bw = q[i + 3];
    const x = aw * bx + ax * bw + ay * bz - az * by;
    const y = aw * by - ax * bz + ay * bw + az * bx;
    const z = aw * bz + ax * by - ay * bx + az * bw;
    const w = aw * bw - ax * bx - ay * by - az * bz;
    const ux = 2 * (y * rz - z * ry), uy = 2 * (z * rx - x * rz), uz = 2 * (x * ry - y * rx);
    const k = 3 * b;
    out[0] = this.pos[k] - this._prevPos[k] - (w * ux + y * uz - z * uy);
    out[1] = this.pos[k + 1] - this._prevPos[k + 1] - (w * uy + z * ux - x * uz);
    out[2] = this.pos[k + 2] - this._prevPos[k + 2] - (w * uz + x * uy - y * ux);
  }

  private _solveGround(h: number): void {
    const { pos, axis } = this, motion = this._motion;
    for (let b = 0; b < this.count; b++) {
      const i = 3 * b, r = this.radius[b], half = this.half[b];
      if (pos[i + 1] > r + half) continue;
      for (let end = half > 0 ? -1 : 1; end <= 1; end += 2) {
        const depth = r - (pos[i + 1] + end * half * axis[i + 1]);
        if (depth <= 0) continue;
        this.contact[b] = 1;
        const rx = end * half * axis[i], ry = end * half * axis[i + 1] - r, rz = end * half * axis[i + 2];
        const normalImpulse = depth / this._pointWeight(b, rx, ry, rz, 0, 1, 0);
        const before = this._pointNormalSpeed(b, rx, ry, rz, 0, 1, 0);
        this._applyPosition(b, rx, ry, rz, 0, normalImpulse, 0);
        this._pointMotion(b, rx, ry, rz, motion);
        this._frictionGround(b, rx, ry, rz, motion[0], motion[2], normalImpulse);
        this._recordContact(b, -1, rx, ry, rz, 0, 0, 0, 0, 1, 0, before, normalImpulse / h);
      }
    }
  }

  private _frictionGround(
    b: number, rx: number, ry: number, rz: number, dx: number, dz: number, normalImpulse: number,
  ): void {
    const d = Math.sqrt(dx * dx + dz * dz);
    if (d < 1e-12) return;
    const nx = dx / d, nz = dz / d;
    const l = Math.min(d / this._pointWeight(b, rx, ry, rz, nx, 0, nz), this.friction * normalImpulse);
    this._applyPosition(b, rx, ry, rz, -l * nx, 0, -l * nz);
  }

  private _pointNormalSpeed(
    b: number, rx: number, ry: number, rz: number, nx: number, ny: number, nz: number,
  ): number {
    const i = 3 * b, v = this.vel, w = this.spin;
    return nx * (v[i] + w[i + 1] * rz - w[i + 2] * ry)
      + ny * (v[i + 1] + w[i + 2] * rx - w[i] * rz)
      + nz * (v[i + 2] + w[i] * ry - w[i + 1] * rx);
  }

  private _recordContact(
    a: number, b: number, rx: number, ry: number, rz: number, sx: number, sy: number, sz: number, nx: number, ny: number, nz: number, before: number, impulse: number,
  ): void {
    if (this._contacts >= MAX_CONTACTS) return;
    const c = this._contacts++, d = this._cData, i = 11 * c;
    this._cBody[2 * c] = a; this._cBody[2 * c + 1] = b;
    d[i] = rx; d[i + 1] = ry; d[i + 2] = rz;
    d[i + 3] = sx; d[i + 4] = sy; d[i + 5] = sz;
    d[i + 6] = nx; d[i + 7] = ny; d[i + 8] = nz;
    d[i + 9] = before; d[i + 10] = impulse;
  }

  // Ne garde que les paires assez proches pour se toucher pendant ce pas.
  private _broadPhase(dt: number): void {
    const { pairs, pos, vel } = this;
    if (this._near.length < pairs.length) this._near = new Int32Array(pairs.length);
    let n = 0;
    for (let k = 0; k < pairs.length; k += 2) {
      const a = pairs[k], b = pairs[k + 1], i = 3 * a, j = 3 * b;
      const dx = pos[i] - pos[j], dy = pos[i + 1] - pos[j + 1], dz = pos[i + 2] - pos[j + 2];
      const speed = Math.abs(vel[i] - vel[j]) + Math.abs(vel[i + 1] - vel[j + 1]) + Math.abs(vel[i + 2] - vel[j + 2]);
      const reach = this.radius[a] + this.half[a] + this.radius[b] + this.half[b] + 0.03 + speed * dt;
      if (dx * dx + dy * dy + dz * dz < reach * reach) { this._near[n++] = a; this._near[n++] = b; }
    }
    this._nearCount = n;
  }

  private _solvePairs(h: number): void {
    const { pos, axis, half, radius } = this, motion = this._motion;
    for (let k = 0; k < this._nearCount; k += 2) {
      const a = this._near[k], b = this._near[k + 1], i = 3 * a, j = 3 * b;
      // Points les plus proches des deux segments : centre + s * axe, |s| <= demi-longueur.
      const wx = pos[i] - pos[j], wy = pos[i + 1] - pos[j + 1], wz = pos[i + 2] - pos[j + 2];
      const ax = axis[i], ay = axis[i + 1], az = axis[i + 2];
      const bx = axis[j], by = axis[j + 1], bz = axis[j + 2];
      const ab = ax * bx + ay * by + az * bz, aw = ax * wx + ay * wy + az * wz, bw = bx * wx + by * wy + bz * wz;
      const ha = half[a], hb = half[b], den = 1 - ab * ab;
      let s = den > 1e-6 ? (ab * bw - aw) / den : 0;
      s = s < -ha ? -ha : s > ha ? ha : s;
      let t = ab * s + bw;
      if (t < -hb || t > hb) {
        t = t < -hb ? -hb : hb;
        s = ab * t - aw;
        s = s < -ha ? -ha : s > ha ? ha : s;
      }
      const dx = wx + s * ax - t * bx, dy = wy + s * ay - t * by, dz = wz + s * az - t * bz;
      const d2 = dx * dx + dy * dy + dz * dz, reach = radius[a] + radius[b];
      if (d2 >= reach * reach || d2 < 1e-12) continue;
      const d = Math.sqrt(d2), nx = dx / d, ny = dy / d, nz = dz / d; // de b vers a
      const rx = s * ax - radius[a] * nx, ry = s * ay - radius[a] * ny, rz = s * az - radius[a] * nz;
      const sx = t * bx + radius[b] * nx, sy = t * by + radius[b] * ny, sz = t * bz + radius[b] * nz;
      const l = (reach - d) / (this._pointWeight(a, rx, ry, rz, nx, ny, nz) + this._pointWeight(b, sx, sy, sz, nx, ny, nz));
      const before = this._pointNormalSpeed(a, rx, ry, rz, nx, ny, nz) - this._pointNormalSpeed(b, sx, sy, sz, nx, ny, nz);
      this._applyPosition(a, rx, ry, rz, l * nx, l * ny, l * nz);
      this._applyPosition(b, sx, sy, sz, -l * nx, -l * ny, -l * nz);

      this._pointMotion(a, rx, ry, rz, motion);
      let mx = motion[0], my = motion[1], mz = motion[2];
      this._pointMotion(b, sx, sy, sz, motion);
      mx -= motion[0]; my -= motion[1]; mz -= motion[2];
      const mn = mx * nx + my * ny + mz * nz;
      mx -= mn * nx; my -= mn * ny; mz -= mn * nz;
      const m = Math.sqrt(mx * mx + my * my + mz * mz);
      if (m > 1e-12) {
        mx /= m; my /= m; mz /= m;
        const f = Math.min(0.6 * l, m / (this._pointWeight(a, rx, ry, rz, mx, my, mz) + this._pointWeight(b, sx, sy, sz, mx, my, mz)));
        this._applyPosition(a, rx, ry, rz, -f * mx, -f * my, -f * mz);
        this._applyPosition(b, sx, sy, sz, f * mx, f * my, f * mz);
      }
      this._recordContact(a, b, rx, ry, rz, sx, sy, sz, nx, ny, nz, before, l / h);
    }
  }

  private _deriveVelocities(h: number): void {
    const { pos, quat, vel, spin, _prevPos: pp, _prevQuat: pq } = this;
    for (let b = 0; b < this.count; b++) {
      const i = 3 * b, k = 4 * b;
      vel[i] = (pos[i] - pp[i]) / h;
      vel[i + 1] = (pos[i + 1] - pp[i + 1]) / h;
      vel[i + 2] = (pos[i + 2] - pp[i + 2]) / h;
      const ax = quat[k], ay = quat[k + 1], az = quat[k + 2], aw = quat[k + 3];
      const bx = -pq[k], by = -pq[k + 1], bz = -pq[k + 2], bw = pq[k + 3];
      const w = aw * bw - ax * bx - ay * by - az * bz;
      let s = (w >= 0 ? 2 : -2) / h;
      let x = s * (aw * bx + ax * bw + ay * bz - az * by);
      let y = s * (aw * by - ax * bz + ay * bw + az * bx);
      let z = s * (aw * bz + ax * by - ay * bx + az * bw);
      const n = Math.sqrt(x * x + y * y + z * z);
      if (n > MAX_SPIN) { this.overspeed++; s = MAX_SPIN / n; x *= s; y *= s; z *= s; }
      spin[i] = x; spin[i + 1] = y; spin[i + 2] = z;
    }
  }

  // Corriger une pénétration crée une vitesse de séparation parasite : on la retire, sans
  // jamais reprendre plus que l'impulsion donnée (le sol ne doit pas « coller »).
  private _solveContactVelocities(): void {
    for (let c = 0; c < this._contacts; c++) {
      const a = this._cBody[2 * c], b = this._cBody[2 * c + 1], d = this._cData, i = 11 * c;
      const nx = d[i + 6], ny = d[i + 7], nz = d[i + 8], before = d[i + 9];
      let speed = this._pointNormalSpeed(a, d[i], d[i + 1], d[i + 2], nx, ny, nz);
      let w = this._pointWeight(a, d[i], d[i + 1], d[i + 2], nx, ny, nz);
      let bounce = this.bounce[a];
      if (b >= 0) {
        speed -= this._pointNormalSpeed(b, d[i + 3], d[i + 4], d[i + 5], nx, ny, nz);
        w += this._pointWeight(b, d[i + 3], d[i + 4], d[i + 5], nx, ny, nz);
        bounce = Math.max(bounce, this.bounce[b]);
      }
      const wanted = before < -0.5 ? -bounce * before : Math.max(before, 0);
      if (speed <= wanted && bounce === 0) continue;
      const p = Math.max((wanted - speed) / w, -d[i + 10]);
      this._applyVelocity(a, d[i], d[i + 1], d[i + 2], p * nx, p * ny, p * nz);
      if (b >= 0) this._applyVelocity(b, d[i + 3], d[i + 4], d[i + 5], -p * nx, -p * ny, -p * nz);
    }
  }

  private _dampJoints(h: number): void {
    const { spin } = this;
    for (let j = 0; j < this.joints; j++) {
      const p = this.jointParent[j], c = this.jointChild[j], i = 3 * p, k = 3 * c;
      const dx = spin[k] - spin[i], dy = spin[k + 1] - spin[i + 1], dz = spin[k + 2] - spin[i + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d < 1e-9) continue;
      const nx = dx / d, ny = dy / d, nz = dz / d;
      const w = this._angularWeight(p, nx, ny, nz) + this._angularWeight(c, nx, ny, nz);
      const l = d * Math.min(this.jointDamping[j] * h, 1 / w); // au plus : annuler l'écart
      this._applyTorque(p, l * nx, l * ny, l * nz);
      this._applyTorque(c, -l * nx, -l * ny, -l * nz);
    }
  }

  private _applyTorque(b: number, x: number, y: number, z: number): void {
    const a = this.axis, i = 3 * b, ix = this.ix[b];
    const k = (this.iy[b] - ix) * (a[i] * x + a[i + 1] * y + a[i + 2] * z);
    this.spin[i] += ix * x + k * a[i];
    this.spin[i + 1] += ix * y + k * a[i + 1];
    this.spin[i + 2] += ix * z + k * a[i + 2];
  }
}
