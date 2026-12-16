// Moteur de rendu WebGL2 écrit de zéro, pensé pour une seule primitive : la capsule.
// Toutes les capsules sont dessinées en un appel (instanciation) ; le sommet d'une sphère
// unité est étiré dans le shader selon le rayon et la demi-longueur de chaque instance.
// Au programme : ombres portées (shadow map + PCF matériel), ciel procédural, sol à grille
// anti-crénelée, ring de sumo, marqueur de cible, brouillard et tone mapping ACES.

import { invert, lookAt, multiply, normalize, ortho, perspective, sub, transformPoint } from './math.ts';
import type { Mat4 } from './math.ts';
import type { Vec3 } from './types.ts';

interface Program { prog: WebGLProgram; u: Record<string, WebGLUniformLocation | null> }

export interface Frame {
  instances: Float32Array;
  opaque: number;
  transparent: number;
  eye: Vec3;
  target: Vec3;
  fov: number;
  focus: Vec3;
  ring?: number;
  targetMarker?: { x: number; z: number } | null;
  finish?: number;
  lane?: boolean;
  time?: number;
  shadowExtent?: number;
}

export const FLOATS_PER_INSTANCE = 16; // pos3 quat4 radius half color3 emissive alpha pad2

const COMMON = /* glsl */`#version 300 es
precision highp float;
precision highp sampler2DShadow;
uniform vec3 uLightDir;      // direction vers le soleil
uniform vec3 uCamPos;
uniform sampler2DShadow uShadow;
uniform mat4 uLightViewProj;
const vec3 SKY_TOP = vec3(0.50, 0.60, 0.72);
const vec3 SKY_HORIZON = vec3(0.80, 0.81, 0.78);
const vec3 SUN = vec3(1.0, 0.95, 0.86);

vec3 skyColor(vec3 d) {
  float h = clamp(d.y, -0.2, 1.0);
  vec3 c = mix(SKY_HORIZON, SKY_TOP, pow(max(h, 0.0), 0.55));
  float s = max(dot(d, uLightDir), 0.0);
  c += SUN * pow(s, 16.0) * 0.08;
  return c;
}

float shadowAt(vec3 world, vec3 n) {
  vec4 p = uLightViewProj * vec4(world + n * 0.03, 1.0);
  vec3 c = p.xyz / p.w * 0.5 + 0.5;
  if (c.x < 0.0 || c.x > 1.0 || c.y < 0.0 || c.y > 1.0 || c.z > 1.0) return 1.0;
  float s = 0.0;
  float texel = 1.0 / float(textureSize(uShadow, 0).x);
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++)
    s += texture(uShadow, vec3(c.xy + vec2(x, y) * texel * 1.5, c.z - 0.0015));
  return s / 9.0;
}

vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 finish(vec3 color, vec3 world) {
  float dist = length(world - uCamPos);
  vec3 dir = normalize(world - uCamPos);
  float fog = 1.0 - exp(-dist * 0.009);
  color = mix(color, SKY_HORIZON, fog);
  return pow(aces(color), vec3(1.0 / 2.2));
}
`;

const CAPSULE_VS = /* glsl */`#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aSide;
layout(location = 2) in vec3 iPos;
layout(location = 3) in vec4 iQuat;
layout(location = 4) in vec2 iSize;
layout(location = 5) in vec3 iColor;
layout(location = 6) in vec2 iMat;    // émission, opacité
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vNormal;
out vec3 vColor;
out vec2 vMat;
out float vAxis;
vec3 rot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
void main() {
  vec3 local = aPos * iSize.x + vec3(0.0, aSide * iSize.y, 0.0);
  vWorld = iPos + rot(iQuat, local);
  vNormal = rot(iQuat, aPos);
  vColor = iColor;
  vMat = iMat;
  vAxis = local.y;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}`;

const CAPSULE_FS = COMMON + /* glsl */`
in vec3 vWorld;
in vec3 vNormal;
in vec3 vColor;
in vec2 vMat;
in float vAxis;
out vec4 outColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 v = normalize(uCamPos - vWorld);
  vec3 h = normalize(uLightDir + v);
  float sh = shadowAt(vWorld, n);
  float diff = max(dot(n, uLightDir), 0.0) * sh;
  float spec = pow(max(dot(n, h), 0.0), 48.0) * sh;
  // Occlusion ambiante bon marché : plus sombre près du sol, côté sol.
  float ao = mix(0.45, 1.0, clamp(vWorld.y * 2.5 + n.y * 0.4 + 0.3, 0.0, 1.0));
  vec3 ambient = mix(vec3(0.26, 0.25, 0.23), vec3(0.50, 0.53, 0.58), n.y * 0.5 + 0.5) * ao;
  vec3 base = vColor;
  vec3 c = base * (ambient + SUN * diff * 1.05) + SUN * spec * 0.12;
  c += vColor * vMat.x;
  outColor = vec4(finish(c, vWorld), vMat.y);
}`;

const DEPTH_FS = /* glsl */`#version 300 es
precision mediump float;
in vec3 vWorld; in vec3 vNormal; in vec3 vColor; in vec2 vMat; in float vAxis;
out vec4 o;
void main() { if (vMat.y < 0.5) discard; o = vec4(1.0); }`;

const GROUND_VS = /* glsl */`#version 300 es
layout(location = 0) in vec2 aPos;
uniform mat4 uViewProj;
uniform vec2 uCenter;
out vec3 vWorld;
void main() {
  vWorld = vec3(aPos.x * 300.0 + uCenter.x, 0.0, aPos.y * 300.0 + uCenter.y);
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}`;

const GROUND_FS = COMMON + /* glsl */`
in vec3 vWorld;
uniform float uTime;
uniform float uRing;       // rayon du ring (0 : aucun)
uniform vec3 uTarget;      // x, z, actif
uniform float uFinish;     // ligne repère sur l'axe X (0 : aucune)
uniform float uLane;       // 1 : piste de course
out vec4 outColor;
float gridLine(vec2 p, float size, float width) {
  vec2 g = abs(fract(p / size - 0.5) - 0.5) * size;
  vec2 w = fwidth(p) * width;
  vec2 l = 1.0 - smoothstep(vec2(0.0), w, g);
  return max(l.x, l.y);
}
void main() {
  vec2 p = vWorld.xz;
  float sh = shadowAt(vWorld, vec3(0.0, 1.0, 0.0));
  vec3 base = vec3(0.50, 0.505, 0.47);
  float checker = mod(floor(p.x) + floor(p.y), 2.0);
  base *= 0.985 + 0.015 * checker;
  float minor = gridLine(p, 1.0, 1.0);
  float major = gridLine(p, 5.0, 1.6);
  vec3 lineCol = vec3(0.16, 0.22, 0.30);
  vec3 c = base;
  c = mix(c, lineCol, minor * 0.2);
  c = mix(c, lineCol, major * 0.42);
  // Piste de course : l'axe X est mis en valeur.
  float lane = 1.0 - smoothstep(0.0, fwidth(p.y) * 1.5, abs(abs(p.y) - 1.2));
  c = mix(c, vec3(0.62, 0.14, 0.04), lane * 0.85 * uLane);
  if (uRing > 0.0) {
    float r = length(p);
    float edge = 1.0 - smoothstep(0.0, fwidth(r) * 2.5, abs(r - uRing));
    float inside = 1.0 - smoothstep(uRing - 0.02, uRing, r);
    c = mix(c, vec3(0.66, 0.58, 0.44), inside * 0.9);
    float straw = 1.0 - smoothstep(0.0, fwidth(r) * 1.5, abs(r - uRing) - 0.06);
    c = mix(c, vec3(0.40, 0.33, 0.20), straw);
    c = mix(c, vec3(0.10, 0.09, 0.08), edge * 0.6);
  }
  if (uTarget.z > 0.0) {
    float d = length(p - uTarget.xy);
    float core = 1.0 - smoothstep(0.12, 0.12 + fwidth(d) * 1.5, d);
    float ring2 = 1.0 - smoothstep(0.0, fwidth(d) * 2.0, abs(d - 0.35) - 0.025);
    vec2 q = abs(p - uTarget.xy);
    float cross = (1.0 - smoothstep(0.0, fwidth(q.x) * 1.5, q.x - 0.012)) * step(q.y, 0.6) + (1.0 - smoothstep(0.0, fwidth(q.y) * 1.5, q.y - 0.012)) * step(q.x, 0.6);
    c = mix(c, vec3(0.62, 0.14, 0.04), clamp(core + ring2 + cross * 0.8, 0.0, 1.0));
  }
  if (uFinish != 0.0) {
    float f = 1.0 - smoothstep(0.0, fwidth(p.x) * 2.0, abs(p.x - uFinish));
    float chk = mod(floor(p.y * 5.0), 2.0);
    c = mix(c, mix(vec3(0.08), vec3(0.95), chk), f * step(abs(p.y), 1.2));
  }
  c *= mix(0.62, 1.0, sh);
  float fade = exp(-length(p - uCamPos.xz) * 0.0);
  outColor = vec4(finish(c * fade, vWorld), 1.0);
}`;

const SKY_VS = /* glsl */`#version 300 es
const vec2 P[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
out vec2 vNdc;
void main() { vNdc = P[gl_VertexID]; gl_Position = vec4(vNdc, 0.9999, 1.0); }`;

const SKY_FS = COMMON + /* glsl */`
in vec2 vNdc;
uniform mat4 uInvViewProj;
out vec4 outColor;
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
void main() {
  vec4 far = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 d = normalize(far.xyz / far.w - uCamPos);
  vec3 c = skyColor(d);
  outColor = vec4(pow(aces(c), vec3(1.0 / 2.2)), 1.0);
}`;

function compile(gl: WebGL2RenderingContext, vs: string, fs: string): Program {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as [number, string][]) {
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? 'shader');
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'programme');
  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(prog, i)!;
    uniforms[info.name] = gl.getUniformLocation(prog, info.name);
  }
  return { prog, u: uniforms };
}

// Sphère unité découpée en deux hémisphères qui partagent l'équateur en double :
// l'anneau supérieur est décalé de +half, l'inférieur de -half, ce qui forme le cylindre.
function capsuleMesh(seg = 28, rings = 9) {
  const pos: number[] = [], side: number[] = [], idx: number[] = [];
  const ringList: [number, number][] = [];
  for (let i = 0; i <= rings; i++) ringList.push([Math.PI / 2 - (i / rings) * Math.PI / 2, 1]);
  for (let i = 0; i <= rings; i++) ringList.push([-(i / rings) * Math.PI / 2, -1]);
  ringList.forEach(([lat, s]) => {
    for (let j = 0; j <= seg; j++) {
      const lon = (j / seg) * Math.PI * 2;
      pos.push(Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon));
      side.push(s);
    }
  });
  const row = seg + 1;
  for (let r = 0; r < ringList.length - 1; r++) for (let j = 0; j < seg; j++) {
    const a = r * row + j, b = a + row;
    idx.push(a, a + 1, b, b, a + 1, b + 1);
  }
  return { pos: new Float32Array(pos), side: new Float32Array(side), idx: new Uint16Array(idx) };
}

export class Renderer {
  canvas: HTMLCanvasElement;
  gl: WebGL2RenderingContext;
  capsule: Program;
  depth: Program;
  ground: Program;
  sky: Program;
  lightDir: Vec3;
  capacity = 0;
  indexCount: number;
  vao: WebGLVertexArrayObject;
  instanceBuffer: WebGLBuffer;
  groundVao: WebGLVertexArrayObject;
  emptyVao: WebGLVertexArrayObject;
  shadowSize = 2048;
  shadowTex: WebGLTexture;
  shadowFbo: WebGLFramebuffer;
  viewProj: Mat4 | null = null;
  invViewProj: Mat4 | null = null;
  lightViewProj: Mat4 | null = null;
  eye: Vec3 = [0, 3, 6];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 indisponible dans ce navigateur');
    this.gl = gl;
    this.capsule = compile(gl, CAPSULE_VS, CAPSULE_FS);
    this.depth = compile(gl, CAPSULE_VS, DEPTH_FS);
    this.ground = compile(gl, GROUND_VS, GROUND_FS);
    this.sky = compile(gl, SKY_VS, SKY_FS);
    this.lightDir = normalize([-0.45, 0.75, 0.35]);

    // Maillage de la capsule + tampon d'instances.
    const mesh = capsuleMesh();
    this.indexCount = mesh.idx.length;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const buf = (data: Float32Array, loc: number, size: number) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    };
    buf(mesh.pos, 0, 3);
    buf(mesh.side, 1, 1);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.STATIC_DRAW);
    this.instanceBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuffer);
    const stride = FLOATS_PER_INSTANCE * 4;
    [[2, 3, 0], [3, 4, 3], [4, 2, 7], [5, 3, 9], [6, 2, 12]].forEach(([loc, size, off]) => {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off * 4);
      gl.vertexAttribDivisor(loc, 1);
    });
    gl.bindVertexArray(null);

    this.groundVao = gl.createVertexArray();
    gl.bindVertexArray(this.groundVao);
    const gb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, gb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.emptyVao = gl.createVertexArray();

    // Carte d'ombre.
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, this.shadowSize, this.shadowSize);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr), h = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  // frame = { instances: Float32Array, opaque: n, transparent: m, eye, target, fov, focus,
  //           ring, targetMarker: {x, z} | null, finish, time }
  render(frame: Frame): void {
    const gl = this.gl;
    this.resize();
    const { width, height } = this.canvas;
    const total = frame.opaque + frame.transparent;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuffer);
    if (total > this.capacity) {
      this.capacity = Math.max(total, this.capacity * 2, 64);
      gl.bufferData(gl.ARRAY_BUFFER, this.capacity * FLOATS_PER_INSTANCE * 4, gl.DYNAMIC_DRAW);
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, frame.instances, 0, total * FLOATS_PER_INSTANCE);

    const view = lookAt(frame.eye, frame.target);
    const proj = perspective(frame.fov, width / height, 0.05, 600);
    this.viewProj = multiply(proj, view);
    this.invViewProj = invert(this.viewProj);
    this.eye = frame.eye;

    // Lumière orthographique centrée sur le point d'intérêt.
    const f = frame.focus, ext = frame.shadowExtent || 9;
    const lightEye: Vec3 = [f[0] + this.lightDir[0] * 40, f[1] + this.lightDir[1] * 40, f[2] + this.lightDir[2] * 40];
    const lightView = lookAt(lightEye, f, [0, 1, 0]);
    // Ancrage au texel pour éviter le scintillement des ombres quand la caméra bouge.
    const texel = (2 * ext) / this.shadowSize;
    const c = transformPoint(lightView, f);
    const sx = Math.round(c[0] / texel) * texel - c[0], sy = Math.round(c[1] / texel) * texel - c[1];
    const lightProj = ortho(-ext - sx, ext - sx, -ext - sy, ext - sy, 1, 90);
    this.lightViewProj = multiply(lightProj, lightView);

    // 1. Ombres.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.FRONT);
    gl.useProgram(this.depth.prog);
    gl.uniformMatrix4fv(this.depth.u.uViewProj, false, this.lightViewProj);
    gl.bindVertexArray(this.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_SHORT, 0, frame.opaque);
    gl.cullFace(gl.BACK);

    // 2. Scène.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.86, 0.87, 0.85, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);

    const common = (p: Program) => {
      gl.useProgram(p.prog);
      gl.uniform3fv(p.u.uLightDir, this.lightDir);
      gl.uniform3fv(p.u.uCamPos, frame.eye);
      gl.uniform1i(p.u.uShadow, 0);
      gl.uniformMatrix4fv(p.u.uLightViewProj, false, this.lightViewProj!);
    };

    common(this.sky);
    gl.uniformMatrix4fv(this.sky.u.uInvViewProj, false, this.invViewProj);
    gl.depthMask(false);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);

    common(this.ground);
    gl.uniformMatrix4fv(this.ground.u.uViewProj, false, this.viewProj);
    gl.uniform2f(this.ground.u.uCenter, Math.round(frame.target[0]), Math.round(frame.target[2]));
    gl.uniform1f(this.ground.u.uTime, frame.time || 0);
    gl.uniform1f(this.ground.u.uRing, frame.ring || 0);
    const t = frame.targetMarker;
    gl.uniform3f(this.ground.u.uTarget, t ? t.x : 0, t ? t.z : 0, t ? 1 : 0);
    gl.uniform1f(this.ground.u.uFinish, frame.finish || 0);
    gl.uniform1f(this.ground.u.uLane, frame.lane ? 1 : 0);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.groundVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.enable(gl.CULL_FACE);

    common(this.capsule);
    gl.uniformMatrix4fv(this.capsule.u.uViewProj, false, this.viewProj);
    gl.bindVertexArray(this.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_SHORT, 0, frame.opaque);
    if (frame.transparent) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuffer);
      // Décale les attributs d'instance pour pointer sur la partie transparente.
      const stride = FLOATS_PER_INSTANCE * 4, base = frame.opaque * stride;
      [[2, 3, 0], [3, 4, 3], [4, 2, 7], [5, 3, 9], [6, 2, 12]].forEach(([loc, size, off]) =>
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, base + off * 4));
      gl.drawElementsInstanced(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_SHORT, 0, frame.transparent);
      [[2, 3, 0], [3, 4, 3], [4, 2, 7], [5, 3, 9], [6, 2, 12]].forEach(([loc, size, off]) =>
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off * 4));
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  }

  // Rayon monde passant par un pixel du canevas (coordonnées CSS).
  ray(px: number, py: number): { origin: Vec3; dir: Vec3 } {
    const rect = this.canvas.getBoundingClientRect();
    const x = ((px - rect.left) / rect.width) * 2 - 1, y = 1 - ((py - rect.top) / rect.height) * 2;
    const inv = this.invViewProj!;
    const near = transformPoint(inv, [x, y, -1]), far = transformPoint(inv, [x, y, 1]);
    return { origin: near, dir: normalize(sub(far, near)) };
  }

  // Projection d'un point monde vers l'écran (coordonnées CSS), null s'il est derrière.
  project(p: Vec3): [number, number] | null {
    const m = this.viewProj;
    if (!m) return null;
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0) return null;
    const x = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w;
    const y = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w;
    return [(x * 0.5 + 0.5) * this.canvas.clientWidth, (0.5 - y * 0.5) * this.canvas.clientHeight];
  }
}
