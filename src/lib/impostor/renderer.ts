// Impostor renderer (WebGL2): draws the subject straight from the captured frames.
//
// Each view is a frame (premultiplied RGBA) plus a per-pixel depth map. For every
// screen pixel the ray is marched through the depth maps of the k views closest
// in direction (hierarchical min-depth tiles skip empty space), the surface is
// refined by bisection, and the colours of the views that agree are blended with
// unstructured-lumigraph weights. A voxel hull carved from the depth maps is drawn
// first (depth only) so each pixel starts its march at the subject.
//
// Cameras follow COLMAP/OpenCV: world → camera, x right, y down, z forward.

import type { ImpostorSet, ViewDef } from "./types";

export const MAX_K = 4;
const NEAR = 0.05, FAR = 1000;

// ---------- math ----------

export type V3 = [number, number, number];
export type M4 = Float32Array;
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
/** World → camera looking from `eye` at `target` (OpenCV axes). */
export function lookAt(eye: V3, target: V3, up: V3): { R: Float32Array; t: Float32Array } {
  const z = norm(sub(target, eye));
  const x = norm(cross(z, up));
  const y = cross(z, x);
  return { R: new Float32Array([...x, ...y, ...z]), t: new Float32Array([-dot(x, eye), -dot(y, eye), -dot(z, eye)]) };
}
/** Camera centre from R, t (world → camera). */
export function camCentre(R: ArrayLike<number>, t: ArrayLike<number>): V3 {
  return [
    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
  ];
}
const colMajor3 = (R: ArrayLike<number>) => new Float32Array([R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
function m4mul(a: ArrayLike<number>, b: ArrayLike<number>): M4 {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  return o;
}
const m4rows = (rows: number[][]): M4 => {
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = rows[r][c];
  return o;
};
export function m4inv(m: ArrayLike<number>): M4 {
  const a = Array.from({ length: 4 }, (_, r) => [0, 1, 2, 3].map((c) => m[c * 4 + r]).concat([0, 1, 2, 3].map((c) => +(c === r))));
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c];
    for (let j = 0; j < 8; j++) a[c][j] /= d;
    for (let r = 0; r < 4; r++)
      if (r !== c) {
        const f = a[r][c];
        for (let j = 0; j < 8; j++) a[r][j] -= f * a[c][j];
      }
  }
  return m4rows(a.map((row) => row.slice(4)));
}
export interface Cam {
  R: ArrayLike<number>; // world → camera, row-major
  t: ArrayLike<number>;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
}
/** OpenCV camera → world-to-clip matrix (column-major). */
export function viewProj(cam: Cam): M4 {
  const { R, t, fx, fy, cx, cy, w, h } = cam;
  const A = (FAR + NEAR) / (FAR - NEAR), B = (-2 * FAR * NEAR) / (FAR - NEAR);
  const K = m4rows([
    [(2 * fx) / w, 0, (2 * cx) / w - 1, 0],
    [0, (-2 * fy) / h, -((2 * cy) / h - 1), 0],
    [0, 0, A, B],
    [0, 0, 1, 0],
  ]);
  const E = m4rows([[R[0], R[1], R[2], t[0]], [R[3], R[4], R[5], t[1]], [R[6], R[7], R[8], t[2]], [0, 0, 0, 1]]);
  return m4mul(K, E);
}

// ---------- shaders ----------

const VS = `#version 300 es
precision highp float;
uniform vec3 uCentre;
uniform vec3 uEye;
uniform float uQuad;
uniform mat4 uVP;
uniform mat4 uInvVP;
uniform bool uFull; // eye inside (or almost) the bounding sphere: full screen
uniform bool uHull; // draw the voxel hull (aPos) instead of the sphere quad
layout(location = 0) in vec3 aPos;
out vec4 vWorld;
invariant gl_Position;
void main() {
  if (uHull) {
    vWorld = vec4(aPos, 1.0);
    gl_Position = uVP * vec4(aPos, 1.0);
    return;
  }
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  if (uFull) {
    gl_Position = vec4(corner, 0.0, 1.0);
    vWorld = uInvVP * vec4(corner, -1.0, 1.0);
    return;
  }
  vec3 n = normalize(uEye - uCentre);
  vec3 a = abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0);
  vec3 u = normalize(cross(a, n));
  vec3 v = cross(n, u);
  vec3 world = uCentre + (u * corner.x + v * corner.y) * uQuad;
  vWorld = vec4(world, 1.0);
  gl_Position = uVP * vec4(world, 1.0);
}`;

// One variant per (hull, k): a constant K unrolls the view loop and keeps the
// uniform array indices static (mobile GPUs).
const FS = (hull: boolean, k: number) => `#version 300 es
${hull ? "#define HULL\n" : ""}#define K ${k}
precision highp float;
precision highp sampler2DArray;
uniform sampler2DArray uColor;
uniform sampler2DArray uDepth;
uniform highp sampler2DArray uTiles; // min depth per tile, one layer per view, mips = levels
uniform int uLayer[${MAX_K}];
uniform int uVi[${MAX_K}];
uniform mat3 uR[${MAX_K}];
uniform vec3 uT[${MAX_K}];
uniform float uW[${MAX_K}];
uniform vec2 uZr[${MAX_K}]; // depth range of each view, padded
uniform vec2 uZq[${MAX_K}]; // exact range, to decode u8 depth
uniform vec4 uCrop[${MAX_K}]; // view crop: x0, y0, x1, y1 (view pixels)
uniform vec2 uOff[${MAX_K}]; // atlas pixel = view pixel + uOff
uniform vec2 uFk[${MAX_K}], uCk[${MAX_K}]; // per-view intrinsics
uniform vec2 uImg[${MAX_K}]; // view image size (outside it: unknown)
uniform bool uDepthU8;
uniform float uPage;
uniform float uStride; // march step, in view pixels
uniform vec3 uEye, uCentre;
uniform float uRadius;
uniform int uSteps;
uniform float uThick;
uniform float uTile;
uniform int uTilesN;
uniform int uMaxLvl;
uniform bool uHiz;
uniform float uHizMin;
uniform float uHullEps;
uniform float uSilR;
uniform float uSilDepth;
uniform vec2 uConf;
uniform mat4 uVP;
in vec4 vWorld;
out vec4 outColor;

vec3 proj(int k, vec3 p) {
  vec3 c = uR[k] * p + uT[k];
  return vec3(uFk[k] * c.xy / c.z + uCk[k], c.z);
}
float depthAt(int k, vec2 px) {
  if (px.x < uCrop[k].x || px.y < uCrop[k].y || px.x >= uCrop[k].z || px.y >= uCrop[k].w) return 0.0;
  float v = texelFetch(uDepth, ivec3(ivec2(floor(px + uOff[k])), uLayer[k]), 0).r;
  if (!uDepthU8 || v == 0.0) return v;
  return mix(uZq[k].x, uZq[k].y, (v * 255.0 - 1.0) / 254.0);
}
// The ray crossed an "unknown" pixel (negative depth): with no surface found the
// view cannot claim the ray is empty there.
bool gUnknown = false;
bool behind(int k, vec3 p) {
  vec3 q = proj(k, p);
  float z = depthAt(k, q.xy);
  if (z < 0.0) gUnknown = true;
  return z > 0.0 && q.z >= z;
}
float tileMin(int k, ivec2 tile, int lvl) {
  int n = uTilesN >> lvl;
  if (tile.x < 0 || tile.y < 0 || tile.x >= n || tile.y >= n) return 1e9;
  return texelFetch(uTiles, ivec3(tile, uVi[k]), lvl).r;
}
// Bilinear depth when the 4 texels are valid and continuous (at an occlusion edge
// the nearest texel is safer).
float depthLin(int k, vec2 px) {
  vec2 f = px - 0.5;
  vec2 i0 = floor(f) + 0.5, w = fract(f);
  float a = depthAt(k, i0), b = depthAt(k, i0 + vec2(1, 0)), c = depthAt(k, i0 + vec2(0, 1)), e = depthAt(k, i0 + vec2(1, 1));
  float lo = min(min(a, b), min(c, e)), hi = max(max(a, b), max(c, e));
  if (lo <= 0.0 || hi - lo > 0.5 * uThick) return depthAt(k, px);
  return mix(mix(a, b, w.x), mix(c, e, w.x), w.y);
}
bool behindLin(int k, vec3 p) {
  vec3 q = proj(k, p);
  float z = depthLin(k, q.xy);
  return z > 0.0 && q.z >= z;
}
void refine(int k, vec3 o, vec3 d, float a, float c, inout int status, inout float th, inout vec2 px) {
  for (int j = 0; j < 6; j++) {
    float m = 0.5 * (a + c);
    if (behindLin(k, o + d * m)) c = m; else a = m;
  }
  vec3 q = proj(k, o + d * c);
  status = abs(q.z - depthLin(k, q.xy)) < uThick ? 1 : -1;
  // Rejected right at the view's silhouette (an empty pixel within uSilR px) and
  // only slightly behind its surface: the ray grazes an outline that differs by a
  // pixel or two between frames, so the view votes "empty" instead of abstaining;
  // otherwise a single view paints the edge alone and it breaks into specks. A point
  // well behind the surface (an arm behind the torso) is a real occlusion.
  if (status < 0 && uSilR > 0.0 && q.z - depthAt(k, q.xy) < uSilDepth) {
    for (int j = 0; j < 8; j++) {
      float an = float(j) * 0.785398;
      if (depthAt(k, q.xy + uSilR * vec2(cos(an), sin(an))) == 0.0) { status = 0; break; }
    }
  }
  th = c;
  px = q.xy;
}

// Surface search along the ray in view k (linear, or hierarchical for long segments).
void marchView(int k, vec3 o, vec3 d, float t0, float t1, inout int status, inout float th, inout vec2 px) {
  gUnknown = false;
  vec3 a0 = uR[k] * o + uT[k];
  vec3 dd = uR[k] * d;
  float ta = t0, tb = t1;
  if (abs(dd.z) > 1e-6) {
    float z0 = (uZr[k].x - a0.z) / dd.z, z1 = (uZr[k].y - a0.z) / dd.z;
    ta = max(ta, min(z0, z1));
    tb = min(tb, max(z0, z1));
  }
  float len = ta < tb ? length(proj(k, o + d * tb).xy - proj(k, o + d * ta).xy) : 0.0;
  if (ta < tb && (!uHiz || len < uHizMin)) {
    int n = clamp(int(ceil(len / uStride)), 1, uSteps);
    float prev = ta;
    for (int i = 0; i <= 256; i++) {
      if (i > n) break;
      float t = mix(ta, tb, float(i) / float(n));
      if (behind(k, o + d * t)) { refine(k, o, d, prev, t, status, th, px); break; }
      prev = t;
    }
  } else if (ta < tb) {
    // Tiles of uTile·2^lvl view pixels hold their min depth: if the ray stays in
    // front of it across the tile it cannot hit anything there, so skip and go up a
    // level; otherwise go down, and march finely at level 0.
    float epsT = (tb - ta) / max(len, 1.0) * 0.02;
    float sx = dd.x * a0.z - a0.x * dd.z, sy = dd.y * a0.z - a0.y * dd.z;
    float t = ta, prev = ta;
    int lvl = 2;
    for (int it = 0; it < 192; it++) {
      if (t >= tb) break;
      vec3 c = a0 + dd * t;
      vec2 q = uFk[k] * c.xy / c.z + uCk[k];
      float sz = uTile * float(1 << lvl);
      vec2 tile = floor(q / sz);
      vec2 X = (tile + vec2(sx > 0.0 ? 1.0 : 0.0, sy > 0.0 ? 1.0 : 0.0)) * sz - uCk[k];
      float dx = X.x * dd.z - uFk[k].x * dd.x, dy = X.y * dd.z - uFk[k].y * dd.y;
      float tx = abs(dx) > 1e-12 ? (uFk[k].x * a0.x - X.x * a0.z) / dx : 1e30;
      float ty = abs(dy) > 1e-12 ? (uFk[k].y * a0.y - X.y * a0.z) / dy : 1e30;
      if (tx < t) tx = 1e30;
      if (ty < t) ty = 1e30;
      float te = min(tb, min(tx, ty));
      float zmin = tileMin(k, ivec2(tile), lvl);
      if (max(c.z, a0.z + dd.z * te) < zmin) {
        prev = te;
        t = te + epsT;
        lvl = min(lvl + 1, uMaxLvl);
        continue;
      }
      if (lvl > 0) { lvl--; continue; }
      float seg = length(proj(k, o + d * te).xy - q);
      int n = clamp(int(ceil(seg / uStride)), 1, 16);
      bool hit = false;
      for (int i = 0; i <= 16; i++) {
        if (i > n) break;
        float tt = mix(t, te, float(i) / float(n));
        if (behind(k, o + d * tt)) { refine(k, o, d, prev, tt, status, th, px); hit = true; break; }
        prev = tt;
      }
      if (hit) break;
      t = te + epsT;
    }
  }
  if (status == 0 && gUnknown) status = -1;
  // No surface, but the ray leaves the view's image (cropped frames): the view
  // does not know what is there, so it does not vote.
  if (status == 0 && ta < tb) {
    vec2 p0 = proj(k, o + d * ta).xy, p1 = proj(k, o + d * tb).xy;
    if (any(lessThan(min(p0, p1), vec2(0.0))) || any(greaterThan(max(p0, p1), uImg[k]))) status = -1;
  }
}

void main() {
  vec3 o = uEye;
  vec3 d = normalize(vWorld.xyz / vWorld.w - uEye);
  vec3 oc = o - uCentre;
  float b = dot(oc, d);
  float disc = b * b - (dot(oc, oc) - uRadius * uRadius);
  if (disc <= 0.0) discard;
  float s = sqrt(disc);
  float t0 = max(-b - s, 0.0), t1 = -b + s;
#ifdef HULL
  // Front face of the hull (the nearest, thanks to the pre-pass): the ray starts on
  // it. Back face: the eye is inside the hull or the near plane clipped it.
  if (gl_FrontFacing) t0 = max(t0, dot(vWorld.xyz / vWorld.w - o, d) - uHullEps);
#endif
  vec4 acc = vec4(0.0);
  float wsum = 0.0, tacc = 0.0, tw = 0.0;
  for (int k = 0; k < K; k++) {
    int status = 0; // 1 hit, 0 empty, -1 rejected (occluded in the view)
    float th = -1.0;
    vec2 px;
    marchView(k, o, d, t0, t1, status, th, px);
    if (status < 0) continue;
    vec2 cp = clamp(px, uCrop[k].xy + 0.5, uCrop[k].zw - 0.5) + uOff[k];
    vec4 col = status == 1 ? texture(uColor, vec3(cp / uPage, float(uLayer[k]))) : vec4(0.0);
    acc += uW[k] * col;
    wsum += uW[k];
    if (col.a > 0.0) { tacc += uW[k] * col.a * th; tw += uW[k] * col.a; }
  }
  if (wsum <= 0.0) discard;
  outColor = acc / wsum;
  // Where most views were rejected (occlusion) a single view decides, and the
  // capture's inconsistencies show raw: fade by the share of weight that voted.
  if (uConf.x < uConf.y) {
    float allW = 0.0;
    for (int k = 0; k < K; k++) allW += uW[k];
    outColor *= smoothstep(uConf.x, uConf.y, wsum / max(allW, 1e-6));
  }
  if (outColor.a < 1.0 / 255.0 || tw <= 0.0) discard;
#ifndef HULL
  vec4 cl = uVP * vec4(o + d * (tacc / tw), 1.0);
  gl_FragDepth = clamp(0.5 * cl.z / cl.w + 0.5, 0.0, 1.0);
#endif
}`;

// Hull pre-pass: depth only.
const VS_PRE = `#version 300 es
precision highp float;
uniform mat4 uVP;
layout(location = 0) in vec3 aPos;
invariant gl_Position;
void main() { gl_Position = uVP * vec4(aPos, 1.0); }`;
const FS_PRE = `#version 300 es
precision mediump float;
out vec4 o;
void main() { o = vec4(0.0); }`;

// ---------- renderer ----------

export interface RenderOptions {
  /** Views blended per pixel (1–4). */
  k: number;
  /** March step, in view pixels. */
  stride: number;
  steps: number;
  /** Surface thickness test, as a fraction of the subject radius. */
  thick: number;
  hiz: boolean;
  hizMin: number;
  maxLvl: number;
  hull: boolean;
  /** Grazing rejections near a view's silhouette vote "empty" (search radius, view px; 0 = off). */
  silR: number;
  /** … only when the point is less than this behind the view's surface (fraction of the radius). */
  silDepth: number;
  /** Confidence fade (share of the k views' weight that voted); lo >= hi = off. */
  confLo: number;
  confHi: number;
}
export const defaultRenderOptions: RenderOptions = {
  k: 3, stride: 1.5, steps: 128, thick: 0.03, hiz: true, hizMin: 32, maxLvl: 5, hull: true,
  silR: 1.5, silDepth: 0.15, confLo: 0.3, confHi: 0.6,
};

export type Rect = { x: number; y: number; w: number; h: number };

/** Compressed colour formats this WebGL2 context can sample. */
export function compressedSupport(gl: WebGL2RenderingContext) {
  return { bc7: !!gl.getExtension("EXT_texture_compression_bptc"), astc: !!gl.getExtension("WEBGL_compressed_texture_astc") };
}
const BPTC_RGBA = 0x8e8c; // COMPRESSED_RGBA_BPTC_UNORM_EXT
const ASTC_4X4 = 0x93b0; // COMPRESSED_RGBA_ASTC_4x4_KHR
type Program = { prog: WebGLProgram; U: Record<string, WebGLUniformLocation | null> };

/** GPU resources for one view set and the draw call. One per WebGL2 context. */
export class ImpostorRenderer {
  readonly meta: ImpostorSet["meta"];
  readonly centre: V3;
  readonly up: V3;
  readonly viewDirs: V3[];
  /** Mean height of the capture cameras above the centre (along `up`). */
  readonly camHeight: number;
  readonly gpuBytes: number;
  options: RenderOptions = { ...defaultRenderOptions };
  private readonly rects: number[][];
  private readonly page: number;
  private readonly pages: number;
  private readonly u8: boolean;
  private readonly zq: Float32Array;
  private readonly zRange: Float32Array;
  private readonly tile: number;
  private readonly tilesN: number;
  private readonly tileLevels: number;
  private readonly progs = new Map<string, Program>();
  private readonly pre: Program;
  private readonly tex: WebGLTexture[] = [];
  private readonly buffers: WebGLBuffer[] = [];
  private readonly quadVao: WebGLVertexArrayObject;
  private readonly hull: { vao: WebGLVertexArrayObject; n: number; vox: number };

  constructor(
    private readonly gl: WebGL2RenderingContext,
    set: ImpostorSet,
  ) {
    const { meta } = set;
    this.meta = meta;
    const N = meta.size, L = meta.views.length;
    this.centre = meta.centre as V3;
    this.up = norm(meta.up as V3);
    this.viewDirs = meta.views.map((v) => norm(sub(camCentre(v.R, v.t), this.centre)));
    this.camHeight = meta.views.reduce((s, v) => s + dot(sub(camCentre(v.R, v.t), this.centre), this.up), 0) / L;
    const atlas = meta.atlas;
    this.page = atlas.page;
    this.pages = atlas.pages;
    this.u8 = atlas.depth === "u8";
    this.rects = meta.views.map((v) => v.rect);
    this.zq = new Float32Array(meta.views.flatMap((v) => v.zr));
    this.zRange = new Float32Array(2 * L);
    for (let i = 0; i < L; i++) {
      // Rounding slack (half float / u8) and the thickness test.
      const lo = this.zq[2 * i], hi = this.zq[2 * i + 1];
      const pad = 0.01 * meta.radius + (hi - lo) / 254 + hi * 1e-3;
      this.zRange[2 * i] = Math.max(lo - pad, 0);
      this.zRange[2 * i + 1] = hi + pad;
    }
    this.pre = this.program(VS_PRE, FS_PRE);
    const cf = set.colorFormat ?? "rgba8";
    if (cf !== "rgba8") {
      const ok = compressedSupport(gl);
      if (!ok[cf]) throw new Error(`this GPU cannot sample ${cf.toUpperCase()} textures`);
    }
    const internal = cf === "bc7" ? BPTC_RGBA : cf === "astc" ? ASTC_4X4 : gl.RGBA8;
    this.tex.push(
      this.arrayTexture(internal, gl.LINEAR, () =>
        cf === "rgba8"
          ? gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, this.page, this.page, this.pages, gl.RGBA, gl.UNSIGNED_BYTE, set.color)
          : gl.compressedTexSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, this.page, this.page, this.pages, internal, set.color)),
      this.u8
        ? this.arrayTexture(gl.R8, gl.NEAREST, () =>
            gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, this.page, this.page, this.pages, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(set.depth)))
        : this.arrayTexture(gl.R16F, gl.NEAREST, () =>
            gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, this.page, this.page, this.pages, gl.RED, gl.HALF_FLOAT, new Uint16Array(set.depth))),
    );
    this.gpuBytes = set.color.byteLength + set.depth.byteLength;
    this.tile = N > 1024 ? 16 : 8;
    this.tilesN = Math.ceil(N / this.tile);
    this.tileLevels = Math.floor(Math.log2(this.tilesN)) + 1;
    const levels = this.buildTiles(set);
    this.hull = this.buildHull(levels);
    this.quadVao = gl.createVertexArray()!;
  }

  private program(vs: string, fs: string): Program {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      return s;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "link");
    const U = new Proxy({} as Record<string, WebGLUniformLocation | null>, {
      get: (cache, name: string) => (name in cache ? cache[name] : (cache[name] = gl.getUniformLocation(prog, name))),
    });
    return { prog, U };
  }
  private getProg(hull: boolean, k: number) {
    const key = `${+hull}${k}`;
    let p = this.progs.get(key);
    if (!p) this.progs.set(key, (p = this.program(VS, FS(hull, k))));
    return p;
  }

  private arrayTexture(internal: number, filter: number, upload: () => void) {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, internal, this.page, this.page, this.pages);
    upload();
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  /** Min-depth pyramid: smallest z of each TILE-px tile of each view (empty = 1e9). */
  private buildTiles(set: ImpostorSet) {
    const gl = this.gl;
    const L = this.meta.views.length, TN = this.tilesN, TILE = this.tile, P = this.page;
    const lvl0 = new Float32Array(TN * TN * L).fill(1e9);
    const u8 = this.u8 ? new Uint8Array(set.depth) : null;
    const h16 = u8 ? null : new Uint16Array(set.depth);
    const half = (h: number) => {
      const e = (h >> 10) & 31, m = h & 1023;
      return e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15);
    };
    for (let i = 0; i < L; i++) {
      const [page, ax, ay, x0, y0, rw, rh] = this.rects[i];
      const lo = this.zq[2 * i], hi = this.zq[2 * i + 1];
      const base = i * TN * TN;
      for (let y = 0; y < rh; y++) {
        const row = (page * P + ay + y) * P + ax;
        const ty = ((y0 + y) / TILE) | 0;
        for (let x = 0; x < rw; x++) {
          const v = u8 ? u8[row + x] : h16![row + x];
          if (!v) continue;
          // Unknown (negative half): counts as z = 0, so the tile is never skipped.
          const z = u8 ? lo + ((hi - lo) * (v - 1)) / 254 : v & 0x8000 ? 0 : half(v);
          const ti = base + ty * TN + (((x0 + x) / TILE) | 0);
          if (z < lvl0[ti]) lvl0[ti] = z;
        }
      }
    }
    for (let j = 0; j < lvl0.length; j++) if (lvl0[j] < 1e9) lvl0[j] *= 1 - 1e-4;
    const tex = gl.createTexture()!;
    this.tex.push(tex);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, this.tileLevels, gl.R32F, TN, TN, L);
    const levels: Float32Array[] = [];
    let cur = lvl0, n = TN;
    for (let l = 0; l < this.tileLevels; l++) {
      if (l > 0) {
        const m = Math.max(1, n >> 1), next = new Float32Array(m * m * L);
        for (let i = 0; i < L; i++)
          for (let y = 0; y < m; y++)
            for (let x = 0; x < m; x++) {
              let z = 1e9;
              for (let dy = 0; dy < 2; dy++)
                for (let dx = 0; dx < 2; dx++) {
                  const sx = 2 * x + dx, sy = 2 * y + dy;
                  if (sx < n && sy < n) z = Math.min(z, cur[(i * n + sy) * n + sx]);
                }
              next[(i * m + y) * m + x] = z;
            }
        cur = next;
        n = m;
      }
      levels.push(cur);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, l, 0, 0, 0, n, n, L, gl.RED, gl.FLOAT, cur);
    }
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return levels;
  }

  /** Voxel hull over the bounding sphere: a voxel goes when some view sees all of it
   *  in front of the min depth of its footprint (conservative), then 1-voxel dilation
   *  and only the boundary faces, wound counter-clockwise seen from outside. */
  private buildHull(levels: Float32Array[]) {
    const gl = this.gl;
    const { meta, centre } = this;
    const N = meta.size, TILE = this.tile, TN = this.tilesN, TL = this.tileLevels;
    const G = 64;
    const r = meta.radius, vox = (2 * r) / G, hd = (vox * Math.sqrt(3)) / 2;
    const lo = centre.map((c) => c - r) as V3;
    const cx = new Float32Array(G), cy = new Float32Array(G), cz = new Float32Array(G);
    for (let i = 0; i < G; i++) {
      cx[i] = lo[0] + (i + 0.5) * vox;
      cy[i] = lo[1] + (i + 0.5) * vox;
      cz[i] = lo[2] + (i + 0.5) * vox;
    }
    const live: number[] = [];
    for (let z = 0; z < G; z++)
      for (let y = 0; y < G; y++)
        for (let x = 0; x < G; x++)
          if (Math.hypot(cx[x] - centre[0], cy[y] - centre[1], cz[z] - centre[2]) <= r + hd) live.push((z * G + y) * G + x);
    let cand = Int32Array.from(live);
    meta.views.forEach((v: ViewDef, i) => {
      const R = v.R, t = v.t, iw = v.w ?? N, ih = v.h ?? N;
      const keep = new Int32Array(cand.length);
      let nk = 0;
      for (const id of cand) {
        const x = id % G, y = ((id / G) | 0) % G, z = (id / (G * G)) | 0;
        const px = cx[x], py = cy[y], pz = cz[z];
        const qz = R[6] * px + R[7] * py + R[8] * pz + t[2];
        if (qz <= hd * 1.5) { keep[nk++] = id; continue; }
        const qx = R[0] * px + R[1] * py + R[2] * pz + t[0];
        const qy = R[3] * px + R[4] * py + R[5] * pz + t[1];
        const u = (v.fx * qx) / qz + v.cx, w = (v.fy * qy) / qz + v.cy;
        const rad = (Math.max(v.fx, v.fy) * hd) / (qz - hd);
        // Footprint leaves the image (cropped frames): the view does not know.
        if (u - rad < 0 || w - rad < 0 || u + rad >= iw || w + rad >= ih) { keep[nk++] = id; continue; }
        let l = 0;
        while (l < TL - 1 && TILE << l < 2 * rad) l++;
        const s = TILE << l, n = TN >> l, lv = levels[l];
        const x0 = Math.floor((u - rad) / s), x1 = Math.floor((u + rad) / s);
        const y0 = Math.floor((w - rad) / s), y1 = Math.floor((w + rad) / s);
        let m = 1e9;
        for (let ty = y0; ty <= y1; ty++)
          for (let tx = x0; tx <= x1; tx++)
            if (tx >= 0 && ty >= 0 && tx < n && ty < n) m = Math.min(m, lv[(i * n + ty) * n + tx]);
        if (qz + hd >= m) keep[nk++] = id;
      }
      cand = keep.subarray(0, nk);
    });
    const dil = new Uint8Array(G * G * G);
    for (const id of cand) {
      const x = id % G, y = ((id / G) | 0) % G, z = (id / (G * G)) | 0;
      for (let dz = -1; dz <= 1; dz++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const X = x + dx, Y = y + dy, Z = z + dz;
            if (X >= 0 && Y >= 0 && Z >= 0 && X < G && Y < G && Z < G) dil[(Z * G + Y) * G + X] = 1;
          }
    }
    const pos: number[] = [], idx: number[] = [];
    const at = (x: number, y: number, z: number) => x >= 0 && y >= 0 && z >= 0 && x < G && y < G && z < G && dil[(z * G + y) * G + x] === 1;
    for (let z = 0; z < G; z++)
      for (let y = 0; y < G; y++)
        for (let x = 0; x < G; x++) {
          if (!dil[(z * G + y) * G + x]) continue;
          for (let a = 0; a < 3; a++)
            for (const sgn of [-1, 1]) {
              const nb = [0, 0, 0];
              nb[a] = sgn;
              if (at(x + nb[0], y + nb[1], z + nb[2])) continue;
              const b = (a + 1) % 3, c = (a + 2) % 3;
              const base = pos.length / 3;
              const quad = sgn > 0 ? [[0, 0], [1, 0], [1, 1], [0, 1]] : [[0, 0], [0, 1], [1, 1], [1, 0]];
              for (const [i, j] of quad) {
                const g = [x, y, z];
                const p = [0, 0, 0];
                p[a] = g[a] + (sgn > 0 ? 1 : 0);
                p[b] = g[b] + i;
                p[c] = g[c] + j;
                pos.push(lo[0] + p[0] * vox, lo[1] + p[1] * vox, lo[2] + p[2] * vox);
              }
              idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
            }
        }
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const ib = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.buffers.push(vb, ib);
    return { vao, n: idx.length, vox };
  }

  /** Compiles the shader variants for `k` up front (compiling mid-session stalls frames). */
  warm(k = this.options.k) {
    for (const hull of [true, false]) this.getProg(hull, Math.max(1, Math.min(MAX_K, k, this.meta.views.length - 1)));
  }

  /** The k views closest in direction to `eye`, with ULR weights (cut-off = (k+1)-th angle). */
  pickViews(eye: V3, k: number) {
    const d = norm(sub(eye, this.centre));
    const ang = this.viewDirs.map((v, i) => ({ i, a: Math.acos(Math.max(-1, Math.min(1, dot(v, d)))) }));
    ang.sort((x, y) => x.a - y.a);
    const thr = ang[Math.min(k, ang.length - 1)].a;
    const sel = ang.slice(0, k).map(({ i, a }) => ({ i, w: Math.max(0, 1 - a / thr) / Math.max(a, 1e-5) }));
    const s = sel.reduce((acc, x) => acc + x.w, 0) || 1;
    return sel.map((x) => ({ i: x.i, w: x.w / s }));
  }

  /** Draws the subject with `vp` (world → clip) into `rect`. `clear` clears colour and
   *  depth inside the rect (null: depth only); `selEye` picks the views (default `eye`). */
  draw(vp: M4, eye: V3, rect: Rect, clear: [number, number, number, number] | null, selEye: V3 = eye) {
    const gl = this.gl, o = this.options, meta = this.meta;
    gl.viewport(rect.x, rect.y, rect.w, rect.h);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(rect.x, rect.y, rect.w, rect.h);
    gl.clearDepth(1);
    if (clear) gl.clearColor(...clear);
    gl.clear(clear ? gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT : gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.DEPTH_TEST);
    const useHull = o.hull && this.hull.n > 0;
    if (useHull) {
      // Depth of the nearest hull face, pushed back a little; the main pass (LEQUAL,
      // no depth writes) then shades that face only, with early-z.
      const mask = gl.getParameter(gl.COLOR_WRITEMASK) as boolean[];
      gl.useProgram(this.pre.prog);
      gl.uniformMatrix4fv(this.pre.U.uVP, false, vp);
      gl.colorMask(false, false, false, false);
      gl.disable(gl.BLEND);
      gl.depthFunc(gl.LESS);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 4);
      gl.bindVertexArray(this.hull.vao);
      gl.drawElements(gl.TRIANGLES, this.hull.n, gl.UNSIGNED_INT, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.colorMask(mask[0], mask[1], mask[2], mask[3]);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);
    }
    const k = Math.max(1, Math.min(MAX_K, o.k, meta.views.length - 1));
    const { prog, U } = this.getProg(useHull, k);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(prog);
    gl.bindVertexArray(useHull ? this.hull.vao : this.quadVao);
    const [colorTex, depthTex, tilesTex] = this.tex;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, colorTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, depthTex);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tilesTex);
    gl.uniform1i(U.uColor, 0);
    gl.uniform1i(U.uDepth, 1);
    gl.uniform1i(U.uTiles, 2);
    const sel = this.pickViews(selEye, k);
    sel.forEach(({ i, w }, j) => {
      const v = meta.views[i];
      const [page, ax, ay, x0, y0, rw, rh] = this.rects[i];
      gl.uniform1i(U[`uLayer[${j}]`], page);
      gl.uniform1i(U[`uVi[${j}]`], i);
      gl.uniform2f(U[`uFk[${j}]`], v.fx, v.fy);
      gl.uniform2f(U[`uCk[${j}]`], v.cx, v.cy);
      gl.uniform2f(U[`uImg[${j}]`], v.w, v.h);
      gl.uniform4f(U[`uCrop[${j}]`], x0, y0, x0 + rw, y0 + rh);
      gl.uniform2f(U[`uOff[${j}]`], ax - x0, ay - y0);
      gl.uniform2f(U[`uZq[${j}]`], this.zq[2 * i], this.zq[2 * i + 1]);
      gl.uniformMatrix3fv(U[`uR[${j}]`], false, colMajor3(v.R));
      gl.uniform3fv(U[`uT[${j}]`], v.t);
      gl.uniform1f(U[`uW[${j}]`], w);
      gl.uniform2f(U[`uZr[${j}]`], this.zRange[2 * i], this.zRange[2 * i + 1]);
    });
    gl.uniform1f(U.uPage, this.page);
    gl.uniform1i(U.uDepthU8, this.u8 ? 1 : 0);
    gl.uniform3fv(U.uEye, eye);
    gl.uniform3fv(U.uCentre, this.centre);
    gl.uniform1f(U.uRadius, meta.radius);
    gl.uniform1i(U.uSteps, o.steps);
    gl.uniform1f(U.uStride, o.stride);
    gl.uniform1f(U.uThick, o.thick * meta.radius);
    gl.uniform1f(U.uTile, this.tile);
    gl.uniform1i(U.uTilesN, this.tilesN);
    gl.uniform1i(U.uMaxLvl, Math.min(o.maxLvl, this.tileLevels - 1));
    gl.uniform1i(U.uHiz, o.hiz ? 1 : 0);
    gl.uniform1f(U.uHizMin, o.hizMin);
    // Quad covering the sphere's silhouette as seen from the eye.
    const D = Math.hypot(...sub(eye, this.centre));
    gl.uniform1i(U.uFull, D < meta.radius * 1.05 ? 1 : 0);
    gl.uniform1f(U.uQuad, ((meta.radius * D) / Math.sqrt(Math.max(D * D - meta.radius * meta.radius, 1e-6))) * 1.01);
    gl.uniformMatrix4fv(U.uVP, false, vp);
    gl.uniformMatrix4fv(U.uInvVP, false, m4inv(vp));
    gl.uniform1i(U.uHull, useHull ? 1 : 0);
    gl.uniform1f(U.uHullEps, this.hull.vox * 0.01);
    gl.uniform1f(U.uSilR, o.silR);
    gl.uniform1f(U.uSilDepth, o.silDepth * meta.radius);
    gl.uniform2f(U.uConf, o.confLo, o.confHi);
    if (useHull) {
      gl.drawElements(gl.TRIANGLES, this.hull.n, gl.UNSIGNED_INT, 0);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
    } else gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    return sel;
  }

  dispose() {
    const gl = this.gl;
    this.tex.forEach((t) => gl.deleteTexture(t));
    this.buffers.forEach((b) => gl.deleteBuffer(b));
    gl.deleteVertexArray(this.hull.vao);
    gl.deleteVertexArray(this.quadVao);
    for (const p of [...this.progs.values(), this.pre]) gl.deleteProgram(p.prog);
    this.progs.clear();
  }
}
