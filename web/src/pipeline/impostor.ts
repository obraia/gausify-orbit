// Impostor build in WebGPU: per-frame depth with no training.
//
// 1. Visual hull: a G³ grid around the orbit centre, carved by the masks (each
//    dilated by the voxel footprint); the exact hull depth of each pixel comes from
//    a short band search against every other frame's mask.
// 2. Refinement: plane sweep behind the hull, cost = colour difference with the
//    neighbouring frames over a 7×7 window (workgroup tiles), parabola sub-step and
//    a 5×5 median. A second pass searches around the first result.
// 3. Edge fill: the soft mask border (alpha > 0 but outside the hull) takes the
//    neighbouring depth, or its hair and fringe would vanish.
// The views are then cropped and packed into 2048² atlas pages (float16 depth).

import type { ImpostorSet, ViewDef } from "../../../src/lib/impostor/types";
import type { Msg } from "../../../src/lib/api";
import { readIntrinsics, readPoses } from "../scene";

export interface ImpostorOptions {
  /** Pixel budget per view: frames are scaled down to fit (memory ~ frames × pixels). */
  maxPixels: number;
  /** Longest side per view, px (applied with the pixel budget); missing = no limit. */
  maxSide?: number;
  grid: number;
  /** Fine mask dilation for the exact hull, px. */
  dilate: number;
  refines: number;
  /** Depths tested per refinement pass. */
  k: number;
  /** Step between them, in voxels. */
  step: number;
  /** Neighbouring frames on each side used for the colour cost. */
  nb: number;
  /** Cost per step away from the base depth (keeps textureless areas on the hull). */
  prior: number;
  /** Steps tested in front of the base in passes after the first. */
  front: number;
  edgeFill: number;
}
export const DEFAULT_IMPOSTOR: ImpostorOptions = {
  maxPixels: 500_000, grid: 256, dilate: 2, refines: 2, k: 48, step: 0.25, nb: 2, prior: 0.0005, front: 24, edgeFill: 20,
};

export interface ImpostorInputs {
  /** dataset/sparse/0 files. */
  cameras: Blob;
  images: Blob;
  /** Frame and mask (white = subject) of a registered image, by its name in images.bin. */
  frame(name: string): Promise<Blob>;
  mask(name: string): Promise<Blob>;
}

const TILE = 16, HALO = 3, TW = TILE + 2 * HALO; // 7×7 window

const WGSL = /* wgsl */ `
struct U {
  K: vec4f,        // fx fy cx cy
  dims: vec4u,     // W H nTrain G
  grid: vec4f,     // half ox oy oz
  vi: u32, nk: u32, kf: u32, nnb: u32,
  stepw: f32, prior: f32, guard: f32, vox: f32,
  r1: u32, r2: u32, thr: f32, nviews: u32,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> cams: array<f32>;      // [N,12]: R (rows) + t
@group(0) @binding(2) var<storage, read> train: array<u32>;
@group(0) @binding(3) var img: texture_2d_array<f32>;            // rgb + mask in alpha
@group(0) @binding(4) var msk: texture_2d_array<f32>;            // r = coarse dilation, g = fine
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var<storage, read_write> occ: array<u32>;
@group(0) @binding(7) var<storage, read_write> zh: array<f32>;   // [N,HW] hull depth
@group(0) @binding(8) var<storage, read_write> zb: array<f32>;   // [N,HW] pass base
@group(0) @binding(9) var<storage, read_write> zo: array<f32>;   // [N,HW] pass output
@group(0) @binding(10) var<storage, read_write> cost: array<f32>; // [K,HW]
@group(0) @binding(11) var<storage, read_write> tmp: array<f32>;  // [HW]
@group(0) @binding(12) var<storage, read> nbs: array<u32>;
@group(0) @binding(13) var<storage, read_write> tmpu: array<u32>;
@group(0) @binding(14) var mskOut: texture_storage_2d_array<rgba8unorm, write>;

fn tocam(v: u32, P: vec3f) -> vec3f {
  let o = v * 12u;
  return vec3f(cams[o]*P.x + cams[o+1u]*P.y + cams[o+2u]*P.z + cams[o+9u],
               cams[o+3u]*P.x + cams[o+4u]*P.y + cams[o+5u]*P.z + cams[o+10u],
               cams[o+6u]*P.x + cams[o+7u]*P.y + cams[o+8u]*P.z + cams[o+11u]);
}
fn rt(v: u32, a: vec3f) -> vec3f {
  let o = v * 12u;
  return vec3f(cams[o]*a.x + cams[o+3u]*a.y + cams[o+6u]*a.z,
               cams[o+1u]*a.x + cams[o+4u]*a.y + cams[o+7u]*a.z,
               cams[o+2u]*a.x + cams[o+5u]*a.y + cams[o+8u]*a.z);
}
fn proj(v: u32, P: vec3f) -> vec3f {
  let q = tocam(v, P);
  return vec3f(u.K.x * q.x / q.z + u.K.z, u.K.y * q.y / q.z + u.K.w, q.z);
}
fn inimg(p: vec3f) -> bool {
  return p.x >= 0.0 && p.y >= 0.0 && p.x < f32(u.dims.x) && p.y < f32(u.dims.y) && p.z > 0.0;
}
fn uvOf(p: vec3f) -> vec2f { return p.xy / vec2f(f32(u.dims.x), f32(u.dims.y)); }
fn voxSize(G: u32) -> f32 { return 2.0 * u.grid.x / f32(G - 1u); }
fn centre(v: u32) -> vec3f { let o = v * 12u; return -rt(v, vec3f(cams[o+9u], cams[o+10u], cams[o+11u])); }
fn rayDir(v: u32, x: u32, y: u32) -> vec3f {
  return rt(v, vec3f((f32(x) + 0.5 - u.K.z) / u.K.x, (f32(y) + 0.5 - u.K.w) / u.K.y, 1.0));
}

// Mask dilation, separable: horizontal pass into tmpu, vertical pass into msk.
@compute @workgroup_size(8, 8, 1)
fn dilateH(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  var m1 = 0.0; var m2 = 0.0;
  let r = i32(max(u.r1, u.r2));
  for (var d = -r; d <= r; d++) {
    let x = i32(g.x) + d;
    if (x < 0 || x >= i32(W)) { continue; }
    let a = textureLoad(img, vec2i(x, i32(g.y)), i32(g.z), 0).a;
    if (abs(d) <= i32(u.r1)) { m1 = max(m1, a); }
    if (abs(d) <= i32(u.r2)) { m2 = max(m2, a); }
  }
  tmpu[(g.z * H + g.y) * W + g.x] = u32(round(m1 * 255.0)) | (u32(round(m2 * 255.0)) << 8u);
}
@compute @workgroup_size(8, 8, 1)
fn dilateV(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  var m1 = 0u; var m2 = 0u;
  let r = i32(max(u.r1, u.r2));
  for (var d = -r; d <= r; d++) {
    let y = i32(g.y) + d;
    if (y < 0 || y >= i32(H)) { continue; }
    let t = tmpu[(g.z * H + u32(y)) * W + g.x];
    if (abs(d) <= i32(u.r1)) { m1 = max(m1, t & 255u); }
    if (abs(d) <= i32(u.r2)) { m2 = max(m2, (t >> 8u) & 255u); }
  }
  textureStore(mskOut, vec2i(g.xy), i32(g.z), vec4f(f32(m1) / 255.0, f32(m2) / 255.0, 0.0, 1.0));
}

// A voxel goes when it falls outside the (coarsely dilated) mask of a frame that
// sees it inside its image; it must be seen by at least half of the frames.
@compute @workgroup_size(64)
fn carve(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let G = u.dims.w;
  let id = g.x + g.y * nw.x * 64u;
  if (id >= G * G * G) { return; }
  let vox = voxSize(G);
  let P = u.grid.yzw - u.grid.x + vec3f(f32(id % G), f32((id / G) % G), f32(id / (G * G))) * vox;
  var seen = 0u;
  for (var k = 0u; k < u.dims.z; k++) {
    let v = train[k];
    let p = proj(v, P);
    if (!inimg(p)) { continue; }
    seen++;
    if (textureSampleLevel(msk, smp, uvOf(p), v, 0.0).r < 0.5) { occ[id] = 0u; return; }
  }
  occ[id] = select(0u, 1u, seen * 2u >= u.dims.z);
}

fn occAt(P: vec3f) -> bool {
  let G = u.dims.w;
  let q = vec3i(round(((P - u.grid.yzw) / u.grid.x + 1.0) * 0.5 * f32(G - 1u)));
  if (any(q < vec3i(0)) || any(q >= vec3i(i32(G)))) { return false; }
  return occ[(u32(q.z) * G + u32(q.y)) * G + u32(q.x)] != 0u;
}

// Exact hull depth of view u.vi: first occupied voxel along the ray, then the first
// point in a 3-voxel band inside every other frame's fine mask.
@compute @workgroup_size(8, 8)
fn hullDepth(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  let vi = u.vi;
  let o = vi * W * H + g.y * W + g.x;
  zh[o] = 0.0;
  if (textureLoad(img, vec2i(g.xy), i32(vi), 0).a <= 0.3) { return; }
  let d = rayDir(vi, g.x, g.y);
  let C = centre(vi);
  let h = u.grid.x; let vox = voxSize(u.dims.w);
  let dist = length(C - u.grid.yzw);
  let z1 = dist + 1.8 * h;
  var hit = -1.0;
  for (var z = max(dist - 1.8 * h, 0.01); z < z1; z += vox * 0.5) {
    if (occAt(C + d * z)) { hit = z; break; }
  }
  if (hit < 0.0) { return; }
  for (var s = 0u; s < 32u; s++) {
    let z = hit + (-2.5 + 3.0 * f32(s) / 31.0) * vox;
    let P = C + d * z;
    var ok = true;
    for (var k = 0u; k < u.dims.z && ok; k++) {
      let v = train[k];
      if (v == vi) { continue; }
      let p = proj(v, P);
      if (inimg(p) && textureSampleLevel(msk, smp, uvOf(p), v, 0.0).g < 0.5) { ok = false; }
    }
    if (ok) { zh[o] = z; return; }
  }
  zh[o] = hit;
}

// Holes / soft edge: 3×3 mean of valid neighbours where mask > thr and z <= 0 (zb → zo).
@compute @workgroup_size(8, 8, 1)
fn fill(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  let v = g.z;
  let o = (v * H + g.y) * W + g.x;
  let z = zb[o];
  zo[o] = z;
  if (z > 0.0 || textureLoad(img, vec2i(g.xy), i32(v), 0).a <= u.thr) { return; }
  var s = 0.0; var n = 0.0;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let x = i32(g.x) + dx; let y = i32(g.y) + dy;
    if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { continue; }
    let q = zb[(v * H + u32(y)) * W + u32(x)];
    if (q > 0.0) { s += q; n += 1.0; }
  } }
  if (n > 0.0) { zo[o] = s / n; }
}

// Search base: zb (with guard, never in front of the hull).
fn base(o: u32) -> f32 {
  let h = zh[o];
  if (u.guard > 0.5) { return select(h, max(zb[o], h), h > 0.0); }
  return zb[o];
}
var<workgroup> sa: array<f32, ${TW * TW}>;
var<workgroup> sn: array<f32, ${TW * TW}>;

// Colour cost of depth step k (workgroup z) for view u.vi, summed over a 7×7
// window from a tile + halo kept in workgroup memory.
@compute @workgroup_size(${TILE}, ${TILE}, 1)
fn sweep(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3u) {
  let W = u.dims.x; let H = u.dims.y; let vi = u.vi; let k = wg.z;
  let ox = i32(wg.x * ${TILE}u) - ${HALO}; let oy = i32(wg.y * ${TILE}u) - ${HALO};
  let off = (f32(k) - f32(u.kf)) * u.stepw;
  for (var t = li; t < ${TW * TW}u; t += ${TILE * TILE}u) {
    let x = ox + i32(t % ${TW}u); let y = oy + i32(t / ${TW}u);
    var a = 0.0; var n = 0.0;
    if (x >= 0 && y >= 0 && x < i32(W) && y < i32(H)) {
      let o = vi * W * H + u32(y) * W + u32(x);
      let z0 = base(o);
      if (z0 > 0.0) {
        let P = centre(vi) + rayDir(vi, u32(x), u32(y)) * (z0 + off);
        let ci = textureLoad(img, vec2i(x, y), i32(vi), 0).rgb;
        for (var j = 0u; j < u.nnb; j++) {
          let v = nbs[j];
          let p = proj(v, P);
          if (!inimg(p)) { continue; }
          let c = textureSampleLevel(img, smp, uvOf(p), v, 0.0);
          if (c.a <= 0.5) { continue; }
          let dd = abs(c.rgb - ci);
          a += dd.x + dd.y + dd.z; n += 1.0;
        }
      }
    }
    sa[t] = a; sn[t] = n;
  }
  workgroupBarrier();
  let x = wg.x * ${TILE}u + lid.x; let y = wg.y * ${TILE}u + lid.y;
  if (x >= W || y >= H) { return; }
  var a = 0.0; var n = 0.0;
  for (var dy = 0u; dy < 7u; dy++) { for (var dx = 0u; dx < 7u; dx++) {
    let t = (lid.y + dy) * ${TW}u + lid.x + dx;
    a += sa[t]; n += sn[t];
  } }
  let p = y * W + x;
  var c = select(9.0, a / max(n, 1e-6), n > 0.25 * 49.0) + u.prior * abs(f32(k) - f32(u.kf));
  if (u.guard > 0.5) {
    let o = vi * W * H + p;
    if (base(o) + off < zh[o] - 0.5 * u.vox) { c += 9.0; }
  }
  cost[k * W * H + p] = c;
}

// Cheapest depth step, refined by a parabola through its neighbours (→ tmp).
@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  let p = g.y * W + g.x; let HW = W * H;
  let o = u.vi * HW + p;
  let z0 = base(o);
  if (zh[o] <= 0.0) { tmp[p] = z0; return; }
  var best = 1e30; var kmin = 0u;
  for (var k = 0u; k < u.nk; k++) { let c = cost[k * HW + p]; if (c < best) { best = c; kmin = k; } }
  let km = clamp(kmin, 1u, u.nk - 2u);
  let c0 = cost[(km - 1u) * HW + p]; let c1 = cost[km * HW + p]; let c2 = cost[(km + 1u) * HW + p];
  let dd = c0 - 2.0 * c1 + c2;
  let off = select(0.0, clamp(0.5 * (c0 - c2) / dd, -0.5, 0.5), dd > 1e-6);
  var z = z0 + (f32(kmin) - f32(u.kf)) * u.stepw;
  if (kmin >= 1u && kmin <= u.nk - 2u) { z = z0 + (f32(km) - f32(u.kf) + off) * u.stepw; }
  tmp[p] = z;
}

// 5×5 median inside the hull (tmp → zo of the view).
@compute @workgroup_size(8, 8)
fn median5(@builtin(global_invocation_id) g: vec3u) {
  let W = u.dims.x; let H = u.dims.y;
  if (g.x >= W || g.y >= H) { return; }
  let HW = W * H; let p = g.y * W + g.x; let base0 = u.vi * HW;
  if (zh[base0 + p] <= 0.0) { zo[base0 + p] = tmp[p]; return; }
  var v: array<f32, 25>; var n = 0u;
  for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
    let x = i32(g.x) + dx; let y = i32(g.y) + dy;
    if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { continue; }
    let q = u32(y) * W + u32(x);
    if (zh[base0 + q] > 0.0) { v[n] = tmp[q]; n++; }
  } }
  for (var i = 1u; i < n; i++) {
    let t = v[i]; var j = i32(i) - 1;
    while (j >= 0 && v[j] > t) { v[j + 1] = v[j]; j--; }
    v[j + 1] = t;
  }
  zo[base0 + p] = v[(n - 1u) / 2u];
}
`;

/** Bindings each entry point uses (the "auto" layout rejects extra entries). */
const USED: Record<string, number[]> = {
  dilateH: [0, 3, 13],
  dilateV: [0, 13, 14],
  carve: [0, 1, 2, 4, 5, 6],
  hullDepth: [0, 1, 2, 3, 4, 5, 6, 7],
  fill: [0, 3, 8, 9],
  sweep: [0, 1, 3, 5, 7, 8, 10, 12],
  pick: [0, 7, 8, 10, 11],
  median5: [0, 7, 9, 11],
};

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a: V3): V3 => scale(a, 1 / Math.hypot(...a));
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function qToR([w, x, y, z]: number[]) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
function solve3(A: number[], b: V3): V3 {
  const det = (m: number[]) =>
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  const D = det(A);
  const col = (i: number) => A.map((v, j) => (j % 3 === i ? b[Math.floor(j / 3)] : v));
  return [det(col(0)) / D, det(col(1)) / D, det(col(2)) / D];
}
const f16 = (() => {
  const f = new Float32Array(1), i = new Uint32Array(f.buffer);
  return (x: number) => {
    f[0] = x;
    const b = i[0], s = (b >>> 16) & 0x8000, e = ((b >>> 23) & 0xff) - 127 + 15, m = b & 0x7fffff;
    if (e <= 0) return s;
    if (e >= 31) return s | 0x7c00;
    return s | ((e << 10) + ((m + 0x1000) >> 13)); // rounds; the carry goes into the exponent
  };
})();

async function rgba(blob: Blob, w: number, h: number) {
  const bmp = await createImageBitmap(blob, { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return ctx.getImageData(0, 0, w, h).data;
}

/** Builds the impostor view set from a masked, posed project. */
export async function buildImpostor(
  input: ImpostorInputs,
  o: ImpostorOptions,
  progress: (fraction: number, msg: Msg) => void,
  log: (line: string) => void,
  signal?: AbortSignal,
): Promise<ImpostorSet> {
  const check = () => {
    if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
  };
  const t0 = performance.now();
  const intr = readIntrinsics(await input.cameras.arrayBuffer());
  if (!intr) throw new Error("the camera model has no readable intrinsics");
  const poses = readPoses(await input.images.arrayBuffer());
  const N = poses.length;
  if (N < 3) throw new Error("too few registered cameras for an impostor");
  const s = Math.min(1, Math.sqrt(o.maxPixels / (intr.width * intr.height)), (o.maxSide ?? Infinity) / Math.max(intr.width, intr.height));
  const W = Math.round(intr.width * s), H = Math.round(intr.height * s), HW = W * H;
  const sx = W / intr.width, sy = H / intr.height;
  const fx = intr.fx * sx, fy = intr.fy * sy, cx = (intr.width / 2) * sx, cy = (intr.height / 2) * sy;
  const Rs = poses.map((p) => qToR(p.qvec));
  const ts = poses.map((p) => p.tvec);
  const centers: V3[] = Rs.map((R, i) => scale([dot([R[0], R[3], R[6]], ts[i]), dot([R[1], R[4], R[7]], ts[i]), dot([R[2], R[5], R[8]], ts[i])], -1));
  // Orbit centre: the point closest to every optical axis.
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b: V3 = [0, 0, 0];
  Rs.forEach((R, i) => {
    const d: V3 = [R[6], R[7], R[8]];
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++) {
        const m = (r === c ? 1 : 0) - d[r] * d[c];
        A[r * 3 + c] += m;
        b[r] += m * centers[i][c];
      }
  });
  const orbit = solve3(A, b);
  const up = norm(scale(Rs.reduce<V3>((acc, R) => [acc[0] + R[3], acc[1] + R[4], acc[2] + R[5]], [0, 0, 0]), -1 / N));
  const dists = centers.map((c) => Math.hypot(...sub(c, orbit))).sort((x, y) => x - y);
  const Rcam = N % 2 ? dists[(N - 1) / 2] : (dists[N / 2 - 1] + dists[N / 2]) / 2;
  const half = ((Rcam * (H / 2)) / fy) * 1.2;
  const G = o.grid, vox = (2 * half) / (G - 1);
  const all = [...Array(N).keys()];
  const rel = centers.map((c) => sub(c, orbit));
  const e1 = norm(sub(rel[0], scale(up, dot(rel[0], up))));
  const e2 = cross(up, e1);
  const az = rel.map((r) => (((Math.atan2(dot(r, e2), dot(r, e1)) * 180) / Math.PI) % 360 + 360) % 360);
  const order = [...all].sort((x, y) => az[x] - az[y]);
  const pos = new Map(order.map((v, k) => [v, k]));

  // Frames: RGB with the mask in alpha.
  const frames: Uint8ClampedArray[] = [];
  for (const [i, p] of poses.entries()) {
    check();
    const [rgb, m] = await Promise.all([rgba(await input.frame(p.name), W, H), rgba(await input.mask(p.name), W, H)]);
    for (let j = 0; j < HW; j++) rgb[4 * j + 3] = m[4 * j];
    frames.push(rgb);
    progress((0.2 * (i + 1)) / N, { key: "impostor.loading", args: { i: i + 1, n: N } });
  }
  log(`impostor: ${N} views ${W}×${H}, voxel ${((vox / Rcam) * fy).toFixed(1)} px`);

  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU is not available");
  const lim = adapter.limits;
  const need = N * HW * 4;
  if (need > lim.maxStorageBufferBindingSize || need > lim.maxBufferSize)
    throw new Error(`the GPU cannot hold ${N} views of ${W}×${H} (needs ${(need / 2 ** 20).toFixed(0)} MiB buffers)`);
  const device = await adapter.requestDevice({
    requiredLimits: { maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize },
  });
  try {
    const module = device.createShaderModule({ code: WGSL });
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const buf = (size: number, usage = S) => device.createBuffer({ size: Math.max(16, size), usage });
    const camsArr = new Float32Array(N * 12);
    Rs.forEach((R, i) => {
      camsArr.set(R, i * 12);
      camsArr.set(ts[i], i * 12 + 9);
    });
    const camsB = buf(camsArr.byteLength, S | CD);
    device.queue.writeBuffer(camsB, 0, camsArr);
    const trainB = buf(N * 4, S | CD);
    device.queue.writeBuffer(trainB, 0, new Uint32Array(all));
    const nbsB = buf(256, S | CD);
    const imgT = device.createTexture({ size: [W, H, N], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    frames.forEach((f, i) => device.queue.writeTexture({ texture: imgT, origin: [0, 0, i] }, f, { bytesPerRow: W * 4, rowsPerImage: H }, [W, H, 1]));
    const mskT = device.createTexture({ size: [W, H, N], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const smp = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    const occB = buf(G ** 3 * 4);
    const zhB = buf(need, S | CS), zbB = buf(need, S | CS | CD), zoB = buf(need, S | CS | CD);
    const costB = buf(o.k * HW * 4), tmpB = buf(HW * 4), tmpuB = buf(need);
    const uB = buf(96, GPUBufferUsage.UNIFORM | CD);
    const rc = Math.ceil(((vox / Rcam) * fy) * 0.87) + o.dilate;
    const uni = (p: Partial<{ vi: number; nk: number; kf: number; nnb: number; stepw: number; prior: number; guard: number; r1: number; r2: number; thr: number }>) => {
      const a = new ArrayBuffer(96), f = new Float32Array(a), u = new Uint32Array(a);
      f.set([fx, fy, cx, cy], 0);
      u.set([W, H, N, G], 4);
      f.set([half, ...orbit], 8);
      u.set([p.vi ?? 0, p.nk ?? 0, p.kf ?? 0, p.nnb ?? 0], 12);
      f.set([p.stepw ?? 0, p.prior ?? 0, p.guard ?? 0, vox], 16);
      u.set([p.r1 ?? 0, p.r2 ?? 0], 20);
      f[22] = p.thr ?? 0;
      u[23] = N;
      device.queue.writeBuffer(uB, 0, a);
    };
    const pipes = new Map<string, GPUComputePipeline>();
    const view = (t: GPUTexture) => t.createView({ dimension: "2d-array" });
    const res: Record<number, GPUBindingResource> = {
      0: { buffer: uB }, 1: { buffer: camsB }, 2: { buffer: trainB }, 3: view(imgT), 4: view(mskT), 5: smp,
      6: { buffer: occB }, 7: { buffer: zhB }, 10: { buffer: costB }, 11: { buffer: tmpB }, 12: { buffer: nbsB },
      13: { buffer: tmpuB }, 14: view(mskT),
    };
    const run = (entry: string, wg: [number, number, number], z: [GPUBuffer, GPUBuffer] = [zbB, zoB]) => {
      let p = pipes.get(entry);
      if (!p) pipes.set(entry, (p = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: entry } })));
      const r = { ...res, 8: { buffer: z[0] }, 9: { buffer: z[1] } } as Record<number, GPUBindingResource>;
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: USED[entry].map((binding) => ({ binding, resource: r[binding] })) }));
      pass.dispatchWorkgroups(...wg);
      pass.end();
      device.queue.submit([enc.finish()]);
    };
    const copy = (from: GPUBuffer, to: GPUBuffer) => {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(from, 0, to, 0, need);
      device.queue.submit([enc.finish()]);
    };
    const g8 = (z = 1): [number, number, number] => [Math.ceil(W / 8), Math.ceil(H / 8), z];
    const done = () => device.queue.onSubmittedWorkDone();
    /** One view at a time, waiting every few: keeps the queue short and cancelable. */
    const perView = async (f: (i: number) => void, at: number, span: number, msg: string) => {
      for (const [k, i] of order.entries()) {
        f(i);
        if (k % 8 === 7) {
          await done();
          check();
          progress(at + (span * (k + 1)) / N, { key: msg, args: { i: k + 1, n: N } });
        }
      }
      await done();
    };

    progress(0.2, { key: "impostor.hull" });
    uni({ r1: rc, r2: o.dilate });
    run("dilateH", g8(N));
    run("dilateV", g8(N));
    uni({});
    run("carve", [1024, Math.ceil(Math.ceil(G ** 3 / 64) / 1024), 1]);
    await perView((i) => {
      uni({ vi: i });
      run("hullDepth", g8());
    }, 0.2, 0.15, "impostor.hull");
    // Holes inside the mask: 30 passes zb ⇄ zo (even, so the result is in zb).
    copy(zhB, zbB);
    uni({ thr: 0.3 });
    for (let it = 0; it < 30; it++) run("fill", g8(N), it % 2 ? [zoB, zbB] : [zbB, zoB]);
    copy(zbB, zhB);
    await done();

    const span = 0.55 / Math.max(o.refines, 1);
    for (let r = 0; r < o.refines; r++) {
      const kf = r === 0 ? 0 : o.front, guard = r === 0 ? 0 : 1;
      await perView((i) => {
        const nb: number[] = [];
        for (let d = -o.nb; d <= o.nb; d++) if (d) nb.push(order[(pos.get(i)! + d + N) % N]);
        device.queue.writeBuffer(nbsB, 0, new Uint32Array(nb));
        uni({ vi: i, nk: o.k, kf, nnb: nb.length, stepw: o.step * vox, prior: o.prior, guard });
        run("sweep", [Math.ceil(W / TILE), Math.ceil(H / TILE), o.k]);
        run("pick", g8());
        run("median5", g8());
      }, 0.35 + r * span, span, "impostor.refine");
      copy(zoB, zbB);
    }

    // Soft mask edge: wherever alpha > 0 and there is still no depth.
    uni({ thr: 0 });
    const passes = o.edgeFill + (o.edgeFill % 2);
    for (let k = 0; k < passes; k++) run("fill", g8(N), k % 2 ? [zoB, zbB] : [zbB, zoB]);

    const read = device.createBuffer({ size: need, usage: GPUBufferUsage.MAP_READ | CD });
    copy(zbB, read);
    await read.mapAsync(GPUMapMode.READ);
    const depth = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    log(`impostor depth: ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    check();
    progress(0.92, { key: "impostor.packing" });
    return pack(frames, depth, { W, H, fx, fy, cx, cy, Rs, ts, centers, order, up, Rcam, names: poses.map((p) => p.name) });
  } finally {
    device.destroy();
  }
}

/** Crops each view to its subject and shelf-packs them into 2048² pages. */
function pack(
  frames: Uint8ClampedArray[],
  depth: Float32Array,
  c: { W: number; H: number; fx: number; fy: number; cx: number; cy: number; Rs: number[][]; ts: number[][]; centers: V3[]; order: number[]; up: V3; Rcam: number; names: string[] },
): ImpostorSet {
  const { W, H, order } = c, HW = W * H;
  const MARGIN = 2;
  const rects = order.map((i) => {
    const f = frames[i];
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (f[4 * (y * W + x) + 3] > 0 || depth[i * HW + y * W + x] !== 0) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    if (x1 < 0) return [0, 0, 4, 4];
    x0 = Math.floor(Math.max(x0 - MARGIN, 0) / 4) * 4;
    y0 = Math.floor(Math.max(y0 - MARGIN, 0) / 4) * 4;
    x1 = Math.min(Math.ceil((x1 + 1 + MARGIN) / 4) * 4, W);
    y1 = Math.min(Math.ceil((y1 + 1 + MARGIN) / 4) * 4, H);
    return [x0, y0, x1 - x0, y1 - y0];
  });
  // 2048² pages, or larger when a high-resolution view does not fit one.
  const PAGE = Math.max(2048, Math.ceil(Math.max(...rects.map((r) => Math.max(r[2], r[3]))) / 256) * 256);
  const byHeight = rects.map((_, k) => k).sort((a, b) => rects[b][3] - rects[a][3]);
  const place: number[][] = [];
  let pg = 0, px = 0, py = 0, shelf = 0;
  for (const k of byHeight) {
    const [, , w, h] = rects[k];
    if (px + w > PAGE) {
      px = 0;
      py += shelf;
      shelf = 0;
    }
    if (py + h > PAGE) {
      pg++;
      px = py = shelf = 0;
    }
    place[k] = [pg, px, py];
    px += w;
    shelf = Math.max(shelf, h);
  }
  const pages = pg + 1;
  const color = new Uint8Array(pages * PAGE * PAGE * 4);
  const d16 = new Uint16Array(pages * PAGE * PAGE);
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  const views: ViewDef[] = order.map((i, k) => {
    const [x0, y0, w, h] = rects[k], [p, ax, ay] = place[k];
    const f = frames[i];
    const R = c.Rs[i], C = c.centers[i];
    let zmin = Infinity, zmax = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const s = (y0 + y) * W + x0 + x, d = (p * PAGE + ay + y) * PAGE + ax + x;
        const a = f[4 * s + 3] / 255;
        color[4 * d] = Math.round(f[4 * s] * a);
        color[4 * d + 1] = Math.round(f[4 * s + 1] * a);
        color[4 * d + 2] = Math.round(f[4 * s + 2] * a);
        color[4 * d + 3] = f[4 * s + 3];
        const z = depth[i * HW + s];
        if (z <= 0) continue;
        d16[d] = f16(z);
        zmin = Math.min(zmin, z);
        zmax = Math.max(zmax, z);
        // Bounding box of the surface (every other pixel is plenty).
        if ((x | y) & 1) continue;
        const u = ((x0 + x + 0.5 - c.cx) / c.fx) * z, v = ((y0 + y + 0.5 - c.cy) / c.fy) * z;
        const P: V3 = [C[0] + R[0] * u + R[3] * v + R[6] * z, C[1] + R[1] * u + R[4] * v + R[7] * z, C[2] + R[2] * u + R[5] * v + R[8] * z];
        for (let q = 0; q < 3; q++) {
          lo[q] = Math.min(lo[q], P[q]);
          hi[q] = Math.max(hi[q], P[q]);
        }
      }
    return {
      name: c.names[i].replace(/\.[^.]+$/, ""), R, t: c.ts[i], fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy, w: W, h: H,
      rect: [p, ax, ay, x0, y0, w, h], zr: zmax > 0 ? [zmin, zmax] : [0, 0],
    };
  });
  return {
    meta: {
      centre: scale([lo[0] + hi[0], lo[1] + hi[1], lo[2] + hi[2]], 0.5),
      radius: (Math.hypot(...sub(hi, lo)) / 2) * 1.05,
      up: c.up,
      distance: c.Rcam,
      size: Math.max(W, H),
      views,
      atlas: { page: PAGE, pages, depth: "f16", color: "rgba8" },
    },
    color,
    depth: d16.buffer as ArrayBuffer,
  };
}
