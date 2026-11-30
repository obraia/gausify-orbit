// GPU texture compression of impostor atlas pages in WebGPU, one 4×4 block per
// thread: BC7 (desktop GPUs) and ASTC 4×4 (mobile and standalone headsets).
//
// Both fit endpoints along the block's principal axis, pick the best weight per
// texel and refine the endpoints by least squares twice. Encoding needs no
// compression feature on the device: a desktop without ASTC still writes ASTC.
//
// BC7: mode 6 only (one subset, RGBA 7-bit endpoints + p-bits, 4-bit weights).
// ASTC: one partition, colour endpoint mode 12 (RGBA direct), a 4×4 grid of 3-bit
// weights; the 63 bits left hold the 8 endpoints at 192 levels (a trit + 6 bits
// each, bounded integer sequence encoding).

export type GpuColorFormat = "bc7" | "astc";

const COMMON = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> outb: array<vec4u>;
@group(0) @binding(2) var<uniform> dims: vec4u; // blocks x, blocks y

fn setBits(v: ptr<function, array<u32, 4>>, pos: u32, n: u32, val: u32) {
  for (var i = 0u; i < n; i++) {
    let b = pos + i;
    if (((val >> i) & 1u) != 0u) { (*v)[b >> 5u] |= 1u << (b & 31u); }
  }
}
// Texels of the block, its mean and principal axis.
fn loadBlock(g: vec3u, px: ptr<function, array<vec4f, 16>>, axis: ptr<function, vec4f>) -> vec4f {
  var mean = vec4f(0.);
  for (var i = 0u; i < 16u; i++) {
    (*px)[i] = round(textureLoad(src, vec2u(g.x * 4u + (i & 3u), g.y * 4u + (i >> 2u)), 0) * 255.0);
    mean += (*px)[i];
  }
  mean /= 16.0;
  var cov: array<vec4f, 4>;
  for (var i = 0u; i < 16u; i++) {
    let d = (*px)[i] - mean;
    cov[0] += d.x * d; cov[1] += d.y * d; cov[2] += d.z * d; cov[3] += d.w * d;
  }
  var ax = vec4f(0.577, 0.577, 0.577, 0.1);
  for (var it = 0; it < 8; it++) {
    let n = vec4f(dot(cov[0], ax), dot(cov[1], ax), dot(cov[2], ax), dot(cov[3], ax));
    let l = length(n);
    if (l < 1e-6) { break; }
    ax = n / l;
  }
  *axis = ax;
  return mean;
}
`;

const BC7 = /* wgsl */ `${COMMON}
const W = array<f32, 16>(0., 4., 9., 13., 17., 21., 26., 30., 34., 38., 43., 47., 51., 55., 60., 64.);

fn fit(px: ptr<function, array<vec4f, 16>>, e0: vec4f, e1: vec4f, idx: ptr<function, array<u32, 16>>) -> f32 {
  var pal: array<vec4f, 16>;
  for (var i = 0u; i < 16u; i++) { pal[i] = floor(((64.0 - W[i]) * e0 + W[i] * e1 + 32.0) / 64.0); }
  var err = 0.0;
  for (var p = 0u; p < 16u; p++) {
    var best = 1e30; var bi = 0u;
    for (var i = 0u; i < 16u; i++) { let d = (*px)[p] - pal[i]; let e = dot(d, d); if (e < best) { best = e; bi = i; } }
    (*idx)[p] = bi; err += best;
  }
  return err;
}
// 7-bit endpoints + p-bits: tries the four p-bit pairs.
fn quantFit(px: ptr<function, array<vec4f, 16>>, a: vec4f, b: vec4f, q0: ptr<function, vec4u>, q1: ptr<function, vec4u>,
            p: ptr<function, vec2u>, idx: ptr<function, array<u32, 16>>) -> f32 {
  var bestErr = 1e30;
  var tidx: array<u32, 16>;
  for (var c = 0u; c < 4u; c++) {
    let p0 = f32(c & 1u); let p1 = f32(c >> 1u);
    let t0 = vec4u(clamp(round((clamp(a, vec4f(0.), vec4f(255.)) - p0) * 0.5), vec4f(0.), vec4f(127.)));
    let t1 = vec4u(clamp(round((clamp(b, vec4f(0.), vec4f(255.)) - p1) * 0.5), vec4f(0.), vec4f(127.)));
    let err = fit(px, vec4f(t0) * 2.0 + p0, vec4f(t1) * 2.0 + p1, &tidx);
    if (err < bestErr) { bestErr = err; *q0 = t0; *q1 = t1; *p = vec2u(c & 1u, c >> 1u); *idx = tidx; }
  }
  return bestErr;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= dims.x || g.y >= dims.y) { return; }
  var px: array<vec4f, 16>;
  var ax: vec4f;
  let mean = loadBlock(g, &px, &ax);
  var tmin = 1e30; var tmax = -1e30;
  for (var i = 0u; i < 16u; i++) { let t = dot(px[i] - mean, ax); tmin = min(tmin, t); tmax = max(tmax, t); }
  var q0: vec4u; var q1: vec4u; var pb: vec2u; var idx: array<u32, 16>;
  var err = quantFit(&px, mean + ax * tmin, mean + ax * tmax, &q0, &q1, &pb, &idx);
  for (var it = 0; it < 2; it++) {
    var s00 = 0.0; var s01 = 0.0; var s11 = 0.0; var r0 = vec4f(0.); var r1 = vec4f(0.);
    for (var i = 0u; i < 16u; i++) {
      let w = W[idx[i]] / 64.0;
      s00 += (1.0 - w) * (1.0 - w); s01 += (1.0 - w) * w; s11 += w * w;
      r0 += (1.0 - w) * px[i]; r1 += w * px[i];
    }
    let det = s00 * s11 - s01 * s01;
    if (abs(det) < 1e-6) { break; }
    var tq0: vec4u; var tq1: vec4u; var tpb: vec2u; var tidx: array<u32, 16>;
    let e2 = quantFit(&px, (s11 * r0 - s01 * r1) / det, (s00 * r1 - s01 * r0) / det, &tq0, &tq1, &tpb, &tidx);
    if (e2 < err) { err = e2; q0 = tq0; q1 = tq1; pb = tpb; idx = tidx; } else { break; }
  }
  // The anchor texel's weight must have its top bit clear: swap and mirror.
  if (idx[0] >= 8u) {
    let t = q0; q0 = q1; q1 = t; pb = pb.yx;
    for (var i = 0u; i < 16u; i++) { idx[i] = 15u - idx[i]; }
  }
  var v: array<u32, 4>;
  setBits(&v, 6u, 1u, 1u); // mode 6
  for (var c = 0u; c < 4u; c++) { setBits(&v, 7u + c * 14u, 7u, q0[c]); setBits(&v, 14u + c * 14u, 7u, q1[c]); }
  setBits(&v, 63u, 1u, pb.x); setBits(&v, 64u, 1u, pb.y);
  setBits(&v, 65u, 3u, idx[0]);
  for (var i = 1u; i < 16u; i++) { setBits(&v, 68u + (i - 1u) * 4u, 4u, idx[i]); }
  outb[g.y * dims.x + g.x] = vec4u(v[0], v[1], v[2], v[3]);
}
`;

const ASTC = /* wgsl */ `${COMMON}
@group(0) @binding(3) var<storage, read> tables: array<u32>; // unquant[192], nearest q[256], trits→T[243]

const W = array<f32, 8>(0., 9., 18., 27., 37., 46., 55., 64.);

// LDR decoding to UNORM8: endpoints widened to 16 bits.
fn interp(e0: vec4f, e1: vec4f, w: f32) -> vec4f {
  return floor(floor((e0 * 257.0 * (64.0 - w) + e1 * 257.0 * w + 32.0) / 64.0) / 256.0);
}
fn quant(x: vec4f) -> vec4u {
  let c = vec4u(clamp(round(x), vec4f(0.), vec4f(255.)));
  return vec4u(tables[192u + c.x], tables[192u + c.y], tables[192u + c.z], tables[192u + c.w]);
}
fn dq(q: vec4u) -> vec4f { return vec4f(f32(tables[q.x]), f32(tables[q.y]), f32(tables[q.z]), f32(tables[q.w])); }
fn fit(px: ptr<function, array<vec4f, 16>>, e0: vec4f, e1: vec4f, idx: ptr<function, array<u32, 16>>) -> f32 {
  var pal: array<vec4f, 8>;
  for (var i = 0u; i < 8u; i++) { pal[i] = interp(e0, e1, W[i]); }
  var err = 0.0;
  for (var p = 0u; p < 16u; p++) {
    var best = 1e30; var bi = 0u;
    for (var i = 0u; i < 8u; i++) { let d = (*px)[p] - pal[i]; let e = dot(d, d); if (e < best) { best = e; bi = i; } }
    (*idx)[p] = bi; err += best;
  }
  return err;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= dims.x || g.y >= dims.y) { return; }
  var px: array<vec4f, 16>;
  var ax: vec4f;
  let mean = loadBlock(g, &px, &ax);
  var tmin = 1e30; var tmax = -1e30;
  for (var i = 0u; i < 16u; i++) { let t = dot(px[i] - mean, ax); tmin = min(tmin, t); tmax = max(tmax, t); }
  var q0 = quant(mean + ax * tmin); var q1 = quant(mean + ax * tmax);
  var idx: array<u32, 16>;
  var err = fit(&px, dq(q0), dq(q1), &idx);
  for (var it = 0; it < 2; it++) {
    var s00 = 0.0; var s01 = 0.0; var s11 = 0.0; var r0 = vec4f(0.); var r1 = vec4f(0.);
    for (var i = 0u; i < 16u; i++) {
      let w = W[idx[i]] / 64.0;
      s00 += (1.0 - w) * (1.0 - w); s01 += (1.0 - w) * w; s11 += w * w;
      r0 += (1.0 - w) * px[i]; r1 += w * px[i];
    }
    let det = s00 * s11 - s01 * s01;
    if (abs(det) < 1e-6) { break; }
    let na = quant((s11 * r0 - s01 * r1) / det); let nb = quant((s00 * r1 - s01 * r0) / det);
    var tidx: array<u32, 16>;
    let e2 = fit(&px, dq(na), dq(nb), &tidx);
    if (e2 < err) { err = e2; q0 = na; q1 = nb; idx = tidx; } else { break; }
  }
  // Mode 12 applies "blue contraction" when the second endpoint's RGB sum is the
  // smaller one (decoded values): swap the endpoints and mirror the weights.
  let d0 = dq(q0); let d1 = dq(q1);
  if (d1.x + d1.y + d1.z < d0.x + d0.y + d0.z) {
    let t = q0; q0 = q1; q1 = t;
    for (var i = 0u; i < 16u; i++) { idx[i] = 7u - idx[i]; }
  }
  // Endpoints r0 r1 g0 g1 b0 b1 a0 a1 as two trit groups (5 + 3 values):
  // m0 T[1:0] m1 T[3:2] m2 T[4] m3 T[6:5] m4 T[7], the last one truncated.
  let vals = array<u32, 8>(q0.x, q1.x, q0.y, q1.y, q0.z, q1.z, q0.w, q1.w);
  var v: array<u32, 4>;
  setBits(&v, 0u, 11u, 0x053u); // block mode: 4×4 grid, 8 weight levels, one plane
  setBits(&v, 13u, 4u, 12u);    // one partition (bits 11-12 = 0), endpoint mode 12
  var pos = 17u;
  let tb = array<u32, 5>(2u, 2u, 1u, 2u, 1u);
  let ts = array<u32, 5>(0u, 2u, 4u, 5u, 7u);
  for (var gi = 0u; gi < 2u; gi++) {
    let base = gi * 5u;
    let cnt = select(5u, 3u, gi == 1u);
    var t: array<u32, 5>;
    for (var j = 0u; j < 5u; j++) { t[j] = select(0u, vals[base + j] >> 6u, j < cnt); }
    let T = tables[448u + t[0] + 3u * t[1] + 9u * t[2] + 27u * t[3] + 81u * t[4]];
    for (var j = 0u; j < cnt; j++) {
      setBits(&v, pos, 6u, vals[base + j] & 63u); pos += 6u;
      setBits(&v, pos, tb[j], (T >> ts[j]) & ((1u << tb[j]) - 1u)); pos += tb[j];
    }
  }
  // Weights are read from bit 127 downwards, least significant bit first.
  for (var i = 0u; i < 16u; i++) {
    for (var b = 0u; b < 3u; b++) { setBits(&v, 127u - (3u * i + b), 1u, (idx[i] >> b) & 1u); }
  }
  outb[g.y * dims.x + g.x] = vec4u(v[0], v[1], v[2], v[3]);
}
`;

/** Five trits from the byte T (ASTC integer sequence encoding). */
function tritsOf(T: number) {
  const bit = (x: number, i: number) => (x >> i) & 1;
  let C: number, t3: number, t4: number;
  if (((T >> 2) & 7) === 7) {
    C = (((T >> 5) & 7) << 2) | (T & 3);
    t4 = t3 = 2;
  } else {
    C = T & 31;
    if (((T >> 5) & 3) === 3) [t4, t3] = [2, bit(T, 7)];
    else [t4, t3] = [bit(T, 7), (T >> 5) & 3];
  }
  let t0: number, t1: number, t2: number;
  if ((C & 3) === 3) [t2, t1, t0] = [2, bit(C, 4), (bit(C, 3) << 1) | (bit(C, 2) & (1 - bit(C, 3)))];
  else if (((C >> 2) & 3) === 3) [t2, t1, t0] = [2, 2, C & 3];
  else [t2, t1, t0] = [bit(C, 4), (C >> 2) & 3, (bit(C, 1) << 1) | (bit(C, 0) & (1 - bit(C, 1)))];
  return [t0, t1, t2, t3, t4];
}

/** Lookup tables of the ASTC encoder, in one buffer:
 *  [0, 192) endpoint unquantization of the 192-level range (q = trit·64 + m: the low
 *  bit of m mirrors the value; checked against hardware decoding),
 *  [192, 448) nearest q for each value 0–255, [448, 691) trits → T byte. */
function astcTables() {
  const t = new Uint32Array(192 + 256 + 243);
  for (let q = 0; q < 192; q++) {
    const m = q & 63, v = 4 * (m >> 1) + (q >> 6);
    t[q] = m & 1 ? 255 - v : v;
  }
  for (let x = 0; x < 256; x++) {
    let best = 0;
    for (let q = 1; q < 192; q++) if (Math.abs(t[q] - x) < Math.abs(t[best] - x)) best = q;
    t[192 + x] = best;
  }
  const seen = new Set<number>();
  for (let T = 0; T < 256; T++) {
    const tr = tritsOf(T);
    const k = tr[0] + 3 * tr[1] + 9 * tr[2] + 27 * tr[3] + 81 * tr[4];
    // The lowest T for each combination: truncated groups need the high bits clear.
    if (!seen.has(k)) {
      seen.add(k);
      t[448 + k] = T;
    }
  }
  return t;
}

/** Compresses square RGBA8 pages (premultiplied, `side` px, a multiple of 4) into
 *  blocks of 16 bytes, row-major per page, pages one after another. */
export async function encodePages(device: GPUDevice, rgba: Uint8Array, side: number, pages: number, format: GpuColorFormat): Promise<Uint8Array> {
  const b = side / 4, blockBytes = b * b * 16;
  const module = device.createShaderModule({ code: format === "bc7" ? BC7 : ASTC });
  const pipe = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
  const src = device.createTexture({ size: [side, side], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const blocks = device.createBuffer({ size: blockBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: blockBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(dims, 0, new Uint32Array([b, b, 0, 0]));
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: src.createView() },
    { binding: 1, resource: { buffer: blocks } },
    { binding: 2, resource: { buffer: dims } },
  ];
  let tables: GPUBuffer | null = null;
  if (format === "astc") {
    const t = astcTables();
    tables = device.createBuffer({ size: t.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(tables, 0, t);
    entries.push({ binding: 3, resource: { buffer: tables } });
  }
  const bind = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
  const out = new Uint8Array(blockBytes * pages);
  try {
    for (let p = 0; p < pages; p++) {
      device.queue.writeTexture({ texture: src }, rgba.subarray(p * side * side * 4, (p + 1) * side * side * 4), { bytesPerRow: side * 4 }, [side, side]);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(b / 8), Math.ceil(b / 8));
      pass.end();
      enc.copyBufferToBuffer(blocks, 0, read, 0, blockBytes);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      out.set(new Uint8Array(read.getMappedRange()), p * blockBytes);
      read.unmap();
    }
  } finally {
    [src].forEach((x) => x.destroy());
    [blocks, read, dims, tables].forEach((x) => x?.destroy());
  }
  return out;
}

/** A WebGPU device for encoding, or null without WebGPU. */
export async function encoderDevice(): Promise<GPUDevice | null> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  return adapter ? adapter.requestDevice() : null;
}
