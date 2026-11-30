// Impostor packages (Orbit View Impostor): one file with the view set, for a viewer
// on any device.
//
//   .ovi  ready for the GPU: the colour atlas already compressed as BC7 (desktop
//         GPUs) and as ASTC 4×4 (mobile, standalone headsets); loads straight into
//         texture memory. Larger on disk.
//   .ovz  compact ("z", like .spz): each colour page a WebP (premultiplied RGB)
//         plus a PNG of its alpha; the viewer compresses them for its GPU when
//         loading (WebGPU), or keeps RGBA8 without it.
//
// Both are ZIP files with manifest.json and depth.u8: each view's depth in 8 bits
// across its own [zmin, zmax] (0 = empty), half of float16 with no visible loss.

import type { ImpostorSet, ViewSetMeta } from "../../../src/lib/impostor/types";
import { entryBlob, readZip, ZipWriter } from "../host/zip";
import { encodePages, encoderDevice, type GpuColorFormat } from "./encode";

export type PackageKind = "compact" | "gpu";
export const PACKAGE_EXT: Record<PackageKind, string> = { compact: ".ovz", gpu: ".ovi" };
const FORMAT = "gausify-orbit-impostor";

interface Manifest {
  format: typeof FORMAT;
  version: 1;
  kind: PackageKind;
  meta: ViewSetMeta;
  /** gpu: block files per format; compact: one colour WebP and one alpha PNG per page. */
  color: { bc7?: string; astc?: string; pages?: string[]; alpha?: string[] };
  depth: string;
}

export type ColorFormat = "rgba8" | GpuColorFormat;
/** A view set ready for the renderer: colour pages as RGBA8 or compressed blocks. */
export type LoadedImpostor = ImpostorSet & { colorFormat: ColorFormat };

async function zipOf(entries: { name: string; blob: Blob; deflate: boolean }[]) {
  const parts: BlobPart[] = [];
  const zip = new ZipWriter((part) => {
    parts.push(part);
  });
  for (const e of entries) await zip.add(e.name, e.blob, e.deflate);
  await zip.finish();
  return new Blob(parts, { type: "application/zip" });
}

/** Writes a package from an RGBA8 view set (as stored in a project). */
/** float16 atlas depth → 8 bits per view across its [zmin, zmax]; 0 stays empty. */
function depthU8(meta: ViewSetMeta, depth: ArrayBuffer) {
  const P = meta.atlas.page;
  const h16 = new Uint16Array(depth);
  const out = new Uint8Array(h16.length);
  const half = (h: number) => {
    const e = (h >> 10) & 31, m = h & 1023;
    return e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15);
  };
  for (const v of meta.views) {
    const [page, ax, ay, , , w, h] = v.rect;
    const [lo, hi] = v.zr;
    const span = Math.max(hi - lo, 1e-6);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = (page * P + ay + y) * P + ax + x;
        const z = h16[i] && !(h16[i] & 0x8000) ? half(h16[i]) : 0;
        if (z > 0) out[i] = Math.min(255, Math.max(1, 1 + Math.round(((z - lo) / span) * 254)));
      }
  }
  return out;
}

export async function writePackage(set: ImpostorSet, kind: PackageKind, progress: (f: number) => void = () => {}): Promise<Blob> {
  const { page, pages } = set.meta.atlas;
  const u8 = set.meta.atlas.depth === "u8" ? new Uint8Array(set.depth) : depthU8(set.meta, set.depth);
  const meta: ViewSetMeta = { ...set.meta, atlas: { ...set.meta.atlas, color: "rgba8", depth: "u8" } };
  const entries: { name: string; blob: Blob; deflate: boolean }[] = [{ name: "depth.u8", blob: new Blob([u8 as BlobPart]), deflate: true }];
  const manifest: Manifest = { format: FORMAT, version: 1, kind, meta, color: {}, depth: "depth.u8" };
  if (kind === "gpu") {
    const device = await encoderDevice();
    if (!device) throw new Error("WebGPU is needed to compress the colour pages");
    try {
      for (const [i, fmt] of (["bc7", "astc"] as const).entries()) {
        const blocks = await encodePages(device, set.color, page, pages, fmt);
        entries.push({ name: `color.${fmt}`, blob: new Blob([blocks as BlobPart]), deflate: true });
        manifest.color[fmt] = `color.${fmt}`;
        progress(0.45 * (i + 1));
      }
    } finally {
      device.destroy();
    }
  } else {
    manifest.color.pages = [];
    manifest.color.alpha = [];
    const canvas = new OffscreenCanvas(page, page);
    const ctx = canvas.getContext("2d")!;
    const px = new ImageData(page, page);
    for (let p = 0; p < pages; p++) {
      const src = set.color.subarray(p * page * page * 4, (p + 1) * page * page * 4);
      // Colour: the premultiplied RGB, opaque (a canvas keeps it untouched only at alpha 255).
      for (let i = 0; i < page * page; i++) {
        px.data[4 * i] = src[4 * i];
        px.data[4 * i + 1] = src[4 * i + 1];
        px.data[4 * i + 2] = src[4 * i + 2];
        px.data[4 * i + 3] = 255;
      }
      ctx.putImageData(px, 0, 0);
      const color = await canvas.convertToBlob({ type: "image/webp", quality: 0.92 });
      for (let i = 0; i < page * page; i++) px.data[4 * i] = px.data[4 * i + 1] = px.data[4 * i + 2] = src[4 * i + 3];
      ctx.putImageData(px, 0, 0);
      const alpha = await canvas.convertToBlob({ type: "image/png" });
      entries.push({ name: `color-${p}.webp`, blob: color, deflate: false }, { name: `alpha-${p}.png`, blob: alpha, deflate: false });
      manifest.color.pages.push(`color-${p}.webp`);
      manifest.color.alpha.push(`alpha-${p}.png`);
      progress((0.9 * (p + 1)) / pages);
    }
  }
  entries.unshift({ name: "manifest.json", blob: new Blob([JSON.stringify(manifest)]), deflate: true });
  const out = await zipOf(entries);
  progress(1);
  return out;
}

async function pixels(blob: Blob, side: number) {
  const bmp = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const c = new OffscreenCanvas(side, side);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return ctx.getImageData(0, 0, side, side).data;
}

/** BC7 mode 6 → RGBA8 (the only mode the encoder writes), for GPUs without BC7. */
function decodeBc7(blocks: Uint8Array, side: number, pages: number) {
  const out = new Uint8Array(side * side * 4 * pages);
  const W = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
  const b = side / 4;
  const bits = (v: DataView, o: number, pos: number, n: number) => {
    let x = 0;
    for (let i = 0; i < n; i++) x |= ((v.getUint8(o + ((pos + i) >> 3)) >> ((pos + i) & 7)) & 1) << i;
    return x;
  };
  const v = new DataView(blocks.buffer, blocks.byteOffset, blocks.byteLength);
  for (let p = 0; p < pages; p++)
    for (let by = 0; by < b; by++)
      for (let bx = 0; bx < b; bx++) {
        const o = ((p * b + by) * b + bx) * 16;
        const p0 = bits(v, o, 63, 1), p1 = bits(v, o, 64, 1);
        const e0 = [0, 1, 2, 3].map((c) => (bits(v, o, 7 + c * 14, 7) << 1) | p0);
        const e1 = [0, 1, 2, 3].map((c) => (bits(v, o, 14 + c * 14, 7) << 1) | p1);
        for (let i = 0; i < 16; i++) {
          const w = W[i === 0 ? bits(v, o, 65, 3) : bits(v, o, 68 + (i - 1) * 4, 4)];
          const d = ((p * side + by * 4 + (i >> 2)) * side + bx * 4 + (i & 3)) * 4;
          for (let c = 0; c < 4; c++) out[d + c] = ((64 - w) * e0[c] + w * e1[c] + 32) >> 6;
        }
      }
  return out;
}

/** Reads a package for a GPU that takes `gpu` formats (WebGL2 extensions). A compact
 *  package is compressed here (WebGPU) to the best of them; without either, RGBA8. */
export async function readPackage(
  file: Blob,
  gpu: { bc7: boolean; astc: boolean },
  progress: (f: number, step: "reading" | "compressing") => void = () => {},
): Promise<LoadedImpostor> {
  const zip = await readZip(file);
  const get = async (name: string) => {
    const e = zip.get(name);
    if (!e) throw new Error(`the impostor package lacks ${name}`);
    return entryBlob(file, e);
  };
  const manifest = JSON.parse(await (await get("manifest.json")).text()) as Manifest;
  if (manifest.format !== FORMAT) throw new Error("not an impostor package");
  const { meta } = manifest;
  const { page, pages } = meta.atlas;
  const depth = await (await get(manifest.depth)).arrayBuffer();
  const want: GpuColorFormat | null = gpu.astc ? "astc" : gpu.bc7 ? "bc7" : null;
  if (manifest.kind === "gpu") {
    const fmt = want && manifest.color[want] ? want : null;
    if (fmt) {
      progress(0.5, "reading");
      return { meta, depth, color: new Uint8Array(await (await get(manifest.color[fmt]!)).arrayBuffer()), colorFormat: fmt };
    }
    // Neither format on this GPU: unpack the BC7 blocks in software.
    if (!manifest.color.bc7) throw new Error("this GPU cannot load the package's textures");
    const blocks = new Uint8Array(await (await get(manifest.color.bc7)).arrayBuffer());
    return { meta, depth, color: decodeBc7(blocks, page, pages), colorFormat: "rgba8" };
  }
  const rgba = new Uint8Array(page * page * 4 * pages);
  for (let p = 0; p < pages; p++) {
    const [c, a] = await Promise.all([pixels(await get(manifest.color.pages![p]), page), pixels(await get(manifest.color.alpha![p]), page)]);
    const dst = rgba.subarray(p * page * page * 4);
    for (let i = 0; i < page * page; i++) {
      dst[4 * i] = c[4 * i];
      dst[4 * i + 1] = c[4 * i + 1];
      dst[4 * i + 2] = c[4 * i + 2];
      dst[4 * i + 3] = a[4 * i];
    }
    progress((0.5 * (p + 1)) / pages, "reading");
  }
  const device = want ? await encoderDevice() : null;
  if (!want || !device) return { meta, depth, color: rgba, colorFormat: "rgba8" };
  try {
    progress(0.5, "compressing");
    return { meta, depth, color: await encodePages(device, rgba, page, pages, want), colorFormat: want };
  } finally {
    device.destroy();
  }
}
