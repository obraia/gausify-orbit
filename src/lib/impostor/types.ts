// View set of an impostor: the captured frames as views (premultiplied RGBA) with a
// per-pixel depth map, packed into atlas pages. Stored in a project as
// impostor/views.json + color.bin (RGBA8 pages) + depth.bin (float16 pages).

export interface ViewDef {
  name: string;
  /** World → camera, row-major 3×3, and translation (COLMAP convention). */
  R: number[];
  t: number[];
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  /** Image size of the view. */
  w: number;
  h: number;
  /** Atlas placement: [page, ax, ay, x0, y0, w, h] (crop origin x0, y0 in the view). */
  rect: number[];
  /** Depth range [zmin, zmax] of the view's pixels. */
  zr: number[];
}

export interface ViewSetMeta {
  /** Bounding sphere of the subject. */
  centre: number[];
  radius: number;
  /** World up (opposite of the cameras' mean y axis). */
  up: number[];
  /** Median camera distance from the orbit centre. */
  distance: number;
  /** Largest view side. */
  size: number;
  views: ViewDef[];
  atlas: { page: number; pages: number; depth: "u8" | "f16"; color: "rgba8" };
}

export interface ImpostorSet {
  meta: ViewSetMeta;
  /** Atlas pages: RGBA8 texels, or 4×4 blocks of 16 bytes when compressed. */
  color: Uint8Array;
  /** Missing = "rgba8". */
  colorFormat?: "rgba8" | "bc7" | "astc";
  depth: ArrayBuffer;
}

export const IMPOSTOR_FILES = { meta: "views.json", color: "color.bin", depth: "depth.bin" } as const;
