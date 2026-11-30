// Impostor viewer page: opens a .ovz / .ovi file (picker, drop, a share link
// /s/<id>, ?url=<address>, or ?opfs=<path> for a file the app exported in this
// browser) and orbits it with mouse or touch.

import { compressedSupport, dot, ImpostorRenderer, lookAt, norm, sub, viewProj, type V3 } from "../../../src/lib/impostor/renderer";
import { readPackage } from "./package";
import { startXR, xrModes } from "./xr";

const L = (() => {
  const lang = navigator.language.toLowerCase();
  if (lang.startsWith("pt"))
    return { open: "Abrir arquivo…", drop: "Arraste um arquivo .ovz ou .ovi", reading: "Lendo", compressing: "Comprimindo para a GPU", lock: "Travar altura", failed: "Não abriu", expired: "Este link expirou ou foi removido", downloading: "Baixando" };
  if (lang.startsWith("es"))
    return { open: "Abrir archivo…", drop: "Arrastra un archivo .ovz o .ovi", reading: "Leyendo", compressing: "Comprimiendo para la GPU", lock: "Fijar altura", failed: "No se abrió", expired: "Este enlace expiró o fue eliminado", downloading: "Descargando" };
  return { open: "Open file…", drop: "Drop a .ovz or .ovi file", reading: "Reading", compressing: "Compressing for the GPU", lock: "Lock height", failed: "Could not open", expired: "This link has expired or was removed", downloading: "Downloading" };
})();

const canvas = document.getElementById("canvas") as HTMLCanvasElement;
const status = document.getElementById("status")!;
const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true, alpha: false });
if (!gl) throw new Error("WebGL2 is not available");
(document.getElementById("open-label") as HTMLElement).textContent = L.open;
(document.getElementById("lock-label") as HTMLElement).textContent = L.lock;
status.textContent = L.drop;

let r: ImpostorRenderer | null = null;
const orbit = { az: 0, el: 0, dist: 1 };
let frame0 = { h0: [1, 0, 0] as V3, e2: [0, 0, 1] as V3 };
let lockEl = false;
let dirty = true;
/** An immersive session draws instead of the page loop. */
let inXR = false;

async function open(blob: Blob, name: string) {
  const t0 = performance.now();
  try {
    // ?gpu=bc7|astc|rgba8 forces a colour path (tests).
    const force = new URLSearchParams(location.search).get("gpu");
    const support = compressedSupport(gl!);
    if (force) Object.assign(support, { bc7: support.bc7 && force === "bc7", astc: support.astc && force === "astc" });
    const set = await readPackage(blob, support, (f, step) => {
      status.textContent = `${name} · ${step === "compressing" ? L.compressing : L.reading} ${Math.round(f * 100)}%`;
    });
    r?.dispose();
    r = new ImpostorRenderer(gl!, set);
    const { centre, up } = r;
    // Start at the first view's direction, at the capture distance.
    const v0 = r.viewDirs[0];
    const h0 = norm(sub(v0, [up[0] * dot(v0, up), up[1] * dot(v0, up), up[2] * dot(v0, up)]));
    frame0 = { h0, e2: [up[1] * h0[2] - up[2] * h0[1], up[2] * h0[0] - up[0] * h0[2], up[0] * h0[1] - up[1] * h0[0]] };
    Object.assign(orbit, { az: 0, el: (Math.asin(Math.max(-1, Math.min(1, r.camHeight / r.meta.distance))) * 180) / Math.PI, dist: r.meta.distance });
    void centre;
    const mb = (r.gpuBytes / 2 ** 20).toFixed(0);
    status.textContent = `${name} · ${r.meta.views.length} views · ${set.colorFormat.toUpperCase()} · ${mb} MiB · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    dirty = true;
    void showXR();
  } catch (e) {
    console.error(e);
    status.textContent = `${L.failed}: ${e instanceof Error ? e.message : String(e)}`;
  }
}

function eye(): V3 {
  const rr = r!;
  if (lockEl) orbit.el = (Math.asin(Math.max(-1, Math.min(1, rr.camHeight / orbit.dist))) * 180) / Math.PI;
  const a = (orbit.az * Math.PI) / 180, e = (orbit.el * Math.PI) / 180;
  const { h0, e2 } = frame0;
  return [0, 1, 2].map((i) => rr.centre[i] + orbit.dist * (Math.cos(e) * (Math.cos(a) * h0[i] + Math.sin(a) * e2[i]) + Math.sin(e) * rr.up[i])) as V3;
}

function draw() {
  requestAnimationFrame(draw);
  const dpr = Math.min(devicePixelRatio, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    [canvas.width, canvas.height] = [w, h];
    dirty = true;
  }
  if (!r || !dirty || inXR) return;
  dirty = false;
  const e = eye();
  const { R, t } = lookAt(e, r.centre, r.up);
  const f = h / 2 / Math.tan((40 * Math.PI) / 360);
  r.draw(viewProj({ R, t, fx: f, fy: f, cx: w / 2, cy: h / 2, w, h }), e, { x: 0, y: 0, w, h }, [0.1, 0.105, 0.115, 1]);
}
requestAnimationFrame(draw);

// Orbit: one pointer rotates, two pinch to zoom; the wheel zooms too.
const pointers = new Map<number, { x: number; y: number }>();
let pinch = 0;
canvas.addEventListener("pointerdown", (e) => {
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  canvas.setPointerCapture(e.pointerId);
});
const lift = (e: PointerEvent) => {
  pointers.delete(e.pointerId);
  pinch = 0;
};
canvas.addEventListener("pointerup", lift);
canvas.addEventListener("pointercancel", lift);
canvas.addEventListener("pointermove", (e) => {
  const p = pointers.get(e.pointerId);
  if (!p || !r) return;
  if (pointers.size === 1) {
    orbit.az -= (e.clientX - p.x) * 0.3;
    if (!lockEl) orbit.el = Math.max(-89, Math.min(89, orbit.el + (e.clientY - p.y) * 0.3));
  }
  p.x = e.clientX;
  p.y = e.clientY;
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) orbit.dist = Math.max(r.meta.radius * 1.1, (orbit.dist * pinch) / d);
    pinch = d;
  }
  dirty = true;
});
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (!r) return;
    orbit.dist = Math.max(r.meta.radius * 1.1, orbit.dist * Math.exp(e.deltaY * 0.001));
    dirty = true;
  },
  { passive: false },
);
(document.getElementById("lock") as HTMLInputElement).addEventListener("change", (e) => {
  lockEl = (e.target as HTMLInputElement).checked;
  dirty = true;
});

// VR / AR buttons, once a subject is loaded and the browser offers the mode.
async function showXR() {
  const modes = await xrModes();
  for (const [id, mode] of [["vr", "immersive-vr"], ["ar", "immersive-ar"]] as const) {
    const btn = document.getElementById(id) as HTMLButtonElement;
    btn.hidden = !modes[id];
    btn.onclick = () => {
      if (!r || inXR) return;
      inXR = true;
      startXR(gl!, r, mode, () => {
        inXR = false;
        dirty = true;
      }).catch((e) => {
        inXR = false;
        dirty = true;
        status.textContent = `WebXR: ${e instanceof Error ? e.message : String(e)}`;
      });
    };
  }
}

// Sources: picker, drop, ?url=, ?opfs=.
const input = document.getElementById("file") as HTMLInputElement;
input.addEventListener("change", () => input.files?.[0] && void open(input.files[0], input.files[0].name));
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer?.files[0];
  if (f) void open(f, f.name);
});
const params = new URLSearchParams(location.search);
const url = params.get("url"), opfs = params.get("opfs");
// Share link (/s/<id>, served by worker/index.ts). In dev, VITE_SHARE_ORIGIN
// points at a `wrangler dev` and ?share=<id> stands in for the path.
const shareId = location.pathname.match(/^\/s\/([0-9A-Za-z]+)/)?.[1] ?? params.get("share");
const nameOf = (p: string) => p.split("/").pop() ?? p;
if (shareId) {
  void (async () => {
    const api = `${import.meta.env.VITE_SHARE_ORIGIN ?? ""}/api/share/${shareId}`;
    const meta = await fetch(api);
    if (!meta.ok) {
      status.textContent = L.expired;
      return;
    }
    const { name } = (await meta.json()) as { name: string };
    status.textContent = `${name} · ${L.downloading}…`;
    await open(await (await fetch(`${api}/file`)).blob(), name);
  })().catch((e) => (status.textContent = `${L.failed}: ${e}`));
} else if (url) void fetch(url).then(async (res) => open(await res.blob(), nameOf(new URL(url, location.href).pathname)));
else if (opfs) {
  void (async () => {
    const parts = opfs.split("/").filter(Boolean);
    let d = await navigator.storage.getDirectory();
    for (const p of parts.slice(0, -1)) d = await d.getDirectoryHandle(p);
    await open(await (await d.getFileHandle(parts[parts.length - 1])).getFile(), parts[parts.length - 1]);
  })().catch((e) => (status.textContent = `${L.failed}: ${e}`));
}
