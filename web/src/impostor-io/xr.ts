// WebXR for the impostor viewer (VR headsets such as Quest; AR on Android).
//
// The subject stands on a "pedestal" about 1.2 m in front of the head, its capture
// "up" on +y and the first view facing the user. Each eye picks its own views. The
// thumbstick turns it (x) and resizes it (y).
//
// Frame rate: up close one view pixel covers several screen pixels, so the
// viewport scale follows that magnification (in steps, changed only after 0.5 s,
// or the image pulses), and a resolution ladder drops a step when frames run late
// and climbs back after a while at full rate (the wait doubles when a climb fails).

import { dot, ImpostorRenderer, m4inv, norm, sub, type M4, type V3 } from "../../../src/lib/impostor/renderer";

/* eslint-disable @typescript-eslint/no-explicit-any */
type XRAny = any;

/** Subject radius in metres when entering (a ~1.4 m tabletop figure). */
const RADIUS_M = 0.7;
/** Screen pixels per view pixel the viewport scale aims for. */
const MAG_PX = 3;
const MAG_STEPS = [1, 0.85, 0.72, 0.6, 0.5];
const LADDER = [1, 0.85, 0.72, 0.6, 0.5, 0.42, 0.35];
const BG: [number, number, number, number] = [0.1, 0.105, 0.115, 1];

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
const rows = (r: number[][]): M4 => {
  const o = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[j * 4 + i] = r[i][j];
  return o;
};
const point = (m: ArrayLike<number>, p: ArrayLike<number>): V3 => {
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  return [0, 1, 2].map((r) => (m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]) / w) as V3;
};

/** Which immersive modes this browser offers. */
export async function xrModes(): Promise<{ vr: boolean; ar: boolean }> {
  const xr: XRAny = (navigator as XRAny).xr;
  if (!xr) return { vr: false, ar: false };
  const [vr, ar] = await Promise.all(["immersive-vr", "immersive-ar"].map((m) => xr.isSessionSupported(m).catch(() => false)));
  return { vr, ar };
}

/** Runs an immersive session on `gl` until it ends; `onEnd` resumes the page loop. */
export async function startXR(gl: WebGL2RenderingContext, r: ImpostorRenderer, mode: "immersive-vr" | "immersive-ar", onEnd: () => void) {
  const xr: XRAny = (navigator as XRAny).xr;
  const session = await xr.requestSession(mode, { optionalFeatures: ["local-floor"] });
  // Not at context creation: on ANGLE/Metal it makes every draw ~2× slower.
  await (gl as XRAny).makeXRCompatible();
  r.warm();
  const layer = new (window as XRAny).XRWebGLLayer(session, gl, { antialias: false, depth: true, alpha: mode === "immersive-ar" });
  if ("fixedFoveation" in layer) layer.fixedFoveation = 0.5;
  session.updateRenderState({ baseLayer: layer });
  let space: XRAny;
  try {
    space = await session.requestReferenceSpace("local-floor");
  } catch {
    space = await session.requestReferenceSpace("local");
  }

  const { centre, up, meta } = r;
  const v0 = r.viewDirs[0];
  const h0 = norm(sub(v0, [up[0] * dot(v0, up), up[1] * dot(v0, up), up[2] * dot(v0, up)]));
  const e2: V3 = [up[1] * h0[2] - up[2] * h0[1], up[2] * h0[0] - up[0] * h0[2], up[0] * h0[1] - up[1] * h0[0]];
  // Subject frame → its capture axes (e2 → x, up → y, first view → +z), centred.
  const base = m4mul(rows([[...e2, 0], [...up, 0], [...h0, 0], [0, 0, 0, 1]]), rows([[1, 0, 0, -centre[0]], [0, 1, 0, -centre[1]], [0, 0, 1, -centre[2]], [0, 0, 0, 1]]));
  const st = {
    anchor: null as V3 | null,
    yaw: 0,
    radiusM: RADIUS_M,
    last: 0,
    dts: [] as number[],
    frames: [] as number[],
    ladder: { level: 0, changed: 0, upAt: -1e9, failAt: -1e9, wait: 3000 },
    mag: { cur: 1, cand: 1, since: 0 },
  };
  const model = (): M4 => {
    const s = st.radiusM / meta.radius, c = Math.cos(st.yaw), n = Math.sin(st.yaw), a = st.anchor!;
    return m4mul(rows([[c * s, 0, n * s, a[0]], [0, s, 0, a[1]], [-n * s, 0, c * s, a[2]], [0, 0, 0, 1]]), base);
  };
  const place = (pose: XRAny) => {
    const p = pose.transform.position, q = pose.transform.orientation;
    // Head forward (−z by the orientation), flattened onto the floor.
    const fx = -2 * (q.x * q.z + q.w * q.y), fz = -(1 - 2 * (q.x * q.x + q.y * q.y));
    const l = Math.hypot(fx, fz) || 1, d = Math.max(1.2, st.radiusM * 2.4);
    st.anchor = [p.x + (fx / l) * d, p.y - 0.1, p.z + (fz / l) * d];
    st.yaw = Math.atan2(-fx / l, -fz / l); // the subject's +z faces the head
  };
  const setLevel = (level: number, time: number) => {
    const ld = st.ladder;
    if (level === ld.level) return;
    if (level < ld.level) ld.upAt = time;
    else if (time - ld.upAt < 2500) {
      // A climb that did not hold: wait longer before the next one (counted once).
      ld.wait = Math.min(30000, ld.wait * 2);
      ld.upAt = -1e9;
      ld.failAt = time;
    }
    ld.level = level;
    ld.changed = time;
  };
  // Tracking recentred (Meta button, lost tracking): move the subject with the
  // origin, or place it again in front when the event has no transform.
  space.addEventListener?.("reset", (ev: XRAny) => {
    const T = ev.transform;
    if (!st.anchor) return;
    if (T) {
      st.anchor = point(T.inverse.matrix, st.anchor);
      st.yaw -= 2 * Math.atan2(T.orientation.y, T.orientation.w);
    } else st.anchor = null;
  });

  const frame = (time: number, xrFrame: XRAny) => {
    session.requestAnimationFrame(frame);
    const pose = xrFrame.getViewerPose(space);
    if (!pose) return;
    if (!st.anchor) place(pose);
    const dt = Math.min(0.1, (time - st.last) / 1000 || 0);
    st.last = time;
    if (dt > 0) {
      st.dts.push(dt * 1000);
      if (st.dts.length > 8) st.dts.shift();
    }
    st.frames.push(time);
    while (st.frames.length && time - st.frames[0] > 1000) st.frames.shift();
    for (const src of session.inputSources) {
      const ax = src.gamepad?.axes;
      if (!ax || ax.length < 4) continue;
      if (Math.abs(ax[2]) > 0.2) st.yaw += ax[2] * dt * 1.5;
      if (Math.abs(ax[3]) > 0.2) st.radiusM = Math.min(3, Math.max(0.1, st.radiusM * Math.exp(-ax[3] * dt)));
    }
    // Resolution ladder: the median of the last 8 frames over budget → a step down
    // (one stalled frame does not count); a step up after `wait` at full rate.
    const hz = session.frameRate ?? 72, ld = st.ladder;
    const med = st.dts.length ? [...st.dts].sort((a, b) => a - b)[st.dts.length >> 1] : 0;
    if (st.dts.length >= 8 && med > 1.12 * (1000 / hz) && time - ld.changed > 150 && ld.level < LADDER.length - 1) {
      setLevel(ld.level + 1, time);
      st.dts.length = 0;
    } else if (ld.level > 0 && st.frames.length >= hz * 0.97 && time - ld.changed >= ld.wait) {
      if (time - ld.failAt > 20000) ld.wait = Math.max(3000, ld.wait / 2);
      setLevel(ld.level - 1, time);
    }

    const M = model(), Minv = m4inv(M);
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.viewport(0, 0, layer.framebufferWidth, layer.framebufferHeight);
    const ar = session.environmentBlendMode && session.environmentBlendMode !== "opaque";
    gl.clearColor(...(ar ? ([0, 0, 0, 0] as [number, number, number, number]) : BG));
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    // Magnification: screen pixels per view pixel at the subject's near side.
    const p = pose.transform.position;
    const head = point(Minv, [p.x, p.y, p.z]);
    const fScreen = pose.views[0].projectionMatrix[5] * (layer.framebufferHeight / 2);
    const dSurf = Math.max(Math.hypot(...sub(head, centre)) - 0.5 * meta.radius, 0.02 * meta.radius);
    const mag = (meta.distance / meta.views[0].fy / dSurf) * fScreen;
    const want = Math.min(1, Math.max(MAG_STEPS[MAG_STEPS.length - 1], MAG_PX / mag));
    const target = [...MAG_STEPS].reverse().find((v) => v >= want - 1e-6) ?? 1;
    if (target !== st.mag.cand) Object.assign(st.mag, { cand: target, since: time });
    if (st.mag.cur !== st.mag.cand && time - st.mag.since >= 500) st.mag.cur = st.mag.cand;
    const scale = Math.min(LADDER[ld.level], st.mag.cur);
    for (const view of pose.views) {
      view.requestViewportScale?.(scale);
      const vp = layer.getViewport(view);
      const eye = point(Minv, [view.transform.position.x, view.transform.position.y, view.transform.position.z]);
      r.draw(m4mul(view.projectionMatrix, m4mul(view.transform.inverse.matrix, M)), eye, { x: vp.x, y: vp.y, w: vp.width, h: vp.height }, null);
    }
  };
  session.addEventListener("end", () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    onEnd();
  });
  session.requestAnimationFrame(frame);
}
