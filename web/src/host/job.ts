// Frames → masks → poses → training in the browser: stage events, resume
// rules and project.json.

import { DEFAULT_IMPOSTOR_SETTINGS, type FrameInfo, type ImpostorSettings, type JobConfig, type JobEvent, type MaskOptions, type MaskStats, type ModelStats, type Msg, type ProjectState, type Stage } from "../../../src/lib/api";
import { train } from "../brush";
import { extractFrames, framesFromImages, probeVideo, type PickedFrame } from "../pipeline/frames";
import { buildAlpha, listImages, makeMasks } from "../pipeline/masks";
import { encodePng } from "../pipeline/png";
import { checkPoses } from "../posecheck/job";
import { DEFAULT_SFM, runSfm } from "../sfm";
import { buildImpostor, DEFAULT_IMPOSTOR } from "../pipeline/impostor";
import { IMPOSTOR_FILES } from "../../../src/lib/impostor/types";
import { renameImages, writeModel } from "../sfm/colmap";
import { dirAt, exists, inputImage, publish, publishDir, readFile, remove, requestPersistence, stem, unpublishUnder, video, writeFile } from "./files";
import { externalMasks } from "./masksource";
import { IMAGE_EXT, layout, pruneProjects, readState, saveState } from "./project";

const ORDER: Stage[] = ["frames", "masks", "poses", "train"];
const before = (a: Stage, b: Stage) => ORDER.indexOf(a) <= ORDER.indexOf(b);

const cancelled = () => new DOMException("cancelled", "AbortError");

/** Events for one stage, with progress throttled to ~15 per second. */
function reporter(emit: (e: JobEvent) => void, stage: Stage, signal: AbortSignal) {
  emit({ type: "stageStarted", stage });
  let last = 0;
  return {
    /** Also the cancellation point for each stage's loops. */
    progress(fraction: number, message: Msg) {
      if (signal.aborted) throw cancelled();
      const now = performance.now();
      if (fraction < 1 && now - last < 66) return;
      last = now;
      emit({ type: "progress", stage, fraction, message });
    },
    log: (line: string) => emit({ type: "log", stage, line }),
  };
}

export async function runJob(cfg: JobConfig, emit: (e: JobEvent) => void, signal: AbortSignal) {
  const t0 = performance.now();
  const at = { stage: null as Stage | null };
  try {
    const out = await run(cfg, emit, signal, at);
    emit({ type: "finished", ply: out.ply, impostor: out.impostor, seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    if (signal.aborted) emit({ type: "cancelled" });
    else {
      console.error(e);
      emit({ type: "failed", stage: at.stage, error: e instanceof Error ? e.message : String(e) });
    }
  }
}

type Output = { ply: string | null; impostor: string | null };
const NONE: Output = { ply: null, impostor: null };

async function run(cfg: JobConfig, emit: (e: JobEvent) => void, signal: AbortSignal, at: { stage: Stage | null }): Promise<Output> {
  const l = layout(cfg.projectDir);
  /** Retouch clips, their dataset and the pre-retouch splat. */
  const retouchFiles = [l.retouch, l.retouchDataset, l.retouchBase];
  const from = cfg.fromStage;
  const to = before(cfg.toStage ?? "train", from) ? from : (cfg.toStage ?? "train");
  let state: ProjectState = await readState(l.root);
  const secs = (t: number) => (performance.now() - t) / 1000;
  requestPersistence();

  // ---------- 1. Frames ----------
  if (before(from, "frames")) {
    at.stage = "frames";
    const t = performance.now();
    const rep = reporter(emit, "frames", signal);
    await pruneProjects(l.root);
    // Later stages become invalid.
    const clear = async () => {
      for (const p of [l.images, l.rejected, `${l.dataset}/sparse`, l.masks, l.alpha, l.poseCheck, l.training, l.finalPly, l.impostor, l.exports, ...retouchFiles]) await remove(p);
      return dirAt(l.images, true);
    };
    let picked: PickedFrame[];
    if (cfg.images?.length) {
      const sources = cfg.images.map(inputImage);
      rep.log(`${sources.length} images from ${cfg.videoPath}`);
      picked = await framesFromImages(sources, cfg.frames, await clear(), (f) => rep.progress(f, { key: "frames.sharpness" }));
    } else {
      const v = video(cfg.videoPath);
      rep.progress(0, { key: "frames.reading" });
      const info = (v.info ??= await probeVideo(v.file));
      rep.log(`${info.width}x${info.height} @ ${info.fps.toFixed(2)} fps, ${info.duration.toFixed(1)}s, ${info.codec}`);
      picked = await extractFrames(v.file, info, cfg.frames, await clear(), (f) =>
        rep.progress(f, { key: "frames.decodingSharpness" }),
      );
    }
    await publishDir(l.images, IMAGE_EXT);
    rep.progress(1, { key: "frames.selected", args: { n: picked.length } });
    const frames = picked.map((f) => ({ path: `${l.images}/${f.name}`, time: f.time, sharpness: f.sharpness, source: f.source }));
    state = { ...state, videoPath: cfg.videoPath, frames, masks: null, masksDir: null, poses: null, finalPly: null, impostor: null, lastPsnr: null, lastExport: null, retouch: null };
    await saveState(l.root, state);
    emit({ type: "framesReady", frames });
    emit({ type: "stageDone", stage: "frames", seconds: secs(t) });
  } else if (!state.frames.length || !(await exists(l.images))) {
    throw new Error("this project has no extracted frames; run from the frames stage");
  }
  if (to === "frames") return NONE;

  // ---------- 2. Masks (optional) ----------
  const m = cfg.masks;
  if (before(from, "masks")) {
    if (m.enabled) {
      at.stage = "masks";
      const t = performance.now();
      const rep = reporter(emit, "masks", signal);
      rep.progress(0, { key: "masks.detecting" });
      await remove(l.masks);
      const origin = new Map(state.frames.map((f) => [f.path.split("/").pop()!, { time: f.source ? null : f.time, source: f.source }]));
      const stats =
        m.method === "external"
          ? await attachedMasks(l.root, state.frames, rep.log, rep.progress)
          : await makeMasks(await dirAt(l.images), await dirAt(l.masks, true), m, rep.log, rep.progress, origin);
      await publishDir(l.masks, /\.png$/i);
      rep.progress(1, m.method === "chroma" ? { key: "masks.doneChroma", args: { n: stats.count } } : { key: "masks.done", args: { n: stats.count, backend: stats.backend } });
      state = { ...state, masks: stats, masksDir: l.masks };
      // The poses were computed with the previous masks.
      if (m.forPoses) {
        for (const p of [...retouchFiles, l.impostor]) await remove(p);
        state = { ...state, poses: null, finalPly: null, impostor: null, lastPsnr: null, lastExport: null, retouch: null };
      }
      await saveState(l.root, state);
      emit({ type: "masksReady", stats, dir: l.masks });
      emit({ type: "stageDone", stage: "masks", seconds: secs(t) });
    } else {
      emit({ type: "stageSkipped", stage: "masks", reason: { key: "masks.disabled" } });
    }
  }
  if (to === "masks") return NONE;
  if (m.enabled && !(state.masks && (await exists(l.masks))))
    throw new Error("this project has no masks; run from the masks stage");

  // ---------- 3. Poses ----------
  // Re-masking without using the masks for poses doesn't change the poses.
  const hasModel = () => exists(`${l.model}/images.bin`);
  const reuse = from === "masks" && !(m.enabled && m.forPoses) && state.poses && (await hasModel());
  if (reuse) {
    emit({ type: "stageSkipped", stage: "poses", reason: { key: "poses.reused" } });
  } else if (before(from, "poses")) {
    at.stage = "poses";
    const t = performance.now();
    const rep = reporter(emit, "poses", signal);
    await remove(`${l.dataset}/sparse`);
    const sfm = await runSfm(
      await dirAt(l.dataset),
      {
        ...DEFAULT_SFM,
        estimator: cfg.poses.estimator,
        window: cfg.poses.matchWindow,
        closedLoop: cfg.poses.closedLoop,
        flatOrbit: cfg.poses.flatOrbit,
        fillMissing: cfg.poses.fillMissing,
        times: new Map(state.frames.filter((f) => !f.source).map((f) => [f.path.split("/").pop()!, f.time])),
        masksDir: m.enabled && m.forPoses ? await dirAt(l.masks) : undefined,
        signal,
      },
      rep.log,
      rep.progress,
    );
    await writeModel(await dirAt(l.dataset), sfm.files);
    const s = sfm.model.stats;
    const stats: ModelStats = {
      registered: Number(s.registered),
      total: Number(s.total),
      points: Number(s.points),
      reprojectionError: Number(s.meanError),
      mapper: [s.mapper === "colmap" ? "COLMAP global mapper (browser)" : "incremental SfM (browser)", s.flat ? "flat orbit" : null]
        .filter(Boolean)
        .join(" · "),
      inferred: Number(s.inferred ?? 0),
      refined: Number(s.refined ?? 0),
    };
    if (stats.registered < 3) throw new Error(`only ${stats.registered} cameras registered; the video can't be reconstructed`);
    // Consistency check (and correction) against the masks. If it fails, the
    // poses stay usable: the model is only rewritten once the rounds are done.
    const check = cfg.poses.check ?? "off";
    if (check !== "off" && m.enabled) {
      try {
        stats.check = await checkPoses(l.root, m, check, rep, signal);
        if (stats.check) rep.progress(1, { key: stats.check.rounds ? "check.corrected" : "check.done", args: { score: (100 * (stats.check.after ?? stats.check.score)).toFixed(1) } });
      } catch (e) {
        if (signal.aborted) throw e;
        console.error(e);
        rep.log(`pose check failed, poses kept: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    // Retouch clips have poses from the old model: they are no longer valid.
    for (const p of [...retouchFiles, l.impostor]) await remove(p);
    state = { ...state, poses: stats, finalPly: null, impostor: null, lastPsnr: null, lastExport: null, retouch: null };
    await saveState(l.root, state);
    emit({ type: "posesReady", stats });
    emit({ type: "stageDone", stage: "poses", seconds: secs(t) });
  } else if (!state.poses || !(await hasModel())) {
    throw new Error("this project has no computed poses; run from the poses stage");
  }
  if (to === "poses") return NONE;

  // ---------- 4. Training ----------
  at.stage = "train";
  const t = performance.now();
  const rep = reporter(emit, "train", signal);
  if (cfg.train.method === "impostor") {
    // Frames + per-pixel depth instead of a splat: replaces the splat (and its retouch).
    if (!m.enabled) throw new Error("the impostor needs the subject cutout (masks)");
    await remove(l.impostor);
    const set = await buildImpostor(
      {
        cameras: await readFile(`${l.model}/cameras.bin`),
        images: await readFile(`${l.model}/images.bin`),
        frame: (name) => readFile(`${l.images}/${name}`),
        mask: (name) => readFile(`${l.masks}/${stem(name)}.png`),
      },
      impostorOptions(cfg.train.impostor),
      rep.progress,
      rep.log,
      signal,
    );
    await writeFile(`${l.impostor}/${IMPOSTOR_FILES.color}`, set.color as BufferSource);
    await writeFile(`${l.impostor}/${IMPOSTOR_FILES.depth}`, set.depth);
    await writeFile(`${l.impostor}/${IMPOSTOR_FILES.meta}`, JSON.stringify(set.meta));
    for (const p of [l.finalPly, l.training, l.exports, l.retouchBase]) await remove(p);
    rep.progress(1, { key: "impostor.done", args: { n: set.meta.views.length } });
    state = { ...state, finalPly: null, impostor: l.impostor, lastPsnr: null, lastExport: null, retouch: null };
    await saveState(l.root, state);
    emit({ type: "stageDone", stage: "train", seconds: secs(t) });
    return { ply: null, impostor: l.impostor };
  }
  const total = Math.max(cfg.train.totalSteps, 1);
  let dataset = l.dataset;
  await remove(l.alpha);
  if (m.enabled) {
    rep.progress(0, { key: "train.alphaDataset" });
    dataset = l.alpha;
    await buildAlphaDataset(l.root, m, rep.log, (msg) => rep.progress(0, msg));
  }
  rep.progress(0, { key: "train.loading" });
  await remove(l.training);
  let lastPsnr: number | null = null;
  let snapshot: string | null = null;
  const ply = await train(
    await dirAt(dataset),
    cfg.train,
    m.enabled,
    {
      status: (msg) => rep.progress(0, msg),
      dataset: (n, e) => rep.log(`dataset: ${n} training views${e ? `, ${e} for evaluation` : ""}`),
      step: (iter, splats) => {
        rep.progress(iter / total, { key: "train.step", args: { iter, total, splats } });
        emit({ type: "train", event: { kind: "step", iter, splats } });
      },
      eval: (iter, psnr, ssim) => {
        lastPsnr = psnr;
        rep.log(`eval at step ${iter}: PSNR ${psnr.toFixed(2)} dB, SSIM ${ssim.toFixed(3)}`);
        emit({ type: "train", event: { kind: "eval", iter, psnr, ssim } });
      },
      snapshot: (iter, data) => {
        // Previews stay in memory only; publish revokes the previous one.
        const path = `${l.training}/export_${iter}.ply`;
        publish(path, new Blob([data as BlobPart]));
        if (snapshot) unpublishUnder(snapshot);
        snapshot = path;
        emit({ type: "train", event: { kind: "snapshot", iter, path } });
      },
      log: rep.log,
    },
    signal,
  );
  publish(l.finalPly, await writeFile(l.finalPly, ply as BufferSource));
  rep.progress(1, { key: "train.done" });
  // New splat: the pre-retouch one is no longer a valid base (the clips still are).
  await remove(l.retouchBase);
  await remove(l.impostor);
  state = { ...state, finalPly: l.finalPly, impostor: null, lastPsnr, lastExport: null, retouch: null };
  await saveState(l.root, state);
  emit({ type: "stageDone", stage: "train", seconds: secs(t) });
  return { ply: l.finalPly, impostor: null };
}

/** The app's impostor settings → build options (the longest side replaces the
 *  default pixel budget). */
function impostorOptions(s: ImpostorSettings = DEFAULT_IMPOSTOR_SETTINGS) {
  const side = Math.min(4096, Math.max(256, Math.round(s.maxSide)));
  return { ...DEFAULT_IMPOSTOR, maxPixels: side * side, maxSide: side, refines: Math.max(0, Math.min(4, Math.round(s.refines))), edgeFill: s.edgeFill ? DEFAULT_IMPOSTOR.edgeFill : 0 };
}

/** Masks from the attached or generated mask video/frames (method "external"):
 *  each frame takes the mask frame at its place in the source. */
async function attachedMasks(root: string, frames: FrameInfo[], log: (s: string) => void, progress: (f: number, msg: Msg) => void): Promise<MaskStats> {
  const l = layout(root);
  const images = await dirAt(l.images);
  const out = await dirAt(l.masks, true);
  const names = await listImages(images);
  if (!names.length) throw new Error("no frames to cut out");
  // Frames all have one size (from one video, or images checked for it).
  const bmp = await createImageBitmap(await (await images.getFileHandle(names[0])).getFile());
  const [width, height] = [bmp.width, bmp.height];
  bmp.close();
  const info = new Map(frames.map((f) => [f.path.split("/").pop()!, f]));
  let done = 0, coverage = 0, empty = 0;
  const { origin, maxGap } = await externalMasks(
    root,
    names.map((name) => ({ name, time: info.get(name)?.time ?? 0, source: info.get(name)?.source, width, height })),
    async (name, mask, w, h) => {
      let sum = 0;
      for (const v of mask) sum += v;
      coverage += sum / (255 * mask.length);
      if (sum < 255 * mask.length * 0.001) empty++;
      const w2 = await (await out.getFileHandle(`${stem(name)}.png`, { create: true })).createWritable();
      await w2.write(await encodePng(mask, w, h, 1));
      await w2.close();
      progress(++done / names.length, { key: "masks.cutting", args: { i: done, n: names.length } });
    },
    log,
  );
  if (maxGap > 1) log(`mask: up to ${maxGap.toFixed(1)} frames away from a project frame (the mask ends early or has fewer frames)`);
  return { count: names.length, noSubject: empty, meanCoverage: coverage / names.length, backend: origin, keyColor: null };
}

/** A masked training dataset (by default dataset_alpha): RGBA images with the
 *  mask as alpha and the model with `.png` names, which Brush looks the images
 *  up by. `maxSide` downscales the images; the model keeps its intrinsics
 *  (Brush derives the field of view from them, whatever the image size). */
export async function buildAlphaDataset(
  root: string,
  m: MaskOptions,
  log: (s: string) => void,
  progress: (msg: Msg) => void,
  { out = layout(root).alpha, maxSide = Infinity }: { out?: string; maxSide?: number } = {},
) {
  const l = layout(root);
  await remove(out);
  await buildAlpha(await dirAt(l.images), await dirAt(l.masks), await dirAt(`${out}/images`, true), m, log, (_, msg) => progress(msg), maxSide);
  for (const f of ["cameras.bin", "points3D.bin"]) await writeFile(`${out}/sparse/0/${f}`, await readFile(`${l.model}/${f}`));
  const images = await (await readFile(`${l.model}/images.bin`)).arrayBuffer();
  await writeFile(`${out}/sparse/0/images.bin`, renameImages(images, (n) => `${stem(n)}.png`));
}
