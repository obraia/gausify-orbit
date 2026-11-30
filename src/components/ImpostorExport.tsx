import { useState } from "react";
import { api, host } from "../lib/api";
import { fmtBytes } from "../lib/format";
import { basename } from "../lib/platform";
import { Field, Segmented } from "./fields";
import { SharePanel } from "./SharePanel";
import { useI18n } from "../i18n";

type Kind = "compact" | "gpu";
const KIND_KEY = "gausify.impostorExport.v1";

/** Writes the project's impostor as a .ovz / .ovi file. */
export function ImpostorExport({ projectDir }: { projectDir: string }) {
  const { t } = useI18n();
  const ti = t.impostorExport;
  const [kind, setKind] = useState<Kind>(() => {
    try {
      return localStorage.getItem(KIND_KEY) === "gpu" ? "gpu" : "compact";
    } catch {
      return "compact";
    }
  });
  const [progress, setProgress] = useState<number | null>(null);
  const [result, setResult] = useState<{ path: string; bytes: number; seconds: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sharing, setSharing] = useState(false);
  if (!api.exportImpostor) return null;

  const choose = (k: Kind) => {
    setKind(k);
    try {
      localStorage.setItem(KIND_KEY, k);
    } catch {
      /* storage unavailable */
    }
  };
  async function run() {
    setProgress(0);
    setError(null);
    setResult(null);
    setSharing(false);
    try {
      setResult(await api.exportImpostor!(projectDir, kind, setProgress));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setProgress(null);
    }
  }

  return (
    <section className="panel">
      <header className="panel-head">
        <h2>{ti.title}</h2>
      </header>
      <fieldset className="export-fields" disabled={progress != null}>
        <Field label={ti.format} hint={kind === "gpu" ? ti.gpuHint : ti.compactHint}>
          <Segmented value={kind} options={[{ value: "compact", label: ti.compact }, { value: "gpu", label: ti.gpu }]} onChange={choose} />
        </Field>
      </fieldset>
      {progress != null ? (
        <div className="export-progress">
          <div className="bar">
            <div className="bar-fill" style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
          <div className="export-status">
            <span className="help">{ti.running}</span>
          </div>
        </div>
      ) : (
        <button className="btn-sm export-run" onClick={run}>
          {ti.run}
        </button>
      )}
      {error && <p className="help export-error">{ti.failed(error)}</p>}
      {result && (
        <div className="export-result">
          <div className="file-name" title={result.path}>
            {basename(result.path)}
          </div>
          <div className="meta-row">
            <span>{ti.done(fmtBytes(result.bytes), result.seconds.toFixed(1))}</span>
          </div>
          <div className="trim-actions">
            <button className="btn-sm" onClick={() => void host.reveal(result.path)}>
              {ti.download}
            </button>
            {api.impostorViewerUrl && (
              <a className="btn-sm ghost" href={api.impostorViewerUrl(result.path)} target="_blank" rel="noreferrer">
                {ti.openViewer}
              </a>
            )}
          </div>
          <button className={`btn-sm export-share ${sharing ? "on" : ""}`} onClick={() => setSharing((v) => !v)}>
            {t.share.button}
          </button>
          {/* The impostor viewer frames the subject itself: no framing to send. */}
          {sharing && <SharePanel path={result.path} bytes={result.bytes} frame={null} impostor onClose={() => setSharing(false)} />}
        </div>
      )}
    </section>
  );
}
