import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { getJob, uploadPlan } from "../api";
import type { JobRecord } from "../types";
import ImagePreparation from "../components/ImagePreparation";
import { originalPreparation, preparationBlockReason, preparedScaleReference, type ImagePreparationState } from "../imagePreparation";

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preparation, setPreparation] = useState(originalPreparation);
  const [fileVersion, setFileVersion] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const submitRef = useRef(false);
  const [useGemini, setUseGemini] = useState(true);
  const [manualScale, setManualScale] = useState("");
  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState("");
  const pollRef = useRef<number | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (pollRef.current !== null) window.clearTimeout(pollRef.current);
    };
  }, []);

  const startPolling = (jobId: string) => {
    if (pollRef.current !== null) window.clearTimeout(pollRef.current);
    const poll = async () => {
      try {
        const latest = await getJob(jobId);
        if (!mountedRef.current) return;
        setJob(latest);
        setError("");
        if (!["created", "processing", "generating"].includes(latest.status)) {
          pollRef.current = null;
          return;
        }
      } catch (exc) {
        if (!mountedRef.current) return;
        setError(String(exc));
      }
      if (mountedRef.current) pollRef.current = window.setTimeout(() => void poll(), 1500);
    };
    pollRef.current = window.setTimeout(() => void poll(), 500);
  };

  const submit = async () => {
    if (!file || submitRef.current) return;
    setError("");
    const blocked = preparationBlockReason(preparation);
    if (blocked) { setError(blocked); return; }
    const parsedScale = !preparation.perspective && manualScale.trim() ? Number(manualScale) : null;
    if (parsedScale !== null && (!Number.isFinite(parsedScale) || parsedScale <= 0)) {
      setError("Manual scale must be a positive number of metres per pixel.");
      return;
    }
    try {
      submitRef.current = true;
      setSubmitting(true);
      const record = await uploadPlan(file, useGemini, manualScale, preparation.crop, preparation.rotationQuarterTurns, preparation.straightenDegrees, preparation.perspective, preparedScaleReference(preparation));
      if (!mountedRef.current) return;
      setJob(record);
      startPolling(record.job_id);
    } catch (exc) {
      if (mountedRef.current) setError(String(exc));
    } finally {
      submitRef.current = false;
      if (mountedRef.current) setSubmitting(false);
    }
  };

  const busy = submitting || (job !== null && ["created", "processing", "generating"].includes(job.status));
  const blocked = preparationBlockReason(preparation);
  const changePreparation = (next: ImagePreparationState) => {
    if (next.perspective) setManualScale("");
    setPreparation(next);
  };

  return (
    <div className="upload-card">
      <h1>Upload a floor plan</h1>
      <p style={{ margin: 0, fontSize: 14, color: "#555" }}>
        PNG/JPEG/WebP of a floor plan, including a photo with known rectangle proportions and a known distance. Analysis detects walls, openings and rooms from the
        image; you review and fix everything in the editor before generating the 3D model.
      </p>
      <label>
        Plan image
        <input type="file" accept="image/png,image/jpeg,image/webp" disabled={busy} onChange={(e) => {
          setFile(e.target.files?.[0] ?? null); setPreparation(originalPreparation()); setManualScale(""); setJob(null); setError(""); setFileVersion((v) => v + 1);
        }} />
      </label>
      {file && <ImagePreparation key={fileVersion} file={file} preparation={preparation} onChange={changePreparation} disabled={busy} />}
      <label className="row" style={{ display: "flex" }}>
        <input type="checkbox" checked={useGemini} disabled={busy} onChange={(e) => setUseGemini(e.target.checked)} />
        Use Gemini for room labels / dimension text / sanity check (never geometry)
      </label>
      {!preparation.perspective && <label>
        Manual scale — metres per pixel (optional; you can also set scale in the editor)
        <input
          type="number"
          min="0.000001"
          step="any"
          inputMode="decimal"
          value={manualScale}
          disabled={busy}
          onChange={(e) => setManualScale(e.target.value)}
          placeholder="e.g. 0.01"
        />
      </label>}
      {!preparation.perspective && <p style={{ margin: 0, fontSize: 12, color: "#667078" }}>Scale applies to this image. Choosing another image or applying perspective correction clears it.</p>}
      {blocked && <p style={{ margin: 0, fontSize: 13, color: "#80500f" }} role="status">{blocked}</p>}
      <div className="row">
        <button type="button" className="primary" onClick={() => void submit()} disabled={!file || busy || Boolean(blocked)}>
          {busy ? "Analyzing…" : "Analyze plan"}
        </button>
        {job && ["needs_review", "model_generated", "blocked"].includes(job.status) && (
          <Link className="button-link" to={`/jobs/${job.job_id}/edit`}>
            Open correction editor →
          </Link>
        )}
      </div>
      {(job || error) && (
        <div className="status-box" role={error ? "alert" : "status"} aria-live="polite">
          {error
            ? error
            : `job ${job!.job_id}\nstatus: ${job!.status}\n${job!.message}` +
              (job!.quality_score != null
                ? `\nquality: ${(job!.quality_score * 100).toFixed(0)}% (${job!.quality_state})`
                : "") +
              (job!.ai_assist_error ? `\ngemini: ${job!.ai_assist_error}` : "")}
        </div>
      )}
    </div>
  );
}
