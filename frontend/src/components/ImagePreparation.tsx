import { useEffect, useRef, useState } from "react";
import { preparePerspective } from "../api";
import { cropBetween, type CropRect, type ImagePoint } from "../crop";
import {
  applyPerspective, beginPerspective, cancelPerspective, changePreparation, cropPreparation, originalPreparation,
  perspectiveFromDraft, preparedImageFrame, preparedScaleReference, PreviewRequestGate,
  redoPreparation, straightenPreparation, turnPreparation, undoPreparation,
  type ImagePreparationState, type PreparationHistory,
} from "../imagePreparation";

type Props = { file: File; preparation: ImagePreparationState; onChange: (state: ImagePreparationState) => void; disabled: boolean };
const cornerNames = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"];

export default function ImagePreparation({ file, preparation, onChange, disabled }: Props) {
  const { crop, rotationQuarterTurns, straightenDegrees, perspectiveDraft, perspective, rectifiedPreview, calibration } = preparation;
  const [angleInput, setAngleInput] = useState(String(straightenDegrees));
  const [angleError, setAngleError] = useState("");
  const [source, setSource] = useState<{ url: string; width: number; height: number } | null>(null);
  const [sourceError, setSourceError] = useState("");
  const [previewError, setPreviewError] = useState("");
  const [preparing, setPreparing] = useState(false);
  const [pending, setPending] = useState<CropRect | null>(null);
  const [mode, setMode] = useState<"crop" | "perspective" | "scale">("crop");
  const [history, setHistory] = useState<PreparationHistory>(() => ({ current: preparation, past: [], future: [] }));
  const historyRef = useRef(history);
  const requestGate = useRef(new PreviewRequestGate());
  const previewUrls = useRef(new Set<string>());
  const start = useRef<ImagePoint | null>(null);

  useEffect(() => { setAngleInput(String(straightenDegrees)); setAngleError(""); }, [straightenDegrees]);
  useEffect(() => {
    const url = URL.createObjectURL(file), img = new Image();
    let cancelled = false;
    setSource(null);
    setSourceError("");
    img.onload = () => { if (!cancelled) setSource({ url, width: img.naturalWidth, height: img.naturalHeight }); };
    img.onerror = () => { if (!cancelled) setSourceError("This image could not be previewed. Please choose a PNG, JPEG or WebP image."); };
    img.src = url;
    return () => {
      cancelled = true;
      requestGate.current.invalidate();
      URL.revokeObjectURL(url);
      for (const previewUrl of previewUrls.current) URL.revokeObjectURL(previewUrl);
      previewUrls.current.clear();
    };
  }, [file]);

  useEffect(() => {
    const retained = new Set([history.current, ...history.past, ...history.future].flatMap((state) => state.rectifiedPreview ? [state.rectifiedPreview.url] : []));
    for (const url of previewUrls.current) {
      if (!retained.has(url)) { URL.revokeObjectURL(url); previewUrls.current.delete(url); }
    }
  }, [history]);

  const restore = (next: PreparationHistory) => {
    requestGate.current.invalidate();
    setPreviewError("");
    setPreparing(false);
    start.current = null;
    setPending(null);
    historyRef.current = next;
    setHistory(next);
    setMode(next.current.perspectiveDraft ? "perspective" : "crop");
    onChange(next.current);
  };
  const commit = (next: ImagePreparationState) => {
    const updated = changePreparation(historyRef.current, next);
    if (updated !== historyRef.current) restore(updated);
  };
  const applyStraightening = () => {
    try {
      if (!angleInput.trim()) throw new Error("Enter an angle between −15° and 15°.");
      commit(straightenPreparation(preparation, Number(angleInput)));
      setAngleError("");
    } catch (error) { setAngleError(error instanceof Error ? error.message : String(error)); }
  };
  const applyRectification = async () => {
    if (!source || !perspectiveDraft || preparing) return;
    setPreviewError("");
    let url: string | null = null;
    let request: ReturnType<PreviewRequestGate["begin"]> | null = null;
    try {
      const oriented = preparedImageFrame(source.width, source.height, rotationQuarterTurns, straightenDegrees);
      const spec = perspectiveFromDraft(perspectiveDraft, oriented.width, oriented.height);
      request = requestGate.current.begin();
      setPreparing(true);
      const blob = await preparePerspective(file, rotationQuarterTurns, straightenDegrees, spec, request.signal);
      if (!request.isCurrent()) return;
      url = URL.createObjectURL(blob);
      const img = new Image();
      const dimensions = await new Promise<{ width: number; height: number }>((resolve, reject) => {
        img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
        img.onerror = () => reject(new Error("The corrected preview could not be displayed. Your preparation has been kept; try again."));
        img.src = url!;
      });
      if (!request.isCurrent()) return;
      if (dimensions.width < 32 || dimensions.height < 32 || dimensions.width > 6000 || dimensions.height > 6000) throw new Error("The corrected preview has unsupported dimensions.");
      previewUrls.current.add(url);
      commit(applyPerspective(preparation, spec, { url, ...dimensions }));
      url = null;
      setPreviewError("");
    } catch (error) {
      if (!request || request.isCurrent()) setPreviewError(error instanceof Error ? error.message : String(error));
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (!request || request.isCurrent()) setPreparing(false);
    }
  };
  const point = (event: React.PointerEvent<SVGSVGElement>): ImagePoint | null => {
    const matrix = event.currentTarget.getScreenCTM();
    if (!matrix) return null;
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return { x: p.x, y: p.y };
  };
  if (sourceError) return <p role="alert">{sourceError}</p>;
  if (!source) return <p role="status">Loading image preview…</p>;
  const oriented = preparedImageFrame(source.width, source.height, rotationQuarterTurns, straightenDegrees);
  const preview = perspectiveDraft ? undefined : rectifiedPreview;
  const frame = preview ?? oriented;
  const visible = perspectiveDraft ? null : pending ?? crop;
  const reference = preparedScaleReference(preparation);
  const displayMode = perspectiveDraft ? "perspective" : mode;
  const inside = (p: ImagePoint) => p.x >= 0 && p.y >= 0 && p.x <= frame.width && p.y <= frame.height;
  const updateDraft = (next: Partial<NonNullable<ImagePreparationState["perspectiveDraft"]>>) => {
    if (perspectiveDraft) commit({ ...preparation, perspectiveDraft: { ...perspectiveDraft, ...next } });
  };
  const startReference = () => {
    commit({ ...preparation, calibration: { points: [], distanceM: "" } });
    setMode("scale");
  };
  return (
    <section aria-label="Image preparation" className="image-preparation">
      <p className="preparation-help">Set orientation first. For a photographed rectangle, correct perspective using its known proportions. Then crop and set a fresh distance reference. The original upload is preserved.</p>
      <div className="row">
        <button type="button" disabled={disabled} onClick={() => commit(turnPreparation(preparation, -1))}>Rotate left 90°</button>
        <button type="button" disabled={disabled} onClick={() => commit(turnPreparation(preparation, 1))}>Rotate right 90°</button>
      </div>
      <div className="row">
        <label>Straighten (degrees, −15 to 15)
          <input type="number" min={-15} max={15} step="0.1" value={angleInput} disabled={disabled}
            style={{ width: 130 }} onChange={(e) => setAngleInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); applyStraightening(); } }} />
        </label>
        <button type="button" disabled={disabled} onClick={applyStraightening}>Apply straightening</button>
      </div>
      <p className="preparation-help small">Clockwise is positive. Changing orientation clears perspective, crop and distance reference.</p>
      {angleError && <p role="alert" className="preparation-error">{angleError}</p>}
      {!perspectiveDraft && <div className="row">
        <button type="button" disabled={disabled} onClick={() => commit(beginPerspective(preparation))}>{perspective ? "Change perspective correction" : "Correct photo perspective"}</button>
        <button type="button" className={displayMode === "crop" ? "active" : ""} disabled={disabled} onClick={() => setMode("crop")}>Select crop</button>
        {perspective && <button type="button" className={displayMode === "scale" ? "active" : ""} disabled={disabled} onClick={startReference}>{reference ? "Reselect reference points" : "Set distance reference"}</button>}
      </div>}
      {perspectiveDraft && <div className="preparation-panel">
        <strong>1. Select the rectangle’s four corners</strong>
        <p className="preparation-help">Click top-left → top-right → bottom-right → bottom-left on the oriented image. Choose the real rectangle whose proportions you know, such as the page boundary.</p>
        <p className="preparation-help" aria-live="polite">{perspectiveDraft.corners.length < 4 ? `Next corner: ${cornerNames[perspectiveDraft.corners.length]}` : "Four corners selected. Review the outline and enter its known proportions."}</p>
        <div className="row">
          <button type="button" disabled={disabled || !perspectiveDraft.corners.length} onClick={() => updateDraft({ corners: perspectiveDraft.corners.slice(0, -1) })}>Undo last corner</button>
          <button type="button" disabled={disabled || !perspectiveDraft.corners.length} onClick={() => updateDraft({ corners: [] })}>Clear corners</button>
        </div>
        <div className="row">
          <label>Known rectangle ratio — width ÷ height
            <input aria-label="Known rectangle width to height ratio" type="number" min="0.000001" step="any" value={perspectiveDraft.aspectRatio} disabled={disabled} placeholder="e.g. 1.414214" onChange={(e) => updateDraft({ aspectRatio: e.target.value })} />
          </label>
          <label>Corrected width (pixels)
            <input type="number" min={32} max={6000} step={1} value={perspectiveDraft.outputWidth} disabled={disabled} onChange={(e) => updateDraft({ outputWidth: e.target.value })} style={{ width: 140 }} />
          </label>
        </div>
        <p className="preparation-help small">Use the rectangle’s actual width and height in the same units. Photographed side lengths cannot reveal its true ratio. Both corrected sides must be 32–6000 pixels.</p>
        <div className="row">
          <button type="button" className="primary" disabled={disabled || preparing || perspectiveDraft.corners.length !== 4 || !perspectiveDraft.aspectRatio.trim()} onClick={() => void applyRectification()}>{preparing ? "Preparing corrected preview…" : "Apply perspective correction"}</button>
          <button type="button" disabled={disabled} onClick={() => commit(cancelPerspective(preparation))}>Cancel perspective</button>
        </div>
      </div>}
      {previewError && <div role="alert" className="preparation-error">{previewError} <button type="button" onClick={() => setPreviewError("")}>Dismiss</button></div>}
      {preview && <div className="preparation-panel">
        <strong>2. Crop, then calibrate the corrected plan</strong>
        <p className="preparation-help">{displayMode === "scale" ? `Click two endpoints of a known distance on the corrected plan (${calibration?.points.length ?? 0}/2 selected).` : "Drag to crop the corrected plan if needed. Changing the crop clears the distance reference."}</p>
        <label>Known distance between reference points (metres)
          <input type="number" min="0.000001" step="any" inputMode="decimal" value={calibration?.distanceM ?? ""} disabled={disabled || calibration?.points.length !== 2}
            placeholder="Select two points first, e.g. 4.2" onChange={(e) => {
              commit({ ...preparation, calibration: { points: calibration?.points ?? [], distanceM: e.target.value } });
              setMode("scale");
            }} />
        </label>
        <p className="preparation-help small" role="status">{reference ? `Distance reference ready: ${reference.distance_m} m. Analysis will use this corrected-plan measurement.` : "A fresh, positive distance measurement is required before analysis. Select points at least one pixel apart."}</p>
      </div>}
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} aria-label={perspectiveDraft ? "Perspective corner selection preview" : perspective ? "Rectified plan crop and calibration preview" : "Prepared plan crop preview"} role="img"
        style={{ width: "100%", maxHeight: 450, background: "#fff", touchAction: "none", cursor: disabled ? "default" : "crosshair" }}
        onPointerDown={(e) => {
          if (disabled || e.button !== 0) return;
          const p = point(e);
          if (!p || !inside(p)) return;
          if (displayMode === "perspective" && perspectiveDraft) {
            if (perspectiveDraft.corners.length < 4) updateDraft({ corners: [...perspectiveDraft.corners, p] });
          } else if (displayMode === "scale" && perspective) {
            const previous = calibration?.points ?? [];
            commit({ ...preparation, calibration: { points: previous.length < 2 ? [...previous, p] : [p], distanceM: previous.length < 2 ? calibration?.distanceM ?? "" : "" } });
            setMode("scale");
          } else {
            start.current = p;
            e.currentTarget.setPointerCapture(e.pointerId);
          }
        }}
        onPointerMove={(e) => {
          const p = point(e);
          if (start.current && p) setPending(cropBetween(start.current, p, frame.width, frame.height));
        }}
        onPointerUp={(e) => {
          const p = point(e);
          if (start.current && p) {
            const next = cropBetween(start.current, p, frame.width, frame.height);
            if (next && next.width >= 32 && next.height >= 32) commit(cropPreparation(preparation, next));
          }
          start.current = null;
          setPending(null);
          if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
        }}
        onPointerCancel={() => { start.current = null; setPending(null); }}>
        {preview ? <image href={preview.url} width={preview.width} height={preview.height} /> : <image href={source.url} width={source.width} height={source.height} transform={oriented.svgTransform} />}
        {visible && <rect x={visible.x} y={visible.y} width={visible.width} height={visible.height} fill="rgba(31,122,77,0.12)" stroke="#16814c" strokeWidth="3" vectorEffect="non-scaling-stroke" />}
        {perspectiveDraft && <polygon points={perspectiveDraft.corners.map((p) => `${p.x},${p.y}`).join(" ")} fill="rgba(26,100,180,.12)" stroke="#1764b4" strokeWidth="2" vectorEffect="non-scaling-stroke" />}
        {perspectiveDraft?.corners.map((p, i) => <g key={i}><circle cx={p.x} cy={p.y} r={Math.max(frame.width, frame.height) / 100} fill="#1764b4" stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke" /><text x={p.x + frame.width / 60} y={p.y + frame.height / 35} fontSize={Math.max(frame.width, frame.height) / 32} fill="#104378" stroke="white" strokeWidth={2} paintOrder="stroke">{i + 1}</text></g>)}
        {preview && calibration?.points.length === 2 && <line x1={calibration.points[0].x} y1={calibration.points[0].y} x2={calibration.points[1].x} y2={calibration.points[1].y} stroke="#ad3d14" strokeWidth="3" vectorEffect="non-scaling-stroke" />}
        {preview && calibration?.points.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={Math.max(frame.width, frame.height) / 100} fill="#ad3d14" stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke" />)}
      </svg>
      <div className="row">
        <button type="button" disabled={disabled || !crop || Boolean(perspectiveDraft)} onClick={() => commit(cropPreparation(preparation, null))}>Clear crop</button>
        <button type="button" disabled={disabled || (!crop && !rotationQuarterTurns && !straightenDegrees && !perspective && !perspectiveDraft)} onClick={() => commit(originalPreparation())}>Reset to original</button>
        <button type="button" disabled={disabled || !history.past.length} onClick={() => restore(undoPreparation(historyRef.current))}>Undo preparation</button>
        <button type="button" disabled={disabled || !history.future.length} onClick={() => restore(redoPreparation(historyRef.current))}>Redo preparation</button>
      </div>
      <p className="preparation-help small" aria-live="polite">
        {frame.width} × {frame.height} pixels · rotation {rotationQuarterTurns * 90}° · straighten {straightenDegrees}°{preview && perspective ? ` · perspective corrected (known ratio ${perspective.aspect_ratio})` : ""}{!perspectiveDraft && crop ? ` · selected ${crop.width} × ${crop.height}` : " · using the full image"}.
        {Math.min(crop?.width ?? frame.width, crop?.height ?? frame.height) < 600 ? " Small image: fine walls and text may be difficult to read. Use a larger original if possible." : " Check that wall lines and dimension text are readable."}
      </p>
      <details>
        <summary>Compare with original</summary>
        <img src={source.url} alt="Original plan before orientation, perspective correction and crop" style={{ width: "100%", maxHeight: 450, objectFit: "contain" }} />
      </details>
      {!perspectiveDraft && <details>
        <summary>Set crop precisely</summary>
        <div className="row">
          {(["x", "y", "width", "height"] as const).map((field) => {
            const current = crop ?? { x: 0, y: 0, width: frame.width, height: frame.height };
            return <label key={field}>{field}<input type="number" value={current[field]} min={field === "x" || field === "y" ? 0 : 32}
              max={field === "x" || field === "width" ? frame.width : frame.height} disabled={disabled} style={{ width: 100 }}
              onChange={(e) => {
                if (!e.target.value) return;
                const next = { ...current, [field]: Number(e.target.value) };
                if (next.width < 32 || next.height < 32) return;
                const clipped = cropBetween(next, { x: next.x + next.width, y: next.y + next.height }, frame.width, frame.height);
                if (clipped && clipped.width >= 32 && clipped.height >= 32) commit(cropPreparation(preparation, clipped));
              }} /></label>;
          })}
        </div>
      </details>}
    </section>
  );
}
