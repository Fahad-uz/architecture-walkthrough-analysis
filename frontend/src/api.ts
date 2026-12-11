import type { FloorPlanModel, JobRecord, QualityReport } from "./types";
import type { CropRect } from "./crop";
import type { PerspectiveSpec, PreparedScaleReference } from "./imagePreparation";

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status}: ${body.slice(0, 500)}`);
  }
  return (await response.json()) as T;
}

export function uploadPlanForm(file: File, useGemini: boolean, manualScale: string, crop?: CropRect | null, rotationQuarterTurns = 0, straightenDegrees = 0, perspective?: PerspectiveSpec | null, reference?: PreparedScaleReference | null): FormData {
  if (Boolean(perspective) !== Boolean(reference)) throw new Error("Perspective correction requires a fresh rectified-plan distance reference.");
  const form = new FormData();
  form.append("file", file);
  form.append("use_gemini", String(useGemini));
  if (!perspective && manualScale.trim()) form.append("manual_scale", manualScale.trim());
  if (perspective && reference) {
    form.append("perspective", JSON.stringify(perspective));
    form.append("prepared_scale_reference", JSON.stringify(reference));
  }
  if (rotationQuarterTurns) form.append("rotation_quarter_turns", String(rotationQuarterTurns));
  if (straightenDegrees) form.append("straighten_degrees", String(straightenDegrees));
  if (crop) {
    for (const field of ["x", "y", "width", "height"] as const) form.append(`crop_${field}`, String(crop[field]));
  }
  return form;
}

export async function uploadPlan(file: File, useGemini: boolean, manualScale: string, crop?: CropRect | null, rotationQuarterTurns = 0, straightenDegrees = 0, perspective?: PerspectiveSpec | null, reference?: PreparedScaleReference | null): Promise<JobRecord> {
  return json(await fetch("/jobs", { method: "POST", body: uploadPlanForm(file, useGemini, manualScale, crop, rotationQuarterTurns, straightenDegrees, perspective, reference) }));
}

/** Server-generated canonical preview; this endpoint never starts analysis. */
export async function preparePerspective(file: File, rotationQuarterTurns: number, straightenDegrees: number, perspective: PerspectiveSpec, signal?: AbortSignal): Promise<Blob> {
  const form = new FormData();
  form.append("file", file);
  if (rotationQuarterTurns) form.append("rotation_quarter_turns", String(rotationQuarterTurns));
  if (straightenDegrees) form.append("straighten_degrees", String(straightenDegrees));
  form.append("perspective", JSON.stringify(perspective));
  const response = await fetch("/prepare-perspective", { method: "POST", body: form, signal });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status}: ${body.slice(0, 500)}`);
  }
  return response.blob();
}

export async function getJob(jobId: string): Promise<JobRecord> {
  return json(await fetch(`/jobs/${jobId}`));
}

export async function getEditData(jobId: string): Promise<{ image_url: string; model: FloorPlanModel }> {
  return json(await fetch(`/jobs/${jobId}/edit-data`));
}

export async function saveCorrections(
  jobId: string,
  model: FloorPlanModel,
): Promise<QualityReport & { model: FloorPlanModel }> {
  return json(
    await fetch(`/jobs/${jobId}/corrections`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(model),
    }),
  );
}

export async function validateCorrections(jobId: string): Promise<QualityReport> {
  return json(await fetch(`/jobs/${jobId}/validate-corrections`, { method: "POST" }));
}

export async function generateModel(jobId: string, force: boolean, bakeMode: string): Promise<JobRecord> {
  const params = new URLSearchParams({ force: String(force), bake_mode: bakeMode });
  return json(await fetch(`/jobs/${jobId}/generate-model?${params}`, { method: "POST" }));
}

export function glbUrl(jobId: string): string {
  return `/jobs/${jobId}/artifacts/building.glb`;
}

/** Version query defeats both the browser HTTP cache and drei's per-URL
 *  loader cache when the server rewrites building.glb in place. */
export function versionedGlbUrl(jobId: string, version?: number): string {
  return `${glbUrl(jobId)}?v=${version ?? 0}`;
}
