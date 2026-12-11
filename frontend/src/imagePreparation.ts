import type { CropRect, ImagePoint } from "./crop";

export type PerspectiveSpec = { corners: [number, number][]; aspect_ratio: number; output_width_px: number };
export type PreparedScaleReference = { points: [[number, number], [number, number]]; distance_m: number };
export type PerspectiveDraft = { corners: ImagePoint[]; aspectRatio: string; outputWidth: string };
export type RectifiedPreview = { url: string; width: number; height: number };
export type ImagePreparationState = {
  crop: CropRect | null;
  rotationQuarterTurns: number;
  straightenDegrees: number;
  perspectiveDraft?: PerspectiveDraft;
  perspective?: PerspectiveSpec;
  rectifiedPreview?: RectifiedPreview;
  calibration?: { points: ImagePoint[]; distanceM: string };
};
export const originalPreparation = (): ImagePreparationState => ({ crop: null, rotationQuarterTurns: 0, straightenDegrees: 0 });

/** Changing orientation discards every fact measured in the previous frame. */
function orientationOnly(state: ImagePreparationState): ImagePreparationState {
  return { crop: null, rotationQuarterTurns: state.rotationQuarterTurns, straightenDegrees: state.straightenDegrees };
}

export function beginPerspective(state: ImagePreparationState): ImagePreparationState {
  return { ...state, perspectiveDraft: {
    corners: state.perspective?.corners.map(([x, y]) => ({ x, y })) ?? [],
    aspectRatio: state.perspective ? String(state.perspective.aspect_ratio) : "",
    outputWidth: String(state.perspective?.output_width_px ?? 1200),
  } };
}

export function cancelPerspective(state: ImagePreparationState): ImagePreparationState {
  const { perspectiveDraft: _draft, ...previous } = state;
  return previous;
}

export function cropPreparation(state: ImagePreparationState, crop: CropRect | null): ImagePreparationState {
  if (JSON.stringify(state.crop) === JSON.stringify(crop)) return state;
  const { calibration: _calibration, ...next } = state;
  return { ...next, crop };
}

/** The ratio is supplied by the user, never estimated from photographed sides. */
export function perspectiveFromDraft(draft: PerspectiveDraft, width: number, height: number): PerspectiveSpec {
  if (draft.corners.length !== 4) throw new Error("Select all four corners in order: top-left, top-right, bottom-right, bottom-left.");
  if (!draft.aspectRatio.trim()) throw new Error("Enter the known rectangle width ÷ height ratio. A photo cannot establish its true ratio.");
  const ratio = Number(draft.aspectRatio), outputWidth = Number(draft.outputWidth);
  if (!Number.isFinite(ratio) || ratio <= 0) throw new Error("The known width ÷ height ratio must be a positive number.");
  if (!Number.isInteger(outputWidth) || outputWidth < 32 || outputWidth > 6000) throw new Error("Output width must be a whole number between 32 and 6000 pixels.");
  const outputHeight = Math.floor(outputWidth / ratio + 0.5);
  if (outputHeight < 32 || outputHeight > 6000) throw new Error("This ratio and output width must produce a height between 32 and 6000 pixels.");
  const corners = draft.corners.map(({ x, y }): [number, number] => {
    if (![x, y].every(Number.isFinite) || x < 0 || y < 0 || x > width || y > height) throw new Error("Every corner must be inside the oriented image.");
    return [x, y];
  });
  for (let i = 0; i < 4; i++) {
    const a = corners[i], b = corners[(i + 1) % 4], c = corners[(i + 2) % 4];
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 1 ||
      (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 0) {
      throw new Error("Corners must form a convex rectangle outline in top-left, top-right, bottom-right, bottom-left order.");
    }
  }
  return { corners, aspect_ratio: ratio, output_width_px: outputWidth };
}

export function applyPerspective(state: ImagePreparationState, spec: PerspectiveSpec, preview: RectifiedPreview): ImagePreparationState {
  return { ...orientationOnly(state), perspective: spec, rectifiedPreview: preview };
}

export function preparedScaleReference(state: ImagePreparationState): PreparedScaleReference | null {
  const preview = state.rectifiedPreview, calibration = state.calibration;
  if (state.perspectiveDraft || !state.perspective || !preview || !calibration || calibration.points.length !== 2) return null;
  const distance = Number(calibration.distanceM);
  if (!Number.isFinite(distance) || distance <= 0) return null;
  const [a, b] = calibration.points;
  if ([a, b].some(({ x, y }) => !Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x > preview.width || y > preview.height)) return null;
  const pixels = Math.hypot(a.x - b.x, a.y - b.y);
  if (pixels < 1 || !Number.isFinite(pixels / distance)) return null;
  return { points: [[a.x, a.y], [b.x, b.y]], distance_m: distance };
}

export function preparationBlockReason(state: ImagePreparationState): string | null {
  if (state.perspectiveDraft) return "Apply perspective correction or cancel it before analyzing.";
  if (state.perspective && !preparedScaleReference(state)) return "After the final crop, select two reference points on the rectified plan and enter their known distance in metres.";
  return null;
}

export type PreparationHistory = { current: ImagePreparationState; past: ImagePreparationState[]; future: ImagePreparationState[] };
export function changePreparation(history: PreparationHistory, next: ImagePreparationState): PreparationHistory {
  if (JSON.stringify(next) === JSON.stringify(history.current)) return history;
  return { current: next, past: [...history.past.slice(-29), history.current], future: [] };
}
export function undoPreparation(history: PreparationHistory): PreparationHistory {
  if (!history.past.length) return history;
  return { current: history.past[history.past.length - 1], past: history.past.slice(0, -1), future: [history.current, ...history.future] };
}
export function redoPreparation(history: PreparationHistory): PreparationHistory {
  if (!history.future.length) return history;
  return { current: history.future[0], past: [...history.past, history.current], future: history.future.slice(1) };
}

/** Both cancellation and a generation check protect against responses racing edits. */
export class PreviewRequestGate {
  private generation = 0;
  private controller: AbortController | null = null;
  invalidate() { this.generation++; this.controller?.abort(); this.controller = null; }
  begin() {
    this.invalidate();
    const generation = this.generation, controller = new AbortController();
    this.controller = controller;
    return { signal: controller.signal, isCurrent: () => generation === this.generation && !controller.signal.aborted };
  }
}

function validateStraightening(angle: number) {
  if (!Number.isFinite(angle) || Math.abs(angle) > 15) throw new Error("Straightening must be between −15° and 15°.");
}

/** Continuous pixel-edge coordinates, matching the server's clockwise turns. */
export function preparedImageFrame(width: number, height: number, turns: number, angle = 0) {
  if (!Number.isInteger(turns) || turns < 0 || turns > 3) throw new Error("Invalid image rotation");
  validateStraightening(angle);
  const matrices = [
    [1, 0, 0, 1, 0, 0],
    [0, 1, -1, 0, height, 0],
    [-1, 0, 0, -1, width, height],
    [0, -1, 1, 0, 0, width],
  ];
  const quarterWidth = turns % 2 ? height : width;
  const quarterHeight = turns % 2 ? width : height;
  let outputWidth = quarterWidth, outputHeight = quarterHeight, matrix = matrices[turns];
  if (angle !== 0) {
    const radians = angle * Math.PI / 180, cosine = Math.cos(radians), sine = Math.sin(radians);
    outputWidth = Math.ceil(Math.abs(quarterWidth * cosine) + Math.abs(quarterHeight * sine) - 1e-9);
    outputHeight = Math.ceil(Math.abs(quarterWidth * sine) + Math.abs(quarterHeight * cosine) - 1e-9);
    const tx = outputWidth / 2 - cosine * quarterWidth / 2 + sine * quarterHeight / 2;
    const ty = outputHeight / 2 - sine * quarterWidth / 2 - cosine * quarterHeight / 2;
    const [a, b, c, d, e, f] = matrix;
    matrix = [cosine * a - sine * b, sine * a + cosine * b,
      cosine * c - sine * d, sine * c + cosine * d,
      cosine * e - sine * f + tx, sine * e + cosine * f + ty];
  }
  return { width: outputWidth, height: outputHeight, matrix, svgTransform: `matrix(${matrix.join(" ")})` };
}

/** A turn clears the old crop; undo restores both its crop and orientation. */
export function turnPreparation(state: ImagePreparationState, direction: -1 | 1): ImagePreparationState {
  return { ...orientationOnly(state), rotationQuarterTurns: (state.rotationQuarterTurns + direction + 4) % 4 };
}

export function straightenPreparation(state: ImagePreparationState, angle: number): ImagePreparationState {
  validateStraightening(angle);
  if (angle === state.straightenDegrees) return state;
  return { ...orientationOnly(state), straightenDegrees: angle };
}
