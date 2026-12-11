import assert from "node:assert/strict";
import test from "node:test";
import {
  applyPerspective, beginPerspective, cancelPerspective, changePreparation, cropPreparation, originalPreparation,
  perspectiveFromDraft, preparationBlockReason, preparedImageFrame, preparedScaleReference,
  PreviewRequestGate, redoPreparation, straightenPreparation, turnPreparation, undoPreparation,
  type ImagePreparationState, type PerspectiveDraft, type PreparationHistory,
} from "../src/imagePreparation.ts";
import { preparePerspective, uploadPlan, uploadPlanForm } from "../src/api.ts";

const draft = (): PerspectiveDraft => ({
  corners: [{ x: 12, y: 8 }, { x: 180, y: 15 }, { x: 170, y: 140 }, { x: 8, y: 135 }],
  aspectRatio: "1.5", outputWidth: "1200",
});
const spec = perspectiveFromDraft(draft(), 200, 150);
const corrected = (): ImagePreparationState => applyPerspective(originalPreparation(), spec, { url: "blob:corrected", width: 1200, height: 800 });
const calibrated = (): ImagePreparationState => ({ ...corrected(), calibration: { points: [{ x: 130, y: 120 }, { x: 530, y: 120 }], distanceM: "4" } });

test("perspective requires an explicit known ratio and four ordered oriented-frame corners", () => {
  const started = beginPerspective({ ...originalPreparation(), crop: { x: 20, y: 20, width: 60, height: 70 } });
  assert.deepEqual(started.perspectiveDraft, { corners: [], aspectRatio: "", outputWidth: "1200" });
  assert.deepEqual(started.crop, { x: 20, y: 20, width: 60, height: 70 });
  assert.match(preparationBlockReason(started)!, /Apply perspective/);
  assert.throws(() => perspectiveFromDraft({ ...draft(), aspectRatio: "" }, 200, 150), /known/);
  assert.throws(() => perspectiveFromDraft({ ...draft(), corners: draft().corners.slice(0, 3) }, 200, 150), /four/);
  assert.throws(() => perspectiveFromDraft({ ...draft(), corners: [...draft().corners].reverse() }, 200, 150), /convex/);
  assert.throws(() => perspectiveFromDraft({ ...draft(), corners: [{ x: -1, y: 0 }, ...draft().corners.slice(1)] }, 200, 150), /inside/);
  const oriented = preparedImageFrame(150, 200, 1);
  assert.deepEqual(perspectiveFromDraft(draft(), oriented.width, oriented.height), spec);
  assert.equal(spec.aspect_ratio, 1.5);
  assert.notEqual(spec.aspect_ratio, Math.hypot(168, 7) / Math.hypot(-10, 125));
});

test("ratio and explicit output width respect both canonical dimension limits", () => {
  for (const aspectRatio of ["0", "-1", "NaN", "Infinity", " "]) {
    assert.throws(() => perspectiveFromDraft({ ...draft(), aspectRatio }, 200, 150));
  }
  for (const outputWidth of ["31", "6001", "32.5", "NaN", ""]) {
    assert.throws(() => perspectiveFromDraft({ ...draft(), outputWidth }, 200, 150));
  }
  for (const aspectRatio of ["0.1", "1000"]) {
    assert.throws(() => perspectiveFromDraft({ ...draft(), aspectRatio }, 200, 150), /height/);
  }
  assert.equal(perspectiveFromDraft({ ...draft(), aspectRatio: "1", outputWidth: "32" }, 200, 150).output_width_px, 32);
  assert.equal(perspectiveFromDraft({ ...draft(), aspectRatio: "1", outputWidth: "6000" }, 200, 150).output_width_px, 6000);
});

test("only a fresh finite positive rectified-frame reference unlocks analysis", () => {
  assert.match(preparationBlockReason(corrected())!, /reference points/);
  assert.deepEqual(preparedScaleReference(calibrated()), { points: [[130, 120], [530, 120]], distance_m: 4 });
  assert.equal(preparationBlockReason(calibrated()), null);
  const before = calibrated();
  for (const distanceM of ["", "0", "-1", "Infinity", "NaN", "5e-324"]) {
    assert.equal(preparedScaleReference({ ...before, calibration: { ...before.calibration!, distanceM } }), null);
  }
  for (const points of [[], [{ x: 1, y: 2 }], [{ x: 1, y: 2 }, { x: 1.5, y: 2 }], [{ x: -1, y: 2 }, { x: 30, y: 2 }], [{ x: 1, y: 2 }, { x: 1201, y: 2 }], [{ x: NaN, y: 2 }, { x: 10, y: 2 }]]) {
    assert.equal(preparedScaleReference({ ...before, calibration: { points, distanceM: "4" } }), null);
  }
  assert.equal(preparedScaleReference({ ...before, perspective: undefined }), null);
  assert.equal(preparedScaleReference({ ...before, rectifiedPreview: undefined }), null);
  assert.equal(preparedScaleReference({ ...before, calibration: { points: [{ x: 0, y: 0 }, { x: 1, y: 0 }], distanceM: "1" } })?.distance_m, 1);
});

test("orientation, perspective, reset and crop changes invalidate dependent measurements", () => {
  const before = calibrated();
  const snapshot = JSON.stringify(before);
  const crop = { x: 100, y: 100, width: 700, height: 500 };
  const cropped = cropPreparation(before, crop);
  assert.equal(cropped.calibration, undefined);
  assert.deepEqual(cropped.perspective, spec);
  assert.deepEqual(cropped.rectifiedPreview, before.rectifiedPreview);
  assert.equal(cropPreparation(cropped, { ...crop }), cropped);
  const recropped = { ...cropped, calibration: before.calibration };
  assert.equal(cropPreparation(recropped, null).calibration, undefined);
  for (const changed of [turnPreparation(before, 1), straightenPreparation(before, 2.5), originalPreparation(), applyPerspective(before, { ...spec, output_width_px: 900 }, { url: "blob:new", width: 900, height: 600 })]) {
    assert.equal(changed.crop, null);
    assert.equal(changed.calibration, undefined);
    assert.equal(preparedScaleReference(changed), null);
  }
  assert.equal(turnPreparation(before, 1).perspective, undefined);
  assert.equal(straightenPreparation(before, 2.5).rectifiedPreview, undefined);
  assert.equal(JSON.stringify(before), snapshot);
});

test("canceling re-correction restores the active crop, preview and calibration", () => {
  const prior = { ...calibrated(), crop: { x: 100, y: 100, width: 600, height: 500 } };
  const selecting = beginPerspective(prior);
  assert.deepEqual(selecting.perspectiveDraft, draft());
  assert.equal(preparedScaleReference(selecting), null);
  assert.deepEqual(cancelPerspective({ ...selecting, perspectiveDraft: { ...draft(), aspectRatio: "2" } }), prior);
  assert.deepEqual(preparedScaleReference(cancelPerspective(selecting)), preparedScaleReference(prior));
});

test("undo and redo restore the complete perspective, crop, preview and reference snapshot", () => {
  let history: PreparationHistory = { current: originalPreparation(), past: [], future: [] };
  const selecting = beginPerspective(history.current);
  history = changePreparation(history, selecting);
  history = changePreparation(history, corrected());
  const crop = { x: 40, y: 50, width: 1100, height: 700 };
  const cropped = cropPreparation(history.current, crop);
  history = changePreparation(history, cropped);
  const ready = { ...cropped, calibration: calibrated().calibration };
  history = changePreparation(history, ready);
  history = changePreparation(history, turnPreparation(history.current, 1));
  history = undoPreparation(history);
  assert.deepEqual(history.current, ready);
  assert.deepEqual(preparedScaleReference(history.current), preparedScaleReference(ready));
  history = undoPreparation(history);
  assert.deepEqual(history.current, cropped);
  assert.equal(history.current.calibration, undefined);
  history = undoPreparation(history);
  assert.deepEqual(history.current, corrected());
  history = redoPreparation(redoPreparation(history));
  assert.deepEqual(history.current, ready);
  assert.equal(history.current.rectifiedPreview?.url, "blob:corrected");
  const branch = changePreparation(history, originalPreparation());
  assert.deepEqual(branch.future, []);
  assert.deepEqual(history.current, ready);
});

test("canonical preview multipart preserves original bytes and never creates a job", async (t) => {
  const bytes = new Uint8Array([255, 216, 0, 25, 255, 217]);
  const file = new File([bytes], "original-photo.jpg", { type: "image/jpeg" });
  const pngBytes = new Uint8Array([137, 80, 78, 71]);
  const gate = new PreviewRequestGate(), request = gate.begin();
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    assert.equal(url, "/prepare-perspective");
    assert.equal(init.signal, request.signal);
    assert.equal(init.method, "POST");
    const form = init.body as FormData;
    assert.deepEqual(JSON.parse(String(form.get("perspective"))), spec);
    assert.equal(form.get("rotation_quarter_turns"), "3");
    assert.equal(form.get("straighten_degrees"), "-2.5");
    assert.equal(form.has("manual_scale"), false);
    assert.equal(form.has("prepared_scale_reference"), false);
    assert.equal(form.has("use_gemini"), false);
    assert.deepEqual(new Uint8Array(await (form.get("file") as File).arrayBuffer()), bytes);
    return new Response(pngBytes, { headers: { "Content-Type": "image/png" } });
  });
  const blob = await preparePerspective(file, 3, -2.5, spec, request.signal);
  assert.equal(blob.type, "image/png");
  assert.deepEqual(new Uint8Array(await blob.arrayBuffer()), pngBytes);
  assert.deepEqual(new Uint8Array(await file.arrayBuffer()), bytes);
});

test("perspective analysis sends paired rectified facts and omits inherited source manual scale", async (t) => {
  const file = new File([new Uint8Array([1, 2, 3, 4])], "untouched.webp", { type: "image/webp" });
  const crop = { x: 40, y: 50, width: 1000, height: 700 };
  const reference = preparedScaleReference(calibrated())!;
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    assert.equal(url, "/jobs");
    const form = init.body as FormData;
    assert.equal(form.has("manual_scale"), false);
    assert.deepEqual(JSON.parse(String(form.get("perspective"))), spec);
    assert.deepEqual(JSON.parse(String(form.get("prepared_scale_reference"))), reference);
    assert.equal(form.get("crop_x"), "40");
    assert.equal(form.get("crop_height"), "700");
    assert.equal(form.get("rotation_quarter_turns"), "1");
    assert.equal(form.get("straighten_degrees"), "2");
    assert.deepEqual(new Uint8Array(await (form.get("file") as File).arrayBuffer()), new Uint8Array([1, 2, 3, 4]));
    return new Response(JSON.stringify({ job_id: "perspective-test" }));
  });
  await uploadPlan(file, false, "0.01", crop, 1, 2, spec, reference);
  assert.throws(() => uploadPlanForm(file, false, "", null, 0, 0, spec), /fresh/);
  assert.throws(() => uploadPlanForm(file, false, "", null, 0, 0, null, reference), /fresh/);
  assert.equal(uploadPlanForm(file, false, "0.01").get("manual_scale"), "0.01");
});

test("stale preview responses cannot publish after edits, file replacement or a newer request", async () => {
  const gate = new PreviewRequestGate();
  let finishOld!: (value: string) => void;
  const oldResponse = new Promise<string>((resolve) => { finishOld = resolve; });
  const oldRequest = gate.begin();
  let visible = "current image";
  const oldPublication = oldResponse.then((value) => { if (oldRequest.isCurrent()) visible = value; });
  gate.invalidate(); // Same path used by orientation/corner/crop edits, history and file cleanup.
  assert.equal(oldRequest.signal.aborted, true);
  const newestRequest = gate.begin();
  if (newestRequest.isCurrent()) visible = "new corrected image";
  finishOld("stale corrected image"); // A transport may ignore cancellation.
  await oldPublication;
  assert.equal(visible, "new corrected image");
  const decodingRequest = gate.begin();
  assert.equal(newestRequest.isCurrent(), false);
  gate.invalidate(); // Also checked after browser image decoding, before commit.
  assert.equal(decodingRequest.isCurrent(), false);
});

test("a rejected preview keeps the full active preparation available for review and retry", async (t) => {
  const current = beginPerspective(calibrated());
  const snapshot = JSON.stringify(current);
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify({ detail: "perspective corners are ill-conditioned" }), { status: 400 }));
  await assert.rejects(preparePerspective(new File(["original"], "photo.png"), 0, 0, spec), /400.*ill-conditioned/);
  assert.equal(JSON.stringify(current), snapshot);
  assert.equal(current.perspectiveDraft?.aspectRatio, "1.5");
  assert.equal(preparationBlockReason(current) !== null, true);
});
