# Correct perspective on a floor-plan photo

In the upload page, set orientation first. Choose **Correct photo
perspective** and mark a rectangle's top-left, top-right, bottom-right and
bottom-left corners in that order. Enter the rectangle's known width divided
by height and apply the correction. The preview is a temporary image.

Crop the corrected image, choose **Set distance reference**, select both
endpoints of a known distance, and enter the distance in metres. After
analysis, review the wall overlay in the editor, save, generate 3D and enter
the walkthrough. Orientation, perspective and crop edits require a fresh
measurement. A photographed rectangle's side lengths vary with perspective,
so use independently known proportions, such as a sheet's dimensions.

## Core contract

`parse_perspective_spec` accepts exactly:

```json
{
  "corners": [[120, 80], [980, 105], [1060, 760], [70, 730]],
  "aspect_ratio": 1.4142135623730951,
  "output_width_px": 1200
}
```

Corners are TL/TR/BR/BL, clockwise in image coordinates, in the frame after
quarter-turns and straightening and before crop. Shapes, numeric types, bounds,
convexity, winding, degeneracy, normalized conditioning and projective poles
are validated. Target height rounds to the nearest integer, halves up. Actual
output dimensions are recorded. Defaults are 32 px minimum side, 6000 px maximum
width/height and 36 million pixels; callers can supply stricter limits.

`perspective_frame` composes source-to-oriented and oriented-to-rectified
homographies in double precision. `warp_perspective` samples the original raster
once using explicit pixel-edge/pixel-centre conversion. Inputs are preserved.
Metadata is detached JSON and matrices are read-only. Rectification metadata
alone does not claim a supported pipeline provenance version.

`validate_prepared_scale_reference` accepts exactly two rectified-frame points
and their known distance in metres. It returns measured pixels and pixels per
metre. Callers must invalidate the reference whenever preparation changes and
establish that the measurement belongs to the current image.

## Verification, 17 November 2026

119 new cases and existing preparation coverage passed: 220 tests. Full Ruff and
mypy across 88 source files passed. Independent probes verified interior
projective landmarks, safe poles outside the retained domain, image type/layout
handling and input preservation. Legacy helpers are byte-for-byte unchanged.

A controlled distortion of the existing private plan used an independently
constructed projective transform and known digital-page ratio. Rectification
returned the original 1072 × 1264 frame: normalized matrix round-trip error
2.6e-13, mean grayscale difference 1.60/255 after two interpolations. Edge
alignment F1 was 0.99983 at a preselected 2 px tolerance. This measures a known
synthetic image transform, not automatic reconstruction or real-photo accuracy.
Private local evidence: outputs/perspective-core-qa-2026-11-17/verification.json.
No new package, model, asset or dataset was downloaded.

## Projective provenance and evaluator

Commit 179ba1e adds `rectified_preparation_metadata(frame, roi, aw, ah)` and a
separate evaluator path for version3. The record includes source/rectified/
analysis dimensions, orientation, the validated rectangle facts, actual padded
ROI, exact per-axis resize composition and forward/inverse matrices. The ROI
must be nonempty and inside the rectified frame.

The evaluator reconstructs the canonical frame and rejects inconsistent facts,
ROIs, dimensions or matrices. It clips complete buffered wall footprints and
room polygons to the observed analysis raster before inverse projection, then
maps every vertex with homogeneous division and clips to source bounds. Holes
and multipart geometry are preserved. This avoids stretching wall thickness by
one misleading global projective scale. Legacy/v1/v2 evaluation is unchanged.

310 focused preparation/metric tests passed. The full Python suite passed:
992 tests, 9 optional skips, 2 existing dependency deprecations. Ruff and mypy
across 88 source files passed. Independent geometry and malformed-record probes
passed. Log: ../planstride-projective-tests-2026-11-17.log.

## Upload contract

`POST /prepare-perspective` accepts the uploaded image, perspective fields and
optional orientation. It returns the corrected PNG and its dimensions without
creating a job. `POST /jobs` accepts `perspective` and
`prepared_scale_reference` together. In that mode it rejects a
`manual_scale` field, including an empty value, and expects crop coordinates
and reference points in the rectified frame. The original uploaded bytes are
available from the project's original-image endpoint. The analysis worker
maps the reference through the actual padded crop and per-axis resize before
computing pixels per metre. The editor uses the analysis raster and the
worker's v3 record.
