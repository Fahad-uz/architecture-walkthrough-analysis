# PlanStride handover for Codex

Reviewed 14 December 2026, India. [Repository](https://github.com/Fahad-uz/architecture-walkthrough-analysis) · [Current checkpoint](https://github.com/Fahad-uz/architecture-walkthrough-analysis/blob/main/CHECKPOINT.md) · [Upgrade brief](https://github.com/Fahad-uz/architecture-walkthrough-analysis/blob/main/docs/upgrade-brief.md)

**Start with door and window recognition.** The app produces editable plans and playable 3D models. Most labelled openings are still missed, and some rooms remain disconnected. Treat all automatic reconstructions as drafts until reviewed. The user prioritizes correct walls and rooms over cosmetic improvements.

## Resume safely

1. Check the current five-hour Codex allowance. Recheck before each major task and after each commit. Below **20% remaining**, stop starting work, save files, push completed changes separately, preserve unfinished work locally, update CHECKPOINT.md, verify the remote and hand off. If the meter is unavailable, say so and checkpoint regularly without guessing.
2. On the original Mac the checkout is under `~/Documents/Codex/2026-09-06/ca/work/architecture-walkthrough-analysis`. Elsewhere, use the repository above. Inspect `git status -sb`, `git log -10 --oneline`, `git ls-remote --heads origin` and current CI. Read the last dated checkpoint first. Newer verified work takes priority over this snapshot. Preserve user edits and existing jobs.
3. At review, local and remote main agreed at `95f0256`, with only main on GitHub. Last application change was `8d27a88`. All three [GitHub checks](https://github.com/Fahad-uz/architecture-walkthrough-analysis/actions/runs/49060566236) passed. Two unrelated Finder files were untracked. This handover is a later documentation change.
4. Verify GitHub attribution as Fahad-uz. Run relevant checks before every push. Commit each completed logical change separately, push promptly and report its GitHub link. Preserve individual commits and use normal merges if integrating branches. Never squash or force-push. Keep the checkpoint current. Record any downloads with source, version, licence and purpose. Exclude secrets, private plans, local outputs and restricted assets.

## What has already changed

| Area | Implemented and worth preserving |
| --- | --- |
| Repository and runtime | Consolidated branches with history intact, renamed the app PlanStride, stabilized image processing and OCR, bounded optional Gemini calls, updated frontend and GLB dependencies and CI checks. |
| Upload and scale | Preview, crop, rotate, straighten, four-corner perspective correction, calibration from a known distance, source-coordinate mapping and preparation history. See docs/perspective-rectification.md. |
| Walls and rooms | Improved thin, outlined and colored walls, structural ink recovery, joins, scale parsing, room boundaries, courtyard holes and balcony ownership. Filters reduce false walls from cabinet fronts, stairs and dimension lines. |
| Review and editing | Clickable findings, gap endpoint markers, saved 3D review links, acknowledgements that expire after geometry edits, undo/redo and recoverable local drafts. Acknowledging a warning leaves quality checks in place. |
| Furnishing and rendering | Editable furniture placement and rotation, clearance and route warnings, room finishes, light tone and brightness, procedural fixtures, stair geometry, ceiling voids, textured Blender GLB export and preview. |
| Walkthrough | Safer spawn and camera orientation, collision checks, guided routes, reset and mobile controls. Full physical passage and reachability still need testing. |
| Evaluation | Reproducible AI-off development runner, source mapping, wall and room scoring, and one-to-one door/window scoring. See docs/baseline.md and docs/benchmark-sources.md. |

### Six commits after the earlier chat handoff at b0af923

| Commit | Result |
| --- | --- |
| 4dc5439 | Verified fresh original and rectified uploads, gap review, saving, exports and browser controls after the corner fix. |
| 619690f | Removed thin dimension extensions forming a false room on 6113 while protecting narrow rooms. |
| 1f8af07 | Stopped repeated speculative closures joining separate drawings. Floor IoU on 3692 rose from 0.6923 to 0.7539. Preserve the improvement on 12102 too. |
| 9171d0a | Added opening class, position and span scoring to tools/benchmark/evaluate_structure.py. |
| 8d27a88 | Added swing-arc and framed glazing evidence in src/architecture_walkthrough/vision/local_openings.py. Added five matched doors and 18 matched windows without changing measured wall, room or stair geometry. |
| 95f0256 | Recorded nine unmatched new predictions and the next diagnostic steps. |

## Verified starting numbers

The AI-off run completed 70 development drawings. Four annotation errors left 66 scorable. These are comparisons with unreviewed CubiCasa5K labels. The 30 reserved examples remain sealed. Do not count edited plans, forced exports or uncertain candidates as automatic successes.

| Metric | Result |
| --- | ---: |
| Wall footprint F1 | 0.420666 |
| Room instance F1 | 0.223502 |
| Room floor IoU | 0.370659 |
| Doors | 10 matches / 45 predictions / 690 labels. Precision 22.22%, recall 1.45% |
| Windows | 28 matches / 97 predictions / 641 labels. Precision 28.87%, recall 4.37% |

The latest recorded local suites had 1,148 Python passes, nine optional skips and two warnings, plus 106 frontend passes. This documentation review verified CI and report integrity without rerunning the suites.

The private original and synthetic rectified photo returned 22 walls / 8 regions and 23 walls / 9 regions respectively. Both retained eight treads and **zero confirmed doors or windows**. Only 5/8 and 7/9 regions overlapped the start's connected free space. Overlap does not prove walkability. The last live browser test used b0af923. Later recognition was checked offline. A synthetic distortion is insufficient evidence of real-camera accuracy.

## Next work in order

1. **Diagnose opening mistakes before changing thresholds.** Inspect the development source pixels, annotations and predicted intervals together. The new door on 7100 matched a window. Windows on 9902 (two) and 6113 matched doors. Predictions on 10149, 918 and the second window on 7949 failed centre tolerance despite strong overlap. The first on 7949 and the window on 971 missed both tests. Check annotation quality, scale, centreline offsets and symbol evidence. Also sample missed labels on architectural drawings, where just one of 251 doors matched. Distinguish missing host walls from wrong classes or offsets.
2. **Reproduce each failure in a small test**, then make one general improvement at a time in vision/local_openings.py, vision/wall_detection.py or geometry/wall_graph.py under src/architecture_walkthrough. Cover both wall directions, rotations, thin strokes, non-opening controls and small rooms. Never classify by gap width alone, hardcode a plan or use an invented redraw as geometry. Check competing stair-end snaps on 3692. Protect 6113, 3692, 12102, 7075 and the rectified kitchen.
3. **Measure before accepting changes.** Use protocol v2 with same-class, one-to-one matches, span IoU at least 0.50 and centre distance at most 0.5% of the original image diagonal. Compare per-style precision, recall, geometry, route availability and failures. Report regressions as well as gains. Keep the four annotation errors explicit. If heuristics stall, review docs/segmentation-model-review.md and verify licensing, speed and measured gains before adding a model.
4. **Run fresh end-to-end tests with the current backend.** Check whether port 8001 is serving older code. Use a fresh port if occupied. Keep Gemini off in server and upload settings. Use disposable jobs, never overwrite existing user work. Follow upload → prepare → analyze → edit → save → reload → export → browser walkthrough. Check both private variants and development examples 9045 and 4575 with confirmed openings. Test real passage through doors, wall collisions, inaccessible rooms, stair boundaries, furniture clearance, guided and manual controls, reset and touch. Check desktop pointer lock in a supported browser. Record export time, memory, device FPS and errors. Avoid overriding quality gates.
5. **Finish the broader brief.** Add diverse permitted real photographs and scans, verify calibration, room adjacency, correction effort, furniture, materials, shadows and lighting under draft and final export. Verify split independence by building and source family, review ground truth independently and freeze the protocol before opening the reserved evaluation set. Report failures and limitations honestly.

## Local evidence and checks

The ignored evidence directory is `outputs/resume-20261213.pftjaQ/`. Use `frames70/report.json`, `v2-frames-metrics/report.json`, `misses.json`, `v2-after-metrics/report.json`, the job ID files and browser reports. The run recorded parent 9171d0a with detector edits present. On 14 December all 90 recorded source hashes matched the reviewed checkout, and the baseline report, manifest and evaluator hashes matched the scoring report. Recheck before reuse. No need to repeat the old b0af923 run.

A fresh GitHub clone lacks ignored data. Use the project tests and permitted development inputs, document missing private evidence and never substitute reserved examples. See README.md for setup and docs/baseline.md for reproduction. Use unique output directories.

From the repository root with existing dependencies, run the applicable checks.

```sh
.venv/bin/python -m pytest -q tests/test_local_openings.py tests/test_wall_graph.py tests/test_benchmark_metrics.py
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m mypy src
.venv/bin/python -m pytest -q
git diff --check
(cd frontend && npm run audit:runtime && npm run typecheck && npm test && npm run build)
```

For local QA on the original Mac, build the frontend first, verify the Blender path and choose an unused port.

```sh
ARCH_WALK_GEMINI_ENABLED=false ARCH_WALK_BLENDER_PATH="$PWD/../tools/Blender.app/Contents/MacOS/Blender" \
  .venv/bin/python -m uvicorn architecture_walkthrough.ui:create_app --factory --host 127.0.0.1 --port 8002
```

At handoff, record commit IDs, files, evidence paths, tests, downloads, blockers, unfinished work and the exact next step in CHECKPOINT.md. Verify the remote hash and give the user the link.
