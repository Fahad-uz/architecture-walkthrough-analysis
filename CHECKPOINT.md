# PlanStride checkpoint

Updated 30 December 2026 (Asia/Kolkata). Read the last dated section first.
Branch consolidation is complete.
The full PlanStride upgrade is NOT complete.

## Resume and publication rules

Read this file and docs/upgrade-brief.md, inspect git status and remote refs,
then resume the next unfinished step. Do not repeat completed work unnecessarily.
Check five-hour usage before major tasks and after commits. Below 20% remaining,
start no new work. Save and push all project work, update this file with exact
next steps for another Codex session, verify the remote, and stop. Mark any
untested work clearly and keep it out of the stable build. Never guess unavailable
usage. Keep checkpoints throughout the work.
Commit and push each completed logical change separately as Fahad-uz; report its
link. Merge tested milestones into main with normal merges, never squash.
No secrets, private plans or restricted dataset assets in Git.

## Published work

Repository: https://github.com/Fahad-uz/architecture-walkthrough-analysis
Working branch: main. Only main remains locally and on GitHub.
Prepared from commit d348da4 (use git log for the full commit and this checkpoint commit).
The commit containing this checkpoint can be found with git log -1.
PR #12 merged at1c7106d17c96c4ccc3d6800750f1624b1205996b, preserving six commits:
branding, image preview/crop/reset/history, editor undo/redo and recoverable local
drafts, dataset acquisition, automatic baseline runner and initial brief.
All three GitHub checks passed. Browser crop/undo/draft recovery was verified.
PR #13 merged normally at bd56cdf59717df56966570a14cea4498ddf6054b:
https://github.com/Fahad-uz/architecture-walkthrough-analysis/pull/13
All five individual feature/checkpoint commits are preserved.
Local master history merged at b3f51445da26654ee809d75e95f19c99d6b3997b.
Its original snapshot is identical to upstream 4168810, already in main;
the merge preserved the original import commit without changing project files.
All 17 local/remote branch references were verified as ancestors of main.
At the user's request, 11 remote branches and four local branches were deleted
after checking their history; only main remains. Detailed inventory and checks:
docs/branch-consolidation.md.
Metric commit:31afb2adc0cede3c31546f9c5de558f8589a4958.
Use git log for subsequent feature/checkpoint commit hashes and merge status.
GitHub CLI is now authenticated as Fahad-uz. Local commit identity and GitHub
attribution were verified. Commits and both normal merges are pushed.

## Completed and merged milestones

- Structural evaluation:70 development analyses,67 completed/3 failed;
 66 scorable,4 explicit evaluation errors. Wall footprint IoU0.247, room-floor
 IoU0.321; these are upstream-label agreement, not independently reviewed accuracy.
 Eight metric tests pass; source alignment checked on one example per style.
- Actionable 2D warnings:focus/highlight, correction guidance, acknowledgements,
 geometry-change invalidation, generation session guard.29 frontend tests,
 typecheck/build passed. Browser acknowledgement survived saving and refreshing,
 quality remained review_required39%. Full details:docs/warning-progress.md.
- Colored-wall recovery:conservative connected-band evidence, no hue/image hacks.
 79 focused tests+lint pass. Seven of70 raw masks changed. Twelve development
 pipeline cases show wall F1 .2827→.2995, no scored wall regression; roomF1 unchanged.
 Native crash colorful/10706 and annotation error8488 remain. Detailed evidence
 and limits:docs/colored-wall-progress.md. No new dependencies or models.
- Full current check logs:../planstride-current-tests.log,
 ../planstride-current-frontend.log, ../planstride-current-build.log.
 These record 447 Python passes/9 integration skips, 29 frontend passes,
 lint/type checks and the production build. All three PR #13 checks passed.
- Fresh main checks on 11 October: Python and frontend passed; the GLB audit
 found the newly published Sharp advisory GHSA-wq5f-xc86-pv6w.
 Commit 610602b upgrades both the direct dependency and override to Sharp 0.35.5.
 Local runtime audit reports zero vulnerabilities, SVG/PNG/WebP conversion passes,
 and furnished GLB optimization preserves all active nodes, geometry bounds and
 35,846 nondegenerate triangles. Twelve zero-area triangles are removed by Draco.
 All three GitHub checks passed on 610602b:
 https://github.com/Fahad-uz/architecture-walkthrough-analysis/actions/runs/38137172904

## Data and reproducible outputs

100 CubiCasa5K v1.0 examples:70 development,30 untouched quarantine.
39,876,235 downloaded file bytes; source/license/SHA256 inventory:
outputs/benchmark-data/cubicasa5k/manifest.json (acquisition_complete:true).
Local noncommercial evaluation only, CC BY-NC4.0; no redistribution.
No exact/hash-near duplicates found, but building/source-family independence and
independent annotation review remain UNVERIFIED. Quarantine is not final eval.
FloorPlanCAD downloads deferred because drawing rights are unclear.
Additional installed packages this session: Sharp 0.35.5, its macOS ARM64 native
binding 0.35.5 and libvips bundle 1.3.4. Sources, licenses and installed sizes are
listed in docs/branch-consolidation.md. No new plans, models or asset packs.

- Baseline:outputs/benchmark-development-baseline/report.json (complete70).
- Metrics:outputs/benchmark-development-metrics-v3/report.json (complete70).
- Candidate subset reports:outputs/colored-wall-pipeline-candidate/report.json
 and outputs/colored-wall-pipeline-candidate-metrics/report.json.
- Private original:outputs/a731b8ed69234c5d84ba219e52fca930/source.jpeg.
- Reviewed reference is never automatic-accuracy evidence.
- Browser test job:6e00fb89eafc435087f4b43c65296840, separate from reference.
- Runtime:http://127.0.0.1:8001; restart if health endpoint is unavailable.
 Use .venv Python, AI disabled; Blender at ../tools/Blender.app/Contents/MacOS/Blender.
 Browser source/recovery screenshot:../../outputs/PlanStride-editor-recovery.png.

## API key check, 12 October 2026

Checked main at 4762f72f19da9e723f25c6b202e799c15348530f against the freshly
fetched GitHub main. Gitleaks 8.30.1 scanned 225 tracked files and all 128
reachable commits, including merge-parent diffs. Both scans found zero secrets.
Default scanner rules were used; repository ignore files and inline allow
comments were not allowed to suppress findings. No secret values were printed
or saved in the summary.

The tracked .env.example contains an empty GEMINI_API_KEY setting. No local
.env file was present. This checks repository content, not credentials held in
GitHub settings or elsewhere on the Mac.

Local summary: outputs/secret-check-2026-10-12/summary.json (ignored by Git).
Additional download: Gitleaks 8.30.1 for macOS ARM64, MIT license,
7,897,593 compressed bytes, used for this local secret check:
https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_darwin_arm64.tar.gz
The archive was verified against the release's SHA256 digest. It is stored at
../tools/gitleaks-8.30.1; its source, size and checksum inventory is recorded in
../gitleaks-download-inventory-2026-10-12.json. No runtime dependencies changed.

## Saved progress, 14 October 2026

- Full70 candidate comparison completed before any Python edits:67 analyses
  completed,3 native crashes;66 scored and4 annotation/geometry errors.
  Wall polygon F1 .374279→.380963, IoU .247304→.251971; six scored plans improve,
  no scored wall F1 regression. Room instance F1 unchanged .203121. This is
  development agreement with unreviewed labels, not final verified accuracy.
  Full details:docs/colored-wall-progress.md. Existing baseline untouched.
- New immutable local reports:
  outputs/benchmark-development-candidate-2026-10-14/report.json and
  outputs/benchmark-development-candidate-metrics-2026-10-14/report.json.
- Native crash isolated to OpenCV4.14.0 macOS ARM KleidiCV resize, in RapidOCR
  detector preprocessing. Minimal reproduction without OCR/ONNX:
  cv2.resize(np.zeros((1026,1580,3),np.uint8),(1568,1024)).
  Stack:kleidicv::neon::kleidicv_resize_generic_stripe_u8<2,3>.
  Disabling optimizations/threads did not help; INTER_LINEAR_EXACT did.
- Isolated OpenCV4.13.0.92 passes the minimal resize and all three previously
  crashing plans:colorful/10706,high_quality/10635,high_quality/13719.
  These were bounded diagnostic probes, not a full candidate evaluation.
  On resume, shared .venv and both dependency manifests were updated to the
  verified OpenCV4.13.0.92. Fix pushed at 4e343b31be2ec990a7bb62654670ffaaeae55a77.
- Crash/probe logs, results and extracted isolated wheel:
  outputs/native-crash-diagnosis/ (ignored).
- Additional download:opencv-python4.13.0.92 macOS13 ARM64 wheel, Apache2.0,
  46,247,052 bytes. Purpose:isolated verification of native resize-crash fix.
  Source:https://files.pythonhosted.org/packages/fc/6f/5a28fef4c4a382be06afe3938c64cc168223016fa520c5abaf37e8862aa5/opencv_python-4.13.0.92-cp37-abi3-macosx_13_0_arm64.whl
  SHA256:caf60c071ec391ba51ed00a4a920f996d0b64e3e46068aac1f646b5de0326a19.
  Verified download inventory:outputs/native-crash-diagnosis/opencv413/inventory.json.

## Crop validation completed

API crop parsing, direct ROI validation and orientation-aware upload dimensions
are complete. Invalid/partial/malformed/out-of-bounds crops fail clearly before
analysis. Original upload bytes and valid padding behavior are preserved.
All8 EXIF orientations across JPEG/PNG/WebP decode consistently; only upload
validation needed an axis swap for orientations5–8. No decoder replacement.
175 focused tests passed, affected-file Ruff and mypy passed, diff check passed.
Files:api/app.py,vision/plan_roi.py,security/file_validation.py,
tests/test_crop_validation.py. These form one focused bug-fix commit.
No new download. Unrelated .DS_Store files remain untracked.

## Completed rotation milestone, 14 October 2026

Quarter-turn preparation is implemented across frontend,API,pipeline and metric
mapping. Rotate left/right, clear crop, reset original, original comparison and
shared undo/redo preserve the original File. Rotation clears the old crop; undo
restores the prior crop and orientation. Multipart rotation_quarter_turns is
integer0..3 clockwise; crop coordinates use the prepared frame. Default0 keeps
legacy uploads working. Backend rotates before ROI without interpolation;
manual metres-per-pixel survives quarter-turns. Metadata image_preparation v1
records EXIF-oriented source/prepared/analysis dimensions and forward/inverse
3x3 matrices in continuous pixel-edge coordinates. Actual padded ROI and exact
per-axis resize are composed. Correction saves retain server-owned provenance
and PlanROI. /original-image serves exact uploaded bytes; /source-image remains
the analysis ROI. Evaluator now consumes nested metadata and retains legacy
fallback. It transforms whole wall footprints including thickness.

Validation:608Python tests passed,9optional integration skips,2deprecation
warnings; full log ../planstride-rotation-tests.log. The final51rotation/evaluator
tests also passed after the final integration fixture was saved. Ruff passed,
mypy passed83source files. Frontend32tests,typecheck and productionbuild passed.
A corrected asymmetric rotated fixture produces identical analysis pixels and
walls/openings/rooms/balconies/scale. No runtime dependency/model/asset downloads.

Runtime restarted with the project venv and AI disabled; server PID6141 saved in
../walkthrough-server.pid, log ../walkthrough-server.log. Health returnedok.
Fresh real-development-plan API smoke test uploaded a counterclockwise variant
of high_quality/932 with corrective clockwise quarter-turn and manual scale.
Job1790674bc15b457c982b3637f1bfe4f8 completed needs_review,39walls/7rooms/0doors/
2windows; original-image bytes matched exactly. This tests workflow/mapping,
not accuracy. Details:outputs/rotation-browser-smoke.json.
Editor:http://127.0.0.1:8001/#/jobs/1790674bc15b457c982b3637f1bfe4f8/edit

Browser visual QA is INCOMPLETE:initial tab opened before the server was ready
and showed connectionrefused. Subsequent binding was blocked on its data:error
page. No security bypass was attempted; a new ordinary localhost tab should be
opened on resume. Do not claim browser rotate/crop/undo or freshGLBwalkthrough
verification from the API smoke test.

## Completed on 15 October 2026

- Browser quarter-turn/crop/undo/redo/reset/original comparison and correction
  saving verified on the original privateplan. All GitHub CI checks passed on
  a6628fd. No repetition of the completed70-image analyses/metrics.
- Found and fixed ignored low-score export override in EditorPage.generate:
  b6abc77. Fresh Blender export, preview loading, walkthrough and guided/manual
  controls verified through the browser. Quality39% still requires review;
  forced export is not automatic-accuracy evidence.
- Fine straightening feature pushed at1b61df4:finite±15°clockwise, expandedwhite
  canvas, exact edge/index warp mapping, crop/quarterturn/angle history, preserved
  original and manualscale, version2 provenance/evaluator support. Zeroangle
  retains version1 and original lossless path. Browser invalid16°,+/−2.5°,crop
  undo/redo and save/provenance tests passed. A deliberatelytilted privateplan
  returned upright after correction;22walls/7rooms,not accuracy certification.
-700Python passes/9optional skips,34frontend passes,Ruff,mypy83files,typecheck,
  productionbuild pass. Logs:../planstride-straightening-tests.log and
  ../planstride-straightening-frontend.log. Independent coordinate review passed.
- Current server PID2521; ../walkthrough-server.pid/log. Healthok. AI disabled.
  Current browser/editor job:f7c01bb7af734d088de0b63c792ce565.
  http://127.0.0.1:8001/#/jobs/f7c01bb7af734d088de0b63c792ce565/edit
- Detailed supported-input/mapping/browser evidence:docs/image-preparation.md.
  Private artifacts:outputs/straightening-qa-2026-10-15/browser-verification.json.
  Screenshots are in parentworkspace outputs,not Git. No new downloads.

## Additional completed work on 15 October

- f293a9f:setup_cubicasa.py reports the unavailable inference provider before
  optional imports/downloads.10targeted tests+lint pass. f93fdd6 records primary
  model references/terms/runtime/availability in docs/segmentation-model-review.md.
  No pretrained model or new package was downloaded/adopted.
- d507bc6:skewed repeated-detail ink evidence and separate regular subsequences
  reduce false structural walls. d348da4 records the full development comparison
  in docs/repetitive-detail-progress.md.70analyses completed/0failures;66scored,
 4same annotation errors. MeanwallF1 .403484→.404386,roomF1 .216164→.217387.
 Onlyarchitectural/5016's scoredwallF1 changed;walls40→30,rooms36→13 against2
 annotatedrooms. Slightwallrecallloss remains recorded;sauna/dimension falsewalls
 persist. This is unreviewed-label agreement,not certifiedaccuracy.
- Full latest completed suite:706Pythonpasses/9optional skips,Ruff+mypy83pass.
  Log:../planstride-repetitive-detail-tests.log. No need to repeat the completed
  analysis/metric runs. Reports:
  outputs/benchmark-repetitive-detail-development-2026-10-15/report.json
  outputs/benchmark-repetitive-detail-metrics-2026-10-15/report.json
  outputs/benchmark-repetitive-detail-metrics-2026-10-15/paired-comparison.json.
- No downloads beyond previously recorded inventory. The browser-tested
  straightening/export/walkthrough evidence is in docs/image-preparation.md.

## Furniture milestone completed on 22 October

- 4d9c2c9 fixes detailed-asset duplication after furniture moves or deletion.
  Rendering and route planning share one resolver. Browser collisions honor the
  same persistent links. Unique legacy mirrors link on load while retaining
  effective height, asset metadata and unknown provenance. CI passed.
- 101aae5 adds furniture selection, add, drag, rotation, resizing, deletion,
  height reset, source labels and wall/door overlap hints. Undo/redo, drafts,
  saving and regeneration retain arrangements. Both commits are pushed to main.
- Full Python suite: 718 passed, 9 optional skips, followed by final additional
  mirror coverage: 38 focused passes and 2 optional integration cases deselected.
  Frontend: 43 tests, typecheck and build pass. Ruff and mypy across 84 files pass.
  Log: ../planstride-furniture-tests-2026-10-22.log.
- Browser job 4536f1c93118459ea18a624265bbadcf verified editing, height reset,
  drag, deletion/undo, drag undo/redo, save, refresh, fresh Blender export,
  preview and walkthrough controls. Saved furniture reaches Blender unchanged;
  layout and scale remain unchanged. Evidence:
  outputs/furniture-qa-2026-10-22/verification.json.
  Guide: docs/furniture-editing.md.
- Automatic quality remains about 40%, review_required. Living/kitchen floors
  and openings are incomplete. This verifies workflow, not structural accuracy.
  No new downloads. .DS_Store files remain untracked.

## Lighting milestone completed on 22 October

- 6d89ca2 persists validated lighting settings through production Blender and
  offline rendering. Shared Kelvin/power math preserves defaults. Power is
  applied after export calibration clamps in all modes.
- 9819644 adds warm/neutral/cool tones, 25–200% brightness, reset, undo/drafts
  and shared lighting in preview/walkthrough. Legacy custom values are retained.
  Both commits are pushed. Guide: docs/lighting-editing.md (b3cb4df).
- Full Python suite: 784 passed, 9 optional skips. Ruff and mypy across 85 files
  pass. Frontend: 49 tests, typecheck and production build pass. Browser tone,
  brightness, undo/redo, reset/undo, save, reload, fresh export and both 3D views
  were verified. Full log: ../planstride-lighting-tests-2026-10-22.log.
- Same real-plan job: layout and furniture unchanged; all 16 exported light
  intensities doubled and became warmer. glTF meshes/accessors were identical.
  Evidence: outputs/lighting-qa-2026-10-22/verification.json.
  A full final bake was not repeated; all mode-specific power paths are tested.
- Server PID 4777 runs the latest backend at 127.0.0.1:8001 with AI disabled.
  No downloads. Review-required structural limitations remain.

## Exact next steps (current: 17 November 2026)

1. Check quota and actual git/remote state. All completed work below is pushed;
   do not restore the old October WIP archive over current main.
2. Integrate the completed perspective core/provenance into a strict upload and
   worker flow, with a known rectangle ratio and freshly validated prepared-
   frame measurement. Reject inherited source manual_scale for perspective.
3. Add the complete four-corner preview/calibration UX and preparation history
   invalidation, then verify upload → correction → export → walkthrough. Current
   product upload has NO perspective control yet; core/evaluator readiness does
   not equal photo reconstruction accuracy.
4. Full route/door-approach checks, structural accuracy and broader independently
   reviewed evaluation remain. The 30 quarantine plans remain untouched. Do not
   repeat completed 70-plan analyses or count corrected models as automatic wins.

## Previous pause status (15 October)

Paused because the user explicitly said "save everything and pause",not because
of quota.35% of the five-hour allowance remained at this pause check. All agents
and their helper stopped; all bounded benchmarks finished. Files are saved.
Completed fixes and reports are pushed to main;root verifies the accompanying
checkpoint push before reply. The seven unfinished furniture files remain local.
A redundant local WIP archive+tracked diff is saved under
outputs/checkpoints/2026-10-15-furniture-wip/ (ignored,not pushed).
Keep .DS_Store and frontend/.DS_Store untracked. ServerPID2521 remains running
with the last restarted image-preparation backend and current builtfrontend;
it has NOT loaded the latest wall/furniture source edits. Current userbrowser
is the saved editor jobf7c01bb7af734d088de0b63c792ce565. No additional downloads.
The full PlanStride upgrade remains incomplete. Resume only on userrequest.

## Active continuation, 24 October 2026

Furniture and lighting remain published and verified. Source-warning position
fix 4a62728 is pushed; CI passed. Interval-anchored openings focus canonical host
endpoints rather than potentially stale cached centres, including diagonal hosts.
Missing referenced IDs are retained for complete 3D resolution.

3D warning feature fc7dc8c is pushed: verified object/floor markers, camera
focus, reset/clear, source backlink and dirty/save/model gating. Missing, stale,
ambiguous, unsupported and source-image-only locations are explicit. Preview
refresh retains the previous plan/GLB pair during writes or version changes and
rechecks status after loading a plan. This bounds concurrent-read races; artifact
URLs remain mutable rather than immutable snapshots.

Published frontend coverage: 77 tests (including 13 3D, 8 asynchronous preview,
3 new source-warning and 4 room-finish cases), typecheck and build pass. Browser verified located
wall focus/marker/framing, reset, clear, source backlink, dirty blocking with
undo, whole-plan finding and obsolete URL. No console warnings/errors.
Guide: docs/warning-3d-review.md. Local workflow evidence:
outputs/warning-3d-qa-2026-10-24/verification.json.
Screenshot: ../../outputs/PlanStride-warning-3D-2026-10-24.png.

Room finishes are published at f4571c0 (backend) and c091c93 (editor). Nullable
room floor/wall preset fields survive actual corrections and face matching.
Both exporters partition existing surface triangles: explicit slab/fallback
coverage, shared/opposite/partial walls, openings and original unpainted faces
are preserved. Conflicting regions retain original finish with a warning.
Preview uses scalar colors; Blender retains existing textures and metre UVs.
No new downloads. Guide: docs/room-finishes.md.

Full backend suite: 809 passed, 9 optional skips, 2 existing deprecations.
Ruff and mypy across 87 source files pass. Frontend: 77 tests, typecheck and
production build pass. Full log: ../planstride-room-finishes-tests-2026-10-24.log.
Independent 70 randomized partitions retained area/volume/winding/manifoldness.
Real Blender synthetic two-room comparison retained bounds/area/volume within
float precision while changing materials; no full final bake repeated.

Browser real-plan QA verified two room choices, undo/redo, automatic reset/undo,
save, reload and fresh none-mode Blender export, preview/walkthrough rendering,
guided tour start and reset. Geometry, furniture, openings and scale unchanged;
export input retained exact room choices. Evidence:
outputs/room-finishes-qa-2026-10-24/{browser-verification,blender-verification}.json.
Screenshot: ../../outputs/PlanStride-room-finishes-2026-10-24.png.
Automatic structural quality remains review_required about 40%; material edits
are not accuracy evidence. User's original active project is untouched.

Server PID 3930 runs the new material backend at http://127.0.0.1:8001 with AI
disabled. Separate QA job: 4536f1c93118459ea18a624265bbadcf; latest generated GLB
version 1792782368034, Blender no-bake. Browser test preview remains available.

## Paused work, 24 October 2026

The user explicitly requested "save everything and pause". Both active agents
were interrupted, and no new development or feature testing was started after
that request. All edited files are saved. Pause allowance: 16% of the five-hour
window remains; this is a user-requested pause, not a quota pause.

Branch: main. Latest published code c091c9382a9198c750b54770ce0a8bf657698fab;
latest published documentation before this checkpoint:
7affa765aed0a2c3505823c12758ddc80423ad6c. GitHub CI passed on 7affa76 (including
all published features). c091c93's earlier run was superseded/cancelled, not a
failure. This checkpoint is committed separately; use git log -1 for its hash.
All completed commits are pushed. The unfinished floor-hole work remains local
and has not been committed/pushed as a completed feature.

### Exact unfinished files

- src/architecture_walkthrough/scene/floor_builder.py
- src/architecture_walkthrough/scene/simple_glb.py
- tests/test_floor_holes.py (new, untracked)

They preserve interior rings in the room-floor union and use a hole-only
triangulation/partition path; ordinary no-hole floors, explicit slabs and the
existing fallback policy remain unchanged. Before the last guard edit, full
suite: 821 passed, 9 optional skips, 2 existing deprecations. Ruff and mypy pass.
Log: ../planstride-courtyard-tests-2026-10-24.log.

Independent review then found Shapely-valid point-touching rings can produce
non-manifold extruded solids. The final guard and two regression cases are now
saved: reject hole/exterior and hole/hole boundary contact explicitly, without
shifting boundaries or filling voids. THESE FINAL EDITS ARE UNTESTED. Do not
publish this unit until the focused checks pass and review confirms the guard.

Actual pre-guard rotated courtyard GLB verification: top area about 76 m²
instead of the old exterior-only 80 m², retaining the 4 m² courtyard within
export float precision. Local evidence:
outputs/courtyard-qa-2026-10-24/verification.json and courtyard.glb. This is a
synthetic renderer contract check, not automatic recognition evidence.

A second task was assigned but interrupted before any files were created:
warn when edited furniture intersects the EXISTING SAVED guided-tour path.
Proposed pure helper: savedRouteWarnings.ts plus tests and a small EditorPage
integration. Use CAPSULE_RADIUS, exact segment-to-rotated-rectangle distance,
ignore walkable floor coverings, break adjacency at malformed waypoints, and
compare against the saved model (not an invented/new route). Show one explicit
review hint. This must not claim all-room connectivity or door-swing checking.
No route-warning implementation is saved yet; begin this only after publishing
the floor-hole fix, if still desired within the broader brief.

### Saved state and resume order

1. Check usage, git status and this checkpoint; preserve both .DS_Store files.
2. Run tests/test_floor_holes.py and relevant floor/material/export tests,
   Ruff and mypy for the final contact guard. Broaden checks only if changes
   or failures warrant it. The previous full 821-test result predates the guard.
3. Review the hole-only path, then commit/push the completed courtyard fix as
   its own logical change. Restart the app afterward; PID 3930 currently runs
   the PUBLISHED materials backend and has not loaded the courtyard edits.
4. Implement and verify the saved-route placement hint described above.
5. Perspective preparation, full route/door-approach checks, structural accuracy
   and broader independently reviewed evaluation remain unfinished. Do not
   repeat completed 70-plan analyses or touch the 30 quarantine plans.

Runtime remains healthy at http://127.0.0.1:8001, AI disabled. Server PID/log:
../walkthrough-server.pid and ../walkthrough-server.log. User's active job
f7c01bb7af734d088de0b63c792ce565 remains untouched. Isolated QA job
4536f1c93118459ea18a624265bbadcf retains saved room finishes, furniture and
neutral/100% lighting, generated Blender GLB version 1792782368034. Original
inputs, QA outputs and drafts remain saved locally. No additional downloads.

A redundant WIP archive, tracked diff and SHA256 inventory are saved in
outputs/checkpoints/2026-10-24-pause/ (ignored, not pushed). Use only for recovery
if current files are missing; do not overwrite newer edits. No secrets included.
The full upgrade remains incomplete. Resume only when the user says continue.


## Active continuation, 17 November 2026

Resumed from the exact saved courtyard work; no backup extraction or completed
benchmark repetition. Local base and GitHub main match e70fe36. Commit identity
is Fahad-uz / fahadmanaff@gmail.com. The historical pause section above remains
as a record; this active continuation takes precedence.

The final courtyard contact guard and two regression cases now pass. Relevant
floor/material/architectural/export suite: 66 passed; full Ruff and mypy across
87 source files passed. Independent concave, rotated, multiple-hole, winding,
redundant-vertex and contact probes found no remaining issue. Ordinary floor,
slab and fallback policies are unchanged. Published at 8d5e77a as a separate bug-fix commit, pushed to main.
Guide: docs/courtyard-floors.md. No new benchmark runs or downloads.
No new download. The previous actual GLB courtyard evidence remains applicable.

The saved-tour furniture hint is now being implemented in a separate frontend
unit. It compares current furniture with the last saved path, suppresses claims
when layout/scale/frame changes, and gives explicit save-first guidance. No
all-room connectivity or door-swing claim is intended. Inspect git status for
its current files. Perspective correction is being audited read-only before
starting that separate milestone. The 30 quarantined plans remain untouched.

Last five-hour usage check: 71% remaining after the courtyard commit. Local
app restarted as PID 3025 with .venv Python and AI disabled; health returned ok.
The app now loads the published courtyard fix. Saved-tour hint remains the
current frontend unit; finish checks and browser QA before publishing it.


### Published saved-route and scale changes, 17 November

3eb58aa is pushed: selected furniture now has a saved guided-tour path overlap
hint with exact oriented footprint/segment distance and camera radius. Missing,
malformed or stationary paths never create links. Layout/scale/frame changes
require saving before comparison. No global route validity or door-swing claim.
90 frontend tests (13 new), typecheck and production build passed. Browser QA
confirmed overlap, stale-layout guidance, undo clearing/restoring and saved-state
recovery. Persisted model unchanged; no browser errors. Guide updated in
 docs/furniture-editing.md. Screenshot and local evidence as listed there.

7278332 is pushed: selecting another upload clears the previous manual metres-
per-pixel scale. Browser verification switched between two existing private
images and confirmed reset, while same-image quarter-turn retained the scale.
Typecheck/build passed. No analysis or AI service call was submitted during
that check. Screenshot: ../../outputs/PlanStride-image-scale-reset-2026-11-17.jpg.

The read-only perspective audit is complete. Four corners alone cannot determine
a true rectangle's aspect ratio. Accurate input must require a known ratio (or
two known dimensions) plus fresh prepared-frame calibration. Existing source
manual_scale cannot silently survive a projective warp. Transform order should
be EXIF → quarter turn → straightening → rectification → crop → analysis resize.
The current evaluator accepts only affine provenance v1/v2; do not expose a
perspective control before homogeneous polygon mapping/provenance/scale/API
and frontend handling are complete.

A standalone validated rectification foundation is in progress, with no API,
pipeline or frontend exposure: new vision/perspective_rectification.py and
new tests/test_perspective.py. Preserve the original perspective.py legacy
helpers unchanged. Inspect actual git status on resume. No new downloads.
Last allowance check: 41% remaining after 7278332. Server PID 3025 is healthy
with AI disabled. User's original job remains untouched.


### Rectification core published, 17 November

c09ddfa is pushed. New vision/perspective_rectification.py and
 tests/test_perspective.py provide strict known-ratio corner validation,
normalized homography/pole guards, one-pass original-raster warp and prepared
measurement-reference calculation. Original perspective.py is unchanged.
119 new cases + existing image preparation = 220 passing tests; Ruff and mypy
88 files pass. Independent review passed. This is a standalone core; no upload,
API, pipeline or CLI exposure and no claim of completed photo reconstruction.
Guide: docs/perspective-rectification.md.

Controlled projective distortion of the private plan verified original-frame
recovery and known measurement math. Matrix round-trip normalized error2.6e-13,
mean grayscale difference1.60/255; edge alignment F1 .99983 at fixed2px tolerance.
These are synthetic image alignment results, not structural accuracy evidence.
Local outputs: outputs/perspective-core-qa-2026-11-17/verification.json.

Current unfinished unit: compose version3 rectification/ROI/resize provenance
and teach the structural evaluator homogeneous complete-polygon mapping. It
must preserve v1/v2 behavior, validate reconstructed transforms, clip geometry
to the supported analysis frame before inverse projection, and map holes and
multipolygons. Work may modify perspective_rectification.py, evaluator and
related tests; inspect actual git status before continuing. Do not expose API/
UI controls before provenance, scale and worker flow are complete. Last usage
check29% remaining after core commit; no new download. Server PID3025 and user's
original job remain unchanged.


## Verified handoff checkpoint, 17 November 2026

All current implementation units are complete, checked and pushed. No unfinished
source edits remain at this checkpoint; preserve only the unrelated untracked
.DS_Store and frontend/.DS_Store files. Historical pause records above are not
the current status. Read this section and the current exact next steps first.

Published this continuation, each as a separate logical commit:
- 8d5e77a: courtyard-hole geometry fix including final boundary-contact guard.
- 059a0cd: courtyard checks and resumed checkpoint.
- 3eb58aa: saved-tour furniture placement hint and stale-route guidance.
- 7278332: clear inherited upload scale when choosing a new image.
- 991a3bb: saved-route checks and rectification requirements.
- c09ddfa: validated perspective-rectification core, legacy helpers preserved.
- 7694e8b: core verification and integration contract.
- 179ba1e: version3 provenance and complete projective benchmark mapping.
This checkpoint/documentation is a separate commit; use git log -1 for its hash.
Branch main; identity Fahad-uz / fahadmanaff@gmail.com. Root verifies remote
matches local main after the checkpoint push. No squash, force push or branch
changes. Earlier CI passed through 991a3bb; inspect the latest CI on resume.

Final local checks: Python992 passed,9 optional skips,2 existing deprecations;
Ruff across src/tests/scripts/tools/benchmark passed; mypy88 source files passed.
Log: ../planstride-projective-tests-2026-11-17.log. Frontend90 tests, typecheck
and production build passed for the saved-route feature. The later scale reset
also passed typecheck/build and direct browser verification.

Independent reviews passed courtyard edge cases, rectification numeric/image
math, v3 canonical validation, full wall footprints and polygon holes/multipart.
No final70-plan benchmark or held-out evaluation was run; no new dataset/model/
package/texture downloads or paid API calls occurred. AI remains disabled.

Browser QA in the isolated job verified saved-route overlap, stale-layout
save-first guidance, undo and restoration of Project saved. The persisted model
was exactly unchanged. Upload QA selected two existing private image files and
confirmed old manual scale clears; same-image rotation keeps scale. No analysis
was submitted during upload QA. No browser errors. Evidence paths and JPEGs:
outputs/saved-route-qa-2026-11-17/verification.json,
../../outputs/PlanStride-saved-tour-warning-2026-11-17.jpg,
../../outputs/PlanStride-image-scale-reset-2026-11-17.jpg.

The app runs at http://127.0.0.1:8001, server PID3025, log/pid in ../walkthrough-
server.log and ../walkthrough-server.pid. Runtime has the courtyard backend and
latest built frontend. New rectification/evaluation utilities have no production
import path, so no runtime restart is needed for those utilities. User's original
job f7c01bb7af734d088de0b63c792ce565 is untouched. QA job4536f1c93118459ea18a624265bbadcf
retains saved finishes/furniture and neutral lighting. Automatic source structure
still requires review at about40%; no claim of perfect generalized reconstruction.

Last quota check before saving:9% of the five-hour allowance remains. No new
major task started after finishing the projective provenance unit. Next is the
API/worker plus complete perspective preview/calibration integration, as listed
above. All edited files are saved; verify status before resuming. Do not restart
completed units or rely on chat memory. The broad PlanStride upgrade is incomplete.

## Active integration, 18 November 2026

Resumed main at 4ff43f3, preserving unrelated .DS_Store files. The historical
17 November handoff above is superseded by this active section. No benchmark
analyses or quarantined examples were repeated. Latest published CI passed.

In progress (not yet published): perspective upload/API/worker/pipeline and
frontend corner/known-ratio preview plus fresh two-point scale calibration.
POST /prepare-perspective returns the canonical one-pass PNG and dimensions
without analysis or a persisted job. POST /jobs carries paired perspective
and prepared_scale_reference JSON, rejects inherited manual_scale, validates
corners/reference/crop in their proper frames and preserves original bytes.
Pipeline calibration uses actual per-axis ROI resize and nests its audit inside
server-owned image_preparation v3. Frontend must invalidate stale preparation
and calibration and preserve whole-state undo/redo before this unit is exposed.

Pipeline focused tests pass; API tests and frontend implementation are in
progress. Inspect current status and rerun only the checks needed for unfinished
changes. Do not publish unverified work. Root owns API/checkpoint, agents own
pipeline plus tests, API tests, and frontend respectively. No new download or
paid API call; AI disabled. Last five-hour check: 82% remains. Server PID3025
still runs the previous backend; restart after integration. User original job
f7c01bb7af734d088de0b63c792ce565 remains untouched.

## Saved and paused at user request, 18 November 2026

Historical pause superseded by the December continuation below.

Published on main: 94c77ca (feat: calibrate rectified plans through analysis
pipeline), authored Fahad-uz / fahadmanaff@gmail.com and pushed. It contains only
pipeline.py and tests/test_perspective_pipeline.py. Strict pairing, single warp,
configured output limits, actual per-axis crop/resize reference scale and v3
audit are implemented. 25 new pipeline cases; 262 combined perspective and
preparation cases pass; Ruff and mypy pass. Root also ran 178 API/crop/pipeline
cases before the final two config-limit tests; all passed. Latest published
predecessor CI at 4ff43f3 passed. No new full-suite claim for this continuation.

UNFINISHED, SAVED LOCALLY, NOT PUSHED:
- src/architecture_walkthrough/api/app.py: canonical preview, strict paired JSON,
  rectified crop/ref bounds and trailing worker propagation. Preview creates a
  missing work_root and cleans its temporary directory. That latest mkdir fix
  has not been rerun against the new suite. Root API Ruff/mypy passed before it.
- tests/test_perspective_upload.py: 78 cases added, not yet a passing suite.
  Latest partial run: 42 passed, 19 failed, 17 deselected. Actual spawned upload
  and correction provenance passed. Many failures are test assumptions: allow
  rejected JobRecords for semantic-invalid /jobs while asserting no analysis or
  leftover upload; preview alone promises no job. Remove original-image assertion
  from mock-analysis crop test (metadata was never published); actual spawn and
  saved upload already test exact source bytes. Rerun after preview mkdir fix.
  Remaining implementation decision: whitespace manual_scale yields FastAPI422
  before handler because the existing form is float; perspective contract wants
  any manual_scale field rejected explicitly. Consider raw string parsing while
  preserving legacy validation behavior. Check decoded-dimension consistency:
  API currently uses validated EXIF-aware PIL dimensions, pipeline uses OpenCV.
  Existing all-EXIF tests passed; verify preview/analysis agree before changing.
- frontend/src/api.ts, components/ImagePreparation.tsx, imagePreparation.ts,
  index.css, pages/UploadPage.tsx: implemented ordered-corner/known-ratio preview,
  crop, fresh two-point calibration, whole-state history and stale request/URL
  guards. New frontend/tests/perspectivePreparation.test.ts is also saved.
  Already-running final checks completed: 99 tests pass (9 new), typecheck and
  production build pass. Browser validation and final review are NOT complete.

EXACT NEXT STEPS:
1. Read this section, inspect git status/remote and quota; preserve .DS_Store and
   frontend/.DS_Store. Do not restore backups over current newer files.
2. Fix new API test assumptions, resolve manual_scale validation, rerun all 78
   new cases plus legacy upload/crop/worker checks. Review preview cleanup,
   resource bounds, actual EXIF decode and protected correction provenance.
3. Finish focused frontend state, serialization, invalidation and stale-response
   tests; typecheck/build. Review partial errors, reset/undo/redo and original
   comparison. Do not expose partially validated controls in the running app.
4. Run full relevant Python checks/Ruff/mypy once integration is stable, then
   publish API and frontend as separate tested logical changes with commit links.
5. Restart app with AI disabled, then isolated browser upload → perspective →
   crop → fresh measurement → analysis → edit/save → generate → walkthrough.
   Verify original bytes, v3 metadata and scale; use controlled photo fixture at
   outputs/perspective-core-qa-2026-11-17/synthetic-photo.png. This tests alignment,
   not automatic structural accuracy. Preserve original user job and tab.
6. Update docs/perspective-rectification.md and stale core module intro; record
   actual results/limits/downloads and publish separate documentation checkpoint.

Runtime: PID3025 is healthy on port8001 with the previous backend; it has NOT
been restarted to load API edits. The frontend agent's candidate production build
finished during pause. Root archived that candidate dist, then rebuilt only the
published frontend from HEAD in a temporary directory and restored frontend/dist.
The paused app therefore serves published compatible UI/backend; WIP sources
remain untouched. Rebuild the candidate after completing API checks on resume.
No browser QA or user job modification was done. Verify loaded bundle on resume.
User job f7c01bb7af734d088de0b63c792ce565 remains untouched. No new download,
paid service call, dataset run or quarantine access. Last usage check after
pipeline push: 67% five-hour allowance remains. Pausing is the user's request,
not a quota threshold. All completed implementation commits are pushed; API/UI
and new API tests are intentionally local WIP. A separate docs checkpoint commit
records this pause. Redundant WIP archive/diff/SHA256 inventory:
outputs/checkpoints/2026-11-18-pause/ (ignored; local recovery only, no secrets).
This includes unfinished-files.tar.gz, tracked-changes.patch, inventory.json,
candidate-frontend-dist.tar.gz and published-ui-build.log. Only explicit source
files and frontend builds were archived, no environment files or credentials.

## Perspective upload and walkthrough verified, 11 December 2026

This is the resume point for the perspective feature. The API, upload interface,
and this checkpoint are separate commits after the previously published
calibration commit. The local run used an isolated job directory and the saved
skewed-photo fixture, with AI disabled.

- API and pipeline checks passed (148 targeted). Preview returned a PNG with no
  project or temporary upload left behind. Corrected uploads rejected stale
  manual scale, including blank multipart values. The original image matched the
  exact bytes sent by the browser.
- Full Python suite passed (1,101 tests, 9 optional skips, 2 existing dependency
  warnings). Ruff passed. Mypy passed across 88 source files. Frontend tests
  (100), TypeScript, and the production build passed.
- In Chromium, four ordered corners and the known ratio produced a 1072 × 1264
  corrected image. The padded analysis crop was 945 × 1195, pixel-identical to
  that region of the preview. The plan's labelled 31 ft reference measured
  9.4488 m at 75.141815 px/m. All 24 detected walls rendered over the cropped
  image, with 99.16% of sampled centerline pixels within 8 px of source ink.
  This checks raster and coordinate alignment. The automatic reconstruction
  still required review, including extra room regions around the stairs.
- The browser saved the test project and generated a 513,228-byte Blender GLB
  with real-time lighting. The first-person walkthrough rendered and its
  collision controls became available. No quality-gate override, browser
  exception or HTTP error occurred on the successful run. Final light baking
  and accuracy on actual camera photos were outside this fixture.
- Evidence is under `outputs/perspective-browser-2026-12-11.ERkfGr/` (ignored).
  It includes verification and alignment records, editor and walkthrough
  screenshots, and disposable jobs. The Playwright browser and its FFmpeg
  helper were downloaded into that test directory. No plan, model, texture,
  dataset or application dependency was downloaded. The existing runtime and
  original user project were left intact.

Next, compare structural detection on the existing development plans. Keep
the reserved plans out of diagnosis and tuning.

## Development comparison and frontend audit, 13 December 2026

The December 11 perspective work is complete. The December 13 user instruction
sets a new stop threshold of **less than 20% remaining** in the five-hour window.
Work is on main. Use `git log -1` for the current checkpoint commit.

- fc0df21 retains the accepted colored wall pixels after border removal.
- 6f13ca5 protects measured wall centerlines supported by those pixels from
  the furniture color filter. Source hashes matched the existing AI-off
  candidate analyses for all 70 development plans. We scored the saved outputs
  with the same evaluator, annotation checksums and protocol as the baseline.
  Six plans improved wall F1 and two improved room F1. Every other scored
  result was identical. Four annotation errors still affect colorful/9192
  and high_quality/8488, 1429 and 230. The 30 reserved plans remain untouched.
- aa7c654 resolves the failed frontend runtime audit on d814ebe. The frontend
  runtime audit, all 100 frontend tests, typecheck and production build passed.
  Python had 1,103 passes, 9 optional skips and two existing dependency warnings.
  Ruff and mypy passed across all 88 source files.

| Mean of 66 scored development plans | d814ebe | 6f13ca5 |
| --- | ---: | ---: |
| Wall area F1 | 0.404386 | 0.414516 |
| Wall area IoU | 0.268640 | 0.275796 |
| Tolerant wall F1 | 0.576949 | 0.589774 |
| Room instance F1 | 0.217387 | 0.220764 |
| Room floor IoU | 0.335959 | 0.339368 |

Mean wall F1 by style moved from 0.336517 to 0.360855 for colorful plans
(23 scored), 0.488332 to 0.493771 for high_quality (20), and stayed at
0.399259 for high_quality_architectural (23). These figures measure agreement
with unreviewed labels. All 70 analyses completed. The local run directory
`outputs/accuracy-development-2026-12-11.j3mvnS/` contains `before/`, `after/`,
`before-metrics/` and diagnostics. The matching candidate metrics are in
`outputs/accuracy-development-2026-12-13/color-metrics/report.json`.
The Python log is beside that folder in `color-pytest.log`.

### Downloads on December 13

All four are MIT-licensed npm archives. Sizes are compressed bytes.

| Package and source | Bytes | Use |
| --- | ---: | --- |
| [react-router 7.18.7](https://registry.npmjs.org/react-router/-/react-router-7.18.7.tgz) | 1,096,705 | Browser routing update |
| [react-router-dom 7.18.7](https://registry.npmjs.org/react-router-dom/-/react-router-dom-7.18.7.tgz) | 2,383 | DOM adapter for routing |
| [cross-spawn 7.1.2](https://registry.npmjs.org/cross-spawn/-/cross-spawn-7.1.2.tgz) | 8,790 | Process launcher used by cross-env |
| [set-cookie-parser 2.7.3](https://registry.npmjs.org/set-cookie-parser/-/set-cookie-parser-2.7.3.tgz) | 6,190 | Fetched during update, restored locked 2.7.2 |

## Wall spans, stairs and starting view, 13 December 2026

Work on `main` through b7fa3ae. Use `git log -1 -- CHECKPOINT.md` to identify
the checkpoint itself. Only unrelated Finder metadata was untracked. No
additional downloads since the four npm packages listed above.

- 640810c recovers one dense, source-supported wall stripe in components
  widened by attached details. See `vision/wall_detection.py`,
  `vision/providers.py` and `tests/test_raster_detail_detection.py`. Comparing
  the detector on the 70 cached development inputs found 14 changed results.
  Reanalyzing these and five controls against the color fix gave the following
  paired means. This is a deliberately selected subset, not a final evaluation.

| 19 development plans | Before | After |
| --- | ---: | ---: |
| Wall area F1 | 0.383139 | 0.404187 |
| Room instance F1 | 0.136468 | 0.155389 |
| Room floor IoU | 0.273053 | 0.334490 |

Wall F1 improved on 11 and held on eight. Room F1 improved on four and fell
on 6113. Floor IoU fell on 6113 and 3692. On 6113 a dimension line appears
to close a thin extra space beside a recovered wall. Check this separately.

- 69dcd3b groups end treads using the pitch of an established stair run in
  `vision/wall_detection.py`, with tests in `tests/test_outline_wall_detection.py`.
  Of the 70 cached development inputs only 5016 changed. Reanalysis raised wall
  F1 from 0.241734 to 0.243418 with room F1 unchanged at 0.133333. Python
  reported 1,116 passes, nine optional skips and two existing warnings.
  Ruff and mypy passed. GitHub checks passed for 640810c and 69dcd3b.
- b7fa3ae avoids starting or resetting against a tall, wide furniture panel.
  The first clear route segment is a fallback after explicit directions and
  suitable visible features. See `frontend/src/navigation.ts`,
  `frontend/src/pages/WalkthroughPage.tsx` and `frontend/tests/navigation.test.ts`.
  All 102 frontend tests, type checking and production build passed. In the
  browser the camera faced the doorway, the tour moved, and reset restored the
  initial frame. No console errors were reported. GitHub checks also passed.

Local evidence lives in `outputs/accuracy-development-2026-12-13/`. See
`core-final-changes.json`, `core-final-metrics/report.json`, `stair-before.json`,
`stair-after.json`, `stair-metrics/report.json`, `app-verification.json` and
the test logs. With AI disabled on port 8001, fresh uploads recognized all
eight tread lines. The original returned 22 walls and eight regions. The
synthetically skewed, rectified and calibrated version returned 23 walls and
nine regions, down one wall from December 11. Both require review and neither
classified any doors or windows. The latter saved without geometry edits and
exported a 510,784-byte Blender GLB without a quality override or light bake.
Use the job IDs in the local verification file. Leave the user's jobs untouched.

## Paused at 19% five-hour allowance, 13 December 2026

The user requested a stop below 20%. All project changes through `1f06820`
are pushed to `main`. The checkpoint is a separate documentation commit.
Use `git log -1 -- CHECKPOINT.md` for its exact hash. There are no unfinished
source edits. Only unrelated Finder metadata was left untracked. No new
downloads since the four npm packages above. The last two code pushes still
had GitHub checks pending at checkpoint preparation. Check the newest main run.

- `ec08ea7` changed `frontend/src/editorWarnings.ts`,
  `frontend/src/pages/EditorPage.tsx` and `frontend/tests/editorWarnings.test.ts`.
  Clicking a supported warning now zooms to the gap and marks its ends with
  red rings. The editor preserves the original findings and geometry. It
  falls back to wall focus when precise endpoints cannot be verified. On the
  saved QA jobs it located all seven original and six rectified width-only
  candidates. These remain unconfirmed. The saved unclosed-gap reports gave
  14/19 and 13/18 exact markers respectively. The browser showed both rings at
  300% zoom on the bedroom entrance without changing the saved plan. All 106
  frontend tests, TypeScript and the build passed.
- `1f06820` changed `src/architecture_walkthrough/geometry/wall_graph.py` and
  `tests/test_wall_graph.py`. A perpendicular gap must extend outwards. Four
  new regressions failed before the fix and passed afterward. On the saved
  original and rectified walls, replaying `perpendicular_endpoint_gaps` with
  0.55–1.40 m changed 10 candidates each to seven and eight respectively.
  This measures candidates only. Full Python suite 1,120 passed, nine optional
  skips and two dependency warnings. Ruff and mypy passed. See local
  `outputs/accuracy-development-2026-12-13/corner-pytest.log`.
- Restarted the AI-disabled local server on port 8001 and verified health.
  The existing walkthrough predates the last corner fix. No new upload,
  export, independent accuracy measurement or full tour regression was run
  after that fix. Do not overwrite the saved original or previous QA results.

### Next for Codex

1. Check the five-hour allowance before starting. Respect the stop rule at
   the top of this file. Inspect status, GitHub main and CI. Read the prior
   dated section and `docs/upgrade-brief.md`. Use the two local job IDs in
   `outputs/accuracy-development-2026-12-13/app-verification.json` as baselines.
   Upload fresh copies with AI off. Reuse the rectification from
   `outputs/perspective-browser-2026-12-11.ERkfGr/analysis-edit-data.json`,
   crop (90, 80, 895, 1145) and 9.4488 m calibration. Compare warnings,
   room boundaries, reachable rooms and stairs after 1f06820. Check save,
   Blender export, first-person movement, reset and gap markers. Do not
   promote width-only guesses to doors or windows. Assess actual symbol
   evidence, then measure confirmed opening precision and recall.
2. Investigate 6113 and 3692. Protect genuine narrow spaces, wall recovery and
   stairs. Evaluate disconnected colored lines on multi-plan pages separately.
   Compare changed outputs and controls against the saved development results.
3. Follow `docs/upgrade-brief.md` for the remaining real-photo, connectivity,
   opening, furnishing, lighting, performance and independent accuracy checks.
   Preserve the 30 reserved plans for frozen evaluation. Keep private data,
   outputs, credentials and restricted datasets out of all commits.

## Fresh corner-fix verification, 13 December 2026

Resumed on main at b0af923. GitHub main and the successful push workflow
matched. The new five-hour window showed 99% remaining at startup. No new
downloads. Evidence and job IDs are local in `outputs/resume-20261213.pftjaQ/`
(see `*.id`, `browser-*-qa.json`, `touch-*-qa.json`, screenshots and
`verify.py`). The earlier QA jobs remain available for comparison.

Both fresh AI-off uploads matched the submitted bytes. The second reused the
December 11 perspective parameters, crop and 9.4488 m calibration. Compared with
the December 13 baselines, walls, rooms, special elements and camera waypoints
matched exactly both before and after saving. Each plan still needs review.
Neither had a confirmed door or window. Each retained eight stair treads.

| Check | Original | Rectified |
| --- | ---: | ---: |
| Walls / regions | 22 / 8 | 23 / 9 |
| Unclosed gap warnings before → now | 19 → 16 | 18 → 15 |
| Gap findings showing endpoint markers | 16/16 | 14/15 |
| Width-only findings showing markers | 7/7 | 6/6 |
| Regions overlapping spawn's connected free space | 5/8 | 7/9 |
| Route length within that component | 30.76 m | 41.84 m |

The planner used a 0.30 m capsule radius plus 0.03 m clearance. Both routes
avoid the stair footprint. The second barely clips one extra unnamed region
(0.13 m of travel). Room connectivity still needs work. The 0.39 score blocked
the original's Blender export at the 0.45 gate. Tested its lightweight preview.
The rectified version exported a 510,784-byte Blender GLB with real-time lighting
in 1.73 s including polling. No override. On both, Chromium with touch emulation
showed movement with W and the guided tour, identical reset screenshots and zero
page or HTTP errors. Approximate animation callback rates across this short
600 × 360 SwiftShader check were 21 and 9.6 Hz. Desktop pointer lock failed in
headless Chromium. Full-tour traversal and physical-device FPS remain unverified.

Next investigate thin dimension strokes on 6113 and inter-plan connections on
3692 using cached development masks, full reanalysis and matched controls.
Preserve both measured walls and narrow rooms. Then quantify opening evidence,
check remaining navigation and visual issues and follow the upgrade brief.
Keep the 30 reserved examples sealed.

## Dimension extensions, 13 December 2026

The preceding browser checkpoint is 4dc5439. A 2 px dimension stroke and two
extension lines formed a false room against a correctly recovered wall on 6113.
The detector now checks for a parallel solid wall, two aligned ends, continuous
source ink and a drop in both return strokes' thickness beyond the wall. Only
then does it remove the bracket and trim its extensions to the junctions.
Horizontal and vertical reproductions failed before the change. Narrow rooms,
intermediate partitions and missing extensions are covered.

Only 6113 changed in the 70 cached development band comparisons. Seven
automatic reanalyses against a separate b0af923 checkout isolated the effect
from the previous corner fix. Wall footprint F1 on 6113 rose from 0.365512 to
0.377421, room F1 from 0.307692 to 0.320000 and floor IoU from 0.149375 to
0.159868. All three scores matched on the six controls, including 3692.
Scores use unreviewed annotations. See `before-metrics/`, `rail-metrics/`,
`paired-subset.json` and `rail-pytest.log` under the fresh verification folder.
Python passed 1,128 tests with nine skips and two warnings. Ruff, mypy (88
files) and diff checks passed. No downloads or reserved examples used.

A full development-only baseline at b0af923 started in `resume70/` for the
next comparison. On 3692 check the two aligned page gaps and several stair
ends snapped past the nearest wall. Verify both independently and assess
possible regressions before changing the doorway policy.

## Repeated false room closures, 13 December 2026

The preceding dimension fix is 619690f. The 3692 page has two floor drawings.
A genuine exterior wall recovered earlier bounded two false floors across the
gutter. Closing every door-width break made the problem worse. Suppressing
every break with two junctions also lost the rectified QA kitchen. A second
trial on repeated junctions removed small rooms and reduced 7075 floor IoU
from 0.09250 to 0.04729. Both trial variants were discarded.

The final rule omits speculative closures only when two gaps span the same
uninterrupted walls at least two gap widths apart. Findings remain reviewable.
Explicit openings, short landings and isolated breaks have regression coverage.
This reduces page bridges, but cannot separate storeys or establish connectivity
between them. Potential competing junction snaps near stair lines still need
investigation.

- Fresh automatic b0af923 baseline in `resume70-metrics/` scored 66/70
  development plans with four annotation errors and all analyses completed.
  Mean wall footprint F1 0.420485, room F1 0.222753, floor IoU 0.369263.
- Replaying the final rule on 70 wall sets and both fresh uploads affected
  only 3692 and 12102. Nine automatic reanalyses in `confirmed-metrics/`
  reproduced improvements against the dimension fix. On 3692 room F1 rose
  from 0.424242 to 0.451613 and floor IoU from 0.692259 to 0.753923. On
  12102 they rose from 0.518519 to 0.528302 and 0.626867 to 0.646879.
  Wall F1 held, as did the other seven controls' room and floor scores.
- Python passed 1,133 tests, nine skipped and two existing warnings. Ruff,
  mypy and diff checks passed. No downloads. Temporary clean baseline worktree
  removed after verification. The 30 reserved plans remain sealed.

Next measure category-specific door/window agreement using the existing
position and interval tolerances before improving symbol detection. Run the
full development comparison, preserve the evidence and revisit navigation,
visuals and real photos. All paths above are under `outputs/resume-20261213.pftjaQ/`.

## Opening evaluator and full comparison, 13 December 2026

The repeated-closure fix is 1f8af07. Fresh runs at b0af923 and 1f8af07
both completed all 70 development analyses. Protocol v2 added calibrated
source-image mapping of the exporter's opening intervals and category-specific
one-to-one matching. See `docs/baseline.md` for the fixed scale-free tolerances,
per-style figures, timings and reproduction. See `resume70/`, `junction70/`,
`v2-before-metrics/` and `v2-after-metrics/` in `outputs/resume-20261213.pftjaQ/`.
The same four annotation errors remain. Only 6113, 3692 and 12102 changed
scores. The 66 scorable plans now average 0.420666 wall footprint F1,
0.223502 room F1 and 0.370659 floor IoU. Openings are very weak at both
revisions, with 5/39 predicted doors matching 690 labels and 10/71 predicted
windows matching 641 labels.

An initial oriented-envelope calculation emitted native numeric warnings.
Using the annotated footprint's longest convex edge gave the same aggregate
counts. Both final metric runs passed with runtime warnings treated as errors.
All 76 evaluator tests and 1,136 full Python tests passed with nine optional
skips and two existing dependency warnings. Ruff and diff checks passed.
No downloads or quarantine access. Next evaluate ink profiles for wall-internal
window lines, require symbol evidence, check door confusion and compare on all
development plans. The full upgrade and independent evaluation remain open.

## Framed door and window evidence, 13 December 2026

The opening evaluator is 9171d0a. GitHub CI passed for all four preceding
commits this session. The earlier presence check treated any ink crossing the
span as wall material. When dense wall runs flank an outlined frame, the new
pass checks for separated longitudinal strokes. It requires a strong quarter
arc for a door or three tracks, clear channels and no substantial swing for
glazing. It skips existing intervals and intersecting walls. The synthetic
door and window cases failed in both wall directions before the fix.

- All 70 AI-off development analyses completed in `frames70/`. See
  `v2-frames-metrics/report.json` and `validate_frames.py frames70 v2-frames`
  in `outputs/resume-20261213.pftjaQ/`. Reproduction and per-style results
  are in `docs/baseline.md`. On 66 scored drawings the detector matched
  10/690 labelled doors from 45 predictions and 28/641 labelled windows
  from 97 predictions. Compared with 1f8af07 this adds five matched doors
  and 18 matched windows. Nine additions missed. Inspect the door on 7100
  and windows on 971, 10149, 918, 7949, 9902 and 6113 for class and interval
  errors. Two-track outlines alone often occurred on both classes.
- Wall, room and stair geometry matched on all 70 plans. No additional
  validation issue codes or lost routes. Only 9045 changed camera waypoints.
  Its two-point segment passed the 0.30 m planner check. Both private QA
  sources were reanalysed with the same parameters. Walls, openings, rooms,
  stairs, routes and warnings matched the earlier browser jobs. They still
  lack confirmed openings.
- Native Blender 4.5.13 crashed at startup inside the sandbox. The approved
  local retry exported 9045 in 1.39 s (499,072 bytes, two door leaves, six
  glass nodes) and 4575 in 1.07 s (472,284 bytes, two leaves, one glass
  node). GLB headers, lengths and node lists checked with no gate override
  or light bake. See `exports-native.log`, `export-*/qa.json`. No downloads.
- 31 opening tests and the full suite passed (1,148 passed, nine optional
  skips, two existing warnings). Ruff, mypy and diff checks passed. No
  reserved plan access. Port 8001 still serves the pre-session process.
  Refresh the runtime before further browser verification of detector edits.

Next diagnose false positives and missing symbols on architectural pages,
including door/window confusion and scale. Check live doorway passage and
collisions, stairs and disconnected regions with the updated backend. Continue
the remaining brief including real photographs, materials, furnishings,
lighting, browser performance and independently reviewed metrics. Keep all
30 reserved plans sealed until the final protocol and split are verified.

## Opening miss review and handoff, 13 December 2026

The last code commit is 8d27a88 on main. Use `git log -1 -- CHECKPOINT.md`
for the subsequent handoff commit. Development paused at 19% remaining in
the five-hour window. GitHub main matched 8d27a88 and CI was in progress at
handoff preparation. No new downloads, uncommitted source changes, background analyses or
reserved data access. The only unrelated files are two untracked .DS_Store
files. Full results, methods and limitations are in `docs/baseline.md`.

Rechecked the nine unmatched additions against both classes using the frozen
centre and span tolerances. The local diagnostic is
`outputs/resume-20261213.pftjaQ/misses.json`. Four matched the opposite class.
The door on 7100 matched a window. Two windows on 9902 and one on 6113
matched doors. Three missed the centre tolerance despite span IoU above 0.75
(10149, 918 and the second window on 7949). The first window on 7949 and
the window on 971 missed both. These are annotation disagreements. Inspect
the image evidence before assigning a cause.

### Resume order

1. Check the active five-hour meter, local and GitHub main, CI and the latest
   checkpoint. Keep existing jobs and the 30 reserved examples intact. Use
   the `frames70/` and `v2-frames-metrics/` reports for comparison. Verify
   hashes before reusing them. No need to rerun the b0af923 baseline.
2. Examine mismatched symbols and missed annotated openings on development
   images. Test how estimated scale, wall centre offsets and thin strokes
   affect hypotheses. Preserve the measured 6113 and 3692 improvements.
   Avoid width-only classification and plan-specific logic.
3. Run the latest AI-disabled backend and repeat end-to-end QA on disposable
   jobs, including actual doorway passage, collisions, route reachability,
   furniture clearance and stairs. The two fresh private QA jobs used
   b0af923 on port 8001. The newer detector was checked offline against both.
   Follow the remaining priorities in `docs/upgrade-brief.md`, including
   photographs, editing, visual quality, performance and independent review.
4. Continue one tested logical commit per push as Fahad-uz. Check usage
   before major tasks and after each commit. Below 20% save, verify the
   remote checkpoint and hand off. Keep private and restricted data local.

## Handover review, 14 December 2026

Start with [CODEX_HANDOVER.md](CODEX_HANDOVER.md). The review covered main
through 95f0256, including all six commits since b0af923. All three GitHub
checks passed on 95f0256. The saved development report matched the scoring
report and all 90 source hashes matched the checkout. No application changes,
new downloads or new evaluation runs. Only unrelated Finder files untracked.
Use `git log -1 -- CODEX_HANDOVER.md` for the handover commit.

Next inspect the nine unmatched opening additions and missed architectural
symbols, then test the updated backend with disposable walkthrough jobs.
Keep the 30 reserved examples sealed. The 20% stop rule remains in force.

## Opening and walkthrough verification, 14 December 2026

Resumed from ff2dd22 on main. The 300-minute meter showed 99% remaining at
startup. GitHub main, identity and CI checked. Verified the frames70 baseline,
protocol v2 evaluator, manifest, 90 source hashes, development input hashes,
saved models and available annotation hashes before comparison. No downloads,
model calls, paid services or reserved inputs. Keep the 30 reserved plans
sealed. All evidence below is local under `outputs/resume-20261214.CxkG28/`.

**Source diagnosis.** See study.py, study.log and hosts.json. On 250 missed
architectural doors, 160 annotated spans mapped outside the configured door
width range at estimated scale. Of those 250, 130 had a parallel wall covering
at least the central 80% within centre tolerance, 23 more had a nearby end and
97 lacked either. Only 48 had both a spanning host and in-range width.
Use these as diagnostics on unreviewed labels. The nine prior disagreements
include transverse offsets of 13.6 px on 10149 and 14.6 px on the second
7949 window. The 918 interval was short and shifted 22.3 px along the wall.
971 spanned part of a much longer label. The first 7949 prediction lacked
a nearby match. Repeated tracks on 9902 and 6113 had no detected swing and
overlapped door labels. Do not infer a door from those widths.

- 5059b15 fixes the raster swing direction, reversed corner hinges and the
  origin of existing door intervals when a wall is extended. Seven failing
  examples now pass. Cached replay changed door data on 13 plans, with no
  match or route loss.
- e2e6309 shares the 0.45 m² room minimum between analysis and correction,
  retaining the separate quality scoring cutoff. Previously saving an unedited
  model lost five small rooms on 9045 and four on 4575. Two consecutive saves
  preserved every room ID and polygon on both and on a separate scaled control.
- 146e0f4 checks that quarter arcs stand out from adjacent ink. The full
  AI-off development run contrast70 completed 70/70 with four unchanged
  annotation errors (colorful/9192 and high_quality/8488, 1429, 230).
  See contrast70-metrics/report.json and compare.log. The 66 scored plans
  averaged 0.420709 wall F1, 0.225402 room F1 and 0.374800 floor IoU.
  Door matches held at 10/690 with 15 predictions instead of 45. Windows
  matched 29/641 with 101 predictions instead of 28/641 with 97. On 7100
  the newly matched window replaced an apparent door. Wall F1 fell on 1644
  and 2050 and floor IoU on 14352. Three routes changed, none lost.
- 850dcff adds DoorJamb meshes to browser collisions. The capsule now checks
  opposing contacts again before accepting a step. Three movement tests
  reproduced squeezing through a narrow doorway before the fix. Frontend
  tests (111), type checking and production build passed.
- 7bd3dac limits repeated wall extensions past a measured through wall to a
  shorter parallel detail. A blanket nearest-snap trial regressed many plans
  and was discarded. Across 70 cached wall sets only 3692 and 12177 changed
  relative to 146e0f4. Fresh snaps10 reanalysis against contrast70 improved
  3692 wall F1 0.580616 → 0.583509, room F1 0.451613 → 0.466667 and floor
  IoU 0.753923 → 0.776108. Wall F1 on 12177 rose 0.395532 → 0.395828.
  Eight controls held. See snaps/, snaps10-metrics/ and compare_subset.py.
- 2feb024 includes the two 6 cm jambs in the preview, baked wall group
  and planner. A continuous clearance check through narrow frames connects
  the 10 cm grid when its lines miss a usable opening. All 1,181 Python
  tests passed with nine optional skips and two dependency warnings. Ruff
  and mypy (89 files) passed. On the two-bedroom test fixture native Blender
  produced a 5,093,484-byte real-time GLB in 0.70 s and a 4,899,584-byte
  draft bake in 45.73 s. Peak child RSS for the bake was 930,447,360 bytes.
  Inspected GLB headers and nodes. See bake.py and bake.log. No final bake.

**Browser QA.** The passage/initial run exposed room loss and clipping.
The live/verify run used 146e0f4 with the 850dcff frontend and fresh
jobs on port 8002. The earlier port 8001 and user jobs were left alone.
The private original and synthetic rectification matched the prior saved
geometry and warnings. Both retained eight stair treads and zero confirmed
openings. Width markers appeared on 7/7 and 6/6 findings and gap markers
on 16/16 and 14/15. Spawn components overlapped 5/8 and 7/9 regions. The
original at 0.39 used preview only. Rectified exported 510,784 bytes in
1.515 s, real-time Blender without override. Both tours (30.76 and 41.84 m)
finished with zero endpoint error, W movement and reset passed and Chromium
reported no page or HTTP errors. Headless SwiftShader touch emulation at
420 × 260 measured roughly 47 and 25 animation callbacks/s on these tours.
These figures do not measure physical-device FPS. See live/verify/*.id,
*-stats.json, *-export.json and *-measured-tour.json. Keep all job data local.

Fresh passage/jambs jobs tested the code published at 2feb024. Chromium
measured the full tours with the camera untouched. Separate door and wall probes
changed only the starting camera in the browser response. 9045 and 4575 saved
21 and 17 rooms without floor loss. Blender exports took 1.874 and 1.499 s
including polling (499,072 and 472,284 bytes, no override). Both automatic
routes remained just 0.75 m inside a single region. Door 0 on each now blocked
the 0.60 m player, with about 0.497 and 0.449 m clear between jambs.
A *separate hypothetical manual scale* on 9045 changed the reconstruction.
All three manual passage probes then passed, the guided route crossed the first
door without intrusion and reached the endpoint after 5.61 m. Solid wall
clearance was about 0.30 m. See passage/jambs/summary.json. No claim of
automatic all-room connectivity. The port 8003 test server was shut down.

**Window evidence.** The first trial applied the profile to every gap. It
removed 25 unmatched windows but changed wall joins, introduced an unmatched
door, and cut room F1 on 14352 from 0.250 to 0.087. Discarded that approach.
See glaze16-metrics/ and glaze-diff.log. The narrower check applies only to
internal gaps on existing hosts. It looks for a clear channel between ink
tracks in the undilated raster, or an isolated strong external track. Width
alone cannot confirm a window. Four tests failed on the previous code.

fd77303 is the last application commit. Replaying 70 cached development
inputs with current.py against contrast70 found five changed window sets.
Fresh automatic reanalysis of those five and eight controls matched 10/193
window labels with 30 predictions versus 45 previously. Doors stayed at 5/8
predictions matched against 166 labels. This is a selected subset. Only
3692 and 12177 changed wall scores, as in snaps10. A route changed on 9045.
See internal.log, confirmed13/, confirmed13-metrics/ and confirm-diff.log.
Both private variants matched their prior walls, rooms, openings, stairs,
routes and warnings offline. Tests passed (54 local opening cases, 1,187
full Python passes, nine skips, two existing warnings). Ruff, mypy (89 files)
and diff checks passed. See internal-private.log and internal-tests.log.

The isolated AI-disabled server on 127.0.0.1:8002 was refreshed to fd77303
and health checked. Its job root is live/verify/jobs. Existing GLBs predate
the last changes. Never overwrite these jobs or the user's original. No
new downloads. Only the two unrelated .DS_Store files remain untracked.

### Next session

1. Check the five-hour meter first. Read CODEX_HANDOVER.md and this newest
   section, verify main and CI including the checkpoint commit, and preserve
   all existing jobs. Check the local process before using port 8002.
2. Run one new development-only analysis of all 70 at fd77303 with protocol v2
   per docs/baseline.md. Compare against contrast70 and the original frames70.
   Verify source and report hashes against their recorded revisions. Report
   per-style changes, routes and regressions, including four annotation errors.
   Do not repeat the older baselines or use any reserved plan.
3. Prioritize recall and scale. Diagnose inaccurate plan-extent scale on
   multi-drawing sheets and distinguish missing host walls from missing
   symbols. Keep width-only gaps unconfirmed. Revisit 14352 before changing
   wall joins. Check 4575 live after the window reduction. Use fresh isolated
   jobs for final walkthrough checks. Verify physical-device performance,
   desktop pointer lock, stair and furniture contacts, real-camera calibration,
   lighting and final baking. The single-source evaluation needs independent
   review and verified building/source separation. Continue docs/upgrade-brief.md.

At checkpoint preparation the five-hour allowance was 20%. All seven code
commits were pushed individually as Fahad-uz. CI for fd77303 was running.
Use git log -1 -- CHECKPOINT.md for the subsequent documentation commit.

## Development baseline verified, 30 December 2026

Resumed at b793eb0 on main with all three CI jobs green. The code matches
fd77303. See docs/baseline.md for the 70-plan comparison and regressions.
The new AI-off outputs are under `outputs/structural-review.GgH8oC/` in
current70/ and current70-metrics/. See verify.py, frames.log and contrast.log.
Verified source hashes against 8d27a88, 146e0f4 and fd77303, plus report,
manifest, evaluator, image, model and available annotation hashes. All 70
completed, 66 scored. No held-out access, downloads or user job edits.
Next check offset door swings, then the scale fallback on separated drawings.
Do not rerun the verified baselines.

## Door swing recovery and scale handoff, 30 December 2026

Work on main through 1a02870, after the e5e81f2 benchmark report. This
checkpoint is a separate commit. Use `git log -1 -- CHECKPOINT.md` for its
hash. At checkpoint preparation the five-hour meter read 20%. All completed
source work is pushed. No new downloads, reserved examples or private job
edits. Only two unrelated Finder files are untracked.

- Changed src/architecture_walkthrough/vision/local_openings.py and
  tests/test_local_openings.py. Four tests demonstrated missed arcs pivoting
  at wall faces. The final fallback requires two measured jambs, door-sized
  width and at least 90% isolated quarter-arc support. It leaves already
  classified openings alone. A trial on perpendicular extensions recovered
  one more match but altered a room on 2050. That variant was discarded.
- Under outputs/structural-review.GgH8oC/ see finaldoors.log (replay on 70
  cached development inputs), final11/ and final11-metrics/ (fresh run of
  all eight trial changes and three controls) and final-door-tests.log.
  In the 11 cases, door matches rose from 4/6 predictions to 11/14 against
  93 labels. One new prediction on 2558 missed. No window changes or lost
  routes. On 869 wall F1 rose .604897 to .611276 and floor IoU slipped
  .441237 to .441162. 2050 stayed unchanged. These are selected comparisons.
  Local checks passed with 61 opening tests, 1,194 Python passes, nine skips,
  two existing warnings, Ruff, mypy on 89 files and diff checks.
- GitHub run 52704289902 failed the GLB tools audit on semver
  GHSA-rfgr-cjwv-66j6. Inspect newer runs including 52704543066. This
  dependency issue remains open. No local application restart or live
  walkthrough verification of the new swing detector yet.

### Resume order

1. Check current allowance, git status, remote main and newest CI. Address
   the semver lockfile advisory in its own tested commit. Check runtime
   audit and GLB optimization. Preserve unrelated local files and user jobs.
2. Investigate scale on sheets with two drawings. Only a local exploratory
   probe exists (scale.py, scale_func.txt and probe.py in the folder above).
   It uses the older contrast70 wall projections. Recheck against current70.
   The 12 m sheet fallback may underestimate physical door widths. Candidate
   splits on 4575, 918, 14352, 6113 and 8249 need verification against actual
   ink. Do not assume every blank strip separates drawings. Test rotations,
   sparse details, narrow rooms, spanning walls, manual calibration and
   higher-priority dimension sources. Keep assumed scale low confidence.
3. Compare with current70 using protocol v2 and a fresh development-only
   candidate run. Recheck 2558, 869, 2050, 3692 and route regressions.
   Test fresh live jobs on 4575 and 9045 including doorway passage and
   collisions. Follow CODEX_HANDOVER.md and docs/upgrade-brief.md for the
   remaining work. Never tune on the 30 reserved examples.
