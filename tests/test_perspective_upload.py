from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import architecture_walkthrough.api.app as api_app
from architecture_walkthrough.api.app import JobRecord, LocalJobRunner
from architecture_walkthrough.config import AISettings, AppConfig, LimitSettings, PathSettings
from architecture_walkthrough.geometry.models import FloorPlanModel
from architecture_walkthrough.vision.image_preparation import prepared_dimensions
from architecture_walkthrough.vision.perspective_rectification import (
    perspective_frame,
    rectified_preparation_metadata,
    warp_perspective,
)
from architecture_walkthrough.vision.plan_roi import detect_plan_roi
from architecture_walkthrough.vision.preprocessing import load_image


def rectangle_spec(width=120, height=90, output_width=120, aspect_ratio=None):
    return {
        "corners": [[0, 0], [width, 0], [width, height], [0, height]],
        "aspect_ratio": width / height if aspect_ratio is None else aspect_ratio,
        "output_width_px": output_width,
    }


def scale_reference(width=120, height=90):
    return {"points": [[10, height / 2], [width - 10, height / 2]], "distance_m": 5}


def perspective_fields(spec=None, reference=None):
    return {
        "perspective": json.dumps(rectangle_spec() if spec is None else spec),
        "prepared_scale_reference": json.dumps(
            scale_reference() if reference is None else reference
        ),
    }


def image_bytes(image=None, *, format="PNG", exif_orientation=None):
    if image is None:
        yy, xx = np.mgrid[:90, :120]
        image = Image.fromarray(np.stack([xx * 2, yy * 2, xx + yy], axis=-1).astype("uint8"))
    stream = BytesIO()
    options = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        options["exif"] = exif
    image.save(stream, format=format, **options)
    return stream.getvalue()


@pytest.fixture
def upload_app(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    config = AppConfig(
        paths=PathSettings(work_root=root), ai=AISettings(gemini_enabled=False)
    )
    config.ocr.enabled = False
    monkeypatch.setattr(api_app, "load_config", lambda: config)
    app = api_app.create_app()
    calls = []
    saved_uploads = []
    original_save = api_app._save_upload_with_limit

    async def track_save(upload, destination, max_bytes):
        saved_uploads.append(destination)
        await original_save(upload, destination, max_bytes)

    monkeypatch.setattr(api_app, "_save_upload_with_limit", track_save)
    monkeypatch.setattr(app.state.runner, "start_analysis", lambda *args: calls.append(args))
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, app=app, config=config, root=root,
            calls=calls, saved_uploads=saved_uploads, image=image_bytes(),
        )


def assert_no_job_or_temporary_upload(harness):
    assert not harness.calls
    assert not harness.app.state.runner.jobs
    assert not harness.root.exists() or not list(harness.root.iterdir())
    assert all(not path.exists() for path in harness.saved_uploads)


def assert_rejected_job_has_no_upload(harness):
    rejected = [job for job in harness.app.state.runner.jobs.values() if job.status == "rejected"]
    assert len(rejected) == 1
    job_dir = harness.root / rejected[0].job_id
    assert {path.name for path in job_dir.iterdir()} == {"job.json"}


@pytest.mark.parametrize("turns", range(4))
def test_preview_full_rectangle_has_lossless_quarter_turn_pixels_without_job(
    upload_app, monkeypatch, turns,
):
    harness = upload_app
    width, height = (90, 120) if turns % 2 else (120, 90)

    def forbidden(*args, **kwargs):
        pytest.fail("preparing a preview must not create a job or run analysis")

    monkeypatch.setattr(harness.app.state.runner, "create_job", forbidden)
    monkeypatch.setattr(api_app, "analyze_image", forbidden)
    response = harness.client.post(
        "/prepare-perspective",
        data={"perspective": json.dumps(rectangle_spec(width, height, width)),
              "rotation_quarter_turns": str(turns)},
        files={"file": ("plan.png", harness.image, "image/png")},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("image/png")
    assert int(response.headers["x-prepared-width"]) == width
    assert int(response.headers["x-prepared-height"]) == height
    original = np.asarray(Image.open(BytesIO(harness.image)))
    actual = np.asarray(Image.open(BytesIO(response.content)))
    np.testing.assert_array_equal(actual, np.rot90(original, -turns))
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("format,suffix,mime,orientation", [
    ("PNG", ".png", "image/png", None),
    ("JPEG", ".jpg", "image/jpeg", 6),
    ("WEBP", ".webp", "image/webp", None),
])
def test_preview_uses_canonical_single_pass_warp_of_unchanged_original(
    upload_app, tmp_path, monkeypatch, format, suffix, mime, orientation,
):
    harness = upload_app
    source = tmp_path / f"original{suffix}"
    original = image_bytes(format=format, exif_orientation=orientation)
    source.write_bytes(original)
    decoded = load_image(source)
    height, width = decoded.shape[:2]
    if orientation == 6:
        assert (width, height) == (90, 120)
    ow, oh = prepared_dimensions(width, height, 1, 7.5)
    spec = {"corners": [[.10 * ow, .12 * oh], [.88 * ow, .10 * oh],
                        [.82 * ow, .88 * oh], [.14 * ow, .82 * oh]],
            "aspect_ratio": 1.5, "output_width_px": 120}
    expected = warp_perspective(
        decoded, perspective_frame(width, height, spec,
                                   rotation_quarter_turns=1, straighten_degrees=7.5),
    )
    calls = []
    original_warp = api_app.warp_perspective

    def capture_warp(image, frame):
        np.testing.assert_array_equal(image, decoded)
        calls.append(frame)
        return original_warp(image, frame)

    monkeypatch.setattr(api_app, "warp_perspective", capture_warp)
    response = harness.client.post(
        "/prepare-perspective",
        data={"perspective": json.dumps(spec), "rotation_quarter_turns": "1",
              "straighten_degrees": "7.5"},
        files={"file": (source.name, original, mime)},
    )

    assert response.status_code == 200, response.text
    actual = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(actual, expected)
    assert len(calls) == 1
    assert source.read_bytes() == original
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("endpoint", ["/prepare-perspective", "/jobs"])
@pytest.mark.parametrize("value", [
    "", " ", "null", "[]", "true", "{bad json",
    '{"corners":[[0,0],[120,0],[120,90],[0,90]],"aspect_ratio":1.3333333333333333,'
    '"aspect_ratio":1.3333333333333333,"output_width_px":120}',
    '{"corners":[[0,0],[120,0],[120,90],[0,90]],"aspect_ratio":NaN,"output_width_px":120}',
    '{"corners":[[0,0],[120,0],[120,90],[0,90]],"aspect_ratio":Infinity,"output_width_px":120}',
])
def test_perspective_json_is_strict_before_job_creation(upload_app, endpoint, value):
    harness = upload_app
    fields = {"perspective": value}
    if endpoint == "/jobs":
        fields["prepared_scale_reference"] = json.dumps(scale_reference())
    response = harness.client.post(
        endpoint, data=fields, files={"file": ("plan.png", harness.image, "image/png")},
    )

    assert response.status_code == 400, response.text
    assert "perspective" in response.json()["detail"]
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("endpoint", ["/prepare-perspective", "/jobs"])
@pytest.mark.parametrize("value", [
    '{"corners":[[0,0],[120,0],[120,90],[0,90]],"aspect_ratio":1e999,"output_width_px":120}',
    json.dumps({**rectangle_spec(), "unknown": 1}),
    json.dumps({**rectangle_spec(), "output_width_px": 120.0}),
    json.dumps({**rectangle_spec(), "output_width_px": True}),
    json.dumps({**rectangle_spec(), "corners": [[0, 0], [120, 90], [120, 0], [0, 90]]}),
])
def test_perspective_geometry_is_validated_before_analysis(upload_app, endpoint, value):
    harness = upload_app
    fields = {"perspective": value}
    if endpoint == "/jobs":
        fields["prepared_scale_reference"] = json.dumps(scale_reference())
    response = harness.client.post(
        endpoint, data=fields, files={"file": ("plan.png", harness.image, "image/png")},
    )

    assert response.status_code == 400, response.text
    assert "perspective" in response.json()["detail"]
    if endpoint == "/prepare-perspective":
        assert_no_job_or_temporary_upload(harness)
    else:
        assert not harness.calls
        assert_rejected_job_has_no_upload(harness)


@pytest.mark.parametrize("endpoint", ["/prepare-perspective", "/jobs"])
@pytest.mark.parametrize("field", ["unknown", "perspective", "file"])
def test_perspective_endpoints_reject_unknown_and_duplicate_multipart_fields(
    upload_app, endpoint, field,
):
    harness = upload_app
    parts = [("file", ("plan.png", harness.image, "image/png")),
             ("perspective", (None, json.dumps(rectangle_spec())))]
    if endpoint == "/jobs":
        parts.append(("prepared_scale_reference", (None, json.dumps(scale_reference()))))
    parts.append((field, ("extra.png", harness.image, "image/png") if field == "file"
                  else (None, json.dumps(rectangle_spec()))))
    response = harness.client.post(endpoint, files=parts)

    assert response.status_code == 400, response.text
    assert "unexpected or duplicate multipart field" in response.json()["detail"]
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("field,value", [
    ("rotation_quarter_turns", ""), ("rotation_quarter_turns", "4"),
    ("straighten_degrees", ""), ("straighten_degrees", "NaN"),
    ("straighten_degrees", "15.01"),
])
def test_preview_rejects_invalid_orientation_and_cleans_upload(upload_app, field, value):
    harness = upload_app
    response = harness.client.post(
        "/prepare-perspective", data={"perspective": json.dumps(rectangle_spec()), field: value},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 400, response.text
    assert field in response.json()["detail"]
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("value", ["", " ", ".01", "not a number", ("scale.txt", b".01")])
def test_perspective_rejects_any_manual_scale_field(upload_app, value):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data=perspective_fields(),
        files={
            "file": ("plan.png", harness.image, "image/png"),
            "manual_scale": (None, value) if isinstance(value, str) else value,
        },
    )
    assert response.status_code == 400, response.text
    assert "manual_scale cannot be used with perspective" in response.json()["detail"]
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("value,expected", [("", None), (" .01 ", 0.01)])
def test_legacy_upload_converts_optional_manual_scale(upload_app, value, expected):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data={"manual_scale": value},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 200, response.text
    assert harness.calls[0][3] == expected


@pytest.mark.parametrize("value", [" ", "not a number"])
def test_legacy_upload_keeps_numeric_manual_scale_validation(upload_app, value):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data={"manual_scale": value},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 422, response.text
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "manual_scale"]
    assert error["type"] == "float_parsing"
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("fields", [
    {"perspective": json.dumps(rectangle_spec())},
    {"prepared_scale_reference": json.dumps(scale_reference())},
])
def test_job_perspective_and_fresh_scale_reference_are_required_together(upload_app, fields):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data=fields, files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 400, response.text
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("value", [
    "", "null", "[]", '{"points":[[10,45],[110,45]],"distance_m":5,"distance_m":6}',
    '{"points":[[10,45],[110,45]],"distance_m":NaN}',
    '{"points":[[10,45],[110,45]],"distance_m":-Infinity}',
])
def test_prepared_scale_json_is_strict_before_job_creation(upload_app, value):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data={**perspective_fields(), "prepared_scale_reference": value},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 400, response.text
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("value", [
    json.dumps({**scale_reference(), "unknown": 1}),
    json.dumps({**scale_reference(), "distance_m": True}),
    json.dumps({**scale_reference(), "distance_m": 0}),
    json.dumps({"points": [[10, 45], [10, 45]], "distance_m": 5}),
    json.dumps({"points": [[10, 45], [121, 45]], "distance_m": 5}),
])
def test_prepared_scale_reference_is_validated_before_analysis(upload_app, value):
    harness = upload_app
    response = harness.client.post(
        "/jobs", data={**perspective_fields(), "prepared_scale_reference": value},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 400, response.text
    assert not harness.calls
    assert_rejected_job_has_no_upload(harness)


def test_duplicate_prepared_scale_reference_is_rejected(upload_app):
    harness = upload_app
    fields = perspective_fields()
    response = harness.client.post(
        "/jobs", files=[("file", ("plan.png", harness.image, "image/png")),
                        *[(name, (None, value)) for name, value in fields.items()],
                        ("prepared_scale_reference", (None, fields["prepared_scale_reference"]))],
    )
    assert response.status_code == 400
    assert "duplicate" in response.json()["detail"]
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("endpoint", ["/prepare-perspective", "/jobs"])
def test_corners_are_validated_in_actual_decoded_frame_after_exif_and_rotation(
    upload_app, endpoint,
):
    harness = upload_app
    # Stored JPEG is 120x90; EXIF makes it 90x120; the extra quarter turn
    # makes the corner frame 120x90 again. Ignoring either step rejects it.
    original = image_bytes(format="JPEG", exif_orientation=6)
    fields = {"perspective": json.dumps(rectangle_spec()), "rotation_quarter_turns": "1"}
    if endpoint == "/jobs":
        fields["prepared_scale_reference"] = json.dumps(scale_reference())
    response = harness.client.post(
        endpoint, data=fields, files={"file": ("plan.jpg", original, "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    if endpoint == "/prepare-perspective":
        assert_no_job_or_temporary_upload(harness)
    else:
        assert harness.calls[0][1].read_bytes() == original

    before = len(harness.calls)
    # These corners fit the stored header but exceed the actual frame after
    # EXIF when no corrective quarter turn is requested.
    fields["rotation_quarter_turns"] = "0"
    rejected = harness.client.post(
        endpoint, data=fields, files={"file": ("plan.jpg", original, "image/jpeg")},
    )
    assert rejected.status_code == 400, rejected.text
    assert len(harness.calls) == before


@pytest.mark.parametrize("turns,degrees", [(0, 0), (1, 0), (1, 7.5)])
def test_job_crop_is_rectified_and_reference_is_pre_crop_and_original_is_preserved(
    upload_app, turns, degrees,
):
    harness = upload_app
    ow, oh = prepared_dimensions(120, 90, turns, degrees)
    spec = rectangle_spec(ow, oh, output_width=240, aspect_ratio=2)
    # Both reference endpoints are outside the selected crop, but remain
    # valid in the full 240x120 rectified frame.
    reference = {"points": [[0, 60], [240, 60]], "distance_m": 6}
    crop = (180, 80, 60, 40)
    fields = perspective_fields(spec, reference)
    fields.update(dict(zip(("crop_x", "crop_y", "crop_width", "crop_height"), map(str, crop))))
    fields.update(rotation_quarter_turns=str(turns), straighten_degrees=str(degrees))
    response = harness.client.post(
        "/jobs", data=fields, files={"file": ("plan.png", harness.image, "image/png")},
    )

    assert response.status_code == 200, response.text
    args = harness.calls[0]
    assert args[-5:] == (crop, turns, degrees, spec, reference)
    assert args[3] is None
    assert args[1].read_bytes() == harness.image
    assert args[1].suffix == ".png"

    fields["crop_width"] = "61"
    rejected = harness.client.post(
        "/jobs", data=fields, files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert rejected.status_code == 400, rejected.text
    assert len(harness.calls) == 1
    assert_rejected_job_has_no_upload(harness)


@pytest.mark.parametrize("payload", [b"", b"not an image"])
def test_preview_cleans_temporary_files_for_invalid_images(upload_app, payload):
    harness = upload_app
    response = harness.client.post(
        "/prepare-perspective", data={"perspective": json.dumps(rectangle_spec())},
        files={"file": ("plan.png", payload, "image/png")},
    )
    assert response.status_code == 400, response.text
    assert_no_job_or_temporary_upload(harness)


def test_preview_cleans_temporary_files_if_warp_fails(upload_app, monkeypatch):
    harness = upload_app

    def fail_warp(*args, **kwargs):
        raise ValueError("simulated invalid warp")

    monkeypatch.setattr(api_app, "warp_perspective", fail_warp)
    response = harness.client.post(
        "/prepare-perspective", data={"perspective": json.dumps(rectangle_spec())},
        files={"file": ("plan.png", harness.image, "image/png")},
    )
    assert response.status_code == 400
    assert harness.saved_uploads
    assert_no_job_or_temporary_upload(harness)


@pytest.mark.parametrize("enabled", [False, True])
def test_analysis_worker_only_adds_perspective_arguments_for_rectification(
    tmp_path, monkeypatch, enabled,
):
    config = AppConfig(ai=AISettings(gemini_enabled=False))
    captured = []
    marker = object()

    def analyze(*args, **kwargs):
        captured.append((args, kwargs))
        return marker

    exported = []
    monkeypatch.setattr(api_app, "analyze_image", analyze)
    monkeypatch.setattr(api_app, "export_simple_glb", lambda *args, **kwargs: exported.append(args))
    source, staging = tmp_path / "original.png", tmp_path / "staging"
    spec, reference = (rectangle_spec(), scale_reference()) if enabled else (None, None)
    extra = (spec, reference) if enabled else ()
    api_app._analysis_worker_entry(source, staging, config.model_dump(mode="json"),
                                   None, (0, 0, 120, 90), 1, 7.5, *extra)

    assert captured[0][0][:2] == (source, staging)
    expected = {"manual_scale": None, "require_ai_success": False,
                "crop_rect": (0, 0, 120, 90), "rotation_quarter_turns": 1,
                "straighten_degrees": 7.5}
    if enabled:
        expected.update(perspective=spec, prepared_scale_reference=reference)
    assert captured[0][1] == expected
    assert exported[0][:2] == (marker, staging / "building.glb")


@pytest.mark.parametrize("enabled", [False, True])
def test_spawn_configuration_passes_rectification_without_changing_legacy_args(
    tmp_path, monkeypatch, enabled,
):
    runner = LocalJobRunner(AppConfig(paths=PathSettings(work_root=tmp_path)))
    captured = []

    def process(**kwargs):
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(runner, "_analysis_context", SimpleNamespace(Process=process))
    source, staging = tmp_path / "original.png", tmp_path / "staging"
    spec, reference = (rectangle_spec(), scale_reference()) if enabled else (None, None)
    extra = (spec, reference) if enabled else ()
    try:
        runner._new_analysis_process(source, staging, runner.config, None, None, 1, 7.5, *extra)
        args = captured[0]["args"]
        assert args[:2] == (source, staging)
        assert args[3:7] == (None, None, 1, 7.5)
        assert args[7:] == extra
        assert captured[0]["target"] is api_app._analysis_worker_entry
        assert captured[0]["daemon"] is True
    finally:
        runner.close()


def test_spawned_perspective_upload_publishes_v3_calibration_and_preserves_original(
    tmp_path, monkeypatch,
):
    config = AppConfig(
        paths=PathSettings(work_root=tmp_path / "jobs"),
        limits=LimitSettings(processing_timeout_seconds=30, max_concurrent_analyses=1),
        ai=AISettings(gemini_enabled=False),
    )
    config.ocr.enabled = False
    config.preprocessing.max_side_px = 160
    monkeypatch.setattr(api_app, "load_config", lambda: config)
    image = Image.new("RGB", (240, 180), "white")
    ImageDraw.Draw(image).rectangle((20, 20, 220, 160), outline="black", width=8)
    original = image_bytes(image)
    ow, oh = prepared_dimensions(240, 180, 1, 7.5)
    spec = rectangle_spec(ow, oh, output_width=240, aspect_ratio=4 / 3)
    reference = {"points": [[40, 90], [200, 90]], "distance_m": 8}
    fields = {**perspective_fields(spec, reference), "rotation_quarter_turns": "1",
              "straighten_degrees": "7.5", "use_gemini": "false",
              "crop_x": "0", "crop_y": "0", "crop_width": "240", "crop_height": "180"}
    app = api_app.create_app()
    with TestClient(app) as client:
        response = client.post(
            "/jobs", data=fields, files={"file": ("plan.png", original, "image/png")},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 30
        terminal = app.state.runner.snapshot(job_id)
        while terminal.status in {"created", "processing"} and time.monotonic() < deadline:
            time.sleep(.02)
            terminal = app.state.runner.snapshot(job_id)
        assert terminal.status == "needs_review", terminal.message
        assert terminal.glb_source == "preview"
        job_dir = config.paths.work_root / job_id
        assert (job_dir / "building.glb").read_bytes()[:4] == b"glTF"
        saved = FloorPlanModel.load_json(job_dir / "floorplan.optimized.json")
        metadata = saved.metadata["image_preparation"]
        assert metadata["version"] == 3
        assert metadata["rotation_quarter_turns"] == 1
        assert metadata["straighten_degrees"] == 7.5
        audit = metadata["prepared_scale_reference"]
        assert audit["points"] == reference["points"]
        assert audit["distance_m"] == 8
        assert audit["pixels_per_metre"] == 20
        assert audit["analysis_pixels_per_metre"] == pytest.approx(20 * 2 / 3)
        assert saved.pixels_per_metre == pytest.approx(audit["analysis_pixels_per_metre"])
        assert client.get(f"/jobs/{job_id}/original-image").content == original
        assert (job_dir / "debug" / "01_original_roi.png").is_file()
        assert not list(job_dir.glob(".analysis.*"))


@pytest.mark.parametrize("tamper", [False, True])
def test_correction_retains_server_rectification_and_nested_scale_audit(
    tmp_path, monkeypatch, tamper,
):
    monkeypatch.setattr(api_app, "load_config", lambda: AppConfig(paths=PathSettings(work_root=tmp_path)))
    job_id = "perspective-correction"
    job_dir = tmp_path / job_id
    (job_dir / "debug").mkdir(parents=True)
    source = job_dir / "original.png"
    source.write_bytes(image_bytes())
    roi_path = job_dir / "debug" / "01_original_roi.png"
    Image.new("RGB", (120, 90), "white").save(roi_path)
    frame = perspective_frame(120, 90, rectangle_spec())
    roi = detect_plan_roi(np.zeros((90, 120, 3), dtype=np.uint8),
                          crop_rect=(0, 0, 120, 90), padding_ratio=0)
    metadata = rectified_preparation_metadata(frame, roi.roi, 120, 90)
    metadata["prepared_scale_reference"] = {
        **scale_reference(), "measured_px": 100, "pixels_per_metre": 20,
        "analysis_points": [[10, 45], [110, 45]], "analysis_measured_px": 100,
        "analysis_pixels_per_metre": 20,
    }
    model = FloorPlanModel.load_json(Path("tests/fixtures/sample_floorplan.json"))
    model.plan_roi = roi.roi
    model.metadata.update(image_preparation=metadata, source_image=str(source), roi_image=str(roi_path))
    model.save_json(job_dir / "floorplan.optimized.json")
    (job_dir / "job.json").write_text(JobRecord(job_id=job_id, status="needs_review").model_dump_json())
    payload = model.model_dump(mode="json")
    payload["metadata"] = {}
    if tamper:
        altered = deepcopy(metadata)
        altered["rectification"]["corners"][0][0] = 999
        altered["prepared_scale_reference"]["distance_m"] = 999
        payload["metadata"] = {"image_preparation": altered, "source_image": "/fake.png"}
    with TestClient(api_app.create_app()) as client:
        response = client.post(f"/jobs/{job_id}/corrections", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["model"]["metadata"]["image_preparation"] == metadata
        corrected = FloorPlanModel.load_json(job_dir / "floorplan.corrected.json")
        assert corrected.metadata["image_preparation"] == metadata
        assert corrected.metadata["source_image"] == str(source)
