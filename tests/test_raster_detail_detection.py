from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from architecture_walkthrough.config import AppConfig
from architecture_walkthrough.pipeline import _classify_special_elements
from architecture_walkthrough.vision.providers import WallBandGeometryProvider
from architecture_walkthrough.vision.wall_detection import (
    WallBand,
    _components_to_bands,
    _suppress_repetitive_detail_bands,
    detect_wall_bands,
)


@pytest.mark.parametrize("transpose", [False, True])
def test_skewed_thin_detail_keeps_thick_perimeter_and_partitions(
    tmp_path: Path, transpose: bool,
) -> None:
    horizontal = np.zeros((700, 1000), dtype=np.uint8)
    vertical = np.zeros_like(horizontal)
    for y in range(80, 165, 12):
        cv2.line(horizontal, (100, y), (650, y + 4), 255, 3)
    # Substantial repeated partitions have similar endpoints and pitch. Their
    # real cross-sections, unlike skew-inflated hairlines, must remain walls.
    for y in range(300, 385, 20):
        cv2.line(horizontal, (100, y), (650, y + 4), 255, 13)
    cv2.rectangle(horizontal, (80, 45), (670, 58), 255, -1)
    cv2.rectangle(horizontal, (80, 190), (670, 203), 255, -1)
    cv2.rectangle(vertical, (80, 45), (92, 203), 255, -1)
    cv2.rectangle(vertical, (658, 45), (670, 203), 255, -1)
    if transpose:
        horizontal, vertical = vertical.T.copy(), horizontal.T.copy()
    paths = [tmp_path / "horizontal.png", tmp_path / "vertical.png"]
    for path, mask in zip(paths, (horizontal, vertical), strict=True):
        assert cv2.imwrite(str(path), mask)

    result = detect_wall_bands(*paths)

    assert len(result.rejected_detail_bands) == 8
    assert len(result.repetitive_detail_regions) == 1
    assert _classify_special_elements(result.repetitive_detail_regions, 50, 700) == []
    for band in result.rejected_detail_bands:
        assert band.thickness_px > 6  # The bounding box retains the raster drift.
        assert band.ink_thickness_px == 5
    orientation = "v" if transpose else "h"
    partitions = [
        band for band in result.bands
        if band.orientation == orientation
        and 295 <= (band.centerline[0] if transpose else band.centerline[1]) <= 390
    ]
    assert len(partitions) == 5
    # All four enclosure sides survive; no inferred line closes the interior.
    enclosure = [band for band in result.bands if band not in partitions]
    assert len(enclosure) == 4


def _horizontal_band(identifier: str, y: float, thickness: float = 4) -> WallBand:
    return WallBand(
        identifier, "h", (100, y - thickness / 2, 550, thickness),
        (100, y, 650, y), thickness, 1,
    )


def test_separate_regular_runs_are_detected_without_spanning_the_interruption() -> None:
    first = [_horizontal_band(f"first_{y}", y) for y in range(80, 129, 12)]
    second = [_horizontal_band(f"second_{y}", y) for y in range(182, 231, 12)]
    isolated = _horizontal_band("isolated", 151)

    kept, rejected, regions = _suppress_repetitive_detail_bands(
        [*first, isolated, *second], (700, 1000),
    )

    assert kept == [isolated]
    assert {band.id for band in rejected} == {band.id for band in [*first, *second]}
    assert len(regions) == 2
    assert all(not (region.rect[1] <= 151 <= region.rect[1] + region.rect[3]) for region in regions)


def test_sparse_parallel_outline_faces_remain_structural() -> None:
    faces = [_horizontal_band(f"face_{y}", y) for y in (80, 100, 240, 260, 400, 420)]

    kept, rejected, regions = _suppress_repetitive_detail_bands(faces, (700, 1000))

    assert kept == faces
    assert rejected == []
    assert regions == []


def test_measured_cross_section_does_not_change_component_geometry_or_thickness() -> None:
    mask = np.zeros((200, 700), dtype=np.uint8)
    cv2.line(mask, (50, 80), (600, 84), 255, 3)

    [band] = _components_to_bands(mask, "h", 40, 3, 30, "raw_")

    assert band.rect == (48, 78, 555, 9)
    assert band.centerline == (48, 82.5, 603, 82.5)
    assert band.thickness_px == 9
    assert band.ink_thickness_px == 5


def _detect_attached_detail(tmp_path, horizontal, ink, transpose=False):
    vertical = np.zeros_like(horizontal)
    if transpose:
        horizontal, vertical, ink = vertical.T, horizontal.T, ink.T
    layers = {}
    for key, mask in (
        ("horizontal_wall_band", horizontal),
        ("vertical_wall_band", vertical),
        ("dark_structural_stroke", ink),
    ):
        layers[key] = tmp_path / f"{key}.png"
        assert cv2.imwrite(str(layers[key]), mask)
    return WallBandGeometryProvider().detect(layers, None, AppConfig())


@pytest.mark.parametrize("transpose", [False, True])
def test_attached_details_preserve_the_measured_partition_only(tmp_path, transpose):
    mask = np.zeros((700, 1000), dtype=np.uint8)
    mask[285:301, 105:775] = 255
    mask[225:285, 189:269] = 255
    mask[299:345, 511:634] = 255
    ink = mask.copy()
    ink[285:301, 105:111] = 0  # Dilation extends beyond the real endpoint.

    result = _detect_attached_detail(tmp_path, mask, ink, transpose)

    [band] = result.bands
    assert band.centerline == ((293, 111, 293, 775) if transpose else (111, 293, 775, 293))
    assert band.thickness_px == 16
    assert len(result.walls) == 1


@pytest.mark.parametrize("case", ["opening", "parallel", "fill", "weak", "short"])
def test_oversized_detail_needs_one_long_continuous_ink_stripe(tmp_path, case):
    mask = np.zeros((700, 1000), dtype=np.uint8)
    mask[285:301, 105:775] = 255
    mask[225:285, 189:269] = 255
    if case == "parallel":
        mask[225:241, 105:775] = 255
    if case == "fill":
        mask[225:301, 105:775] = 255
    if case == "short":
        mask[:, 284:] = 0
    ink = mask.copy()
    if case == "opening":
        ink[285:301, 420:449] = 0  # Raw gap bridged by the processed mask.
    if case == "weak":
        ink[289:301, 105:775] = 0

    assert not _detect_attached_detail(tmp_path, mask, ink).bands


def test_outer_detail_recovery_does_not_create_a_duplicate_wall(tmp_path):
    mask = np.zeros((700, 1000), dtype=np.uint8)
    mask[31:47, 105:775] = 255
    mask[47:117, 189:269] = 255

    result = _detect_attached_detail(tmp_path, mask, mask)

    assert len(result.repetitive_detail_regions) == 1
    assert len(result.walls) == 1


def test_long_dimension_rail_with_connected_labels_stays_out_of_the_layout(tmp_path):
    mask = np.zeros((700, 1000), dtype=np.uint8)
    mask[285:292, 35:965] = 255
    for x in (50, 380, 710):
        mask[235:285, x:x+80] = 255
    ink = mask.copy()
    ink[[285, 291], :] = 0

    assert not _detect_attached_detail(tmp_path, mask, ink).walls


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("detail", ["dimension", "narrow_room", "partition", "missing_return"])
def test_hairline_extensions_beyond_a_solid_wall(tmp_path, transpose, detail):
    horizontal = np.zeros((700, 1000), np.uint8)
    vertical = np.zeros_like(horizontal)
    horizontal[300:320, 150:750] = 255
    horizontal[380:384, 150:750] = 255
    vertical[100:384, 150:170] = 255
    vertical[100:384, 730:750] = 255
    ink = np.zeros_like(horizontal)
    ink[301:319, 151:749] = 255
    ink[381:383, 151:749] = 255
    ink[101:319, 151:169] = 255
    ink[101:319, 731:749] = 255
    ink[319:383, 151:153] = 255
    if detail != "missing_return":
        ink[319:383, 747:749] = 255
    if detail == "narrow_room":
        ink[319:383, 151:169] = 255
        ink[319:383, 731:749] = 255
    if detail == "partition":
        vertical[310:384, 425:440] = 255
        ink[310:384, 426:439] = 255
    if transpose:
        horizontal, vertical, ink = vertical.T, horizontal.T, ink.T
    paths = [tmp_path / name for name in ("h.png", "v.png", "ink.png")]
    for path, mask in zip(paths, (horizontal, vertical, ink), strict=True):
        assert cv2.imwrite(str(path), mask)

    result = detect_wall_bands(*paths[:2], structural_mask_path=paths[2])
    lines = {band.centerline for band in result.bands}
    if transpose:
        lines = {(y1, x1, y2, x2) for x1, y1, x2, y2 in lines}
    assert (150, 310, 750, 310) in lines
    if detail == "dimension":
        assert (150, 382, 750, 382) not in lines
        assert (160, 100, 160, 310) in lines
        assert (740, 100, 740, 310) in lines
    else:
        assert (150, 382, 750, 382) in lines
        assert (160, 100, 160, 384) in lines
