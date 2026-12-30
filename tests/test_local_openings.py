from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from architecture_walkthrough.config import GeometryDefaults, OpeningDetectionSettings
from architecture_walkthrough.geometry.models import Point2D, WallSegment
from architecture_walkthrough.geometry.wall_graph import enumerate_faces
from architecture_walkthrough.vision.local_openings import build_thin_line_mask, detect_local_openings
from architecture_walkthrough.vision.preprocessing import preprocess_array

PPM = 50.0
HEIGHT = 300
WIDTH = 520
SETTINGS = OpeningDetectionSettings()
DEFAULTS = GeometryDefaults()


def _wall(wall_id: str, x1: float, y1: float, x2: float, y2: float) -> WallSegment:
    return WallSegment(id=wall_id, start=Point2D(x=x1, y=y1), end=Point2D(x=x2, y=y2), thickness_m=0.16)


def _blank() -> np.ndarray:
    return np.zeros((HEIGHT, WIDTH), dtype=np.uint8)


def _color_swing(center: tuple[int, int]) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    cx, cy = center
    points = np.array(
        [
            (cx, cy - 28),
            (cx + 28, cy),
            (cx, cy + 28),
            (cx - 28, cy),
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], False, (0, 0, 255), 2)
    for offset in (-14, -7, 0, 7, 14):
        cv2.line(
            image,
            (cx - 20 + abs(offset), cy + offset),
            (cx + offset, cy - 20 + abs(offset)),
            (0, 0, 255),
            1,
        )
    return image


def _dark_wall_pair_with_gap() -> np.ndarray:
    # Horizontal wall at metre y=3.0 -> pixel row 150; gap 0.9 m between x px 200..245.
    dark = _blank()
    cv2.rectangle(dark, (50, 146), (200, 154), 255, -1)
    cv2.rectangle(dark, (245, 146), (450, 154), 255, -1)
    return dark


def _walls_pair() -> list[WallSegment]:
    return [_wall("w0", 1.0, 3.0, 4.0, 3.0), _wall("w1", 4.9, 3.0, 9.0, 3.0)]


def test_gap_with_swing_arc_is_a_door_with_hinge_and_merged_wall() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    # Quarter arc hinged at the gap's right end, sweeping up in image space.
    cv2.ellipse(thin, (245, 150), (45, 45), 0, 180, 270, 255, 2)
    result = detect_local_openings(_walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert len(result.walls) == 1
    merged = result.walls[0]
    assert merged.id == "w0"
    assert merged.start.x == pytest.approx(1.0)
    assert merged.end.x == pytest.approx(9.0)

    assert len(result.doors) == 1 and not result.windows
    door = result.doors[0]
    assert door.wall_id == "w0"
    assert door.start_offset_m == pytest.approx(3.0, abs=0.05)
    assert door.end_offset_m == pytest.approx(3.9, abs=0.05)
    assert "swing_arc" in door.evidence_source
    assert door.hinge_side == "end"
    assert door.confidence > 0.5
    assert not result.ambiguous


def test_gap_with_parallel_lines_is_a_window() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    for row in (147, 150, 153):
        cv2.line(thin, (200, row), (245, row), 255, 1)
    result = detect_local_openings(_walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert len(result.windows) == 1 and not result.doors
    window = result.windows[0]
    assert "parallel_lines" in window.evidence_source
    assert window.start_offset_m == pytest.approx(3.0, abs=0.05)
    assert window.sill_height_m == DEFAULTS.sill_height_m


def test_single_thin_line_does_not_masquerade_as_a_window() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    cv2.line(thin, (200, 150), (245, 150), 255, 1)

    result = detect_local_openings(_walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert not result.windows and not result.doors
    assert len(result.ambiguous) == 1


def test_single_strong_glazing_track_can_confirm_external_window() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    cv2.line(thin, (200, 147), (245, 147), 255, 2)
    walls = [
        wall.model_copy(update={"external": True, "wall_type": "external"})
        for wall in _walls_pair()
    ]

    result = detect_local_openings(walls, dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert len(result.windows) == 1
    assert "external_glazing_line" in result.windows[0].evidence_source


def test_bare_gap_remains_ambiguous_and_does_not_merge_walls() -> None:
    dark = _dark_wall_pair_with_gap()
    result = detect_local_openings(_walls_pair(), dark, _blank(), PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert len(result.walls) == 2
    assert not result.doors and not result.windows
    assert len(result.ambiguous) == 1
    candidate = result.ambiguous[0]
    assert candidate.kind == "ambiguous"
    assert candidate.width_m == pytest.approx(0.9)
    assert candidate.evidence == ("wall_gap",)


def test_colored_diagonal_swing_symbol_confirms_nearby_wall_gap() -> None:
    result = detect_local_openings(
        _walls_pair(),
        _dark_wall_pair_with_gap(),
        _blank(),
        PPM,
        HEIGHT,
        SETTINGS,
        DEFAULTS,
        color_image=_color_swing((230, 180)),
    )

    assert len(result.doors) == 1
    assert "colored_swing_symbol" in result.doors[0].evidence_source
    assert len(result.walls) == 1


def test_colored_swing_can_confirm_perpendicular_corner_door_gap() -> None:
    walls = [
        _wall("vertical", 4.0, 1.0, 4.0, 2.5),
        _wall("bottom", 1.0, 3.4, 5.0, 3.4),
    ]
    result = detect_local_openings(
        walls,
        _blank(),
        _blank(),
        PPM,
        HEIGHT,
        SETTINGS,
        DEFAULTS,
        color_image=_color_swing((170, 152)),
    )

    assert len(result.doors) == 1
    assert "perpendicular_endpoint_gap" in result.doors[0].evidence_source
    extended = next(wall for wall in result.walls if wall.id == "vertical")
    assert max(extended.start.y, extended.end.y) == pytest.approx(3.4)


def test_weak_symbol_noise_does_not_confirm_or_merge_gap() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    # A few pixels near a possible hinge are not enough to meet the configured
    # swing-arc or glazing-line coverage thresholds.
    cv2.line(thin, (245, 145), (250, 140), 255, 1)

    result = detect_local_openings(_walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert len(result.walls) == 2
    assert not result.doors and not result.windows
    assert len(result.ambiguous) == 1


def test_barely_threshold_arc_without_leaf_remains_ambiguous() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    # A short curve can occur on furniture or a fixture near the wall. It
    # should not confirm a door without either a strong quarter arc or leaf.
    cv2.ellipse(thin, (245, 150), (45, 45), 0, 210, 225, 255, 2)

    result = detect_local_openings(_walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert not result.doors
    assert len(result.walls) == 2
    assert result.ambiguous


def test_interior_mask_break_on_single_wall_is_detected() -> None:
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    cv2.ellipse(thin, (245, 150), (45, 45), 0, 180, 270, 255, 2)
    walls = [_wall("w0", 1.0, 3.0, 9.0, 3.0)]
    result = detect_local_openings(walls, dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert len(result.doors) == 1
    door = result.doors[0]
    assert door.start_offset_m == pytest.approx(3.0, abs=0.1)
    assert door.end_offset_m == pytest.approx(3.9, abs=0.1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("symbol", ["door", "glazing", "outline", "unflanked", "single", "crossing"])
def test_drawn_frame_inside_a_solid_wall_requires_distinct_symbol_evidence(symbol, reverse):
    dark = _blank()
    thin = _blank()
    cv2.rectangle(dark, (50, 146), (449, 154), 255, -1)
    dark[146:155, 200:260] = 0
    dark[146, 200:260] = 255
    if symbol != "single":
        dark[154, 200:260] = 255
    if symbol in {"glazing", "unflanked", "crossing"}:
        dark[150, 200:260] = 255
    if symbol == "unflanked":
        dark[147:154, 50:200] = 0
    if symbol == "door":
        cv2.ellipse(thin, (200, 146), (60, 60), 0, 270, 360, 255, 2)
    walls = [_wall("main", 9, 3, 1, 3) if reverse else _wall("main", 1, 3, 9, 3)]
    if symbol == "crossing":
        walls.append(_wall("partition", 4.6, 3, 4.6, 5))
    result = detect_local_openings(walls, dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert len(result.doors) == int(symbol == "door")
    assert len(result.windows) == int(symbol == "glazing")
    for opening in result.doors + result.windows:
        assert opening.center.x == pytest.approx(4.6, abs=.03)
        assert opening.width_m == pytest.approx(1.2, abs=.03)
        assert opening.wall_id == "main"
    if symbol == "door":
        assert result.doors[0].hinge_side == ("end" if reverse else "start")
        assert result.doors[0].swing_side == ("right" if reverse else "left")


def test_confirmed_opening_lets_rooms_close_across_the_gap() -> None:
    dark = _blank()
    thin = _blank()
    # Square room 1..9 / 1..5 metres with a divider at x=5 broken by a door gap.
    walls = [
        _wall("w0", 1, 1, 9, 1),
        _wall("w1", 9, 1, 9, 5),
        _wall("w2", 9, 5, 1, 5),
        _wall("w3", 1, 5, 1, 1),
        _wall("w4", 5, 1, 5, 2.5),
        _wall("w5", 5, 3.4, 5, 5),
    ]
    for wall in walls:
        p0 = (int(wall.start.x * PPM), int(HEIGHT - wall.start.y * PPM))
        p1 = (int(wall.end.x * PPM), int(HEIGHT - wall.end.y * PPM))
        cv2.line(dark, p0, p1, 255, 8)
    # Erase the doorway span from the divider and draw its swing arc.
    cv2.rectangle(dark, (int(5 * PPM) - 6, int(HEIGHT - 3.4 * PPM)), (int(5 * PPM) + 6, int(HEIGHT - 2.5 * PPM)), 0, -1)
    cv2.ellipse(thin, (int(5 * PPM), int(HEIGHT - 2.5 * PPM)), (45, 45), 0, 180, 270, 255, 2)

    result = detect_local_openings(walls, dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert len(result.doors) == 1
    faces = enumerate_faces(result.walls, result.doors, result.windows)
    assert len(faces.faces) == 2


def test_no_walls_yields_empty_result() -> None:
    result = detect_local_openings([], _blank(), _blank(), PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert result.walls == [] and result.doors == [] and result.windows == []


def test_thin_line_mask_excludes_bold_structure() -> None:
    adaptive = _blank()
    dark = _blank()
    cv2.rectangle(adaptive, (50, 146), (450, 154), 255, -1)  # everything drawn
    cv2.rectangle(dark, (50, 146), (450, 154), 255, -1)  # bold walls
    cv2.line(adaptive, (100, 200), (200, 200), 255, 1)  # a thin annotation
    thin = build_thin_line_mask(adaptive, dark)
    assert thin[200, 150] > 0
    assert thin[150, 250] == 0


@pytest.mark.parametrize("symbol", ["none", "arc", "glazing", "colored_swing"])
def test_jpeg_source_ink_distinguishes_plain_gaps_from_opening_symbols(
    tmp_path: Path, symbol: str,
) -> None:
    # A slightly uneven, compressed white background becomes dark texture
    # after histogram equalization. Opening evidence must still come from ink.
    rng = np.random.default_rng(7)
    background = np.linspace(240, 255, WIDTH)[None, :] + rng.normal(0, 2, (HEIGHT, WIDTH))
    source = cv2.cvtColor(np.clip(background, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for start, end in (((50, 146), (200, 154)), ((245, 146), (450, 154))):
        cv2.rectangle(source, start, end, (0, 0, 0), 2)
    if symbol == "arc":
        cv2.ellipse(source, (245, 150), (45, 45), 0, 180, 270, (0, 0, 0), 2)
    elif symbol == "glazing":
        for row in (147, 150, 153):
            cv2.line(source, (200, row), (245, row), (0, 0, 0), 1)
    elif symbol == "colored_swing":
        colored = _color_swing((230, 180))
        source[np.min(colored, axis=2) < 255] = colored[np.min(colored, axis=2) < 255]
    encoded, jpeg = cv2.imencode(".jpg", source, [cv2.IMWRITE_JPEG_QUALITY, 65])
    assert encoded
    source = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    preprocessing = preprocess_array(source, tmp_path)
    adaptive = cv2.imread(str(preprocessing.layers["adaptive_binary"]), cv2.IMREAD_GRAYSCALE)
    dark = cv2.imread(str(preprocessing.layers["dark_structural_stroke"]), cv2.IMREAD_GRAYSCALE)
    fixtures = cv2.imread(str(preprocessing.layers["furniture_fixture_mask"]), cv2.IMREAD_GRAYSCALE)
    thin = build_thin_line_mask(adaptive, dark, fixtures, source_image_bgr=source)

    result = detect_local_openings(
        _walls_pair(), dark, thin, PPM, HEIGHT, SETTINGS, DEFAULTS, color_image=source,
    )

    assert len(result.doors) == (1 if symbol in {"arc", "colored_swing"} else 0)
    assert len(result.windows) == (1 if symbol == "glazing" else 0)
    assert len(result.walls) == (2 if symbol == "none" else 1)
    if symbol == "none":
        assert len(result.ambiguous) == 1


def test_counter_outline_does_not_extend_wall_to_perpendicular_boundary() -> None:
    walls = [
        _wall("vertical", 4.0, 1.0, 4.0, 2.5),
        _wall("bottom", 1.0, 3.4, 5.0, 3.4),
    ]
    thin = _blank()
    # A cabinet's parallel front/back edges between the endpoint and the
    # boundary are not glazing in a missing wall.
    for column in (197, 200, 203):
        cv2.line(thin, (column, 130), (column, 175), 255, 1)

    result = detect_local_openings(walls, _blank(), thin, PPM, HEIGHT, SETTINGS, DEFAULTS)

    assert not result.doors and not result.windows
    assert result.walls == sorted(walls, key=lambda wall: str(wall.id))


def test_localized_curve_with_leaf_does_not_confirm_quarter_swing() -> None:
    thin = _blank()
    # A counter/fixture curve covers half the proposed swing, with a line at
    # the proposed hinge. Total coverage alone used to accept it as a door.
    cv2.ellipse(thin, (245, 150), (45, 45), 0, 207, 243, 255, 2)
    cv2.line(thin, (245, 150), (245, 105), 255, 2)

    result = detect_local_openings(
        _walls_pair(), _dark_wall_pair_with_gap(), thin, PPM, HEIGHT, SETTINGS, DEFAULTS,
    )

    assert not result.doors and not result.windows
    assert len(result.walls) == 2
    assert len(result.ambiguous) == 1


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("hinge_at_start", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_wall_gap_leaf_opens_toward_measured_arc(vertical, hinge_at_start, reverse):
    from architecture_walkthrough.scene.door_builder import door_meshes

    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    hinge_x = 200 if hinge_at_start else 245
    first = 270 if hinge_at_start else 180
    cv2.ellipse(thin, (hinge_x, 150), (45, 45), 0, first, first + 90, 255, 2)
    # Transposing the raster puts the swing on the west side of a vertical wall.
    if vertical:
        dark, thin = dark.T.copy(), thin.T.copy()
        wall = _wall("host", 3, 1.4, 3, 9.4)
    else:
        wall = _wall("host", 1, 3, 9, 3)
    if reverse:
        wall = wall.model_copy(update={"start": wall.end, "end": wall.start})
    result = detect_local_openings([wall], dark, thin, PPM, dark.shape[0], SETTINGS, DEFAULTS)
    door, = result.doors
    leaf, _ = door_meshes(wall, door, (255, 255, 255, 255))
    expected = (2.55, (WIDTH - hinge_x) / PPM) if vertical else (hinge_x / PPM, 3.45)
    assert leaf.centroid[:2] == pytest.approx(expected, abs=0.04)


@pytest.mark.parametrize("extend_start", [False, True])
def test_corner_door_hinge_uses_extended_wall_direction(extend_start):
    # The endpoint gap is measured outward. The merged wall runs left to right.
    start = 2.0 if extend_start else 6.0
    wall = _wall("source", 2.9, 3, 6, 3)
    boundary_x = start if extend_start else start + 0.9
    boundary = _wall("target", boundary_x, 1, boundary_x, 5)
    thin = _blank()
    cv2.ellipse(thin, (round(start * PPM), 150), (45, 45), 0, 270, 360, 255, 2)
    result = detect_local_openings([wall, boundary], _blank(), thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    door, = result.doors
    assert door.hinge_side == "start"
    assert door.swing_side == "left"


def test_extending_wall_start_does_not_move_an_already_confirmed_door():
    walls = [
        _wall("host", 2.9, 3, 5, 3),
        _wall("continuation", 5.9, 3, 9, 3),
        _wall("boundary", 2, 1, 2, 5),
    ]
    thin = _blank()
    for x in (100, 250):
        cv2.ellipse(thin, (x, 150), (45, 45), 0, 270, 360, 255, 2)

    result = detect_local_openings(walls, _blank(), thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert sorted(door.center.x for door in result.doors) == pytest.approx([2.45, 5.45])


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("symbol", ["hatching", "filled_detail", "thin_arc"])
def test_swing_arc_must_stand_out_from_surrounding_ink(vertical, symbol):
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    if symbol == "thin_arc":
        cv2.ellipse(thin, (200, 150), (45, 45), 0, 270, 360, 255, 1)
        thin = cv2.dilate(thin, np.ones((3, 3), dtype=np.uint8))
    elif symbol == "filled_detail":
        thin[98:144, 195:253] = 255
    else:
        for x in range(194, 254, 5):
            thin[98:144, x:x + 3] = 255
    # A straight counter edge alone should not turn dense texture into a swing.
    cv2.line(thin, (200, 150), (200, 105), 255, 1)
    walls = _walls_pair()
    if vertical:
        dark, thin = dark.T.copy(), thin.T.copy()
        walls = [_wall("w0", 3, 1.4, 3, 5.5), _wall("w1", 3, 6.4, 3, 9.4)]
    result = detect_local_openings(walls, dark, thin, PPM, dark.shape[0], SETTINGS, DEFAULTS)
    assert len(result.doors) == int(symbol == "thin_arc")
    assert not result.windows
    assert len(result.walls) == (1 if symbol == "thin_arc" else 2)


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("symbol", ["solid_band", "hatching", "glazing"])
def test_internal_gap_requires_separated_glazing_strokes_even_after_dilation(external, symbol):
    thin = _blank()
    if symbol == "solid_band":
        thin[146:155, 200:246] = 255
    elif symbol == "hatching":
        for column in range(200, 246, 6):
            thin[143:158, column:column + 3] = 255
    else:
        thin[147:154:3, 200:246] = 255
    walls = [_wall("host", 1, 3, 9, 3).model_copy(update={"external": external})]
    image = cv2.cvtColor(255 - thin, cv2.COLOR_GRAY2BGR)
    dilated = cv2.dilate(thin, np.ones((3, 3), dtype=np.uint8))
    result = detect_local_openings(
        walls, _dark_wall_pair_with_gap(), dilated, PPM, HEIGHT, SETTINGS, DEFAULTS, color_image=image,
    )
    assert len(result.windows) == int(symbol == "glazing")
    assert not result.doors
    assert result.walls == walls
    assert len(result.ambiguous) == int(symbol != "glazing")


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("hinge_at_start", [False, True])
def test_door_swing_drawn_at_jamb_face_with_inset_leaf(vertical, hinge_at_start):
    dark = _dark_wall_pair_with_gap()
    thin = _blank()
    x, first = (200, 270) if hinge_at_start else (245, 180)
    # Half of a 0.24 m wall at 50 px/m is six pixels. The arc starts
    # at the inside face, and the leaf stops short of the far jamb.
    cv2.ellipse(thin, (x, 144), (42, 42), 0, first, first + 90, 255, 2)
    walls = _walls_pair()
    for wall in walls:
        wall.thickness_m = 0.24
    if vertical:
        dark, thin = dark.T.copy(), thin.T.copy()
        for wall in walls:
            for point in (wall.start, wall.end):
                point.x, point.y = 3, WIDTH / PPM - point.x

    result = detect_local_openings(walls, dark, thin, PPM, dark.shape[0], SETTINGS, DEFAULTS)
    door, = result.doors
    assert door.width_m == pytest.approx(0.9)
    assert door.hinge_side == ("start" if hinge_at_start != vertical else "end")
    assert door.swing_side == "left"
    assert "swing_arc" in door.evidence_source


@pytest.mark.parametrize("max_width", [0.75, 1.4])
def test_face_search_rejects_oversized_gap_or_short_offset_curve(max_width):
    thin = _blank()
    cv2.ellipse(thin, (200, 146), (41, 41), 0, 270, 360 if max_width < 0.9 else 318, 255, 2)
    settings = SETTINGS.model_copy(update={"max_door_width_m": max_width})
    result = detect_local_openings(_walls_pair(), _dark_wall_pair_with_gap(), thin, PPM, HEIGHT, settings, DEFAULTS)
    assert not result.doors
    assert len(result.walls) == 2


def test_offset_swing_cannot_extend_a_wall_to_an_unconfirmed_corner():
    walls = [_wall("source", 1, 3, 4, 3), _wall("boundary", 4.9, 1, 4.9, 5)]
    thin = _blank()
    cv2.ellipse(thin, (200, 146), (41, 41), 0, 270, 360, 255, 2)
    result = detect_local_openings(walls, _blank(), thin, PPM, HEIGHT, SETTINGS, DEFAULTS)
    assert not result.doors
    assert result.walls == sorted(walls, key=lambda w: str(w.id))
