from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from architecture_walkthrough.geometry.models import Point2D, WallSegment


@dataclass(frozen=True)
class WallBand:
    id: str
    orientation: str
    rect: tuple[float, float, float, float]
    centerline: tuple[float, float, float, float]
    thickness_px: float
    confidence: float
    external: bool = False
    # Raster drift inflates the bounding-box width of thin scanned strokes.
    # Detail recognition may use their measured cross-section; geometry and
    # every wall-pairing/fixture decision retain thickness_px above.
    ink_thickness_px: float | None = None


@dataclass(frozen=True)
class RepetitiveDetailRegion:
    """Dense, regularly spaced linework such as stair treads or hatching."""

    orientation: str
    rect: tuple[float, float, float, float]
    spacing_px: float
    line_count: int

    def is_stair_like(self) -> bool:
        """Separate tread fields from wide, shallow material hatching."""

        _x, _y, width, height = self.rect
        run_span = width if self.orientation == "h" else height
        progression_span = height if self.orientation == "h" else width
        if run_span <= 0 or progression_span <= 0:
            return False
        aspect = progression_span / run_span
        relative_pitch = self.spacing_px / run_span
        return 4 <= self.line_count <= 30 and 0.35 <= aspect <= 2.8 and 0.045 <= relative_pitch <= 0.35


@dataclass(frozen=True)
class FixtureDetailRegion:
    """A closed shallow footprint with a thin front and structural backing.

    This is evidence for a built-in fixture, not a furniture type prediction.
    Its room context still needs to distinguish a cupboard from a counter.
    Coordinates remain in the detector's image-pixel coordinate system.
    """

    polygon: tuple[tuple[float, float], ...]
    front_band_ids: tuple[str, ...]
    max_depth_px: float
    confidence: float = 0.75


@dataclass(frozen=True)
class WallDetectionResult:
    bands: list[WallBand]
    walls: list[WallSegment]
    debug_overlay_path: Path | None = None
    repetitive_detail_regions: list[RepetitiveDetailRegion] = field(default_factory=list)
    rejected_detail_bands: list[WallBand] = field(default_factory=list)
    fixture_detail_regions: list[FixtureDetailRegion] = field(default_factory=list)
    rejected_fixture_bands: list[WallBand] = field(default_factory=list)


def _write_overlay(
    image_shape: tuple[int, int],
    bands: list[WallBand],
    debug_dir: Path | None,
    rejected_detail_bands: list[WallBand] | None = None,
    repetitive_detail_regions: list[RepetitiveDetailRegion] | None = None,
    fixture_detail_regions: list[FixtureDetailRegion] | None = None,
) -> Path | None:
    if debug_dir is None:
        return None
    debug_dir.mkdir(parents=True, exist_ok=True)
    overlay = np.full((image_shape[0], image_shape[1], 3), 255, dtype=np.uint8)
    for band in bands:
        x, y, w, h = band.rect
        color = (20, 120, 240) if band.orientation == "h" else (60, 170, 70)
        cv2.rectangle(overlay, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
        x1, y1, x2, y2 = band.centerline
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 1)
        cv2.putText(overlay, band.id, (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    for region in repetitive_detail_regions or []:
        x, y, w, h = region.rect
        cv2.rectangle(
            overlay,
            (int(round(x)), int(round(y))),
            (int(round(x + w)), int(round(y + h))),
            (180, 70, 180),
            2,
        )
        cv2.putText(
            overlay,
            f"detail x{region.line_count}",
            (int(round(x)), max(12, int(round(y)) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 70, 180),
            1,
        )
    for band in rejected_detail_bands or []:
        x1, y1, x2, y2 = band.centerline
        cv2.line(
            overlay,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (80, 80, 190),
            1,
        )
    for fixture_region in fixture_detail_regions or []:
        points = np.rint(fixture_region.polygon).astype(np.int32)
        cv2.polylines(overlay, [points], True, (170, 150, 10), 2)
        cv2.putText(
            overlay, "fixture", tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (170, 150, 10), 1,
        )
    path = debug_dir / "wall_band_overlay.png"
    cv2.imwrite(str(path), overlay)
    return path


def _measured_wall_core(
    component: np.ndarray,
    source_ink: np.ndarray,
    basis: int,
    min_thickness_px: float,
    max_thickness_px: float,
) -> tuple[int, int, int, int] | None:
    """Locate a single uninterrupted wall within a wider connected shape.

    Both arrays are oriented along the wall, with distance in columns. Short
    attached linework can make the bounding box much wider than the wall.
    Require one dominant stripe and check against ink before morphology so a
    filled-in opening or an entire hatched area cannot supply the evidence.
    """
    length = component.shape[1]
    stripes = _true_runs(component.mean(axis=1) >= 0.85, max_gap=0)
    if len(stripes) != 1:
        return None
    top, bottom = stripes[0]
    thickness = bottom - top
    if not max(min_thickness_px, 4, basis * 0.004) <= thickness <= max_thickness_px:
        return None

    stripe = component[top:bottom]
    raw = (source_ink[top:bottom] > 0) & stripe
    spans = _true_runs((stripe.mean(axis=0) >= 0.80) & raw.any(axis=0), max_gap=2)
    if not spans:
        return None
    start, end = max(spans, key=lambda span: span[1] - span[0])
    if end - start < max(0.85 * length, 20 * thickness):
        return None
    if stripe[:, start:end].mean() < 0.95 or raw[:, start:end].mean() < 0.55:
        return None
    # Very thin dimension rails can cross the whole drawing and acquire
    # thick tabs from labels. Only trust this fallback for substantial ink
    # (at least 10 cm across a 12 m span, independent of raster resolution).
    median_ink = float(np.median(raw[:, start:end].sum(axis=0)))
    if end - start > 120 * median_ink:
        return None
    return start, top, end - start, thickness


def _components_to_bands(
    mask: np.ndarray,
    orientation: str,
    min_length_px: float,
    min_thickness_px: float,
    max_thickness_px: float,
    prefix: str,
    *,
    source_ink: np.ndarray | None = None,
    outer_edges: tuple[WallBand, ...] = (),
) -> list[WallBand]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    bands: list[WallBand] = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        long_side = w if orientation == "h" else h
        thickness = h if orientation == "h" else w
        if long_side < min_length_px:
            continue
        if thickness < min_thickness_px:
            continue
        if thickness > max_thickness_px:
            basis = max(mask.shape)
            if source_ink is None or long_side < basis * 0.20:
                continue
            # The outer-detail detector already handles these components,
            # including their hatch exclusions and perpendicular side walls.
            if any(
                x <= edge.centerline[0] < x + w and y <= edge.centerline[1] < y + h
                for edge in outer_edges
            ):
                continue
            component = labels[y:y + h, x:x + w] == label
            raw = source_ink[y:y + h, x:x + w]
            core = _measured_wall_core(
                component if orientation == "h" else component.T,
                raw if orientation == "h" else raw.T,
                basis, min_thickness_px, max_thickness_px,
            )
            if core is None:
                continue
            start, offset, long_side, thickness = core
            if long_side < min_length_px:
                continue
            if orientation == "h":
                x, y, w, h = x + start, y + offset, long_side, thickness
            else:
                x, y, w, h = x + offset, y + start, thickness, long_side
            area = np.count_nonzero(labels[y:y + h, x:x + w] == label)
        fill_ratio = area / max(w * h, 1)
        if fill_ratio < 0.22:
            continue
        if orientation == "h":
            center = y + h / 2
            centerline = (float(x), float(center), float(x + w), float(center))
        else:
            center = x + w / 2
            centerline = (float(center), float(y), float(center), float(y + h))
        confidence = max(0.1, min(1.0, fill_ratio * min(1.0, long_side / (min_length_px * 3))))
        component = labels[y:y + h, x:x + w] == label
        cross_sections = np.count_nonzero(component, axis=0 if orientation == "h" else 1)
        ink_thickness = float(np.median(cross_sections[cross_sections > 0]))
        bands.append(
            WallBand(
                id=f"{prefix}{len(bands):03d}",
                orientation=orientation,
                rect=(float(x), float(y), float(w), float(h)),
                centerline=centerline,
                thickness_px=float(thickness),
                confidence=confidence,
                ink_thickness_px=ink_thickness,
            )
        )
    return bands


def _true_runs(values: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Return half-open true runs, bridging only tiny rasterization gaps."""

    active = np.asarray(values, dtype=bool).copy()
    if max_gap > 0:
        index = 0
        while index < len(active):
            if active[index]:
                index += 1
                continue
            end = index
            while end < len(active) and not active[end]:
                end += 1
            if index > 0 and end < len(active) and end - index <= max_gap:
                active[index:end] = True
            index = end
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    return runs


def _dense_outer_detail_components(
    mask: np.ndarray,
    orientation: str,
    min_length_px: float,
    max_thickness_px: float,
) -> tuple[list[WallBand], list[RepetitiveDetailRegion]]:
    """Recover the envelope edge hidden inside an outer patterned component.

    Balcony brickwork, facade hatching, and deck boards can connect to a real
    exterior line, producing one component too thick for normal wall-band
    extraction. The component's outward-most long run is still direct wall
    evidence. Its dense interior is also recorded so perpendicular hatch
    strokes cannot later become walls.
    """

    image_height, image_width = mask.shape[:2]
    image_progression = image_height if orientation == "h" else image_width
    image_run = image_width if orientation == "h" else image_height
    basis = max(image_width, image_height)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    recovered: list[WallBand] = []
    regions: list[RepetitiveDetailRegion] = []

    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        long_side = width if orientation == "h" else height
        thickness = height if orientation == "h" else width
        fill_ratio = area / max(width * height, 1)
        progression_start = y if orientation == "h" else x
        progression_end = progression_start + thickness
        near_start = progression_start <= image_progression * 0.16
        near_end = progression_end >= image_progression * 0.84
        if (
            long_side < max(min_length_px * 4.0, image_run * 0.25)
            or thickness <= max_thickness_px
            or thickness > basis * 0.22
            or long_side / max(thickness, 1) < 3.0
            or not 0.10 <= fill_ratio <= 0.82
            or not (near_start or near_end)
        ):
            continue

        component = labels[y : y + height, x : x + width] == label
        progression_view = component if orientation == "h" else component.T
        use_start_edge = near_start and (not near_end or progression_start < image_progression / 2)
        edge_depth = max(3, min(thickness, int(round(thickness * 0.18))))
        edge_indices = range(0, edge_depth) if use_start_edge else range(thickness - edge_depth, thickness)
        boundary_candidates: list[tuple[int, int, int]] = []
        for progression_index in edge_indices:
            runs = _true_runs(progression_view[progression_index], max_gap=2)
            if not runs:
                continue
            run_start, run_end = max(runs, key=lambda run: run[1] - run[0])
            boundary_candidates.append((run_end - run_start, progression_index, run_start))
        if not boundary_candidates:
            continue
        boundary_length, progression_index, run_start = max(boundary_candidates)
        if boundary_length < max(min_length_px * 2.0, image_run * 0.20):
            continue
        run_end = run_start + boundary_length

        run_density = progression_view.sum(axis=0)
        core_threshold = max(4, int(round(thickness * 0.10)))
        core_runs = _true_runs(run_density >= core_threshold, max_gap=max(2, int(round(basis * 0.004))))
        if not core_runs:
            continue
        core_start, core_end = max(core_runs, key=lambda run: run[1] - run[0])
        if core_end - core_start < min_length_px * 2.0:
            continue

        projection = progression_view[:, core_start:core_end].sum(axis=1)
        course_runs = _true_runs(projection >= (core_end - core_start) * 0.42, max_gap=1)
        course_centers = [(start + end - 1) / 2.0 for start, end in course_runs]
        spacings = [
            second - first
            for first, second in zip(course_centers, course_centers[1:])
            if second - first >= 3.0
        ]
        spacing = float(np.median(spacings)) if spacings else max(3.0, thickness / 6.0)
        line_count = max(4, len(course_centers))

        coordinate = progression_start + progression_index + 0.5
        global_run_start = (x if orientation == "h" else y) + run_start
        global_run_end = (x if orientation == "h" else y) + run_end
        band_thickness = 3.0
        if orientation == "h":
            centerline = (float(global_run_start), coordinate, float(global_run_end), coordinate)
            rect = (
                float(global_run_start),
                coordinate - band_thickness / 2.0,
                float(boundary_length),
                band_thickness,
            )
            region_rect = (
                float(x + core_start),
                float(y),
                float(core_end - core_start),
                float(height),
            )
        else:
            centerline = (coordinate, float(global_run_start), coordinate, float(global_run_end))
            rect = (
                coordinate - band_thickness / 2.0,
                float(global_run_start),
                band_thickness,
                float(boundary_length),
            )
            region_rect = (
                float(x),
                float(y + core_start),
                float(width),
                float(core_end - core_start),
            )
        recovered.append(
            WallBand(
                id=f"recovered_outer_{orientation}_{len(recovered):03d}",
                orientation=orientation,
                rect=rect,
                centerline=centerline,
                thickness_px=band_thickness,
                confidence=0.82,
                external=True,
            )
        )
        regions.append(
            RepetitiveDetailRegion(
                orientation=orientation,
                rect=region_rect,
                spacing_px=spacing,
                line_count=line_count,
            )
        )
    return recovered, regions


def _suppress_bands_inside_dense_details(
    bands: list[WallBand],
    regions: list[RepetitiveDetailRegion],
) -> tuple[list[WallBand], list[WallBand]]:
    """Remove perpendicular mortar/hatch strokes while keeping strip edges."""

    kept: list[WallBand] = []
    rejected: list[WallBand] = []
    for band in bands:
        reject = False
        span_start, span_end = _band_span(band)
        span_length = max(span_end - span_start, 1.0)
        for region in regions:
            if band.orientation == region.orientation:
                continue
            x, y, width, height = region.rect
            edge_margin = max(6.0, region.spacing_px * 2.0)
            if region.orientation == "h":
                coordinate = _band_coordinate(band)
                overlap = max(0.0, min(span_end, y + height) - max(span_start, y))
                interior = x + edge_margin < coordinate < x + width - edge_margin
            else:
                coordinate = _band_coordinate(band)
                overlap = max(0.0, min(span_end, x + width) - max(span_start, x))
                interior = y + edge_margin < coordinate < y + height - edge_margin
            if interior and overlap / span_length >= 0.68:
                reject = True
                break
        (rejected if reject else kept).append(band)
    return kept, rejected


def _recover_dense_detail_side_extensions(
    regions: list[RepetitiveDetailRegion],
    structural_bands: list[WallBand],
    image_shape: tuple[int, int],
) -> list[WallBand]:
    """Extend a measured side wall through a connected outer hatch strip.

    A side is recovered only when a perpendicular structural band is already
    aligned with that texture edge and touches or overlaps the strip. The
    hatch therefore cannot create a new partition by itself; it can only fill
    the portion of an existing wall hidden by connected pattern linework.
    """

    basis = float(max(image_shape))
    coordinate_tolerance = max(8.0, basis * 0.028)
    span_tolerance = max(6.0, basis * 0.018)
    recovered: list[WallBand] = []
    for region in regions:
        x, y, width, height = region.rect
        if region.orientation == "h":
            candidates = [band for band in structural_bands if band.orientation == "v"]
            side_coordinates = (x, x + width)
            region_start, region_end = y, y + height
        else:
            candidates = [band for band in structural_bands if band.orientation == "h"]
            side_coordinates = (y, y + height)
            region_start, region_end = x, x + width
        for side_coordinate in side_coordinates:
            aligned: list[tuple[float, float, WallBand]] = []
            for band in candidates:
                coordinate_delta = abs(_band_coordinate(band) - side_coordinate)
                if coordinate_delta > coordinate_tolerance:
                    continue
                band_start, band_end = _band_span(band)
                span_gap = max(0.0, max(band_start, region_start) - min(band_end, region_end))
                if span_gap <= span_tolerance:
                    aligned.append((coordinate_delta, span_gap, band))
            if not aligned:
                continue
            source = min(aligned, key=lambda value: (value[0], value[1]))[2]
            coordinate = _band_coordinate(source)
            thickness = max(3.0, min(source.thickness_px, basis * 0.025))
            if region.orientation == "h":
                centerline = (coordinate, region_start, coordinate, region_end)
                rect = (
                    coordinate - thickness / 2.0,
                    region_start,
                    thickness,
                    region_end - region_start,
                )
                orientation = "v"
            else:
                centerline = (region_start, coordinate, region_end, coordinate)
                rect = (
                    region_start,
                    coordinate - thickness / 2.0,
                    region_end - region_start,
                    thickness,
                )
                orientation = "h"
            recovered.append(
                WallBand(
                    id=f"recovered_detail_side_{orientation}_{len(recovered):03d}",
                    orientation=orientation,
                    rect=rect,
                    centerline=centerline,
                    thickness_px=thickness,
                    confidence=min(0.90, source.confidence + 0.06),
                    external=source.external,
                )
            )
    return recovered


def _band_coordinate(band: WallBand) -> float:
    return band.centerline[1] if band.orientation == "h" else band.centerline[0]


def _band_span(band: WallBand) -> tuple[float, float]:
    values = (
        (band.centerline[0], band.centerline[2])
        if band.orientation == "h"
        else (band.centerline[1], band.centerline[3])
    )
    return min(values), max(values)


def _longest_regular_sequence(
    bands: list[WallBand],
    *,
    min_count: int,
    min_spacing_px: float,
    max_spacing_px: float,
) -> tuple[list[WallBand], float]:
    """Find the strongest arithmetic run of parallel line coordinates."""

    ordered = sorted(bands, key=_band_coordinate)
    best: list[WallBand] = []
    best_spacing = 0.0
    for first_index, first in enumerate(ordered):
        for second_index in range(first_index + 1, len(ordered)):
            spacing = _band_coordinate(ordered[second_index]) - _band_coordinate(first)
            if spacing < min_spacing_px:
                continue
            if spacing > max_spacing_px:
                break
            tolerance = max(2.0, spacing * 0.22)
            sequence = [first, ordered[second_index]]
            expected = _band_coordinate(ordered[second_index]) + spacing
            for candidate in ordered[second_index + 1 :]:
                coordinate = _band_coordinate(candidate)
                if coordinate < expected - tolerance:
                    continue
                if coordinate > expected + tolerance:
                    break
                sequence.append(candidate)
                expected += spacing
            if len(sequence) > len(best):
                best = sequence
                best_spacing = spacing
    if len(best) < min_count:
        return [], 0.0

    # Half-pixel rounding of the first two centers can accumulate enough
    # drift to leave an end tread as a wall. Check the adjacent observed
    # lines against the pitch over the whole run, never across a missing step.
    first_coord = _band_coordinate(best[0])
    last_coord = _band_coordinate(best[-1])
    pitch = (last_coord - first_coord) / (len(best) - 1)
    if min_spacing_px <= pitch <= max_spacing_px:
        end_tolerance = min(2.0, pitch * 0.15)
        lower = max(min_spacing_px, pitch - end_tolerance)
        upper = min(max_spacing_px, pitch + end_tolerance)
        before = ordered.index(best[0]) - 1
        after = ordered.index(best[-1]) + 1
        extended = list(best)
        if before >= 0 and lower <= first_coord - _band_coordinate(ordered[before]) <= upper:
            extended.insert(0, ordered[before])
        if after < len(ordered) and lower <= _band_coordinate(ordered[after]) - last_coord <= upper:
            extended.append(ordered[after])
        if len(extended) > len(best):
            span = _band_coordinate(extended[-1]) - _band_coordinate(extended[0])
            return extended, span / (len(extended) - 1)
    return best, best_spacing


def _suppress_repetitive_detail_bands(
    bands: list[WallBand],
    image_shape: tuple[int, int],
    *,
    min_count: int = 4,
) -> tuple[list[WallBand], list[WallBand], list[RepetitiveDetailRegion]]:
    """Reject repeated thin runs before they can become walls.

    Stair treads, balcony brick courses and material hatches share a useful
    geometric signature: at least four thin, similarly spanning lines at a
    regular pitch.  Real wall faces can be parallel too, but they do not form
    a dense arithmetic family with almost identical endpoints.  Suppression
    happens before collinear merging so a tread touching a true room boundary
    cannot drag that boundary across the stairwell.
    """

    if len(bands) < min_count:
        return list(bands), [], []
    basis = float(max(image_shape))
    thin_limit = max(5.0, basis * 0.006)
    endpoint_tolerance = max(5.0, basis * 0.012)
    min_spacing = max(5.0, basis * 0.005)
    max_spacing = max(min_spacing + 1.0, basis * 0.055)
    rejected_ids: set[int] = set()
    regions: list[RepetitiveDetailRegion] = []

    for orientation in ("h", "v"):
        eligible = [
            band
            for band in bands
            if band.orientation == orientation
            and (band.ink_thickness_px if band.ink_thickness_px is not None else band.thickness_px)
            <= thin_limit
        ]
        parents = list(range(len(eligible)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first: int, second: int) -> None:
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parents[second_root] = first_root

        for first_index, first in enumerate(eligible):
            first_start, first_end = _band_span(first)
            first_length = first_end - first_start
            for second_index in range(first_index + 1, len(eligible)):
                second = eligible[second_index]
                second_start, second_end = _band_span(second)
                second_length = second_end - second_start
                length_ratio = min(first_length, second_length) / max(first_length, second_length, 1.0)
                if (
                    length_ratio >= 0.78
                    and abs(first_start - second_start) <= endpoint_tolerance
                    and abs(first_end - second_end) <= endpoint_tolerance
                ):
                    union(first_index, second_index)

        grouped: dict[int, list[WallBand]] = {}
        for index, band in enumerate(eligible):
            grouped.setdefault(find(index), []).append(band)
        for group in grouped.values():
            # A label or occlusion can interrupt a repeated field. Recognize
            # each independently supported run, never bridge missing courses.
            remaining = list(group)
            while len(remaining) >= min_count:
                sequence, spacing = _longest_regular_sequence(
                    remaining,
                    min_count=min_count,
                    min_spacing_px=min_spacing,
                    max_spacing_px=max_spacing,
                )
                if not sequence:
                    break
                sequence_ids = {id(band) for band in sequence}
                rejected_ids.update(sequence_ids)
                remaining = [band for band in remaining if id(band) not in sequence_ids]
                span_start = min(_band_span(band)[0] for band in sequence)
                span_end = max(_band_span(band)[1] for band in sequence)
                coordinate_start = min(_band_coordinate(band) for band in sequence) - spacing * 0.5
                coordinate_end = max(_band_coordinate(band) for band in sequence) + spacing * 0.5
                rect = (
                    (span_start, coordinate_start, span_end - span_start, coordinate_end - coordinate_start)
                    if orientation == "h"
                    else (coordinate_start, span_start, coordinate_end - coordinate_start, span_end - span_start)
                )
                regions.append(
                    RepetitiveDetailRegion(
                        orientation=orientation,
                        rect=rect,
                        spacing_px=spacing,
                        line_count=len(sequence),
                    )
                )

    # A thin line running through the middle of repeated treads is usually a
    # stair centre/stringer or a hatch stroke, not a full-height wall.  Keep
    # perimeter faces by protecting a margin along the region's two sides.
    for band in bands:
        if id(band) in rejected_ids:
            continue
        for region in regions:
            if band.orientation == region.orientation:
                continue
            # A stair center/stringer is often a close double line. Closing
            # hollow strokes fuses it into a thicker band than the treads.
            # Limit this exception to recognized stairs and half a tread pitch
            # so a substantial partition across the field remains structural.
            stringer_limit = (
                max(thin_limit, min(thin_limit * 2.0, region.spacing_px * 0.5))
                if region.is_stair_like() else thin_limit
            )
            if band.thickness_px > stringer_limit:
                continue
            x, y, width, height = region.rect
            edge_margin = max(3.0, region.spacing_px * 0.35)
            if region.orientation == "h":
                coordinate = band.centerline[0]
                span_start, span_end = sorted((band.centerline[1], band.centerline[3]))
                overlap = max(0.0, min(span_end, y + height) - max(span_start, y))
                interior = x + edge_margin < coordinate < x + width - edge_margin
            else:
                coordinate = band.centerline[1]
                span_start, span_end = sorted((band.centerline[0], band.centerline[2]))
                overlap = max(0.0, min(span_end, x + width) - max(span_start, x))
                interior = y + edge_margin < coordinate < y + height - edge_margin
            covered = overlap / max(span_end - span_start, 1.0)
            if interior and covered >= 0.65:
                rejected_ids.add(id(band))
                break

    rejected = [band for band in bands if id(band) in rejected_ids]
    kept = [band for band in bands if id(band) not in rejected_ids]
    return kept, rejected, regions


def _pair_parallel_wall_faces(
    bands: list[WallBand],
    image_shape: tuple[int, int],
) -> list[WallBand]:
    """Collapse two thin CAD wall faces onto their physical centerline.

    Globally increasing the collinear tolerance also merges nearby furniture
    edges and can erase short real walls.  Pair only highly overlapping thin
    faces at a plausible drawn wall thickness, then let the normal collinear
    pass handle fragmentation along that new centerline.
    """

    basis = float(max(image_shape))
    thin_limit = max(5.0, basis * 0.006)
    min_separation = max(5.0, basis * 0.007)
    max_separation = max(18.0, basis * 0.024)
    target_separation = max(10.0, basis * 0.015)
    available = [band for band in bands]
    paired_ids: set[int] = set()
    pair_candidates: list[tuple[float, int, int]] = []

    for first_index, first in enumerate(available):
        if first.thickness_px > thin_limit:
            continue
        first_start, first_end = _band_span(first)
        first_length = first_end - first_start
        for second_index in range(first_index + 1, len(available)):
            second = available[second_index]
            if second.orientation != first.orientation or second.thickness_px > thin_limit:
                continue
            separation = abs(_band_coordinate(second) - _band_coordinate(first))
            if not min_separation <= separation <= max_separation:
                continue
            second_start, second_end = _band_span(second)
            second_length = second_end - second_start
            overlap = max(0.0, min(first_end, second_end) - max(first_start, second_start))
            overlap_ratio = overlap / max(first_length, second_length, 1.0)
            shorter_coverage = overlap / max(min(first_length, second_length), 1.0)
            if overlap_ratio < 0.55 or shorter_coverage < 0.90:
                continue
            separation_score = abs(separation - target_separation) / max(target_separation, 1.0)
            pair_candidates.append((overlap_ratio - separation_score * 0.12, first_index, second_index))

    pairs: list[WallBand] = []
    for _score, first_index, second_index in sorted(pair_candidates, reverse=True):
        first = available[first_index]
        second = available[second_index]
        if id(first) in paired_ids or id(second) in paired_ids:
            continue
        paired_ids.update((id(first), id(second)))
        orientation = first.orientation
        coordinate = (_band_coordinate(first) + _band_coordinate(second)) / 2.0
        separation = abs(_band_coordinate(second) - _band_coordinate(first))
        # Only the overlap is evidence of a physical wall. CAD dimension
        # extension lines often continue one face far beyond the other; a
        # union turns those measurement tails into phantom walls/rooms.
        # Half a wall width reaches the adjoining wall's centerline at corners.
        starts = (_band_span(first)[0], _band_span(second)[0])
        ends = (_band_span(first)[1], _band_span(second)[1])
        span_start = max(min(starts), max(starts) - separation / 2.0)
        span_end = min(max(ends), min(ends) + separation / 2.0)
        thickness = separation + (first.thickness_px + second.thickness_px) / 2.0
        rect = (
            (span_start, coordinate - thickness / 2.0, span_end - span_start, thickness)
            if orientation == "h"
            else (coordinate - thickness / 2.0, span_start, thickness, span_end - span_start)
        )
        centerline = (
            (span_start, coordinate, span_end, coordinate)
            if orientation == "h"
            else (coordinate, span_start, coordinate, span_end)
        )
        pairs.append(
            WallBand(
                id=f"paired_{orientation}_{len(pairs):03d}",
                orientation=orientation,
                rect=rect,
                centerline=centerline,
                thickness_px=thickness,
                confidence=min(1.0, (first.confidence + second.confidence) / 2.0 + 0.12),
                external=first.external or second.external,
            )
        )

    unpaired = [band for band in available if id(band) not in paired_ids]
    # In an outlined plan, long isolated hairlines outside the envelope formed
    # by paired faces are dimension annotations. Single-line plans have no
    # such evidence, so their exterior lines must remain untouched.
    if len(pairs) >= 3 and {pair.orientation for pair in pairs} == {"h", "v"}:
        structural = [*pairs, *(band for band in unpaired if band.thickness_px > thin_limit)]
        min_x = min(min(band.centerline[0], band.centerline[2]) for band in structural)
        max_x = max(max(band.centerline[0], band.centerline[2]) for band in structural)
        min_y = min(min(band.centerline[1], band.centerline[3]) for band in structural)
        max_y = max(max(band.centerline[1], band.centerline[3]) for band in structural)
        margin = max(3.0, max_separation / 2.0)
        unpaired = [
            band for band in unpaired
            if band.thickness_px > thin_limit
            or _band_span(band)[1] - _band_span(band)[0] < basis * 0.20
            or (
                min_y - margin <= _band_coordinate(band) <= max_y + margin
                if band.orientation == "h"
                else min_x - margin <= _band_coordinate(band) <= max_x + margin
            )
        ]
    return [*unpaired, *pairs]


def _suppress_enclosed_fixture_fronts(
    bands: list[WallBand],
    image_shape: tuple[int, int],
    *,
    internal_thickness_m: float = 0.12,
    external_thickness_m: float = 0.20,
) -> tuple[list[WallBand], list[WallBand], list[FixtureDetailRegion]]:
    """Keep thin cupboard/counter fronts out of full-height wall topology.

    A thin line alone is insufficient evidence. This requires an established
    outlined-wall drawing style, a closed shallow face, and a thicker parallel
    backing wall covering each front. Whole faces can be L-shaped. Paired or
    thick walls are never removed, nor are unclosed runs across open rooms.
    Nominal wall thickness supplies a conservative depth estimate until the
    later scale solver has measured the plan; fixture identity needs review.
    """

    paired = [band for band in bands if band.id.startswith("paired_")]
    if len(paired) < 3 or {band.orientation for band in paired} != {"h", "v"}:
        return list(bands), [], []
    basis = float(max(image_shape))
    thin_limit = max(5.0, basis * 0.006)
    thin = [band for band in bands if band.thickness_px <= thin_limit and band not in paired]
    backing = [band for band in bands if band.thickness_px >= thin_limit * 1.6]
    if not thin or not backing:
        return list(bands), [], []

    stroke_width = float(np.median([band.thickness_px for band in thin]))
    interior = [band for band in backing if not band.id.startswith("paired_")]
    width_samples = interior or paired
    nominal_thickness = internal_thickness_m if interior else external_thickness_m
    physical_wall_width = float(np.median([band.thickness_px for band in width_samples])) - stroke_width
    if physical_wall_width <= 0 or nominal_thickness <= 0:
        return list(bands), [], []
    # Never let a large nominal scale interpretation swallow a broad room.
    max_depth = min(0.80 * physical_wall_width / nominal_thickness, basis * 0.075)
    min_depth = max(stroke_width * 2.0, physical_wall_width * 1.5)
    if max_depth <= min_depth:
        return list(bands), [], []

    def line_for(band: WallBand, extension: float = 0.0) -> LineString:
        start, end = _band_span(band)
        coordinate = _band_coordinate(band)
        points = (
            [(start - extension, coordinate), (end + extension, coordinate)]
            if band.orientation == "h" else
            [(coordinate, start - extension), (coordinate, end + extension)]
        )
        return LineString(points)

    eligible: list[WallBand] = []
    for front in thin:
        start, end = _band_span(front)
        for back in backing:
            if front.orientation != back.orientation:
                continue
            depth = abs(_band_coordinate(front) - _band_coordinate(back))
            back_start, back_end = _band_span(back)
            overlap = max(0.0, min(end, back_end) - max(start, back_start))
            if min_depth <= depth <= max_depth and overlap >= (end - start) * 0.85:
                eligible.append(front)
                break
    if not eligible:
        return list(bands), [], []

    # Face endpoints lie on the drawn wall face, while paired bands use the
    # wall centre. A local half-width extension closes those corners without
    # spanning ordinary doorways or creating a room boundary through a hall.
    corner_tolerance = max(3.0, thin_limit + 2.0, float(np.median([band.thickness_px for band in paired])) / 2.0)
    lines = [line_for(band, max(corner_tolerance, band.thickness_px / 2.0 + 2.0)) for band in bands]
    faces = list(polygonize(unary_union(lines)))
    rejected_ids: set[str] = set()
    regions: list[FixtureDetailRegion] = []
    epsilon = max(0.05, basis * 0.0001)
    for face in faces:
        if face.interiors or face.area < min_depth**2 or not face.buffer(-max_depth / 2.0).is_empty:
            continue
        boundary = face.boundary.buffer(epsilon)
        fronts = [
            band for band in eligible
            if boundary.intersection(line_for(band)).length >= max(
                line_for(band).length * 0.85, line_for(band).length - corner_tolerance * 2.0,
            )
        ]
        if not fronts:
            continue
        # Reject a shallow face only when all its thin boundaries have the
        # same backing evidence; this protects mixed fixture/partition runs.
        touching_thin = [
            band for band in thin
            if boundary.intersection(line_for(band)).length > max(corner_tolerance, line_for(band).length * 0.15)
        ]
        front_ids = {band.id for band in fronts}
        if any(band.id not in front_ids for band in touching_thin):
            continue
        rejected_ids.update(front_ids)
        regions.append(FixtureDetailRegion(
            polygon=tuple((float(x), float(y)) for x, y in list(face.exterior.coords)[:-1]),
            front_band_ids=tuple(band.id for band in fronts),
            max_depth_px=max_depth,
        ))
    return (
        [band for band in bands if band.id not in rejected_ids],
        [band for band in bands if band.id in rejected_ids],
        regions,
    )


def _merge_band_group(group: list[WallBand], band_id: str) -> WallBand:
    orientation = group[0].orientation
    xs = [band.rect[0] for band in group]
    ys = [band.rect[1] for band in group]
    x2s = [band.rect[0] + band.rect[2] for band in group]
    y2s = [band.rect[1] + band.rect[3] for band in group]
    x, y, x2, y2 = min(xs), min(ys), max(x2s), max(y2s)
    if orientation == "h":
        center = sum((band.centerline[1] * band.confidence) for band in group) / sum(band.confidence for band in group)
        centerline = (x, center, x2, center)
    else:
        center = sum((band.centerline[0] * band.confidence) for band in group) / sum(band.confidence for band in group)
        centerline = (center, y, center, y2)
    return WallBand(
        id=band_id,
        orientation=orientation,
        rect=(x, y, x2 - x, y2 - y),
        centerline=centerline,
        thickness_px=float(np.median([band.thickness_px for band in group])),
        confidence=float(np.mean([band.confidence for band in group])),
        external=any(band.external for band in group),
    )


def _merge_collinear_bands(
    bands: list[WallBand],
    coordinate_tolerance_px: float,
    gap_tolerance_px: float,
) -> list[WallBand]:
    """Merge nearby, overlapping runs without inventing the span between them.

    The old implementation sorted primarily by the rounded line coordinate and
    then used a one-sided ``next.start <= previous.end + tolerance`` check.  A
    segment in the next coordinate bucket could therefore appear *after* a
    far-right segment while starting hundreds of pixels to its left.  The
    one-sided check treated those disjoint runs as touching and emitted a
    phantom wall covering their entire bounding box.

    Build connected components with a symmetric interval-distance test instead.
    This remains transitive for genuinely fragmented wall runs, while two spans
    only join when their projections actually overlap or are separated by at
    most ``gap_tolerance_px``.
    """

    def line_coordinate(band: WallBand) -> float:
        return band.centerline[1] if band.orientation == "h" else band.centerline[0]

    def span(band: WallBand) -> tuple[float, float]:
        values = (
            (band.centerline[0], band.centerline[2])
            if band.orientation == "h"
            else (band.centerline[1], band.centerline[3])
        )
        return min(values), max(values)

    def interval_gap(first: WallBand, second: WallBand) -> float:
        first_start, first_end = span(first)
        second_start, second_end = span(second)
        return max(0.0, max(first_start, second_start) - min(first_end, second_end))

    merged: list[WallBand] = []
    for orientation in ("h", "v"):
        oriented = [band for band in bands if band.orientation == orientation]
        oriented.sort(key=lambda band: (line_coordinate(band), span(band)[0], span(band)[1]))

        parents = list(range(len(oriented)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first: int, second: int) -> None:
            root_first = find(first)
            root_second = find(second)
            if root_first != root_second:
                parents[root_second] = root_first

        for first_index, first in enumerate(oriented):
            for second_index in range(first_index + 1, len(oriented)):
                second = oriented[second_index]
                coordinate_delta = line_coordinate(second) - line_coordinate(first)
                if coordinate_delta > coordinate_tolerance_px:
                    break
                if interval_gap(first, second) <= gap_tolerance_px:
                    union(first_index, second_index)

        grouped: dict[int, list[WallBand]] = {}
        for index, band in enumerate(oriented):
            grouped.setdefault(find(index), []).append(band)
        groups = sorted(
            grouped.values(),
            key=lambda group: (min(line_coordinate(band) for band in group), min(span(band)[0] for band in group)),
        )
        for group in groups:
            merged.append(_merge_band_group(group, f"{orientation}wall_{len(merged):03d}"))
    return merged


def _band_ink_widths(band: WallBand, ink: np.ndarray) -> np.ndarray:
    x, y, width, height = map(round, band.rect)
    patch = ink[y:y + height, x:x + width]
    return np.count_nonzero(patch, axis=0 if band.orientation == "h" else 1)


def _trim_dimension_extension(
    band: WallBand, wall: WallBand, rail: WallBand, ink: np.ndarray,
) -> WallBand | None:
    """Check for a substantial run becoming a single hairline past a corner."""
    edge, tip = _band_coordinate(wall), _band_coordinate(rail)
    start, end = _band_span(band)
    if min(abs(start - tip), abs(end - tip)) > 2 * rail.thickness_px:
        return None
    if not start + band.thickness_px < edge < end - band.thickness_px:
        return None
    widths = _band_ink_widths(band, ink)
    positions = np.arange(len(widths)) + start
    outward = (positions - edge) * np.sign(tip - edge)
    extension = widths[(outward > wall.thickness_px) & (outward < abs(tip - edge) - rail.thickness_px)]
    interior = widths[(outward < -wall.thickness_px) & (outward > -3 * wall.thickness_px)]
    if not len(extension) or not len(interior):
        return None
    if np.mean((extension > 0) & (extension <= rail.thickness_px)) < 0.85:
        return None
    if np.median(interior) < 2 * rail.thickness_px:
        return None
    if tip > edge:
        end = edge
    else:
        start = edge
    x, y, width, height = band.rect
    coord = _band_coordinate(band)
    if band.orientation == "h":
        return replace(band, rect=(start, y, end - start, height), centerline=(start, coord, end, coord))
    return replace(band, rect=(x, start, width, end - start), centerline=(coord, start, coord, end))


def _remove_dimension_extensions(bands: list[WallBand], ink: np.ndarray) -> list[WallBand]:
    """Remove a dimension bracket only when both end strokes narrow beyond a solid wall."""
    basis = max(ink.shape)
    kept = {band.id: band for band in bands}
    for rail in bands:
        start, end = _band_span(rail)
        length = end - start
        if length < 0.20 * basis or rail.thickness_px > max(4, 0.003 * basis):
            continue
        # A rail must carry a long, continuous stroke in the pre-dilation image.
        stroke = _band_ink_widths(rail, ink)
        if np.mean(stroke > 0) < 0.95 or np.median(stroke) > length / 150:
            continue
        coord = _band_coordinate(rail)
        returns = [
            band for band in kept.values()
            if band.orientation != rail.orientation and start <= _band_coordinate(band) <= end
            and _band_span(band)[0] <= coord <= _band_span(band)[1]
        ]
        if len(returns) != 2:
            continue
        returns.sort(key=_band_coordinate)
        if any(
            abs(_band_coordinate(band) - tip) > band.thickness_px
            for band, tip in zip(returns, (start, end), strict=True)
        ):
            continue
        for wall in bands:
            if wall.orientation != rail.orientation or wall.thickness_px < 3 * rail.thickness_px:
                continue
            distance = abs(_band_coordinate(wall) - coord)
            if not 2 * wall.thickness_px < distance < length / 4:
                continue
            lo, hi = _band_span(wall)
            if max(abs(lo - start), abs(hi - end)) > wall.thickness_px:
                continue
            if np.median(_band_ink_widths(wall, ink)) < 2 * rail.thickness_px:
                continue
            first, second = (_trim_dimension_extension(b, wall, rail, ink) for b in returns)
            if first and second:
                kept[first.id], kept[second.id] = first, second
                del kept[rail.id]
                break
    return list(kept.values())


def _classify_external(bands: list[WallBand], image_shape: tuple[int, int]) -> list[WallBand]:
    if not bands:
        return []
    centers_x = [(band.centerline[0] + band.centerline[2]) / 2 for band in bands]
    centers_y = [(band.centerline[1] + band.centerline[3]) / 2 for band in bands]
    min_x, max_x = min(centers_x), max(centers_x)
    min_y, max_y = min(centers_y), max(centers_y)
    tolerance = max(image_shape) * 0.035
    classified: list[WallBand] = []
    for band in bands:
        cx = (band.centerline[0] + band.centerline[2]) / 2
        cy = (band.centerline[1] + band.centerline[3]) / 2
        external = (
            abs(cx - min_x) <= tolerance
            or abs(cx - max_x) <= tolerance
            or abs(cy - min_y) <= tolerance
            or abs(cy - max_y) <= tolerance
        )
        classified.append(
            WallBand(
                id=band.id,
                orientation=band.orientation,
                rect=band.rect,
                centerline=band.centerline,
                thickness_px=band.thickness_px,
                confidence=band.confidence,
                external=external,
            )
        )
    return classified


def detect_wall_bands(
    horizontal_mask_path: Path,
    vertical_mask_path: Path,
    debug_dir: Path | None = None,
    min_length_ratio: float = 0.035,
    merge_gap_ratio: float = 0.012,
    coordinate_tolerance_ratio: float = 0.006,
    min_thickness_px: int = 3,
    max_thickness_ratio: float = 0.04,
    internal_thickness_m: float = 0.12,
    external_thickness_m: float = 0.20,
    wall_height_m: float = 3.0,
    structural_mask_path: Path | None = None,
) -> WallDetectionResult:
    horizontal = cv2.imread(str(horizontal_mask_path), cv2.IMREAD_GRAYSCALE)
    vertical = cv2.imread(str(vertical_mask_path), cv2.IMREAD_GRAYSCALE)
    if horizontal is None or vertical is None:
        raise ValueError("failed to read wall-band masks")
    source_ink = None
    if structural_mask_path is not None:
        source_ink = cv2.imread(str(structural_mask_path), cv2.IMREAD_GRAYSCALE)
        if source_ink is None or source_ink.shape != horizontal.shape or source_ink.shape != vertical.shape:
            raise ValueError("structural ink and wall bands must share the same image frame")
    height, width = horizontal.shape[:2]
    basis = max(width, height)
    min_length_px = basis * min_length_ratio
    max_thickness_px = max(min_thickness_px + 1, basis * max_thickness_ratio, 12.0)
    gap_tolerance_px = basis * merge_gap_ratio
    coordinate_tolerance_px = basis * coordinate_tolerance_ratio
    recovered_h, dense_h_regions = _dense_outer_detail_components(
        horizontal,
        "h",
        min_length_px,
        max_thickness_px,
    )
    recovered_v, dense_v_regions = _dense_outer_detail_components(
        vertical,
        "v",
        min_length_px,
        max_thickness_px,
    )
    h_bands = _components_to_bands(
        horizontal, "h", min_length_px, min_thickness_px, max_thickness_px, "hraw_",
        source_ink=source_ink, outer_edges=tuple(recovered_h),
    )
    v_bands = _components_to_bands(
        vertical, "v", min_length_px, min_thickness_px, max_thickness_px, "vraw_",
        source_ink=source_ink, outer_edges=tuple(recovered_v),
    )
    structural_bands, rejected_detail_bands, repetitive_detail_regions = _suppress_repetitive_detail_bands(
        h_bands + v_bands,
        (height, width),
    )
    dense_regions = [*dense_h_regions, *dense_v_regions]
    structural_bands, dense_rejected_bands = _suppress_bands_inside_dense_details(
        structural_bands,
        dense_regions,
    )
    recovered_sides = _recover_dense_detail_side_extensions(
        dense_regions,
        structural_bands,
        (height, width),
    )
    rejected_detail_bands.extend(dense_rejected_bands)
    repetitive_detail_regions.extend(dense_regions)
    # Join fragments on the same measured face before pairing its opposite
    # face. A perpendicular wall can split one face into multiple components.
    structural_bands = _merge_collinear_bands(
        structural_bands, min(2.0, coordinate_tolerance_px), gap_tolerance_px,
    )
    structural_bands = _pair_parallel_wall_faces(structural_bands, (height, width))
    structural_bands, rejected_fixture_bands, fixture_detail_regions = _suppress_enclosed_fixture_fronts(
        structural_bands, (height, width),
        internal_thickness_m=internal_thickness_m,
        external_thickness_m=external_thickness_m,
    )
    structural_bands.extend([*recovered_h, *recovered_v, *recovered_sides])
    bands = _merge_collinear_bands(structural_bands, coordinate_tolerance_px, gap_tolerance_px)
    if source_ink is not None:
        bands = _remove_dimension_extensions(bands, source_ink)
    bands = _classify_external(bands, (height, width))
    walls: list[WallSegment] = []
    for index, band in enumerate(bands):
        x1, y1, x2, y2 = band.centerline
        walls.append(
            WallSegment(
                id=f"w{index:03d}",
                start=Point2D(x=x1, y=y1),
                end=Point2D(x=x2, y=y2),
                thickness_m=external_thickness_m if band.external else internal_thickness_m,
                height_m=wall_height_m,
                external=band.external,
                wall_type="external" if band.external else "internal",
                confidence=band.confidence,
                evidence_source="wall_band",
                source_band_id=band.id,
            )
        )
    overlay_path = _write_overlay(
        (height, width),
        bands,
        debug_dir,
        rejected_detail_bands,
        repetitive_detail_regions,
        fixture_detail_regions,
    )
    return WallDetectionResult(
        bands=bands,
        walls=walls,
        debug_overlay_path=overlay_path,
        repetitive_detail_regions=repetitive_detail_regions,
        rejected_detail_bands=rejected_detail_bands,
        fixture_detail_regions=fixture_detail_regions,
        rejected_fixture_bands=rejected_fixture_bands,
    )


def _axis_aligned_segment(x1: int, y1: int, x2: int, y2: int) -> tuple[str, float, float, float] | None:
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    if dx < 1 and dy < 1:
        return None
    if dx >= dy * 2.5:
        return "h", (y1 + y2) / 2, min(x1, x2), max(x1, x2)
    if dy >= dx * 2.5:
        return "v", (x1 + x2) / 2, min(y1, y2), max(y1, y2)
    return None


def detect_wall_lines(edge_image_path: Path, thickness_m: float = 0.12, height_m: float = 3.0) -> list[WallSegment]:
    image = cv2.imread(str(edge_image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to read edge image: {edge_image_path}")
    lines = cv2.HoughLinesP(image, 1, 3.14159 / 180, threshold=80, minLineLength=70, maxLineGap=12)
    if lines is None:
        return []
    walls: list[WallSegment] = []
    for [[x1, y1, x2, y2]] in lines:
        segment = _axis_aligned_segment(int(x1), int(y1), int(x2), int(y2))
        if segment is None:
            continue
        orientation, coord, start, end = segment
        if end - start < 60:
            continue
        if orientation == "h":
            wall_start = Point2D(x=float(start), y=float(coord))
            wall_end = Point2D(x=float(end), y=float(coord))
        else:
            wall_start = Point2D(x=float(coord), y=float(start))
            wall_end = Point2D(x=float(coord), y=float(end))
        walls.append(
            WallSegment(
                start=wall_start,
                end=wall_end,
                thickness_m=thickness_m,
                height_m=height_m,
                confidence=0.25,
                evidence_source="legacy_hough_supplement",
            )
        )
    return walls
