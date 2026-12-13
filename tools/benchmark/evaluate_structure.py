"""Development-only geometric agreement with CubiCasa's upstream SVG labels.

SVG coordinates are F1_scaled pixel coordinates, as in CubiCasa's official
loader. This does not rescale annotations to the SVG viewBox or register them
against predictions. Upstream annotations have not been independently reviewed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.errors import GEOSException
from shapely.geometry import LineString, Polygon, box
from shapely.ops import transform, unary_union

from architecture_walkthrough.geometry.models import BoundingBox, DoorOpening, PlanROI, WallSegment, WindowOpening
from architecture_walkthrough.scene.wall_builder import opening_from_door, opening_from_window
from architecture_walkthrough.vision.perspective_rectification import (
    perspective_frame,
    rectified_preparation_metadata,
)

from run_baseline import checksum, load_samples, write_json

PROTOCOL = {
    "version": 2,
    "wall_metric": "polygon area precision/recall/F1/IoU; not centreline F1",
    "wall_tolerance": "0.005 * original image diagonal, additionally reported separately",
    "room_match_min_iou": 0.5,
    "room_matching": "maximum cardinality bipartite; deterministic IoU-descending search",
    "opening_center_tolerance": "0.005 * original image diagonal (scale-free pixels)",
    "opening_interval_min_iou": 0.5,
    "opening_matching": "one-to-one by class, span projected parallel to longest annotation edge",
    "opening_aggregation": "pooled counts, undefined rates reported as null",
    "excluded_room_class": "Outdoor",
    "alignment": "SVG polygons directly in F1_scaled pixels; no viewBox rescale or registration",
    "accuracy_scope": "development agreement with unreviewed upstream annotations",
}


def svg_transform(text: str) -> np.ndarray:
    matrix = np.eye(3)
    token = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
    if token.sub("", text).strip(" ,\t\r\n"):
        raise ValueError("Unsupported SVG transform syntax")
    for name, arguments in token.findall(text):
        values = [float(v) for v in re.split(r"[\s,]+", arguments.strip()) if v]
        item = np.eye(3)
        if name == "matrix" and len(values) == 6:
            a, b, c, d, e, f = values
            item = np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        elif name == "translate" and len(values) in (1, 2):
            item[0, 2] = values[0]
            item[1, 2] = values[-1] if len(values) == 2 else 0
        elif name == "scale" and len(values) in (1, 2):
            item[0, 0], item[1, 1] = values[0], values[-1]
        elif name == "rotate" and len(values) in (1, 3):
            angle = math.radians(values[0])
            item[:2, :2] = [[math.cos(angle), -math.sin(angle)],
                            [math.sin(angle), math.cos(angle)]]
            if len(values) == 3:
                centre = np.array(values[1:])
                item[:2, 2] = centre - item[:2, :2] @ centre
        else:
            raise ValueError(f"Unsupported SVG transform: {name}")
        matrix = matrix @ item
    return matrix


def load_svg(path: Path, width: int, height: int) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    bounds = box(0, 0, width, height)
    output: dict[str, Any] = {
        "walls": [], "rooms": [], "outdoor_rooms": [], "doors": [], "windows": [], "repaired": 0,
    }

    def walk(element, inherited):
        matrix = inherited @ svg_transform(element.get("transform", ""))
        classes = element.get("class", "").split()
        category = next((key for tag, key in (
            ("Wall", "walls"), ("Space", "rooms"), ("Door", "doors"), ("Window", "windows"),
        ) if tag in classes), None)
        if category:
            if category == "rooms" and "Outdoor" in classes:
                category = "outdoor_rooms"
            polygons = [child for child in element if child.tag.rsplit("}", 1)[-1] == "polygon"]
            if len(polygons) != 1:
                raise ValueError("Expected one direct structural polygon")
            child = polygons[0]
            values = [float(v) for v in re.split(r"[\s,]+", child.get("points", "").strip()) if v]
            if len(values) < 6 or len(values) % 2:
                raise ValueError("Invalid structural polygon coordinates")
            points = np.array(values).reshape(-1, 2)
            transformed = np.c_[points, np.ones(len(points))] @ (
                matrix @ svg_transform(child.get("transform", ""))
            ).T
            polygon = Polygon(transformed[:, :2])
            if not polygon.is_valid:
                output["repaired"] += 1
                polygon = make_valid(polygon)
            polygon = polygon.intersection(bounds)
            if polygon.is_empty or polygon.area <= 0:
                raise ValueError("Structural polygon has no area in the image")
            if category in ("doors", "windows"):
                output[category].append(_opening_axis(polygon))
            else:
                output[category].append(polygon)
        for child in element:
            walk(child, matrix)

    walk(root, np.eye(3))
    if not output["walls"] or not output["rooms"]:
        raise ValueError("SVG has no usable walls or indoor rooms")
    return output


def _opening_axis(polygon: Polygon) -> LineString:
    """Upstream opening polygons describe the cut in the wall, excluding swing arcs."""
    corners = np.asarray(polygon.convex_hull.exterior.coords)
    edges = np.diff(corners, axis=0)
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis /= np.linalg.norm(axis)
    center = np.asarray(polygon.centroid.coords[0])
    offsets = (corners - center) @ axis
    return LineString([center + axis * offsets.min(), center + axis * offsets.max()])


def _opening_geometry(model: dict[str, Any], source_geometry) -> dict[str, list[LineString]]:
    """Map the same wall intervals the exporter uses, including legacy offsets."""
    walls = {wall["id"]: wall for wall in model["walls"] if wall.get("id")}
    result: dict[str, list[LineString]] = {"doors": [], "windows": []}
    for key in result:
        for obj in model.get(key, []):
            # Unattached predictions still count, but cannot match a wall span.
            if obj.get("wall_id") not in walls:
                result[key].append(LineString())
                continue
            wall = WallSegment.model_validate(walls[obj["wall_id"]])
            if key == "doors":
                opening = opening_from_door(wall, DoorOpening.model_validate(obj))
            else:
                opening = opening_from_window(wall, WindowOpening.model_validate(obj))
            start = np.array([wall.start.x, wall.start.y])
            direction = np.array([wall.end.x, wall.end.y]) - start
            length = float(np.linalg.norm(direction))
            if length == 0:
                result[key].append(LineString())
                continue
            direction /= length
            span = LineString([start + direction * opening.start_m, start + direction * opening.end_m])
            result[key].append(source_geometry(span))
    return result


def _v3_matrix(value: Any, expected: Any) -> np.ndarray:
    if (type(value) is not list or len(value) != 3
            or any(type(row) is not list or len(row) != 3 for row in value)
            or any(type(item) not in (int, float) for row in value for item in row)):
        raise ValueError("Invalid projective preparation matrix")
    matrix = np.asarray(value, dtype=float)
    if (not np.isfinite(matrix).all()
            or not np.allclose(matrix, expected, rtol=1e-9, atol=1e-9)):
        raise ValueError("Projective preparation matrix disagrees with the recorded operations")
    return matrix


def _v3_inverse(preparation: dict[str, Any], model: dict[str, Any],
                analysis_size: tuple[int, int], image_size: tuple[int, int]) -> np.ndarray:
    try:
        dimensions = {}
        for name in ("source", "prepared", "analysis"):
            size = tuple(preparation[f"{name}_{axis}_px"] for axis in ("width", "height"))
            if any(type(item) is not int or item <= 0 for item in size):
                raise ValueError("Invalid projective preparation dimensions")
            dimensions[name] = size
        if dimensions["source"] != image_size or dimensions["analysis"] != analysis_size:
            raise ValueError("Projective preparation dimensions do not match image artifacts")
        turns, degrees = preparation["rotation_quarter_turns"], preparation["straighten_degrees"]
        if type(turns) is not int or type(degrees) not in (int, float):
            raise ValueError("Invalid projective preparation orientation")
        rectification = preparation["rectification"]
        if type(rectification) is not dict:
            raise ValueError("Expected a rectangle rectification record")
        spec = {key: rectification[key] for key in ("corners", "aspect_ratio", "output_width_px")}
        frame = perspective_frame(*image_size, spec, rotation_quarter_turns=turns,
                                  straighten_degrees=degrees)
        expected_rectification = frame.rectification_metadata()
        if set(rectification) != set(expected_rectification):
            raise ValueError("Incomplete or unexpected rectangle rectification facts")
        for key, expected in expected_rectification.items():
            if key == "oriented_to_prepared":
                _v3_matrix(rectification[key], expected)
            elif key.endswith("_px"):
                if type(rectification[key]) is not int or rectification[key] != expected:
                    raise ValueError("Inconsistent rectangle rectification dimensions")
            elif rectification[key] != expected:
                raise ValueError("Inconsistent rectangle rectification facts")
        if dimensions["prepared"] != (frame.width, frame.height):
            raise ValueError("Prepared dimensions do not match rectangle rectification")
        roi_rect = preparation["prepared_roi"]
        if (type(roi_rect) is not dict or set(roi_rect) != {"x", "y", "width", "height"}
                or any(type(item) not in (int, float) or not math.isfinite(item)
                       for item in roi_rect.values())):
            raise ValueError("Invalid recorded rectified ROI")
        if model["plan_roi"]["rect"] != roi_rect:
            raise ValueError("Model ROI disagrees with the recorded rectified ROI")
        roi = PlanROI(rect=BoundingBox(**roi_rect), confidence=1,
                      full_image_width_px=frame.width, full_image_height_px=frame.height)
        expected_record = rectified_preparation_metadata(frame, roi, *analysis_size)
        forward = _v3_matrix(preparation["source_to_analysis"], expected_record["source_to_analysis"])
        inverse = _v3_matrix(preparation["analysis_to_source"], expected_record["analysis_to_source"])
        if (not np.allclose(forward @ inverse, np.eye(3), rtol=0, atol=1e-9)
                or not np.allclose(inverse @ forward, np.eye(3), rtol=0, atol=1e-9)):
            raise ValueError("Inconsistent projective preparation inverse")
        return inverse
    except (KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Invalid image preparation transform: {exc}") from exc


def _projective_geometry(geometry, matrix: np.ndarray):
    """Map every vertex, including polygon holes and multipart components."""
    if geometry.is_empty:
        return geometry

    def project(x, y, z=None):
        points = np.c_[x, y, np.ones(len(x))]
        homogeneous = points @ matrix.T
        denominator = homogeneous[:, 2]
        magnitude = np.abs(points * matrix[2]).sum(axis=1)
        if (not np.isfinite(homogeneous).all()
                or np.any(np.abs(denominator) <= 1e-10 * magnitude)
                or not (np.all(denominator > 0) or np.all(denominator < 0))):
            raise ValueError("Projective geometry crosses a pole or has a nonfinite coordinate")
        mapped = homogeneous[:, :2] / denominator[:, None]
        if not np.isfinite(mapped).all():
            raise ValueError("Projective geometry has a nonfinite mapped coordinate")
        return mapped[:, 0], mapped[:, 1]

    return transform(project, geometry)


def _v3_prediction_geometry(model: dict[str, Any], preparation: dict[str, Any],
                            analysis_size: tuple[int, int], image_size: tuple[int, int],
                            ppm: float) -> dict[str, Any]:
    inverse = _v3_inverse(preparation, model, analysis_size, image_size)
    aw, ah = analysis_size
    metre_factors = [ppm, 0, 0, -ppm, 0, ah]
    analysis_bounds, source_bounds = box(0, 0, aw, ah), box(0, 0, *image_size)

    def source_geometry(geometry):
        # v3 policy: predictions outside the observed analysis raster cannot
        # contribute area or reach an inverse-homography pole outside its frame.
        observed = affine_transform(geometry, metre_factors).intersection(analysis_bounds)
        return _projective_geometry(observed, inverse).intersection(source_bounds)

    walls = []
    for wall in model["walls"]:
        endpoints = [(wall[key]["x"], wall[key]["y"]) for key in ("start", "end")]
        footprint = LineString(endpoints).buffer(wall["thickness_m"] / 2, cap_style=2)
        walls.append(source_geometry(footprint))
    rooms = []
    for room in model["rooms"]:
        polygon = make_valid(Polygon([(p["x"], p["y"]) for p in room["points"]]))
        rooms.append(source_geometry(polygon))
    return {"walls": walls, "rooms": rooms, **_opening_geometry(model, source_geometry)}


def prediction_geometry(model: dict[str, Any], analysis_size: tuple[int, int],
                        image_size: tuple[int, int]) -> dict[str, Any]:
    ppm = float(model["pixels_per_metre"])
    aw, ah = analysis_size
    if min(aw, ah, ppm) <= 0 or not math.isfinite(ppm):
        raise ValueError("Invalid prediction coordinate transform")
    metadata = model.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid prediction metadata")
    preparation = metadata.get("image_preparation")
    if (isinstance(preparation, dict) and type(preparation.get("version")) is int
            and preparation["version"] == 3):
        return _v3_prediction_geometry(model, preparation, analysis_size, image_size, ppm)
    if preparation is not None:
        try:
            if not isinstance(preparation, dict):
                raise ValueError("Expected an image preparation record")
            version = preparation["version"]
            if type(version) is not int or version not in (1, 2):
                raise ValueError("Unsupported image preparation version")
            turns = preparation["rotation_quarter_turns"]
            if type(turns) is not int or turns not in range(4):
                raise ValueError("Invalid quarter-turn rotation")
            dimensions = {}
            for frame in ("source", "prepared", "analysis"):
                size = tuple(preparation[f"{frame}_{axis}_px"] for axis in ("width", "height"))
                if any(type(value) is not int or value <= 0 for value in size):
                    raise ValueError("Invalid preparation dimensions")
                dimensions[frame] = size
            if dimensions["source"] != image_size or dimensions["analysis"] != analysis_size:
                raise ValueError("Preparation dimensions do not match image artifacts")
            expected_prepared = image_size[::-1] if turns % 2 else image_size
            if version == 2:
                degrees = preparation["straighten_degrees"]
                if (type(degrees) not in (int, float) or not math.isfinite(degrees)
                        or not -15 <= degrees <= 15):
                    raise ValueError("Invalid fine-angle straightening")
                if degrees != 0:
                    cosine = math.cos(math.radians(degrees))
                    sine = math.sin(math.radians(degrees))
                    width, height = expected_prepared
                    expected_prepared = (
                        math.ceil(abs(width * cosine) + abs(height * sine) - 1e-9),
                        math.ceil(abs(width * sine) + abs(height * cosine) - 1e-9),
                    )
            if dimensions["prepared"] != expected_prepared:
                raise ValueError("Prepared dimensions do not match image rotation")
            forward = np.asarray(preparation["source_to_analysis"], dtype=float)
            inverse = np.asarray(preparation["analysis_to_source"], dtype=float)
            for matrix in (forward, inverse):
                if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                    raise ValueError("Invalid preparation matrix")
                if not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-12):
                    raise ValueError("Preparation matrix must be affine")
            computed_inverse = np.linalg.inv(forward)
            if (not np.isfinite(computed_inverse).all()
                    or not np.allclose(inverse, computed_inverse, rtol=1e-9, atol=1e-9)
                    or not np.allclose(forward @ inverse, np.eye(3), rtol=0, atol=1e-9)
                    or not np.allclose(inverse @ forward, np.eye(3), rtol=0, atol=1e-9)):
                raise ValueError("Inconsistent preparation inverse")
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Invalid image preparation transform: {exc}") from exc
        # Source/display pixels use image edges; model metres have Y up.
        # Transform complete footprints, including thickness, after composition.
        metre_to_analysis = np.array([[ppm, 0, 0], [0, -ppm, ah], [0, 0, 1]])
        mapping = inverse @ metre_to_analysis
        factors = [*mapping[0, :2], *mapping[1, :2], *mapping[:2, 2]]
    else:
        roi = model["plan_roi"]["rect"]
        if min(roi["width"], roi["height"]) <= 0:
            raise ValueError("Invalid prediction coordinate transform")
        # Legacy records have only an axis-aligned ROI. Undo actual resize
        # dimensions independently to handle integer rounding on each axis.
        factors = [ppm * roi["width"] / aw, 0, 0, -ppm * roi["height"] / ah,
                   roi["x"], roi["y"] + roi["height"]]
    bounds = box(0, 0, *image_size)
    def source_geometry(geometry):
        return affine_transform(geometry, factors).intersection(bounds)

    walls = []
    for wall in model["walls"]:
        endpoints = [(wall[key]["x"], wall[key]["y"]) for key in ("start", "end")]
        footprint = LineString(endpoints).buffer(wall["thickness_m"] / 2, cap_style=2)
        walls.append(source_geometry(footprint))
    rooms = []
    for room in model["rooms"]:
        polygon = make_valid(Polygon([(p["x"], p["y"]) for p in room["points"]]))
        rooms.append(source_geometry(polygon))
    return {"walls": walls, "rooms": rooms, **_opening_geometry(model, source_geometry)}


def area_scores(prediction, truth, tolerance: float = 0) -> dict[str, float]:
    precision = (prediction.intersection(truth.buffer(tolerance)).area / prediction.area
                 if prediction.area else 0.0)
    recall = (truth.intersection(prediction.buffer(tolerance)).area / truth.area
              if truth.area else 0.0)
    union = prediction.union(truth).area
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "iou": prediction.intersection(truth).area / union if union else 0.0,
    }


def _matches(ious: list[list[float]], minimum: float) -> dict[int, int]:
    edges = [sorted((j for j, score in enumerate(row) if score >= minimum),
                    key=lambda j: (-row[j], j)) for row in ious]
    truth_to_prediction: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in truth_to_prediction or augment(truth_to_prediction[j], seen):
                truth_to_prediction[j] = i
                return True
        return False

    for index in range(len(ious)):
        augment(index, set())
    return truth_to_prediction


def match_rooms(predicted: list[Any], truth: list[Any], minimum: float = 0.5) -> dict[str, Any]:
    ious = [[area_scores(p, t)["iou"] for t in truth] for p in predicted]
    truth_to_prediction = _matches(ious, minimum)
    matched = [ious[i][j] for j, i in truth_to_prediction.items()]
    tp = len(matched)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    return {
        "matched": tp, "predicted": len(predicted), "truth": len(truth),
        "false_positive": len(predicted) - tp, "false_negative": len(truth) - tp,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "matched_mean_iou": float(np.mean(matched)) if matched else None,
    }


def _interval_iou(prediction: LineString, truth: LineString, tolerance: float) -> float:
    if prediction.length <= 0 or prediction.centroid.distance(truth.centroid) > tolerance:
        return 0.0
    start, end = np.asarray(truth.coords)
    direction = (end - start) / truth.length
    lo, hi = sorted((np.asarray(prediction.coords) - start) @ direction)
    overlap = max(0.0, min(hi, truth.length) - max(lo, 0.0))
    return float(overlap / (max(hi, truth.length) - min(lo, 0.0)))


def _opening_counts(matched: int, predicted: int, truth: int) -> dict[str, Any]:
    return {
        "matched": matched, "predicted": predicted, "truth": truth,
        "false_positive": predicted - matched, "false_negative": truth - matched,
        "precision": matched / predicted if predicted else None,
        "recall": matched / truth if truth else None,
        "f1": 2 * matched / (predicted + truth) if predicted + truth else None,
    }


def match_openings(predicted: list[LineString], truth: list[LineString], tolerance: float) -> dict[str, Any]:
    ious = [[_interval_iou(p, t, tolerance) for t in truth] for p in predicted]
    pairs = _matches(ious, PROTOCOL["opening_interval_min_iou"])
    scores = _opening_counts(len(pairs), len(predicted), len(truth))
    scores["matches"] = [
        {"prediction": i, "annotation": j, "interval_iou": ious[i][j],
         "center_error_px": predicted[i].centroid.distance(truth[j].centroid)}
        for j, i in pairs.items()
    ]
    return scores


def diagnostic_overlay(image_path: Path, output_path: Path, predicted, truth) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for geometry, colour in ((unary_union(truth["walls"]), (0, 100, 255)),
                             (unary_union(predicted["walls"]), (255, 40, 0))):
        polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
        for polygon in polygons:
            if polygon.geom_type == "Polygon":
                draw.line(list(polygon.exterior.coords), fill=colour, width=2)
                for interior in polygon.interiors:
                    draw.line(list(interior.coords), fill=colour, width=2)
    image.thumbnail((1400, 1400))
    image.save(output_path)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("metrics")]
    openings = {}
    for key in ("doors", "windows"):
        rows = [r["metrics"][key] for r in scored]
        openings[key] = _opening_counts(
            sum(row["matched"] for row in rows),
            sum(row["predicted"] for row in rows),
            sum(row["truth"] for row in rows),
        )
    return {
        **openings,
        "images": len(results), "scored": len(scored),
        "analysis_failures": sum(r["analysis_status"] != "completed" for r in results),
        "annotation_or_artifact_errors": sum("evaluation_error" in r for r in results),
        "wall_area_iou_mean": float(np.mean([r["metrics"]["wall"]["iou"] for r in scored]))
        if scored else None,
        "wall_area_f1_mean": float(np.mean([r["metrics"]["wall"]["f1"] for r in scored]))
        if scored else None,
        "wall_tolerant_area_f1_mean": float(np.mean([
            r["metrics"]["wall_tolerant"]["f1"] for r in scored])) if scored else None,
        "room_instance_f1_mean": float(np.mean([r["metrics"]["rooms"]["f1"] for r in scored]))
        if scored else None,
        "room_floor_iou_mean": float(np.mean([r["metrics"]["room_floor"]["iou"] for r in scored]))
        if scored else None,
    }


def evaluate(manifest_path: Path, report_path: Path, output: Path) -> dict[str, Any]:
    samples = load_samples(manifest_path, "development")
    baseline = json.loads(report_path.read_text())
    if baseline.get("split") != "development" or baseline.get("mode") != "automatic_unedited":
        raise ValueError("Only automatic development reports may be evaluated")
    if baseline.get("status") != "finished" or len(baseline["results"]) != len(samples):
        raise ValueError("Finish all development analyses before evaluation")
    by_id = {entry["id"]: entry for entry in baseline["results"]}
    if set(by_id) != {sample["id"] for sample in samples}:
        raise ValueError("Development sample IDs do not match the baseline")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "protocol": PROTOCOL, "manifest_sha256": checksum(manifest_path),
              "baseline_report_sha256": checksum(report_path), "evaluator_sha256": checksum(Path(__file__)),
              "baseline_git_commit": baseline["provenance"]["git_commit"],
              "ground_truth_independently_reviewed": False, "split": "development", "results": []}
    for sample in samples:
        result = by_id[sample["id"]]
        row = {"id": sample["id"], "style": sample.get("style", "unknown"),
               "analysis_status": result["status"], "image_sha256": sample["image_sha256"]}
        try:
            if result["image_sha256"] != sample["image_sha256"]:
                raise ValueError("Baseline image hash mismatch")
            annotation = manifest_path.parent / sample["annotation"]["path"]
            if checksum(annotation) != sample["annotation"]["sha256"]:
                raise ValueError("Annotation checksum mismatch")
            image_path = Path(sample["input_path"])
            with Image.open(image_path) as source:
                image_size = source.size
            truth = load_svg(annotation, *image_size)
            predicted = {"walls": [], "rooms": [], "doors": [], "windows": []}
            if result["status"] == "completed":
                directory = report_path.parent / result["artifact_directory"] / "analysis"
                model_path = directory / "floorplan.json"
                if checksum(model_path) != result["model_sha256"]:
                    raise ValueError("Model checksum mismatch")
                model = json.loads(model_path.read_text())
                with Image.open(directory / "debug/01_original_roi.png") as roi_image:
                    analysis_size = roi_image.size
                predicted = prediction_geometry(model, analysis_size, image_size)
            tolerance = 0.005 * math.hypot(*image_size)
            wall_p, wall_t = unary_union(predicted["walls"]), unary_union(truth["walls"])
            row["metrics"] = {
                "wall": area_scores(wall_p, wall_t),
                "wall_tolerant": area_scores(wall_p, wall_t, tolerance),
                "tolerance_pixels": tolerance,
                "rooms": match_rooms(predicted["rooms"], truth["rooms"]),
                "doors": match_openings(predicted["doors"], truth["doors"], tolerance),
                "windows": match_openings(predicted["windows"], truth["windows"], tolerance),
                "room_floor": area_scores(unary_union(predicted["rooms"]), unary_union(truth["rooms"])),
                "gt_polygon_repairs": truth["repaired"],
                "outdoor_rooms_excluded": len(truth["outdoor_rooms"]),
            }
            row["annotation_sha256"] = checksum(annotation)
            diagnostic_overlay(image_path, output / (result["artifact_directory"] + ".png"),
                               predicted, truth)
        except (ValueError, KeyError, OSError, ET.ParseError, GEOSException) as exc:
            # Invalid upstream geometry must remain visible as a failed sample,
            # rather than aborting the collection or silently changing labels.
            row.pop("metrics", None)
            row["evaluation_error"] = f"{type(exc).__name__}: {exc}"
        report["results"].append(row)
        write_json(output / "report.json", report)
    report["summary"] = summarize(report["results"])
    report["by_style"] = {style: summarize([r for r in report["results"] if r["style"] == style])
                          for style in sorted({r["style"] for r in report["results"]})}
    report["status"] = "finished"
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = evaluate(arguments.manifest.resolve(), arguments.baseline.resolve(), arguments.output.resolve())
    print(json.dumps(result["summary"], indent=2))
