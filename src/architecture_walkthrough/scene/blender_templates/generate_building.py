"""Headless Blender generator: floorplan JSON -> lit GLB.

Runs inside Blender 3.4+:
  blender --background --python generate_building.py -- \
      --floorplan plan.json --output building.glb --mode final \
      [--samples N] [--lightmap-px N] [--no-denoise]

Geometry is identical across all bake modes; only lighting treatment differs:
  none  - no bake; punctual lights exported (KHR_lights_punctual fallback)
  draft - fast Cycles bake for iteration
  final - high-quality Cycles bake (the default for real output)
"""

from __future__ import annotations

import argparse
import json
import math
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

# ---------------------------------------------------------------------------
# Arguments


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--floorplan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["final", "draft", "none"], default="final")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--lightmap-px", type=int, default=None)
    parser.add_argument("--no-denoise", action="store_true")
    return parser.parse_args(argv)


ARGS = parse_args()
PLAN = json.loads(Path(ARGS.floorplan).read_text(encoding="utf-8"))
# Load the server's exact, dependency-free lighting math. Blender has its own
# Python environment, so importing the server package would require Pydantic.
effective_lighting = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "lighting_values.py")
)["effective_lighting"]
LIGHTING = effective_lighting(PLAN.get("lighting") or {})
partition_finish_mesh = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "finish_regions.py")
)["partition_finish_mesh"]
MATERIAL_PLAN = (
    (PLAN.get("metadata") or {}).get("blender_material_plan") or {}
)
if not isinstance(MATERIAL_PLAN, dict):
    MATERIAL_PLAN = {}
MODE = ARGS.mode
SAMPLES = ARGS.samples or (256 if MODE == "final" else 16)
LIGHTMAP_PX = ARGS.lightmap_px or (2048 if MODE == "final" else 512)
DENOISE = not ARGS.no_denoise

WALL_HEIGHT_DEFAULT = 2.8
FLOOR_THICKNESS = 0.1
CEILING_THICKNESS = 0.08
BASEBOARD_HEIGHT = 0.1
DOOR_LEAF_OPEN_DEG = 90.0
MIN_OPENING_WIDTH = 0.18
MIN_ROOM_FLOOR_COVERAGE = 0.45

# ---------------------------------------------------------------------------
# Scene reset


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = DENOISE


def enable_gpu_if_available() -> str:
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        return "cpu"
    cprefs = prefs.preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            cprefs.compute_device_type = backend
        except TypeError:
            continue
        cprefs.get_devices()
        gpus = [d for d in cprefs.devices if d.type != "CPU"]
        if gpus:
            for device in cprefs.devices:
                device.use = device.type != "CPU"
            bpy.context.scene.cycles.device = "GPU"
            return backend.lower()
    return "cpu"


# ---------------------------------------------------------------------------
# Materials


def make_pbr(
    name: str,
    rgba,
    roughness: float = 0.7,
    metallic: float = 0.0,
    transmission: float = 0.0,
    alpha_mode: str = "OPAQUE",
    double_sided: bool = True,
) -> bpy.types.Material:
    normalized_alpha_mode = str(alpha_mode or "OPAQUE").upper()
    if normalized_alpha_mode not in {"OPAQUE", "MASK", "BLEND"}:
        normalized_alpha_mode = "OPAQUE"
    effective_rgba = tuple(rgba)
    if normalized_alpha_mode == "OPAQUE":
        effective_rgba = (*effective_rgba[:3], 1.0)

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = effective_rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = float(effective_rgba[3])
        if normalized_alpha_mode == "MASK":
            alpha_value = material.node_tree.nodes.new("ShaderNodeValue")
            alpha_value.name = "glTF Alpha"
            alpha_value.outputs[0].default_value = float(effective_rgba[3])
            alpha_clip = material.node_tree.nodes.new("ShaderNodeMath")
            alpha_clip.name = "glTF Alpha Clip"
            alpha_clip.operation = "GREATER_THAN"
            alpha_clip.inputs[1].default_value = 0.5
            material.node_tree.links.new(
                alpha_value.outputs[0],
                alpha_clip.inputs[0],
            )
            material.node_tree.links.new(
                alpha_clip.outputs[0],
                bsdf.inputs["Alpha"],
            )
    material.diffuse_color = effective_rgba
    material.use_backface_culling = not double_sided
    if transmission > 0:
        # Blender 4+/5 renamed Transmission to Transmission Weight.
        key = "Transmission Weight" if "Transmission Weight" in bsdf.inputs else "Transmission"
        bsdf.inputs[key].default_value = transmission
    try:
        if normalized_alpha_mode == "MASK":
            material.blend_method = "CLIP"
            material.alpha_threshold = 0.5
        elif normalized_alpha_mode == "BLEND":
            material.blend_method = "BLEND"
        else:
            material.blend_method = "OPAQUE"
    except (AttributeError, TypeError):
        pass
    return material


MATERIALS: dict[str, bpy.types.Material] = {}


def material_key(value: object) -> str:
    cleaned = "".join(
        char if char.isalnum() else "_"
        for char in str(value or "").strip().lower()
    )
    return "_".join(part for part in cleaned.split("_") if part)


def scalar_material(name: str, payload: dict) -> bpy.types.Material:
    raw_color = payload.get("base_color", [0.8, 0.8, 0.8, 1.0])
    try:
        color = tuple(
            max(0.0, min(1.0, float(component)))
            for component in raw_color
        )
    except (TypeError, ValueError):
        color = (0.8, 0.8, 0.8, 1.0)
    if len(color) != 4:
        color = (0.8, 0.8, 0.8, 1.0)
    try:
        roughness = max(0.0, min(1.0, float(payload.get("roughness", 0.65))))
        metallic = max(0.0, min(1.0, float(payload.get("metallic", 0.0))))
    except (TypeError, ValueError):
        roughness, metallic = 0.65, 0.0
    material = make_pbr(
        f"PBR_{material_key(name) or 'fallback'}",
        color,
        roughness=roughness,
        metallic=metallic,
        alpha_mode=str(payload.get("alpha_mode") or "OPAQUE").upper(),
        double_sided=bool(payload.get("double_sided", False)),
    )
    material["texture_scale_m"] = max(0.01, float(payload.get("texture_scale_m") or 1.0))
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes["Principled BSDF"]
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "MaterialUV"
    for field, socket in (
        ("base_color_texture", "Base Color"),
        ("roughness_texture", "Roughness"),
        ("metallic_texture", "Metallic"),
        ("normal_texture", "Normal"),
    ):
        path = payload.get(field)
        if not path or not Path(str(path)).is_file():
            continue
        try:
            image = bpy.data.images.load(str(path), check_existing=True)
        except RuntimeError as exc:
            print(f"[generate_building] could not load {field} {path}: {exc}")
            continue
        image.colorspace_settings.name = "sRGB" if field == "base_color_texture" else "Non-Color"
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = image
        texture.extension = "REPEAT"
        links.new(uv.outputs["UV"], texture.inputs["Vector"])
        if field == "normal_texture":
            normal = nodes.new("ShaderNodeNormalMap")
            normal.uv_map = "MaterialUV"
            links.new(texture.outputs["Color"], normal.inputs["Color"])
            links.new(normal.outputs["Normal"], bsdf.inputs[socket])
        else:
            links.new(texture.outputs["Color"], bsdf.inputs[socket])
    return material


def material_for_preset(
    preset: object,
    fallback_role: str,
) -> bpy.types.Material:
    key = material_key(preset)
    if key:
        resolved = MATERIALS.get(f"preset:{key}")
        if resolved is not None:
            return resolved
    return MATERIALS[fallback_role]


def planned_default(role: str, fallback_role: str) -> bpy.types.Material:
    defaults = MATERIAL_PLAN.get("defaults") or {}
    preset = defaults.get(role) if isinstance(defaults, dict) else None
    return material_for_preset(preset, fallback_role)


def planned_indexed(
    collection: str,
    index: int,
    default_role: str,
    fallback_role: str,
) -> bpy.types.Material:
    presets = MATERIAL_PLAN.get(collection) or []
    preset = presets[index] if isinstance(presets, list) and index < len(presets) else None
    if preset is not None:
        return material_for_preset(preset, fallback_role)
    return planned_default(default_role, fallback_role)


def build_materials() -> None:
    style = PLAN.get("style") or {}
    floor_preset = str(style.get("floor_material") or "wood").lower()
    if "marble" in floor_preset or "tile" in floor_preset:
        floor_name = "Floor_Stone"
        floor_color = (0.72, 0.74, 0.75, 1.0)
        floor_roughness = 0.32
    else:
        floor_name = "Floor_Wood"
        floor_color = (0.52, 0.34, 0.20, 1.0)
        floor_roughness = 0.45

    MATERIALS["wall"] = make_pbr("Wall_Plaster", (0.90, 0.89, 0.86, 1.0), roughness=0.82)
    MATERIALS["floor"] = make_pbr(floor_name, floor_color, roughness=floor_roughness)
    MATERIALS["ceiling"] = make_pbr("Ceiling_Paint", (0.92, 0.92, 0.90, 1.0), roughness=0.9)
    MATERIALS["baseboard"] = make_pbr("Baseboard_Paint", (0.94, 0.93, 0.90, 1.0), roughness=0.5)
    MATERIALS["door"] = make_pbr("Door_Wood", (0.42, 0.26, 0.14, 1.0), roughness=0.4)
    MATERIALS["frame"] = make_pbr("Frame_Paint", (0.93, 0.92, 0.89, 1.0), roughness=0.45)
    MATERIALS["glass"] = make_pbr("Window_Glass", (0.8, 0.9, 0.95, 1.0), roughness=0.05, transmission=1.0)
    MATERIALS["upholstery"] = make_pbr("Furniture_Upholstery", (0.24, 0.43, 0.55, 1.0), roughness=0.78)
    MATERIALS["upholstery_cushion"] = make_pbr(
        "Furniture_Upholstery_Cushion",
        (0.34, 0.54, 0.63, 1.0),
        roughness=0.84,
    )
    MATERIALS["fabric_light"] = make_pbr("Furniture_Fabric_Light", (0.82, 0.78, 0.69, 1.0), roughness=0.86)
    MATERIALS["fabric_accent"] = make_pbr(
        "Furniture_Fabric_Accent",
        (0.69, 0.66, 0.58, 1.0),
        roughness=0.9,
    )
    MATERIALS["wood"] = make_pbr("Furniture_Wood", (0.39, 0.22, 0.11, 1.0), roughness=0.52)
    MATERIALS["wood_light"] = make_pbr("Furniture_Wood_Light", (0.62, 0.42, 0.23, 1.0), roughness=0.50)
    MATERIALS["counter"] = make_pbr("Counter_Stone", (0.68, 0.69, 0.66, 1.0), roughness=0.28)
    MATERIALS["cabinet"] = make_pbr("Cabinet_Wood", (0.34, 0.18, 0.09, 1.0), roughness=0.48)
    MATERIALS["cabinet_front"] = make_pbr(
        "Cabinet_Front",
        (0.43, 0.25, 0.13, 1.0),
        roughness=0.52,
    )
    MATERIALS["metal"] = make_pbr("Metal_Dark", (0.12, 0.14, 0.16, 1.0), roughness=0.24, metallic=0.72)
    MATERIALS["fixture"] = make_pbr("Fixture_Ceramic", (0.92, 0.94, 0.93, 1.0), roughness=0.22)
    MATERIALS["rug"] = make_pbr("Rug_Fabric", (0.46, 0.20, 0.16, 1.0), roughness=0.92)
    MATERIALS["plant"] = make_pbr("Plant_Leaves", (0.12, 0.38, 0.17, 1.0), roughness=0.8)
    MATERIALS["pot"] = make_pbr("Plant_Pot", (0.38, 0.20, 0.12, 1.0), roughness=0.72)
    planned_materials = MATERIAL_PLAN.get("materials") or {}
    if isinstance(planned_materials, dict):
        for preset_name, payload in sorted(planned_materials.items()):
            if not isinstance(payload, dict):
                continue
            key = material_key(preset_name)
            if key:
                MATERIALS[f"preset:{key}"] = scalar_material(key, payload)

    # Grounded procedural furniture uses the same real surface maps as the
    # architecture without replacing the user's item list or placements.
    for role, preset in (("wood", "wood"), ("wood_light", "wood"), ("cabinet", "wood")):
        mapped = MATERIALS.get(f"preset:{preset}")
        if mapped is not None:
            MATERIALS[role] = mapped


# ---------------------------------------------------------------------------
# Geometry helpers


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.collection.objects.link(obj)
    return obj


def new_box(name: str, size: Vector, location: Vector, z_rotation: float, material: bpy.types.Material) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    hx, hy, hz = size.x / 2, size.y / 2, size.z / 2
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    # Keep every face counter-clockwise from outside the box.  Cycles does not
    # bake useful direct/indirect light onto backfaces; the former inward
    # winding therefore produced black wall and trim lightmaps even though
    # double-sided realtime glTF materials looked acceptable in no-bake mode.
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = (0.0, 0.0, z_rotation)
    obj.data.materials.append(material)
    return link(obj)


def wall_vec(wall: dict) -> tuple[Vector, Vector, float, float]:
    start = Vector((wall["start"]["x"], wall["start"]["y"], 0.0))
    end = Vector((wall["end"]["x"], wall["end"]["y"], 0.0))
    direction = end - start
    length = direction.length
    angle = math.atan2(direction.y, direction.x)
    return start, end, length, angle


def apply_finish_regions(obj, regions, wall=None):
    """Replace triangles in place, preserving original materials and solid shape."""
    if not regions:
        return obj
    bpy.context.view_layer.update()
    original = obj.data
    original.calc_loop_triangles()
    vertices = [tuple(obj.matrix_world @ vertex.co) for vertex in original.vertices]
    triangles = list(original.loop_triangles)
    faces = [list(triangle.vertices) for triangle in triangles]
    original_indices = [original.polygons[triangle.polygon_index].material_index for triangle in triangles]
    vertices, faces, labels, sources = partition_finish_mesh(vertices, faces, regions, wall=wall)
    inverse = obj.matrix_world.inverted()
    mesh = bpy.data.meshes.new(original.name + "_Finishes")
    mesh.from_pydata([tuple(inverse @ Vector(point)) for point in vertices], [], faces)
    for material in original.materials:
        mesh.materials.append(material)
    material_indices = {}
    for preset in sorted({label for label in labels if label is not None}):
        material_indices[preset] = len(mesh.materials)
        mesh.materials.append(material_for_preset(preset, "wall" if wall else "floor"))
    for face, label, source in zip(mesh.polygons, labels, sources):
        face.material_index = material_indices[label] if label is not None else original_indices[source]
    mesh.update()
    obj.data = mesh
    if original.users == 0:
        bpy.data.meshes.remove(original)
    return obj


def assign_material_uvs() -> None:
    """Box-project in metres; vertical walls must not collapse onto XY UVs."""
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        uv = mesh.uv_layers.get("MaterialUV") or mesh.uv_layers.new(name="MaterialUV")
        mesh.uv_layers.active = uv
        uv.active_render = True
        for face in mesh.polygons:
            material = mesh.materials[face.material_index] if face.material_index < len(mesh.materials) else None
            scale = float(material.get("texture_scale_m", 1.0)) if material else 1.0
            normal = face.normal
            dominant = max(range(3), key=lambda axis: abs(normal[axis]))
            axes = (1, 2) if dominant == 0 else (0, 2) if dominant == 1 else (0, 1)
            for loop_index in face.loop_indices:
                point = mesh.vertices[mesh.loops[loop_index].vertex_index].co
                uv.data[loop_index].uv = (point[axes[0]] / scale, point[axes[1]] / scale)


def opening_interval(opening: dict, wall_length: float | None = None) -> tuple[float, float] | None:
    start, end = opening.get("start_offset_m"), opening.get("end_offset_m")
    if start is not None and end is not None:
        interval = (float(start), float(end))
    else:
        offset, width = opening.get("offset_m"), float(opening.get("width_m") or 0.9)
        if offset is None:
            return None
        interval = (float(offset) - width / 2, float(offset) + width / 2)
    start_m, end_m = sorted(interval)
    if wall_length is not None:
        start_m = max(0.0, start_m)
        end_m = min(float(wall_length), end_m)
    if end_m - start_m < MIN_OPENING_WIDTH:
        print(
            f"[generate_building] skipping invalid opening {opening.get('id') or '<unnamed>'}: "
            f"{start_m:.3f}-{end_m:.3f}m"
        )
        return None
    return start_m, end_m


def openings_on_wall(wall_id: str) -> tuple[list[dict], list[dict]]:
    doors = [d for d in PLAN.get("doors", []) if d.get("wall_id") == wall_id]
    windows = [w for w in PLAN.get("windows", []) if w.get("wall_id") == wall_id]
    return doors, windows


def normalize_opening_hosts() -> None:
    """Upgrade legacy indexed hosts in the renderer copy, never the source model."""
    walls = PLAN.get("walls") or []
    aliases = {str(index): wall for index, wall in enumerate(walls)}
    aliases.update({wall["id"]: wall for wall in walls if wall.get("id")})
    for index, wall in enumerate(walls):
        if not wall.get("id"):
            candidate = f"renderer_wall_{index}"
            while candidate in aliases:
                candidate += "_"
            wall["id"] = candidate
    for opening in [*(PLAN.get("doors") or []), *(PLAN.get("windows") or [])]:
        wall = aliases.get(str(opening.get("wall_id")))
        if wall is None and opening.get("wall_id") is None and walls:
            center = opening.get("center") or {}
            point = Vector((float(center.get("x", 0)), float(center.get("y", 0)), 0.0))
            candidates = []
            for candidate in walls:
                start, end, length, _angle = wall_vec(candidate)
                if length <= 0:
                    continue
                direction = (end - start) / length
                offset = min(length, max(0.0, (point - start).dot(direction)))
                candidates.append(((point - start - direction * offset).length, candidate))
            if candidates:
                distance, candidate = min(candidates, key=lambda pair: pair[0])
                if distance <= max(float(candidate.get("thickness_m") or 0.12) * 3, 0.35):
                    wall = candidate
        if wall is None:
            print(f"[generate_building] opening {opening.get('id')} has no valid wall host")
            continue
        opening["wall_id"] = wall["id"]
        if opening.get("offset_m") is None and opening.get("start_offset_m") is None:
            start, end, length, _angle = wall_vec(wall)
            if length > 0:
                center = opening.get("center") or {}
                point = Vector((float(center.get("x", 0)), float(center.get("y", 0)), 0.0))
                opening["offset_m"] = (point - start).dot((end - start) / length)


def merge_wall_junctions() -> None:
    """Remove overlapping interior faces that bake as black squares at junctions."""
    walls = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.name.startswith("Wall_")]
    if len(walls) < 2:
        return
    shell = walls[0]
    operands = bpy.data.collections.new("WallUnionOperands")
    for wall in walls[1:]:
        operands.objects.link(wall)
    modifier = shell.modifiers.new("Continuous_Wall_Shell", "BOOLEAN")
    modifier.operation = "UNION"
    modifier.solver = "EXACT"
    modifier.operand_type = "COLLECTION"
    modifier.collection = operands
    if hasattr(modifier, "material_mode"):
        modifier.material_mode = "TRANSFER"
    _make_sole_active(shell)
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    for wall in walls[1:]:
        bpy.data.objects.remove(wall, do_unlink=True)
    bpy.data.collections.remove(operands)
    shell.name = "Wall_Shell"


def build_wall(wall: dict, index: int) -> bpy.types.Object:
    start, _end, length, angle = wall_vec(wall)
    thickness = float(wall.get("thickness_m") or 0.12)
    height = float(wall.get("height_m") or WALL_HEIGHT_DEFAULT)
    center = start + Vector((math.cos(angle), math.sin(angle), 0.0)) * (length / 2)
    wall_material = planned_indexed(
        "wall_presets",
        index,
        "wall",
        "wall",
    )
    obj = new_box(
        f"Wall_{index:03d}",
        Vector((length, thickness, height)),
        Vector((center.x, center.y, height / 2)),
        angle,
        wall_material,
    )
    doors, windows = openings_on_wall(wall.get("id") or "")
    cutters: list[bpy.types.Object] = []
    for opening in doors:
        interval = opening_interval(opening, length)
        if interval is None:
            continue
        o_start, o_end = interval
        width = o_end - o_start
        door_height = float(opening.get("height_m") or 2.1)
        local = (o_start + o_end) / 2
        position = start + Vector((math.cos(angle), math.sin(angle), 0.0)) * local
        cutters.append(
            new_box(
                f"Cut_Door_{index:03d}_{len(cutters)}",
                Vector((width, thickness * 3, door_height)),
                Vector((position.x, position.y, door_height / 2)),
                angle,
                wall_material,
            )
        )
    for opening in windows:
        interval = opening_interval(opening, length)
        if interval is None:
            continue
        o_start, o_end = interval
        width = o_end - o_start
        window_height = float(opening.get("height_m") or 1.2)
        sill = float(opening.get("sill_height_m", 0.9))
        local = (o_start + o_end) / 2
        position = start + Vector((math.cos(angle), math.sin(angle), 0.0)) * local
        cutters.append(
            new_box(
                f"Cut_Window_{index:03d}_{len(cutters)}",
                Vector((width, thickness * 3, window_height)),
                Vector((position.x, position.y, sill + window_height / 2)),
                angle,
                wall_material,
            )
        )
    for cutter in cutters:
        cutter.display_type = "WIRE"
        cutter.hide_render = True
        modifier = obj.modifiers.new("Opening", "BOOLEAN")
        modifier.operation = "DIFFERENCE"
        modifier.solver = "EXACT"
        modifier.object = cutter
    if cutters:
        # Explicit selection works on both Blender 3.4 (the Debian/Docker
        # baseline) and current Blender. It avoids relying on newer context
        # override behavior for operator polling.
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for modifier in list(obj.modifiers):
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        for cutter in cutters:
            bpy.data.objects.remove(cutter, do_unlink=True)
    apply_finish_regions(obj, [region for region in MATERIAL_PLAN.get("wall_regions", [])
                              if region["wall_index"] == index], wall=wall)
    return obj


def build_polygon_slab(name: str, points: list[dict], z: float, thickness: float, material: bpy.types.Material) -> bpy.types.Object | None:
    coords = [Vector((p["x"], p["y"], 0.0)) for p in points]
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords.pop()
    if len(coords) < 3:
        return None
    triangles = triangulate_indices(coords)
    if not triangles:
        return None
    mesh = bpy.data.meshes.new(name)
    top = [(c.x, c.y, z) for c in coords]
    bottom = [(c.x, c.y, z - thickness) for c in coords]
    verts = top + bottom
    n = len(coords)
    clockwise = sum(
        coords[index].x * coords[(index + 1) % n].y
        - coords[(index + 1) % n].x * coords[index].y
        for index in range(n)
    ) < 0
    faces: list[tuple[int, ...]] = []
    for tri in triangles:
        # tessellate_polygon follows the source loop's winding, which is
        # commonly clockwise in reconstructed plans.  Normalize the top to
        # counter-clockwise and make the bottom its exact opposite.
        top_face = tuple(reversed(tri)) if clockwise else tuple(tri)
        faces.append(top_face)
        faces.append(tuple(index + n for index in reversed(top_face)))
    for i in range(n):
        j = (i + 1) % n
        if clockwise:
            faces.append((i, j, j + n, i + n))
        else:
            faces.append((i, i + n, j + n, j))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)
    link(obj)
    if name.startswith("Floor_") and MATERIAL_PLAN.get("floor_regions_enabled"):
        apply_finish_regions(obj, MATERIAL_PLAN.get("floor_regions", []))
    return obj


def triangulate_indices(coords: list[Vector]) -> list[tuple[int, int, int]]:
    """Normalize mathutils tessellation across Blender's supported versions."""
    lookup = {tuple(point): index for index, point in enumerate(coords)}
    return [
        tuple(vertex if isinstance(vertex, int) else lookup[tuple(vertex)] for vertex in triangle)
        for triangle in tessellate_polygon([coords])
    ]


def polygon_area(points: list[dict]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            float(point["x"]) * float(points[(index + 1) % len(points)]["y"])
            - float(points[(index + 1) % len(points)]["x"]) * float(point["y"])
            for index, point in enumerate(points)
        )
    ) / 2


def room_floor_coverage(rooms: list[dict], walls: list[dict]) -> float:
    if not rooms or not walls:
        return 0.0
    xs = [float(value) for wall in walls for value in (wall["start"]["x"], wall["end"]["x"])]
    ys = [float(value) for wall in walls for value in (wall["start"]["y"], wall["end"]["y"])]
    envelope_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    if envelope_area <= 0:
        return 0.0
    # Valid reconstructed room faces do not overlap. Capping still keeps a
    # malformed payload from reporting impossible coverage above one.
    room_area = sum(polygon_area(room.get("points") or []) for room in rooms)
    return min(1.0, room_area / envelope_area)


def build_floors(rooms: list[dict], walls: list[dict]) -> None:
    slabs = PLAN.get("slabs") or []
    if slabs:
        for index, slab in enumerate(slabs):
            build_polygon_slab(
                f"Floor_{index:03d}",
                slab.get("points") or [],
                0.0,
                float(slab.get("thickness_m") or FLOOR_THICKNESS),
                planned_indexed(
                    "slab_presets",
                    index,
                    "floor",
                    "floor",
                ),
            )
        return
    if rooms and (not walls or room_floor_coverage(rooms, walls) >= MIN_ROOM_FLOOR_COVERAGE):
        for index, room in enumerate(rooms):
            build_polygon_slab(
                f"Floor_{index:03d}",
                room.get("points") or [],
                0.0,
                FLOOR_THICKNESS,
                planned_indexed(
                    "room_floor_base_presets" if MATERIAL_PLAN.get("floor_regions_enabled") else "room_floor_presets",
                    index,
                    "floor",
                    "floor",
                ),
            )
        return
    if not walls:
        return
    xs = [float(value) for wall in walls for value in (wall["start"]["x"], wall["end"]["x"])]
    ys = [float(value) for wall in walls for value in (wall["start"]["y"], wall["end"]["y"])]
    pad = 0.3
    envelope = [
        {"x": min(xs) - pad, "y": min(ys) - pad},
        {"x": max(xs) + pad, "y": min(ys) - pad},
        {"x": max(xs) + pad, "y": max(ys) + pad},
        {"x": min(xs) - pad, "y": max(ys) + pad},
    ]
    build_polygon_slab(
        "Floor_000",
        envelope,
        0.0,
        FLOOR_THICKNESS,
        planned_default("floor", "floor"),
    )


def build_baseboards(wall: dict, index: int) -> list[bpy.types.Object]:
    start, _end, length, angle = wall_vec(wall)
    thickness = float(wall.get("thickness_m") or 0.12) * 1.15
    doors, _windows = openings_on_wall(wall.get("id") or "")
    blocked: list[tuple[float, float]] = []
    for door in doors:
        interval = opening_interval(door, length)
        if interval:
            blocked.append(interval)
    blocked.sort()
    wall_material = planned_indexed(
        "wall_presets",
        index,
        "wall",
        "baseboard",
    )
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for b_start, b_end in blocked:
        if b_start > cursor:
            spans.append((cursor, b_start))
        cursor = max(cursor, b_end)
    if cursor < length:
        spans.append((cursor, length))
    objs = []
    for span_index, (s, e) in enumerate(spans):
        if e - s < 0.05:
            continue
        mid = (s + e) / 2
        position = start + Vector((math.cos(angle), math.sin(angle), 0.0)) * mid
        objs.append(
            new_box(
                f"Baseboard_{index:03d}_{span_index}",
                Vector((e - s, thickness, BASEBOARD_HEIGHT)),
                Vector((position.x, position.y, BASEBOARD_HEIGHT / 2)),
                angle,
                wall_material,
            )
        )
    return objs


def build_door_assets(door: dict, walls_by_id: dict, index: int) -> None:
    wall = walls_by_id.get(door.get("wall_id"))
    if wall is None:
        return
    start, _end, length, angle = wall_vec(wall)
    interval = opening_interval(door, length)
    if interval is None:
        return
    o_start, o_end = interval
    width = o_end - o_start
    height = float(door.get("height_m") or 2.1)
    thickness = float(wall.get("thickness_m") or 0.12)
    direction = Vector((math.cos(angle), math.sin(angle), 0.0))
    door_material = planned_indexed(
        "door_presets",
        index,
        "door",
        "door",
    )
    # Frame: two jambs and a header hugging the cut.
    for side_offset in (o_start + 0.03, o_end - 0.03):
        position = start + direction * side_offset
        new_box(
            f"DoorJamb_{index:03d}_{side_offset:.2f}",
            Vector((0.06, thickness * 1.15, height)),
            Vector((position.x, position.y, height / 2)),
            angle,
            door_material,
        )
    header_mid = start + direction * ((o_start + o_end) / 2)
    new_box(
        f"DoorHeader_{index:03d}",
        Vector((width, thickness * 1.15, 0.08)),
        Vector((header_mid.x, header_mid.y, height + 0.04)),
        angle,
        door_material,
    )
    # Leaf hinged at hinge_side, slightly open.
    hinge_side = door.get("hinge_side") or "start"
    swing = 1.0 if (door.get("swing_side") or "left") == "left" else -1.0
    hinge_offset = o_start if hinge_side == "start" else o_end
    leaf_direction = 1.0 if hinge_side == "start" else -1.0
    hinge_point = start + direction * hinge_offset
    leaf_angle = angle + leaf_direction * swing * math.radians(DOOR_LEAF_OPEN_DEG)
    leaf_center = hinge_point + Vector((math.cos(leaf_angle), math.sin(leaf_angle), 0.0)) * (leaf_direction * width / 2)
    new_box(
        f"DoorLeaf_{index:03d}",
        Vector((width - 0.04, 0.045, height - 0.04)),
        Vector((leaf_center.x, leaf_center.y, (height - 0.04) / 2)),
        leaf_angle,
        door_material,
    )


def build_window_assets(window: dict, walls_by_id: dict, index: int) -> None:
    wall = walls_by_id.get(window.get("wall_id"))
    if wall is None:
        return
    start, _end, length, angle = wall_vec(wall)
    interval = opening_interval(window, length)
    if interval is None:
        return
    o_start, o_end = interval
    width = o_end - o_start
    height = float(window.get("height_m") or 1.2)
    sill = float(window.get("sill_height_m", 0.9))
    thickness = float(wall.get("thickness_m") or 0.12)
    direction = Vector((math.cos(angle), math.sin(angle), 0.0))
    mid = start + direction * ((o_start + o_end) / 2)
    z_mid = sill + height / 2
    frame_material = planned_indexed(
        "window_frame_presets",
        index,
        "window_frame",
        "frame",
    )
    # Frame border.
    for offset, size in (
        (Vector((0, 0, -height / 2)), Vector((width, thickness * 1.1, 0.06))),
        (Vector((0, 0, height / 2)), Vector((width, thickness * 1.1, 0.06))),
    ):
        new_box(
            f"WindowFrame_{index:03d}_{offset.z:.2f}",
            size,
            Vector((mid.x, mid.y, z_mid)) + offset,
            angle,
            frame_material,
        )
    for side in (o_start + 0.03, o_end - 0.03):
        position = start + direction * side
        new_box(
            f"WindowJamb_{index:03d}_{side:.2f}",
            Vector((0.06, thickness * 1.1, height)),
            Vector((position.x, position.y, z_mid)),
            angle,
            frame_material,
        )
    # Keep the transmission-capable glass shader until the scalar registry
    # contract can express transmission without degrading window realism.
    new_box(
        f"WindowGlass_{index:03d}",
        Vector((width - 0.05, 0.02, height - 0.05)),
        Vector((mid.x, mid.y, z_mid)),
        angle,
        MATERIALS["glass"],
    )


# ---------------------------------------------------------------------------
# Procedural furniture and architectural elements


def safe_name(value: object) -> str:
    cleaned = "".join(char if str(char).isalnum() else "_" for char in str(value or "unknown"))
    return cleaned.strip("_") or "unknown"


def oriented_xy(item: dict, local_x: float, local_y: float) -> tuple[float, float]:
    center = item.get("center") or {}
    angle = math.radians(float(item.get("rotation_deg") or 0.0))
    return (
        float(center.get("x") or 0.0) + local_x * math.cos(angle) - local_y * math.sin(angle),
        float(center.get("y") or 0.0) + local_x * math.sin(angle) + local_y * math.cos(angle),
    )


def asset_box(
    prefix: str,
    item: dict,
    part: str,
    local_x: float,
    local_y: float,
    width: float,
    depth: float,
    height: float,
    z_center: float,
    material: str,
    bevel_width: float | None = None,
    bevel_segments: int = 2,
) -> bpy.types.Object:
    x, y = oriented_xy(item, local_x, local_y)
    obj = new_box(
        f"{prefix}_{safe_name(part)}",
        Vector((max(0.025, width), max(0.025, depth), max(0.025, height))),
        Vector((x, y, z_center)),
        math.radians(float(item.get("rotation_deg") or 0.0)),
        MATERIALS[material],
    )
    bevel = obj.modifiers.new("Soft_Edges", "BEVEL")
    shortest_side = max(0.025, min(width, depth, height))
    requested_bevel = (
        min(0.025, max(0.004, shortest_side * 0.08))
        if bevel_width is None
        else max(0.002, float(bevel_width))
    )
    bevel.width = min(requested_bevel, shortest_side * 0.42)
    bevel.segments = max(1, int(bevel_segments))
    return obj


def asset_cylinder(
    prefix: str,
    item: dict,
    part: str,
    local_x: float,
    local_y: float,
    width: float,
    depth: float,
    height: float,
    z_center: float,
    material: str,
    *,
    segments: int = 16,
    top_scale: float = 1.0,
    local_rotation_deg: float = 0.0,
) -> bpy.types.Object:
    """Build a context-free elliptical cylinder or frustum."""
    width = max(0.025, float(width))
    depth = max(0.025, float(depth))
    height = max(0.025, float(height))
    segments = max(8, int(segments))
    top_scale = max(0.05, float(top_scale))
    bottom_rx, bottom_ry = width / 2, depth / 2
    top_rx, top_ry = bottom_rx * top_scale, bottom_ry * top_scale
    hz = height / 2
    verts = []
    for z, rx, ry in ((-hz, bottom_rx, bottom_ry), (hz, top_rx, top_ry)):
        verts.extend(
            (
                rx * math.cos(math.tau * index / segments),
                ry * math.sin(math.tau * index / segments),
                z,
            )
            for index in range(segments)
        )
    faces = [
        tuple(reversed(range(segments))),
        tuple(range(segments, segments * 2)),
    ]
    for index in range(segments):
        next_index = (index + 1) % segments
        faces.append(
            (
                index,
                next_index,
                segments + next_index,
                segments + index,
            )
        )

    name = f"{prefix}_{safe_name(part)}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    x, y = oriented_xy(item, local_x, local_y)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector((x, y, z_center))
    obj.rotation_euler = (
        0.0,
        0.0,
        math.radians(float(item.get("rotation_deg") or 0.0) + local_rotation_deg),
    )
    obj.data.materials.append(MATERIALS[material])
    link(obj)
    bevel = obj.modifiers.new("Soft_Rims", "BEVEL")
    bevel.width = min(0.008, min(width, depth, height) * 0.12)
    bevel.segments = 2
    return obj


def asset_ellipsoid(
    prefix: str,
    item: dict,
    part: str,
    local_x: float,
    local_y: float,
    width: float,
    depth: float,
    height: float,
    z_center: float,
    material: str,
    *,
    longitude_segments: int = 16,
    latitude_segments: int = 8,
    local_rotation_deg: float = 0.0,
) -> bpy.types.Object:
    """Build a smooth low-poly ellipsoid without relying on bpy operators."""
    width = max(0.025, float(width))
    depth = max(0.025, float(depth))
    height = max(0.025, float(height))
    longitude_segments = max(8, int(longitude_segments))
    latitude_segments = max(4, int(latitude_segments))
    rx, ry, rz = width / 2, depth / 2, height / 2
    verts = [(0.0, 0.0, -rz)]
    for latitude in range(1, latitude_segments):
        phi = -math.pi / 2 + math.pi * latitude / latitude_segments
        ring_radius = math.cos(phi)
        verts.extend(
            (
                rx * ring_radius * math.cos(math.tau * longitude / longitude_segments),
                ry * ring_radius * math.sin(math.tau * longitude / longitude_segments),
                rz * math.sin(phi),
            )
            for longitude in range(longitude_segments)
        )
    top_index = len(verts)
    verts.append((0.0, 0.0, rz))

    faces = []
    first_ring = 1
    for longitude in range(longitude_segments):
        next_longitude = (longitude + 1) % longitude_segments
        faces.append((0, first_ring + next_longitude, first_ring + longitude))
    for latitude in range(latitude_segments - 2):
        lower_ring = 1 + latitude * longitude_segments
        upper_ring = lower_ring + longitude_segments
        for longitude in range(longitude_segments):
            next_longitude = (longitude + 1) % longitude_segments
            faces.append(
                (
                    lower_ring + longitude,
                    lower_ring + next_longitude,
                    upper_ring + next_longitude,
                    upper_ring + longitude,
                )
            )
    last_ring = 1 + (latitude_segments - 2) * longitude_segments
    for longitude in range(longitude_segments):
        next_longitude = (longitude + 1) % longitude_segments
        faces.append((top_index, last_ring + longitude, last_ring + next_longitude))

    name = f"{prefix}_{safe_name(part)}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    x, y = oriented_xy(item, local_x, local_y)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector((x, y, z_center))
    obj.rotation_euler = (
        0.0,
        0.0,
        math.radians(float(item.get("rotation_deg") or 0.0) + local_rotation_deg),
    )
    obj.data.materials.append(MATERIALS[material])
    return link(obj)


def build_table(item: dict, prefix: str, width: float, depth: float, coffee: bool = False) -> None:
    surface_z = 0.42 if coffee else 0.76
    top_thickness = 0.07
    top_bottom = surface_z - top_thickness
    asset_box(
        prefix,
        item,
        "Top",
        0,
        0,
        width,
        depth,
        top_thickness,
        surface_z - top_thickness / 2,
        "wood_light",
        bevel_width=0.035,
        bevel_segments=3,
    )
    leg_height = top_bottom
    leg_width = max(0.035, min(width, depth) * 0.08)
    apron_height = min(0.12, leg_height * 0.22)
    apron_z = top_bottom - apron_height / 2
    apron_thickness = max(0.025, min(0.035, min(width, depth) * 0.08))
    apron_y = max(0.0, depth / 2 - apron_thickness / 2)
    apron_x = max(0.0, width / 2 - apron_thickness / 2)
    asset_box(prefix, item, "Apron_Front", 0, -apron_y, width * 0.78, apron_thickness, apron_height, apron_z, "wood")
    asset_box(prefix, item, "Apron_Back", 0, apron_y, width * 0.78, apron_thickness, apron_height, apron_z, "wood")
    asset_box(prefix, item, "Apron_Left", -apron_x, 0, apron_thickness, depth * 0.72, apron_height, apron_z, "wood")
    asset_box(prefix, item, "Apron_Right", apron_x, 0, apron_thickness, depth * 0.72, apron_height, apron_z, "wood")
    for x_sign in (-1.0, 1.0):
        for y_sign in (-1.0, 1.0):
            asset_cylinder(
                prefix,
                item,
                f"Leg_{int(x_sign)}_{int(y_sign)}",
                x_sign * width * 0.38,
                y_sign * depth * 0.36,
                leg_width,
                leg_width,
                leg_height,
                leg_height / 2,
                "wood",
                segments=12,
                top_scale=1.28,
            )


def asset_revolved_shell(
    prefix: str,
    item: dict,
    part: str,
    profile: list[tuple[float, float]],
    width: float,
    depth: float,
    local_y: float,
) -> bpy.types.Object:
    """Revolve a closed ceramic profile, retaining the bowl's open cavity."""
    segments = 32
    rings = profile[:-1] if profile[0] == profile[-1] else profile
    verts = [
        (width / 2 * radius * math.cos(math.tau * index / segments),
         depth / 2 * radius * math.sin(math.tau * index / segments), z)
        for radius, z in rings
        for index in range(segments)
    ]
    faces = []
    for ring in range(len(rings)):
        following_ring = (ring + 1) % len(rings)
        for index in range(segments):
            following_index = (index + 1) % segments
            faces.append((ring * segments + index, ring * segments + following_index,
                          following_ring * segments + following_index,
                          following_ring * segments + index))
    name = f"{prefix}_{safe_name(part)}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    x, y = oriented_xy(item, 0, local_y)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector((x, y, 0))
    obj.rotation_euler.z = math.radians(float(item.get("rotation_deg") or 0.0))
    obj.data.materials.append(MATERIALS["fixture"])
    link(obj)
    return obj


def asset_family(category: str) -> str:
    """Resolve specific semantic categories before broad room-like tokens."""
    normalized = category.lower().replace("-", "_").replace(" ", "_")
    tokens = {token for token in normalized.split("_") if token}
    if "sink" in tokens or normalized.endswith("sink"):
        return "sink"
    if {"stove", "stovetop", "hob", "cooktop"} & tokens:
        return "stove"
    if (
        "table" in tokens
        or normalized.endswith("table")
        or "nightstand" in tokens
        or "bedside" in tokens
    ):
        return "table"
    if "chair" in tokens:
        return "chair"
    if "bed" in tokens or normalized.startswith("bed_") or normalized.endswith("_bed"):
        return "bed"
    if "sofa" in tokens or "couch" in tokens:
        return "sofa"
    if {"wardrobe", "cabinet", "shelf", "bookshelf", "bookcase", "closet"} & tokens:
        return "wardrobe"
    if "toilet" in tokens or "wc" in tokens:
        return "toilet"
    if "counter" in tokens or "kitchen" in tokens:
        return "counter"
    if {"bath", "bathtub", "fixture"} & tokens or "bath" in normalized:
        return "fixture"
    if "rug" in tokens or "carpet" in tokens:
        return "rug"
    if "tv" in tokens or "television" in tokens:
        return "tv"
    if "plant" in tokens:
        return "plant"
    return "generic"


def build_procedural_asset(item: dict, prefix: str, category: str) -> None:
    category = category.lower()
    family = asset_family(category)
    width = max(0.20, float(item.get("width_m") or 0.60))
    depth = max(0.20, float(item.get("depth_m") or 0.60))

    if family == "bed":
        # Keep every visible part inside the grounded footprint. Expanding a
        # detected bed in the renderer can push it through an adjacent wall.
        asset_box(prefix, item, "Frame", 0, 0, width, depth, 0.18, 0.13, "wood", bevel_width=0.018)
        headboard_depth = max(0.025, depth * 0.07)
        asset_box(
            prefix,
            item,
            "Mattress",
            0,
            -depth * 0.035,
            width * 0.93,
            depth * 0.82,
            0.21,
            0.315,
            "fabric_light",
            bevel_width=0.055,
            bevel_segments=3,
        )
        asset_box(
            prefix,
            item,
            "Duvet",
            0,
            -depth * 0.15,
            width * 0.88,
            depth * 0.54,
            0.065,
            0.448,
            "fabric_accent",
            bevel_width=0.03,
            bevel_segments=3,
        )
        asset_box(
            prefix,
            item,
            "Headboard",
            0,
            max(0.0, depth / 2 - headboard_depth / 2),
            width * 0.96,
            headboard_depth,
            0.74,
            0.40,
            "wood",
            bevel_width=0.018,
        )
        pillow_count = 2 if width >= 1.05 else 1
        pillow_width = width * (0.36 if pillow_count == 2 else 0.56)
        for pillow_index in range(pillow_count):
            pillow_x = (
                (pillow_index - (pillow_count - 1) / 2) * width * 0.43
                if pillow_count > 1
                else 0.0
            )
            asset_ellipsoid(
                prefix,
                item,
                f"Pillow_{pillow_index + 1:02d}",
                pillow_x,
                depth * 0.29,
                pillow_width,
                depth * 0.16,
                0.12,
                0.49,
                "fabric_light",
            )
        return

    if family == "sofa":
        # Small sofa footprints often represent single modules in a sectional.
        # Preserve those modules and let cushion count communicate their scale.
        arm_width = max(0.065, min(width * 0.105, 0.16))
        inner_width = max(width - arm_width * 2.0, width * 0.62)
        cushion_count = 1 if width < 1.15 else 2 if width < 2.10 else 3
        cushion_gap = min(0.025, inner_width * 0.025)
        cushion_width = (
            inner_width - cushion_gap * (cushion_count - 1)
        ) / cushion_count
        asset_box(
            prefix,
            item,
            "Base",
            0,
            0,
            width * 0.92,
            depth * 0.82,
            0.16,
            0.16,
            "upholstery",
            bevel_width=0.025,
        )
        asset_box(
            prefix,
            item,
            "Back",
            0,
            depth * 0.45,
            width * 0.88,
            depth * 0.10,
            0.58,
            0.47,
            "upholstery",
            bevel_width=0.025,
            bevel_segments=3,
        )
        for cushion_index in range(cushion_count):
            cushion_x = (
                -inner_width / 2
                + cushion_width / 2
                + cushion_index * (cushion_width + cushion_gap)
            )
            asset_box(
                prefix,
                item,
                f"Seat_Cushion_{cushion_index + 1:02d}",
                cushion_x,
                -depth * 0.08,
                cushion_width * 0.96,
                depth * 0.60,
                0.17,
                0.325,
                "upholstery_cushion",
                bevel_width=0.05,
                bevel_segments=3,
            )
            asset_box(
                prefix,
                item,
                f"Back_Cushion_{cushion_index + 1:02d}",
                cushion_x,
                depth * 0.37,
                cushion_width * 0.96,
                depth * 0.17,
                0.43,
                0.575,
                "upholstery_cushion",
                bevel_width=0.05,
                bevel_segments=3,
            )
        for side in (-1.0, 1.0):
            asset_box(
                prefix,
                item,
                f"Arm_{int(side)}",
                side * (width - arm_width) / 2,
                0,
                arm_width,
                depth * 0.88,
                0.46,
                0.31,
                "upholstery",
                bevel_width=0.035,
                bevel_segments=3,
            )
            for y_sign in (-1.0, 1.0):
                asset_cylinder(
                    prefix,
                    item,
                    f"Foot_{int(side)}_{int(y_sign)}",
                    side * width * 0.39,
                    y_sign * depth * 0.31,
                    0.045,
                    0.045,
                    0.09,
                    0.045,
                    "wood",
                    segments=10,
                    top_scale=1.18,
                )
        return

    if family == "chair":
        asset_box(
            prefix,
            item,
            "Seat",
            0,
            -depth * 0.03,
            width * 0.92,
            depth * 0.82,
            0.11,
            0.45,
            "upholstery_cushion",
            bevel_width=0.035,
            bevel_segments=3,
        )
        asset_box(
            prefix,
            item,
            "Back",
            0,
            depth * 0.445,
            width * 0.86,
            depth * 0.09,
            0.46,
            0.69,
            "upholstery",
            bevel_width=0.03,
            bevel_segments=3,
        )
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                asset_cylinder(
                    prefix,
                    item,
                    f"Leg_{int(x_sign)}_{int(y_sign)}",
                    x_sign * width * 0.37,
                    y_sign * depth * 0.34,
                    0.038,
                    0.038,
                    0.40,
                    0.20,
                    "wood",
                    segments=10,
                    top_scale=1.18,
                )
        return

    if family == "table":
        coffee = "coffee" in category or "side" in category
        build_table(item, prefix, width, depth, coffee=coffee)
        return

    if family == "wardrobe":
        asset_box(prefix, item, "Carcass", 0, 0, width, depth, 1.85, 0.925, "cabinet")
        door_depth = min(0.035, depth)
        door_y = -max(0.0, depth / 2 - door_depth / 2)
        asset_box(prefix, item, "Door_Left", -width * 0.24, door_y, width * 0.46, door_depth, 1.66, 0.93, "wood_light")
        asset_box(prefix, item, "Door_Right", width * 0.24, door_y, width * 0.46, door_depth, 1.66, 0.93, "wood_light")
        return

    if family == "stove":
        asset_box(prefix, item, "Body", 0, depth * 0.015, width * 0.96, depth * 0.93, 0.86, 0.43, "cabinet")
        oven_door_depth = min(0.026, depth)
        oven_door_y = max(0.0, depth / 2 - oven_door_depth / 2)
        for face_name, face_sign in (("A", -1.0), ("B", 1.0)):
            asset_box(
                prefix,
                item,
                f"Oven_Door_{face_name}",
                0,
                face_sign * oven_door_y,
                width * 0.76,
                oven_door_depth,
                0.46,
                0.48,
                "metal",
                bevel_width=0.012,
            )
        asset_box(
            prefix,
            item,
            "Cooktop",
            0,
            0,
            width,
            depth,
            0.055,
            0.895,
            "metal",
            bevel_width=0.014,
        )
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                asset_cylinder(
                    prefix,
                    item,
                    f"Burner_{int(x_sign)}_{int(y_sign)}",
                    x_sign * width * 0.24,
                    y_sign * depth * 0.23,
                    min(width, depth) * 0.22,
                    min(width, depth) * 0.22,
                    0.016,
                    0.931,
                    "fixture",
                    segments=14,
                )
        return

    if family == "sink":
        asset_box(prefix, item, "Cabinet", 0, depth * 0.015, width * 0.96, depth * 0.93, 0.86, 0.43, "cabinet")
        basin_width = width * 0.70
        basin_depth = depth * 0.58
        rim_width = max(0.035, min(width, depth) * 0.075)
        asset_box(prefix, item, "Rim_Front", 0, -depth * 0.355, width * 0.84, rim_width, 0.055, 0.895, "fixture", bevel_width=0.012)
        asset_box(prefix, item, "Rim_Back", 0, depth * 0.355, width * 0.84, rim_width, 0.055, 0.895, "fixture", bevel_width=0.012)
        asset_box(prefix, item, "Rim_Left", -width * 0.39, 0, rim_width, depth * 0.64, 0.055, 0.895, "fixture", bevel_width=0.012)
        asset_box(prefix, item, "Rim_Right", width * 0.39, 0, rim_width, depth * 0.64, 0.055, 0.895, "fixture", bevel_width=0.012)
        # A low dark insert below the four rim rails reads as a recessed basin
        # without a fragile boolean or a convex "metal mound".
        asset_box(
            prefix,
            item,
            "Basin",
            0,
            -depth * 0.015,
            basin_width,
            basin_depth,
            0.025,
            0.875,
            "metal",
            bevel_width=0.045,
            bevel_segments=3,
        )
        faucet_size = max(0.03, min(width, depth) * 0.065)
        asset_cylinder(
            prefix,
            item,
            "Faucet_Base",
            0,
            depth * 0.37,
            faucet_size,
            faucet_size,
            0.25,
            1.02,
            "metal",
            segments=12,
        )
        asset_box(
            prefix,
            item,
            "Faucet_Spout",
            0,
            depth * 0.22,
            faucet_size,
            depth * 0.30,
            faucet_size,
            1.135,
            "metal",
            bevel_width=0.012,
        )
        return

    if family == "counter":
        asset_box(prefix, item, "Cabinet", 0, depth * 0.025, width * 0.96, depth * 0.90, 0.84, 0.45, "cabinet")
        asset_box(
            prefix,
            item,
            "Worktop",
            0,
            0,
            width,
            depth,
            0.07,
            0.905,
            "counter",
            bevel_width=0.016,
        )
        asset_box(
            prefix,
            item,
            "ToeKick",
            0,
            -depth * 0.425,
            width * 0.90,
            depth * 0.08,
            0.12,
            0.06,
            "metal",
            bevel_width=0.006,
        )
        module_count = max(1, min(6, round(width / 0.58)))
        module_span = width * 0.90 / module_count
        front_depth = min(0.025, depth)
        handle_depth = min(0.025, depth)
        for module_index in range(module_count):
            module_x = -width * 0.45 + module_span * (module_index + 0.5)
            # The source gives a long-axis rotation but not which side faces
            # the room. Detail both long faces so wall-side hardware is hidden
            # naturally and the visible side is never left blank.
            for face_name, face_sign in (("A", -1.0), ("B", 1.0)):
                asset_box(
                    prefix,
                    item,
                    f"Front_{face_name}_{module_index + 1:02d}",
                    module_x,
                    face_sign * max(0.0, depth / 2 - front_depth / 2),
                    max(0.05, module_span - 0.014),
                    front_depth,
                    0.62,
                    0.49,
                    "cabinet_front",
                    bevel_width=0.008,
                )
                asset_box(
                    prefix,
                    item,
                    f"Handle_{face_name}_{module_index + 1:02d}",
                    module_x,
                    face_sign * max(0.0, depth / 2 - handle_depth / 2),
                    min(0.16, module_span * 0.34),
                    handle_depth,
                    0.022,
                    0.72,
                    "metal",
                    bevel_width=0.006,
                )
        return

    if family == "toilet":
        asset_cylinder(prefix, item, "Pedestal", 0, -depth * 0.09,
                       width * 0.48, depth * 0.43, 0.28, 0.14, "fixture", segments=24)
        asset_revolved_shell(
            prefix, item, "Bowl",
            [(0.48, 0.18), (0.90, 0.36), (0.94, 0.44), (0.78, 0.44),
             (0.58, 0.27), (0.12, 0.22), (0.12, 0.18), (0.48, 0.18)],
            width, depth * 0.74, -depth * 0.12,
        )
        asset_revolved_shell(
            prefix, item, "Seat",
            [(0.78, 0.44), (0.99, 0.44), (0.99, 0.48), (0.78, 0.48), (0.78, 0.44)],
            width, depth * 0.74, -depth * 0.12,
        )
        asset_box(prefix, item, "Cistern", 0, depth * 0.36,
                  width * 0.88, depth * 0.24, 0.38, 0.57, "fixture", bevel_width=0.035)
        asset_box(prefix, item, "Cistern_Lid", 0, depth * 0.36,
                  width * 0.92, depth * 0.27, 0.035, 0.7775, "fixture", bevel_width=0.009)
        asset_cylinder(prefix, item, "Flush_Button", 0, depth * 0.36,
                       width * 0.12, depth * 0.08, 0.012, 0.801, "metal", segments=12)
        return

    if family == "fixture":
        asset_box(prefix, item, "Body", 0, 0, width, depth, 0.38, 0.22, "fixture")
        asset_box(prefix, item, "Inset", 0, -depth * 0.05, width * 0.68, depth * 0.67, 0.08, 0.43, "metal")
        return

    if family == "rug":
        asset_box(prefix, item, "Rug", 0, 0, width, depth, 0.025, 0.017, "rug")
        return

    if family == "tv":
        asset_box(prefix, item, "Console", 0, 0, width, depth, 0.42, 0.21, "wood")
        asset_box(prefix, item, "Screen", 0, 0, width * 0.78, 0.035, 0.78, 0.92, "metal")
        return

    if family == "plant":
        asset_cylinder(
            prefix,
            item,
            "Pot",
            0,
            0,
            width * 0.52,
            depth * 0.52,
            0.32,
            0.16,
            "pot",
            segments=14,
            top_scale=1.28,
        )
        stem_height = 0.44
        for stem_index, (stem_x, stem_y) in enumerate(
            ((-width * 0.10, 0.0), (width * 0.09, depth * 0.04), (0.0, -depth * 0.08)),
            start=1,
        ):
            asset_cylinder(
                prefix,
                item,
                f"Stem_{stem_index:02d}",
                stem_x,
                stem_y,
                0.022,
                0.022,
                stem_height,
                0.49,
                "plant",
                segments=10,
            )
        for leaf_index, leaf in enumerate(
            (
                (-width * 0.15, depth * 0.04, width * 0.38, depth * 0.30, 0.24, 0.64, -25.0),
                (width * 0.15, depth * 0.08, width * 0.40, depth * 0.28, 0.25, 0.72, 28.0),
                (0.0, -depth * 0.12, width * 0.44, depth * 0.32, 0.27, 0.79, 4.0),
                (-width * 0.06, depth * 0.02, width * 0.34, depth * 0.26, 0.24, 0.88, 52.0),
            ),
            start=1,
        ):
            leaf_x, leaf_y, leaf_width, leaf_depth, leaf_height, leaf_z, leaf_rotation = leaf
            asset_ellipsoid(
                prefix,
                item,
                f"Leaf_{leaf_index:02d}",
                leaf_x,
                leaf_y,
                leaf_width,
                leaf_depth,
                leaf_height,
                leaf_z,
                "plant",
                longitude_segments=12,
                latitude_segments=6,
                local_rotation_deg=leaf_rotation,
            )
        return

    asset_box(prefix, item, "Body", 0, 0, width, depth, 0.55, 0.275, "wood_light")


def build_furniture(item: dict, index: int) -> None:
    category = safe_name(item.get("category") or "unknown")
    prefix = f"Furniture_{index:03d}_{category}"
    build_procedural_asset(item, prefix, category)
    if item.get("height_m") is not None:
        parts = [obj for obj in bpy.context.scene.objects if obj.name.startswith(prefix + "_") and obj.type == "MESH"]
        bpy.context.view_layer.update()
        top = max((float((obj.matrix_world @ Vector(corner)).z) for obj in parts for corner in obj.bound_box), default=0.0)
        if top > 1e-6:
            scale = float(item["height_m"]) / top
            for obj in parts:
                obj.location.z *= scale
                obj.scale.z *= scale


def build_special_element(element: dict, index: int) -> None:
    kind = safe_name(element.get("kind") or "unknown")
    prefix = f"Special_{index:03d}_{kind}"
    polygon = element.get("polygon") or []
    if kind in {"balcony", "terrace"} and len(polygon) >= 3:
        build_polygon_slab(
            prefix,
            polygon,
            0.02,
            0.08,
            planned_default("balcony", "counter"),
        )
        return
    if kind in {"stair", "stairs", "staircase"}:
        # Load only the shared standard-library geometry helper. Importing the
        # full application inside Blender would require its Python dependencies.
        import runpy

        helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] / "stair_builder.py"))
        item = helpers["stair_placement"](element)
        parts = helpers["stair_parts"](item["width_m"], item["depth_m"], element.get("metadata"))
        for part in parts:
            x, y = oriented_xy(item, part["x"], part["y"])
            new_box(
                f"{prefix}_{part['name']}",
                Vector((part["width"], part["depth"], part["height"])),
                Vector((x, y, part["z"])),
                math.radians(item["rotation_deg"]),
                MATERIALS["counter"],
            )
        return
    if kind == "lift":
        item = dict(element)
        item.setdefault("center", {"x": 0.0, "y": 0.0})
        width = max(1.0, float(item.get("width_m") or 1.4))
        depth = max(1.0, float(item.get("depth_m") or 1.4))
        asset_box(prefix, item, "Floor", 0, 0, width, depth, 0.08, 0.04, "metal")
        asset_box(prefix, item, "Rear", 0, depth * 0.49, width, 0.08, 2.2, 1.1, "metal")
        for side in (-1.0, 1.0):
            asset_box(prefix, item, f"Side_{int(side)}", side * width * 0.48, 0, 0.08, depth, 2.2, 1.1, "metal")
        return
    if kind in {"kitchen_counter", "counter", "shelf"} and element.get("center"):
        build_procedural_asset(element, prefix, kind)


# ---------------------------------------------------------------------------
# Lighting


def point_in_room(x: float, y: float, points: list[dict]) -> bool:
    inside = False
    for index, a in enumerate(points):
        b = points[(index + 1) % len(points)]
        if (a["y"] > y) != (b["y"] > y):
            crossing = (b["x"] - a["x"]) * (y - a["y"]) / (b["y"] - a["y"]) + a["x"]
            if x < crossing:
                inside = not inside
    return inside


def room_light_positions(points: list[dict]) -> list[tuple[float, float]]:
    """Distribute lights inside a room, including narrow or concave floor plans."""
    if len(points) < 3 or polygon_area(points) <= 1e-8:
        return []
    xs, ys = [p["x"] for p in points], [p["y"] for p in points]
    nx = max(1, min(8, math.ceil((max(xs) - min(xs)) / 3.0)))
    ny = max(1, min(8, math.ceil((max(ys) - min(ys)) / 3.0)))
    positions = []
    for ix in range(nx):
        for iy in range(ny):
            x = min(xs) + (ix + 0.5) * (max(xs) - min(xs)) / nx
            y = min(ys) + (iy + 0.5) * (max(ys) - min(ys)) / ny
            if point_in_room(x, y, points):
                positions.append((x, y))
    if positions:
        return positions
    coords = [Vector((p["x"], p["y"], 0.0)) for p in points]
    triangles = triangulate_indices(coords)
    if not triangles:
        return []
    triangle = max(triangles, key=lambda tri: (coords[tri[1]] - coords[tri[0]]).cross(coords[tri[2]] - coords[tri[0]]).length)
    center = sum((coords[index] for index in triangle), Vector()) / 3
    return [(center.x, center.y)]


def build_lighting() -> None:
    power = LIGHTING["power_factor"]
    bpy.context.scene.view_settings.exposure = LIGHTING["exposure"]
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    sky = nodes.new("ShaderNodeTexSky")
    if hasattr(sky, "sky_type"):
        try:
            sky.sky_type = "NISHITA"
        except TypeError:
            pass
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(40)
        sky.sun_rotation = math.radians(135)
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = 0.04 * power
    tint = nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1.0
    tint.inputs[2].default_value = (*LIGHTING["color_scale"], 1.0)
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(sky.outputs["Color"], tint.inputs[1])
    links.new(tint.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])

    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data["base_energy"] = 0.1
    sun_data.energy = 0.1 * power
    sun_data.color = LIGHTING["color_scale"]
    sun_data.angle = math.radians(2.0)
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0.0, math.radians(135))
    link(sun)

    for index, room in enumerate(PLAN.get("rooms", [])):
        points = room.get("points", [])
        if len(points) < 3:
            continue
        positions = room_light_positions(points)
        area = polygon_area(points)
        walls = PLAN.get("walls") or []
        height = min((float(w.get("height_m") or WALL_HEIGHT_DEFAULT) for w in walls), default=WALL_HEIGHT_DEFAULT)
        ceiling = PLAN.get("ceiling") or {}
        if ceiling.get("enabled"):
            height = min(height, float(ceiling.get("height_m") or height))
        for fixture_index, (cx, cy) in enumerate(positions):
            name = f"RoomLight_{index:03d}_{fixture_index:02d}"
            light_data = bpy.data.lights.new(name, "POINT")
            base_energy = max(12.0, min(80.0, area * 6.0 / len(positions)))
            light_data["base_energy"] = base_energy
            light_data.energy = base_energy * power
            light_data.color = LIGHTING["light_color"]
            light_data.shadow_soft_size = 0.22
            light = bpy.data.objects.new(name, light_data)
            light.location = (cx, cy, max(0.3, height - 0.3))
            link(light)


def tune_realtime_lights_for_export() -> None:
    """Keep portable glTF lighting useful without exporting bake-level power.

    The room lights need substantial power while Cycles bakes enclosed rooms,
    but those same values can clip badly in realtime viewers.  Baked modes also
    retain procedural furniture and door leaves as ordinary PBR materials, so
    omitting lights from the GLB leaves those semantic assets almost black.
    """
    power = LIGHTING["power_factor"]
    for obj in bpy.context.scene.objects:
        if obj.type != "LIGHT":
            continue
        light = obj.data
        light["bake_energy"] = float(light.energy)
        if light.type == "SUN":
            # The glTF exporter converts Blender watts to photometric units
            # using 683 lm/W. Calibrate the exported lux/candela, not watts:
            # exporting 0.1 W/m² used to create a 68-lux browser key light.
            light.energy = (1.2 / 683.0) * power
            continue
        if light.type != "POINT":
            continue
        base_energy = float(light.get("base_energy", light.energy / power if power else 0.0))
        if MODE == "none":
            intensity_cd = max(6.0, min(18.0, base_energy * 0.30))
        else:
            intensity_cd = max(4.0, min(12.0, base_energy * 0.20))
        # Apply user power after calibration clamps; otherwise dim/bright
        # settings can collapse to the same exported punctual-light intensity.
        light.energy = intensity_cd * power * (4.0 * math.pi) / 683.0


# ---------------------------------------------------------------------------
# Lightmap baking


def _make_sole_active(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def join_objects(names_prefixes: list[str], joined_name: str) -> bpy.types.Object | None:
    targets = [o for o in bpy.context.scene.objects if o.type == "MESH" and any(o.name.startswith(p) for p in names_prefixes)]
    if not targets:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for target in targets:
        target.select_set(True)
    bpy.context.view_layer.objects.active = targets[0]
    if len(targets) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = joined_name
    return joined


def bake_object_lightmap(obj: bpy.types.Object, image_name: str, resolution: int) -> bpy.types.Image:
    lightmap = bpy.data.images.new(image_name, resolution, resolution, alpha=False, float_buffer=False)
    uv_layer = obj.data.uv_layers.get("LightmapUV") or obj.data.uv_layers.new(name="LightmapUV")
    obj.data.uv_layers.active = uv_layer
    _make_sole_active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    try:
        # Smart Project keeps connected coplanar triangles in one UV island.
        # Lightmap Pack splits every polygon, which exposed dark filtering
        # seams along the tessellation diagonals of otherwise flat floors.
        bpy.ops.uv.smart_project(island_margin=0.01)
    except Exception:
        bpy.ops.uv.lightmap_pack(PREF_CONTEXT="ALL_FACES", PREF_MARGIN_DIV=0.2)
    bpy.ops.object.mode_set(mode="OBJECT")
    for slot in obj.material_slots:
        material = slot.material
        if material is None or not material.use_nodes:
            continue
        nodes = material.node_tree.nodes
        image_node = nodes.new("ShaderNodeTexImage")
        image_node.image = lightmap
        image_node.name = f"BakeTarget_{material.name}"
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "LightmapUV"
        material.node_tree.links.new(uv_node.outputs["UV"], image_node.inputs["Vector"])
        nodes.active = image_node
    _make_sole_active(obj)
    bpy.ops.object.bake(type="COMBINED", uv_layer="LightmapUV", use_clear=True)
    return lightmap


def rewire_to_baked(obj: bpy.types.Object, lightmap: bpy.types.Image) -> None:
    """After baking, materials become emissive lightmap lookups so the GLB
    carries offline lighting that any glTF viewer displays as-is."""
    for slot in obj.material_slots:
        source = slot.material
        if source is None:
            continue
        baked = bpy.data.materials.new(f"{source.name}_Baked_{obj.name}")
        baked.use_nodes = True
        nodes = baked.node_tree.nodes
        links = baked.node_tree.links
        nodes.clear()
        image_node = nodes.new("ShaderNodeTexImage")
        image_node.image = lightmap
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "LightmapUV"
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = 1.0
        output = nodes.new("ShaderNodeOutputMaterial")
        links.new(uv_node.outputs["UV"], image_node.inputs["Vector"])
        links.new(image_node.outputs["Color"], emission.inputs["Color"])
        links.new(emission.outputs["Emission"], output.inputs["Surface"])
        slot.material = baked


def run_bake() -> None:
    groups = [
        # Keep jambs in the structural collider when baking joins the meshes.
        (["Wall_", "DoorJamb_"], "Walls_Joined", LIGHTMAP_PX),
        (["Floor_"], "Floors_Joined", LIGHTMAP_PX),
        (["Ceiling_"], "Ceilings_Joined", max(512, LIGHTMAP_PX // 2)),
        # Door leaves remain separate colliders with their DoorLeaf_* names.
        (["Baseboard_", "DoorHeader_", "WindowFrame_", "WindowJamb_"], "Trim_Joined", max(512, LIGHTMAP_PX // 2)),
    ]
    baked_groups = []
    for prefixes, joined_name, resolution in groups:
        joined = join_objects(prefixes, joined_name)
        if joined is None:
            continue
        print(f"[generate_building] baking {joined_name} at {resolution}px")
        try:
            lightmap = bake_object_lightmap(joined, f"Lightmap_{joined_name}", resolution)
        except Exception as exc:  # GPU init can fail late (e.g. outdated driver)
            if bpy.context.scene.cycles.device == "GPU":
                print(f"[generate_building] GPU bake failed ({exc}); retrying on CPU")
                bpy.context.scene.cycles.device = "CPU"
                lightmap = bake_object_lightmap(joined, f"Lightmap_{joined_name}", resolution)
            else:
                raise
        lightmap.pack()
        baked_groups.append((joined, lightmap, list(joined.data.materials)))
    # Every bake must see the same original PBR surfaces. Rewiring one group
    # early turns its already-lit pixels into emitters during the next bake.
    for joined, lightmap, original_materials in baked_groups:
        rewire_to_baked(joined, lightmap)
        if joined.name == "Walls_Joined":
            # The ceiling occludes these faces during baking. Keep exposed
            # cutaway tops in their surface material when the roof is hidden,
            # without adding overlapping geometry or changing collisions.
            top_height = min(float(w.get("height_m") or WALL_HEIGHT_DEFAULT) for w in PLAN["walls"])
            restored = {}
            for face in joined.data.polygons:
                if face.normal.z < 0.999:
                    continue
                if (joined.matrix_world @ face.center).z < top_height - 0.001:
                    continue
                source_index = face.material_index
                if source_index not in restored:
                    restored[source_index] = len(joined.data.materials)
                    joined.data.materials.append(original_materials[source_index])
                face.material_index = restored[source_index]


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    import time as _time

    started = _time.time()
    reset_scene()
    device = enable_gpu_if_available() if MODE != "none" else "n/a"
    print(f"[generate_building] mode={MODE} samples={SAMPLES} lightmap={LIGHTMAP_PX} device={device}")
    build_materials()
    normalize_opening_hosts()

    walls = PLAN.get("walls", [])
    walls_by_id = {w.get("id"): w for w in walls if w.get("id")}
    for index, wall in enumerate(walls):
        build_wall(wall, index)
        build_baseboards(wall, index)
    merge_wall_junctions()

    rooms = PLAN.get("rooms", [])
    build_floors(rooms, walls)
    ceiling = PLAN.get("ceiling") or {}
    if rooms and ceiling.get("enabled", False):
        ceiling_height = float(ceiling.get("height_m") or WALL_HEIGHT_DEFAULT)
        ceiling_thickness = float(ceiling.get("thickness_m") or CEILING_THICKNESS)
        void_ids = (PLAN.get("metadata") or {}).get("ceiling_void_room_ids", [])
        void_ids = void_ids if isinstance(void_ids, list) else []
        for index, room in enumerate(rooms):
            if room.get("id") in void_ids:
                continue
            build_polygon_slab(
                f"Ceiling_{index:03d}",
                room.get("points", []),
                ceiling_height + ceiling_thickness,
                ceiling_thickness,
                material_for_preset(
                    MATERIAL_PLAN.get("ceiling_preset"),
                    "ceiling",
                ),
            )
    for index, balcony in enumerate(PLAN.get("balconies") or []):
        build_polygon_slab(
            f"Balcony_{index:03d}",
            balcony.get("points") or [],
            0.02,
            0.08,
            planned_indexed(
                "balcony_floor_presets",
                index,
                "balcony",
                "counter",
            ),
        )

    for index, door in enumerate(PLAN.get("doors", [])):
        build_door_assets(door, walls_by_id, index)
    for index, window in enumerate(PLAN.get("windows", [])):
        build_window_assets(window, walls_by_id, index)

    for index, item in enumerate(PLAN.get("furniture", [])):
        build_furniture(item, index)
    for index, element in enumerate(PLAN.get("special_elements", [])):
        build_special_element(element, index)

    assign_material_uvs()
    build_lighting()

    if MODE != "none":
        run_bake()

    # Export controlled lights in every mode.  Static architectural groups may
    # be emissive lightmaps in draft/final, but semantic assets are deliberately
    # kept as separate PBR meshes for interaction and still require illumination.
    tune_realtime_lights_for_export()

    output = Path(ARGS.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "filepath": str(output),
        "export_format": "GLB",
        "export_apply": True,
        "export_lights": True,
    }
    bpy.ops.export_scene.gltf(**export_kwargs)
    # Build report: makes the preset that actually ran visible to the app/UI,
    # so "which bake was this?" is never ambiguous again.
    report = {
        "mode": MODE,
        "samples": SAMPLES if MODE != "none" else 0,
        "lightmap_px": LIGHTMAP_PX if MODE != "none" else 0,
        "denoise": DENOISE,
        "device": bpy.context.scene.cycles.device.lower() if MODE != "none" else "n/a",
        "device_backend": device,
        "duration_seconds": round(_time.time() - started, 1),
    }
    output.with_suffix(".bake.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[generate_building] wrote {output} ({report})")


main()
