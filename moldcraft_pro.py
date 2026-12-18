# ==============================================================================
# MOLDCRAFT PRO v1.3 — Industrial Casting, Venting, Brand & Mother Mold Suite
# Target: Blender 4.2 – 5.3+ (Clean Single-File Modular Architecture)
# ==============================================================================

bl_info = {
    "name": "MoldCraft Pro — Air-Trap, Venting, Brand Stamp & Matrix Mother Mold Suite",
    "author": "MoldCraft Engineering",
    "version": (1, 3, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N-Panel) > MoldCraft Pro",
    "description": (
        "Production casting suite: 3D volumetric air-trap solver, 3-mode venting "
        "with model-size auto-calibration, fast local-patch brand stamping, "
        "Shore-tunable matrix silicone envelopes, and Eco/Balanced/Heavy "
        "support-free 3D-printed mother molds with recessed silicone locking keys."
    ),
    "warning": "",
    "category": "Mesh",
}

import bpy
import bmesh
import gpu
import blf
import math
import os
from collections import deque
from bpy.app.handlers import persistent
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree
from gpu_extras.batch import batch_for_shader
from bpy_extras.view3d_utils import (
    location_3d_to_region_2d,
    region_2d_to_origin_3d,
    region_2d_to_vector_3d,
)
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
    FloatVectorProperty,
)
from bpy.types import (
    Operator,
    Panel,
    PropertyGroup,
    UIList,
)


# ==============================================================================
# SECTION 1.1: GLOBAL CONSTANTS, SHORE & STRENGTH PRESETS, RUNTIME CACHE
# ==============================================================================

ADDON_PREFIX = "MCPro"
ATTR_TRAP_COLOR = "MoldCraft_AirTrap"
ATTR_DRAFT_COLOR = "MoldCraft_DraftCheck"
ROOT_COLLECTION_PREFIX = "MoldCraft_"

# Silicone Shore A hardness presets (defaults tuned for 15 Shore A RTV silicone)
SILICONE_SHORE_PRESETS = {
    "10A": {
        "label": "10A",
        "wall_mm": 10.0,
        "key_radius_mm": 3.0,
        "key_spacing_mm": 16.0,
        "seal_bead_mm": 1.2,
        "slit_ridge_mm": 1.0,
        "density": 1.08,
        "min_cushion_mm": 4.2,
    },
    "15A": {
        "label": "15A",
        "wall_mm": 9.0,
        "key_radius_mm": 2.8,
        "key_spacing_mm": 18.0,
        "seal_bead_mm": 1.1,
        "slit_ridge_mm": 1.1,
        "density": 1.10,
        "min_cushion_mm": 3.8,
    },
    "20A": {
        "label": "20A",
        "wall_mm": 8.0,
        "key_radius_mm": 2.6,
        "key_spacing_mm": 24.0,
        "seal_bead_mm": 1.0,
        "slit_ridge_mm": 1.4,
        "density": 1.12,
        "min_cushion_mm": 3.5,
    },
    "30A": {
        "label": "30A",
        "wall_mm": 6.5,
        "key_radius_mm": 2.2,
        "key_spacing_mm": 28.0,
        "seal_bead_mm": 0.9,
        "slit_ridge_mm": 1.6,
        "density": 1.16,
        "min_cushion_mm": 3.0,
    },
}

_PRESET_LOCK = False

# Non-persistent runtime cache for GPU viewport overlays
_RUNTIME_CACHE = {
    "gpu_draw_handler_3d": None,
    "gpu_draw_handler_2d": None,
    "trap_markers": [],        # List of dicts: {id, pos, normal, vol_mm3, vented, label}
    "cut_guides": [],          # List of world-space line endpoint pairs for Cut-After-Demold mode
    "parting_preview": [],     # List of world-space line endpoint pairs for parting seams
    "pour_arrow": None,        # Tuple (origin, tip) for +Z open-base pour indicator
    "rubber_band_line": None,  # Tuple (p_start, p_hover) during 2-click vent picking
    "last_trap_result": None,  # Cached face-set dict for instant Yellow toggle repaint
    "active_object_name": "",  # Guards against showing stale overlays for other objects
}


def get_silicone_shore_label(props):
    """Returns concise Shore hardness label (e.g., '15A', '20A', or custom '12A')."""
    preset = props.silicone_shore_preset
    if preset in SILICONE_SHORE_PRESETS:
        return SILICONE_SHORE_PRESETS[preset]["label"]
    return f"{int(props.silicone_custom_shore)}A"


def get_silicone_min_key_cushion_mm(props):
    """Returns minimum recommended silicone thickness remaining over protruding keys."""
    preset = props.silicone_shore_preset
    if preset in SILICONE_SHORE_PRESETS:
        return SILICONE_SHORE_PRESETS[preset]["min_cushion_mm"]
    shore = int(props.silicone_custom_shore)
    if shore <= 12:
        return 4.2
    if shore <= 17:
        return 3.8
    if shore <= 25:
        return 3.5
    return 3.0


def get_model_height_mm(context, obj=None):
    """Returns the Master Idol's vertical Z height in millimeters (defaults to 120 mm if unset)."""
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return 120.0
    props = context.scene.moldcraft_props
    target = obj or props.target_object
    if target and target.type == "MESH" and target.name in bpy.data.objects:
        h_mm = bu_to_mm(context, target.dimensions.z, target)
        if h_mm > 5.0:
            return h_mm
    return 120.0


def clear_runtime_overlays():
    """Purges all transient GPU viewport geometry and cached scan masks."""
    _RUNTIME_CACHE["trap_markers"].clear()
    _RUNTIME_CACHE["cut_guides"].clear()
    _RUNTIME_CACHE["parting_preview"].clear()
    _RUNTIME_CACHE["pour_arrow"] = None
    _RUNTIME_CACHE["rubber_band_line"] = None
    _RUNTIME_CACHE["last_trap_result"] = None
    _RUNTIME_CACHE["active_object_name"] = ""


@persistent
def _on_blend_load_pre(_dummy):
    """Automatically clears stale GPU overlays when loading a new or different .blend file."""
    clear_runtime_overlays()


# ==============================================================================
# SECTION 1.2: BLENDER 4.2 – 5.3+ COMPATIBILITY, MODE GUARD & BOOLEAN ENGINE
# ==============================================================================

def ensure_object_mode(context):
    """Guarantees Blender is in OBJECT mode before running mesh/modifier/selection ops."""
    if not context:
        return
    if context.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass


def compute_matrix_fingerprint(obj):
    """Returns a compact transform + topology signature to detect stale silicone envelopes."""
    if not obj or obj.type != "MESH":
        return ""
    m = obj.matrix_world
    vals = [round(m[r][c], 4) for r in range(4) for c in range(4)]
    return f"{obj.name}|{len(obj.data.vertices)}|{vals}"


def _world_aabbs_overlap(obj_a, obj_b, eps=1e-4):
    """Fast world-space axis-aligned bounding-box overlap check."""
    if not obj_a or not obj_b:
        return False
    pts_a = [obj_a.matrix_world @ Vector(c) for c in obj_a.bound_box]
    pts_b = [obj_b.matrix_world @ Vector(c) for c in obj_b.bound_box]
    if not pts_a or not pts_b:
        return False
    min_a = Vector((min(p.x for p in pts_a), min(p.y for p in pts_a), min(p.z for p in pts_a)))
    max_a = Vector((max(p.x for p in pts_a), max(p.y for p in pts_a), max(p.z for p in pts_a)))
    min_b = Vector((min(p.x for p in pts_b), min(p.y for p in pts_b), min(p.z for p in pts_b)))
    max_b = Vector((max(p.x for p in pts_b), max(p.y for p in pts_b), max(p.z for p in pts_b)))
    return (
        (min_a.x <= max_b.x + eps and max_a.x >= min_b.x - eps)
        and (min_a.y <= max_b.y + eps and max_a.y >= min_b.y - eps)
        and (min_a.z <= max_b.z + eps and max_a.z >= min_b.z - eps)
    )


def _quick_mesh_volume(mesh_data):
    """Fast signed volume check on a Blender Mesh data-block."""
    bm = bmesh.new()
    bm.from_mesh(mesh_data)
    vol = abs(bm.calc_volume(signed=True))
    bm.free()
    return vol


def draw_gpu_lines_safe(coords, rgba, line_width=2.0):
    """
    Vulkan / Metal / OpenGL compatible thick-line renderer for Blender 4.2–5.3+.
    Uses POLYLINE_UNIFORM_COLOR so line widths render properly on Vulkan backends.
    """
    if not coords or len(coords) < 2:
        return
    try:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        vp = gpu.state.viewport_get()
        shader.bind()
        shader.uniform_float("viewportSize", (float(vp[2]), float(vp[3])))
        shader.uniform_float("lineWidth", float(line_width))
        shader.uniform_float("color", rgba)
        batch = batch_for_shader(shader, "LINES", {"pos": coords})
        batch.draw(shader)
    except Exception:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.line_width_set(float(line_width))
        shader.bind()
        shader.uniform_float("color", rgba)
        batch = batch_for_shader(shader, "LINES", {"pos": coords})
        batch.draw(shader)
        gpu.state.line_width_set(1.0)


def apply_boolean_op(
    target_obj,
    cutter_obj,
    operation="DIFFERENCE",
    preferred_solver="MANIFOLD",
    cleanup_doubles=True,
    merge_dist_bu=None,
    use_self=False,
):
    """
    Industrial Blender 4.2–5.3+ Boolean wrapper:
      - `use_self=False` by default to prevent exponential RAM hangs on dense AI meshes.
      - Temporarily mutes pre-existing user modifiers on `target_obj`.
      - Escalates automatically on silent MANIFOLD no-ops: MANIFOLD -> EXACT -> FLOAT -> FAST.
      - Converts weld tolerance into `target_obj` local scale before cleanup.
    """
    if not target_obj or not cutter_obj or target_obj.type != "MESH" or cutter_obj.type != "MESH":
        return False

    ctx = bpy.context
    if merge_dist_bu is None:
        merge_dist_bu = mm_to_bu(ctx, 0.005, target_obj)

    obj_scale = target_obj.matrix_world.to_scale()
    avg_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    local_merge_dist = max(merge_dist_bu / max(avg_scale, 1e-6), 1e-7)

    backup_mesh = target_obj.data.copy()
    orig_verts = len(target_obj.data.vertices)
    orig_polys = len(target_obj.data.polygons)
    aabb_hit = _world_aabbs_overlap(target_obj, cutter_obj)
    orig_vol = _quick_mesh_volume(target_obj.data) if aabb_hit else 0.0

    saved_mod_states = [(m, m.show_viewport) for m in target_obj.modifiers]
    for m, _ in saved_mod_states:
        m.show_viewport = False

    depsgraph = ctx.evaluated_depsgraph_get()
    success = False
    fallback_unchanged_mesh = None
    active_mod = None

    try:
        solvers_to_try = []
        probe_mod = target_obj.modifiers.new(name="__mc_probe", type="BOOLEAN")
        available = list(probe_mod.bl_rna.properties["solver"].enum_items.keys())
        target_obj.modifiers.remove(probe_mod)

        for s in (preferred_solver, "EXACT", "MANIFOLD", "FLOAT", "FAST"):
            if s in available and s not in solvers_to_try:
                solvers_to_try.append(s)

        for idx_s, solver in enumerate(solvers_to_try):
            active_mod = target_obj.modifiers.new(name="__MC_Bool", type="BOOLEAN")
            active_mod.operation = operation
            active_mod.object = cutter_obj
            active_mod.solver = solver
            if hasattr(active_mod, "use_self"):
                active_mod.use_self = bool(use_self)
            if hasattr(active_mod, "use_hole_tolerant"):
                active_mod.use_hole_tolerant = True

            depsgraph.update()
            eval_obj = target_obj.evaluated_get(depsgraph)
            new_mesh = bpy.data.meshes.new_from_object(eval_obj)
            target_obj.modifiers.remove(active_mod)
            active_mod = None

            if len(new_mesh.polygons) == 0:
                bpy.data.meshes.remove(new_mesh)
                continue

            is_unchanged = (
                aabb_hit
                and len(new_mesh.vertices) == orig_verts
                and len(new_mesh.polygons) == orig_polys
                and abs(_quick_mesh_volume(new_mesh) - orig_vol) <= max(orig_vol * 1e-6, 1e-9)
            )
            if solver == "MANIFOLD" and is_unchanged and idx_s < (len(solvers_to_try) - 1):
                if fallback_unchanged_mesh is None:
                    fallback_unchanged_mesh = new_mesh
                else:
                    bpy.data.meshes.remove(new_mesh)
                continue

            old_mesh = target_obj.data
            target_obj.data = new_mesh
            if old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
            success = True
            break

        if not success and fallback_unchanged_mesh is not None:
            old_mesh = target_obj.data
            target_obj.data = fallback_unchanged_mesh
            if old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
            fallback_unchanged_mesh = None
            success = True
        elif fallback_unchanged_mesh is not None:
            bpy.data.meshes.remove(fallback_unchanged_mesh)
            fallback_unchanged_mesh = None
    finally:
        if active_mod is not None and active_mod.name in target_obj.modifiers:
            target_obj.modifiers.remove(active_mod)
        if fallback_unchanged_mesh is not None and fallback_unchanged_mesh.users == 0:
            bpy.data.meshes.remove(fallback_unchanged_mesh)
        for m, prev_show in saved_mod_states:
            if m.name in target_obj.modifiers:
                m.show_viewport = prev_show

    if success:
        if backup_mesh.users == 0:
            bpy.data.meshes.remove(backup_mesh)
        if cleanup_doubles:
            bm = bmesh.new()
            bm.from_mesh(target_obj.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=local_merge_dist)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(target_obj.data)
            bm.free()
            target_obj.data.update()
    else:
        old_mesh = target_obj.data
        target_obj.data = backup_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)

    return success


def apply_local_patch_boolean_op(
    context,
    target_obj,
    cutter_obj,
    operation="DIFFERENCE",
    margin_mm=2.5,
):
    """
    RAM-safe, ~1-second Local-Patch Boolean for high-density AI statues (100k–500k faces).
    Instead of running EXACT Boolean over the entire statue:
      1. Extracts ONLY faces inside `cutter_obj`'s expanded world AABB (+2 topological rings).
      2. Closes the extracted patch cleanly on the back side using Material Slot 1
         so it forms a small (~500–3,000 face) watertight solid.
      3. Runs EXACT/MANIFOLD Boolean (`use_self=False`) strictly on that small patch.
      4. Strips all Material Slot 1 temporary back-cap faces and welds the modified
         patch seamlessly back into the full statue along the untouched boundary loop.
    Falls back safely to standard `apply_boolean_op(..., use_self=False)` on small meshes.
    """
    if not target_obj or not cutter_obj or target_obj.type != "MESH" or cutter_obj.type != "MESH":
        return False

    # Small meshes don't need patch extraction
    if len(target_obj.data.polygons) <= 15000:
        return apply_boolean_op(
            target_obj, cutter_obj, operation=operation, preferred_solver="EXACT", use_self=False
        )

    # Compute cutter world AABB + margin
    c_pts = [cutter_obj.matrix_world @ Vector(c) for c in cutter_obj.bound_box]
    if not c_pts:
        return False
    margin_bu = mm_to_bu(context, margin_mm, target_obj)
    c_min = Vector((
        min(p.x for p in c_pts) - margin_bu,
        min(p.y for p in c_pts) - margin_bu,
        min(p.z for p in c_pts) - margin_bu,
    ))
    c_max = Vector((
        max(p.x for p in c_pts) + margin_bu,
        max(p.y for p in c_pts) + margin_bu,
        max(p.z for p in c_pts) + margin_bu,
    ))
    c_diag = (c_max - c_min).length

    # Load raw base mesh into world space (do not bake unapplied modifiers)
    mat_w = target_obj.matrix_world.copy()
    inv_w = mat_w.inverted()
    is_mirrored = mat_w.determinant() < 0.0

    full_bm = bmesh.new()
    full_bm.from_mesh(target_obj.data)
    full_bm.transform(mat_w)
    if is_mirrored:
        bmesh.ops.reverse_faces(full_bm, faces=full_bm.faces)
    full_bm.verts.ensure_lookup_table()
    full_bm.faces.ensure_lookup_table()
    full_bm.normal_update()

    # 1. Seed patch faces overlapping expanded cutter AABB
    seed_verts = {
        v for v in full_bm.verts
        if (c_min.x <= v.co.x <= c_max.x and c_min.y <= v.co.y <= c_max.y and c_min.z <= v.co.z <= c_max.z)
    }
    patch_faces = set()
    for v in seed_verts:
        for f in v.link_faces:
            patch_faces.add(f)

    if not patch_faces:
        full_bm.free()
        return True

    # Expand 2 topological rings so the cut boundary sits cleanly outside cutter_obj
    for _ in range(2):
        ring_verts = set()
        for f in patch_faces:
            for v in f.verts:
                ring_verts.add(v)
        for v in ring_verts:
            for f in v.link_faces:
                patch_faces.add(f)

    # If patch covers almost the entire mesh, fall back directly
    if len(patch_faces) > int(len(full_bm.faces) * 0.45):
        full_bm.free()
        return apply_boolean_op(
            target_obj, cutter_obj, operation=operation, preferred_solver="EXACT", use_self=False
        )

    # 2. Copy only `patch_faces` into a lightweight `patch_bm`
    patch_bm = bmesh.new()
    vert_map = {}
    avg_n = Vector((0.0, 0.0, 0.0))

    for f in patch_faces:
        avg_n += f.normal * f.calc_area()
        new_verts = []
        for v in f.verts:
            nv = vert_map.get(v.index)
            if nv is None:
                nv = patch_bm.verts.new(v.co)
                vert_map[v.index] = nv
            new_verts.append(nv)
        try:
            nf = patch_bm.faces.new(new_verts)
            nf.material_index = 0
        except ValueError:
            pass

    if avg_n.length > 1e-8:
        avg_n.normalize()
    else:
        avg_n = Vector((0.0, 0.0, 1.0))

    patch_bm.verts.ensure_lookup_table()
    patch_bm.edges.ensure_lookup_table()
    patch_bm.faces.ensure_lookup_table()

    # 3. Close open boundary of `patch_bm` into a watertight solid using Material Slot 1
    b_edges = [e for e in patch_bm.edges if e.is_boundary]
    if b_edges:
        back_depth = max(c_diag * 0.75, mm_to_bu(context, 8.0, target_obj))
        b_verts = set()
        for e in b_edges:
            b_verts.add(e.verts[0])
            b_verts.add(e.verts[1])

        back_map = {v: patch_bm.verts.new(v.co - (avg_n * back_depth)) for v in b_verts}

        for e in b_edges:
            if not e.link_faces:
                continue
            lf = e.link_faces[0]
            v0, v1 = e.verts[0], e.verts[1]
            # Match winding order of real face so skirt normal faces cleanly outward
            f_verts = list(lf.verts)
            idx0 = f_verts.index(v0)
            nxt_v = f_verts[(idx0 + 1) % len(f_verts)]
            if nxt_v == v1:
                quad = (v1, v0, back_map[v0], back_map[v1])
            else:
                quad = (v0, v1, back_map[v1], back_map[v0])
            try:
                sf = patch_bm.faces.new(quad)
                sf.material_index = 1
            except ValueError:
                pass

        cap_edges = [e for e in patch_bm.edges if e.is_boundary]
        if cap_edges:
            fill_res = bmesh.ops.holes_fill(patch_bm, edges=cap_edges, sides=0)
            cap_faces = [f for f in fill_res.get("faces", []) if f.is_valid]
            for cf in cap_faces:
                cf.material_index = 1
            if cap_faces:
                tri_res = bmesh.ops.triangulate(patch_bm, faces=cap_faces)
                for tf in tri_res.get("faces", []):
                    if tf.is_valid:
                        tf.material_index = 1

    bmesh.ops.recalc_face_normals(patch_bm, faces=patch_bm.faces)

    # Create temporary patch mesh object with 2 material slots to track real vs cap faces
    patch_mesh = bpy.data.meshes.new("__MC_LocalPatch")
    patch_bm.to_mesh(patch_mesh)
    patch_bm.free()

    mat0 = bpy.data.materials.get("__MC_PatchReal") or bpy.data.materials.new("__MC_PatchReal")
    mat1 = bpy.data.materials.get("__MC_PatchCap") or bpy.data.materials.new("__MC_PatchCap")
    patch_mesh.materials.append(mat0)
    patch_mesh.materials.append(mat1)

    patch_obj = bpy.data.objects.new("__MC_LocalPatchObj", patch_mesh)
    context.scene.collection.objects.link(patch_obj)

    # 4. Run fast Boolean ONLY on the lightweight local patch
    ok = apply_boolean_op(
        patch_obj,
        cutter_obj,
        operation=operation,
        preferred_solver="EXACT",
        cleanup_doubles=True,
        use_self=False,
    )

    if not ok:
        remove_object_safely(patch_obj)
        full_bm.free()
        return apply_boolean_op(
            target_obj, cutter_obj, operation=operation, preferred_solver="FLOAT", use_self=False
        )

    # 5. Strip temporary back-cap (material_index == 1) and stitch real result back into `full_bm`
    res_bm = bmesh.new()
    res_bm.from_mesh(patch_obj.data)
    remove_object_safely(patch_obj)

    cap_del = [f for f in res_bm.faces if f.material_index == 1]
    if cap_del:
        bmesh.ops.delete(res_bm, geom=cap_del, context="FACES")
    loose_v = [v for v in res_bm.verts if len(v.link_faces) == 0]
    if loose_v:
        bmesh.ops.delete(res_bm, geom=loose_v, context="VERTS")

    if len(res_bm.faces) == 0:
        res_bm.free()
        full_bm.free()
        return False

    # Delete original patch faces from `full_bm`
    bmesh.ops.delete(full_bm, geom=list(patch_faces), context="FACES_ONLY")
    orphan_v = [v for v in full_bm.verts if len(v.link_faces) == 0]
    if orphan_v:
        bmesh.ops.delete(full_bm, geom=orphan_v, context="VERTS")

    # Append Booleaned patch into `full_bm`
    res_vert_map = {}
    for v in res_bm.verts:
        res_vert_map[v.index] = full_bm.verts.new(v.co)
    for f in res_bm.faces:
        try:
            full_bm.faces.new([res_vert_map[v.index] for v in f.verts])
        except ValueError:
            pass
    res_bm.free()

    # Weld strictly along open boundary seam where the patch meets the untouched statue
    seam_verts = [v for v in full_bm.verts if v.is_boundary]
    weld_bu = max(mm_to_bu(context, 0.015, target_obj), 1e-6)
    if seam_verts:
        bmesh.ops.remove_doubles(full_bm, verts=seam_verts, dist=weld_bu)

    # Transform back into `target_obj` local space and commit
    full_bm.transform(inv_w)
    if is_mirrored:
        bmesh.ops.reverse_faces(full_bm, faces=full_bm.faces)
    bmesh.ops.recalc_face_normals(full_bm, faces=full_bm.faces)

    orig_mats = list(target_obj.data.materials)
    full_bm.to_mesh(target_obj.data)
    full_bm.free()
    target_obj.data.materials.clear()
    for m in orig_mats:
        target_obj.data.materials.append(m)
    target_obj.data.update()
    return True


def set_mesh_smooth(mesh_data, smooth=True):
    """Blender 4.1–5.3+ compatible smooth/flat shading without deprecated use_auto_smooth."""
    if not mesh_data or len(mesh_data.polygons) == 0:
        return
    mesh_data.polygons.foreach_set("use_smooth", [smooth] * len(mesh_data.polygons))
    mesh_data.update()


def get_or_create_color_attribute(mesh_data, attr_name):
    """Creates or retrieves a Blender 4.2–5.3+ CORNER BYTE_COLOR attribute."""
    if attr_name in mesh_data.color_attributes:
        attr = mesh_data.color_attributes[attr_name]
    else:
        attr = mesh_data.color_attributes.new(
            name=attr_name,
            type="BYTE_COLOR",
            domain="CORNER",
        )
    mesh_data.color_attributes.active_color = attr
    mesh_data.color_attributes.render_color_index = mesh_data.color_attributes.find(attr_name)
    return attr


def set_viewport_attribute_shading(context, enable=True):
    """
    Switches 3D Viewport Solid shading color_type to Color Attribute.
    Uses Blender 4.2–5.3+'s internal enum 'VERTEX' (displayed as 'Attribute' in UI),
    verified dynamically against `bl_rna` to prevent TypeErrors on any Blender version.
    """
    if not context or not context.screen:
        return
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    valid_types = space.shading.bl_rna.properties["color_type"].enum_items.keys()
                    if enable:
                        space.shading.type = "SOLID"
                        if "VERTEX" in valid_types:
                            space.shading.color_type = "VERTEX"
                        elif "ATTRIBUTE" in valid_types:
                            space.shading.color_type = "ATTRIBUTE"
                    else:
                        if "MATERIAL" in valid_types:
                            space.shading.color_type = "MATERIAL"


def export_object_stl_safe(context, obj, filepath, global_scale=1.0):
    """Blender 4.2–5.3+ native C++ STL export with safe mode and selection restoration."""
    ensure_object_mode(context)
    prev_active = context.view_layer.objects.active
    prev_selected = list(context.selected_objects)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    context.view_layer.objects.active = obj

    try:
        if hasattr(bpy.ops.wm, "stl_export"):
            bpy.ops.wm.stl_export(
                filepath=filepath,
                export_selected_objects=True,
                global_scale=global_scale,
                ascii_format=False,
                apply_modifiers=True,
            )
        else:
            bpy.ops.export_mesh.stl(
                filepath=filepath,
                use_selection=True,
                global_scale=global_scale,
                ascii=False,
                use_mesh_modifiers=True,
            )
        exported = True
    except Exception as exc:
        print(f"[MoldCraft Pro] STL export failed for {obj.name}: {exc}")
        exported = False
    finally:
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_selected:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

    return exported


# ==============================================================================
# SECTION 1.3: UNIT SCALE ENGINE (MASTER-ANCHORED AUTO MM / METER HANDLING)
# ==============================================================================

def detect_mm_per_bu(context, obj=None):
    """
    Determines millimeters per 1.0 Blender Unit (BU).
    Always anchors AUTO detection to `settings.target_object` first so small
    temporary parts (plugs, logos, stamps < 5 BU) are never misread as meters.
    """
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return 1000.0
    settings = context.scene.moldcraft_props
    if settings.unit_mode == "MILLIMETERS":
        return 1.0
    if settings.unit_mode == "METERS":
        return 1000.0

    ref = settings.target_object
    if not ref or ref.type != "MESH" or ref.name not in bpy.data.objects:
        ref = obj

    if ref and ref.type == "MESH":
        dims = ref.dimensions
        max_dim = max(dims.x, dims.y, dims.z)
        if max_dim > 0.0:
            return 1000.0 if max_dim < 5.0 else 1.0
    return 1000.0 * context.scene.unit_settings.scale_length


def mm_to_bu(context, mm_val, obj=None):
    """Convert millimeters to Blender Units for the active target object."""
    mm_per_bu = detect_mm_per_bu(context, obj)
    return float(mm_val) / max(mm_per_bu, 1e-9)


def bu_to_mm(context, bu_val, obj=None):
    """Convert Blender Units to millimeters for the active target object."""
    mm_per_bu = detect_mm_per_bu(context, obj)
    return float(bu_val) * mm_per_bu


def bu3_to_mm3(context, vol_bu3, obj=None):
    """Convert cubic Blender Units to cubic millimeters (mm^3)."""
    mm_per_bu = detect_mm_per_bu(context, obj)
    return float(vol_bu3) * (mm_per_bu ** 3)


def bu3_to_cm3(context, vol_bu3, obj=None):
    """Convert cubic Blender Units to cubic centimeters (cm^3 = mL)."""
    return bu3_to_mm3(context, vol_bu3, obj) / 1000.0


# ==============================================================================
# SECTION 1.4: COLLECTION & OBJECT LIFECYCLE MANAGER
# ==============================================================================

def get_or_create_collection(name, parent=None):
    """Gets or creates a Blender collection linked under parent (or Scene root)."""
    if name in bpy.data.collections:
        col = bpy.data.collections[name]
    else:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def get_project_collections(target_obj):
    """Creates clean Outliner project hierarchy for all generated mold assets."""
    base_name = target_obj.name if target_obj else "Project"
    root = get_or_create_collection(f"{ROOT_COLLECTION_PREFIX}{base_name}")
    return {
        "root": root,
        "vents": get_or_create_collection(f"{base_name}_01_Vents", root),
        "brand": get_or_create_collection(f"{base_name}_02_Brand_Stamps", root),
        "silicone": get_or_create_collection(f"{base_name}_03_Silicone_Envelope", root),
        "mold": get_or_create_collection(f"{base_name}_04_Mother_Mold", root),
        "plinth": get_or_create_collection(f"{base_name}_05_Plinth_And_Master", root),
    }


def remove_object_safely(obj):
    """Deletes an object and its orphaned mesh/curve/font data block safely."""
    if not obj or obj.name not in bpy.data.objects:
        return
    data = obj.data
    obj_type = obj.type
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and data.users == 0:
        if obj_type == "MESH":
            bpy.data.meshes.remove(data)
        elif obj_type in {"CURVE", "FONT"}:
            bpy.data.curves.remove(data)


def clear_collection_objects(collection):
    """Removes all objects inside a managed MoldCraft sub-collection."""
    for obj in list(collection.objects):
        remove_object_safely(obj)


def create_mesh_object_from_bmesh(name, bm, collection, location=(0, 0, 0), smooth=True):
    """Converts a BMesh into a scene Mesh Object linked to collection."""
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    set_mesh_smooth(mesh, smooth=smooth)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    collection.objects.link(obj)
    return obj


# ==============================================================================
# SECTION 1.5: CORE GEOMETRY, NEGATIVE-SCALE GUARD, DECIMATION & TAUBIN SMOOTHER
# ==============================================================================

def get_evaluated_world_bmesh(context, obj, triangulate=False):
    """
    Returns a BMesh of `obj`'s evaluated geometry in world space, automatically
    reversing inverted winding on negative-scale (mirrored) objects.
    """
    depsgraph = context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    temp_mesh = bpy.data.meshes.new_from_object(eval_obj)

    bm = bmesh.new()
    bm.from_mesh(temp_mesh)
    bpy.data.meshes.remove(temp_mesh)

    mat_w = obj.matrix_world
    bm.transform(mat_w)
    if mat_w.determinant() < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)

    if triangulate:
        bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    return bm


def create_decimated_proxy_bmesh(context, obj, target_faces=18000):
    """Produces a lightweight world-space proxy BMesh using C++ Decimate for fast tilt search."""
    depsgraph = context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    base_mesh = bpy.data.meshes.new_from_object(eval_obj)
    n_polys = len(base_mesh.polygons)
    mat_w = obj.matrix_world

    if n_polys <= target_faces or n_polys == 0:
        bm = bmesh.new()
        bm.from_mesh(base_mesh)
        bpy.data.meshes.remove(base_mesh)
        bm.transform(mat_w)
        if mat_w.determinant() < 0.0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        return bm

    ratio = max(0.02, min(0.95, float(target_faces) / float(n_polys)))
    tmp_obj = bpy.data.objects.new("__MC_ProxyTmp", base_mesh)
    context.scene.collection.objects.link(tmp_obj)
    mod = tmp_obj.modifiers.new(name="__MC_Decimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio

    depsgraph.update()
    dec_eval = tmp_obj.evaluated_get(depsgraph)
    dec_mesh = bpy.data.meshes.new_from_object(dec_eval)

    bm = bmesh.new()
    bm.from_mesh(dec_mesh)
    bpy.data.meshes.remove(dec_mesh)
    remove_object_safely(tmp_obj)

    bm.transform(mat_w)
    if mat_w.determinant() < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    return bm


def get_world_bounds_from_bmesh(bm):
    """Returns (min_vec, max_vec, center_vec, size_vec) in world space."""
    if not bm.verts:
        z = Vector((0.0, 0.0, 0.0))
        return z, z, z, z
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    bmin = Vector((min(xs), min(ys), min(zs)))
    bmax = Vector((max(xs), max(ys), max(zs)))
    return bmin, bmax, (bmin + bmax) * 0.5, (bmax - bmin)


def compute_bmesh_volume_and_area(bm):
    """Computes exact signed volume (in BU^3) and total surface area (in BU^2)."""
    vol = abs(bm.calc_volume(signed=True))
    area = sum(f.calc_area() for f in bm.faces)
    return vol, area


def build_world_bvh(context, obj):
    """Creates a fast BVHTree in world space for raycasting and distance queries."""
    bm = get_evaluated_world_bmesh(context, obj, triangulate=True)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def voxel_remesh_object(context, obj, voxel_size_bu, adaptivity=0.0, smooth_normals=True):
    """Applies a Voxel Remesh modifier to guarantee a watertight manifold solid."""
    mod = obj.modifiers.new(name="__MC_VoxelRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = max(voxel_size_bu, 1e-5)
    mod.adaptivity = adaptivity
    mod.use_smooth_shade = smooth_normals

    depsgraph = context.evaluated_depsgraph_get()
    depsgraph.update()
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj)
    obj.modifiers.remove(mod)

    if len(new_mesh.polygons) > 0:
        old_mesh = obj.data
        obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        set_mesh_smooth(obj.data, smooth=smooth_normals)
        return True

    bpy.data.meshes.remove(new_mesh)
    return False


def _laplacian_jacobi_pass(bm, factor):
    """Simultaneous Jacobi Laplacian pass supporting positive (smooth) & negative (Taubin) factors."""
    new_coords = []
    for v in bm.verts:
        edges = v.link_edges
        deg = len(edges)
        if deg == 0:
            new_coords.append(v.co.copy())
            continue
        avg = Vector((0.0, 0.0, 0.0))
        for e in edges:
            avg += e.other_vert(v).co
        avg /= float(deg)
        new_coords.append(v.co + (avg - v.co) * factor)

    for v, co in zip(bm.verts, new_coords):
        v.co = co


def smooth_mesh_laplacian_and_convex(obj, iterations=18, factor=0.50, convex_bias=0.35):
    """
    Volume-preserving Taubin smoother + pure vertex-only 3D Convex Hull outward
    bridging so rigid mother mold shells never die-lock onto concave overhangs.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    lam = max(0.05, min(0.62, factor))
    mu = -(lam * 1.04)

    for _ in range(iterations):
        _laplacian_jacobi_pass(bm, lam)
        _laplacian_jacobi_pass(bm, mu)

    if convex_bias > 0.001 and len(bm.verts) >= 8:
        hull_bm = bmesh.new()
        for v in bm.verts:
            hull_bm.verts.new(v.co)
        hull_bm.verts.ensure_lookup_table()

        res = bmesh.ops.convex_hull(hull_bm, input=hull_bm.verts)
        discard = set(res.get("geom_interior", [])) | set(res.get("geom_unused", []))
        verts_to_del = [g for g in discard if isinstance(g, bmesh.types.BMVert) and g.is_valid]
        if verts_to_del:
            bmesh.ops.delete(hull_bm, geom=verts_to_del, context="VERTS")

        if len(hull_bm.faces) > 0:
            bmesh.ops.recalc_face_normals(hull_bm, faces=hull_bm.faces)
            bmesh.ops.triangulate(hull_bm, faces=hull_bm.faces)
            hull_bvh = BVHTree.FromBMesh(hull_bm)
            hull_bm.free()

            bm.normal_update()
            for v in bm.verts:
                loc, _, _, dist = hull_bvh.find_nearest(v.co)
                if loc is not None and dist > 1e-6:
                    to_hull = loc - v.co
                    if to_hull.dot(v.normal) > 0.0:
                        v.co = v.co.lerp(loc, convex_bias)

            for _ in range(3):
                _laplacian_jacobi_pass(bm, 0.35)
                _laplacian_jacobi_pass(bm, -0.36)
        else:
            hull_bm.free()

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def assign_preview_material(obj, name, rgba, roughness=0.45, metallic=0.0):
    """Assigns a clean viewport/render preview material to generated mold parts."""
    if name in bpy.data.materials:
        mat = bpy.data.materials[name]
    else:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = metallic
            if rgba[3] < 0.99 and "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = rgba[3]
        mat.diffuse_color = rgba
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    return mat


def poll_mesh_object(self, obj):
    """Filter callback for mesh PointerProperty fields."""
    return obj is not None and obj.type == "MESH"


def poll_logo_object(self, obj):
    """Filter callback for Logo object (accepts MESH, CURVE, or FONT)."""
    return obj is not None and obj.type in {"MESH", "CURVE", "FONT"}


# ==============================================================================
# SECTION 1.6: MODEL-SIZE AUTO-CALIBRATION & LIVE UI CALLBACKS
# ==============================================================================

def apply_vent_auto_calibration(context, props):
    """
    Auto-calibrates breakaway vent tip, feeder branch, master collector trunk,
    and pocket noise filter strictly proportional to the imported idol's height
    and casting mix viscosity, multiplied by `props.vent_scale_mult`.
    """
    h_mm = get_model_height_mm(context, props.target_object)
    mix = props.vent_mix_preset
    scale = props.vent_scale_mult

    # Size tier baselines (Small < 90mm, Medium 90-160mm, Large > 160mm)
    if h_mm < 90.0:
        tip_base, branch_base, trunk_base, min_vol = 0.80, 1.60, 2.40, 2.5
    elif h_mm <= 160.0:
        tip_base, branch_base, trunk_base, min_vol = 1.00, 2.00, 3.00, 5.0
    else:
        tip_base, branch_base, trunk_base, min_vol = 1.20, 2.40, 3.60, 8.0

    # Anti-clog viscosity adjustment for thick Resin + Marble Dust or Plaster
    visc_boost = 0.0 if mix == "FLUID_RESIN" else (0.30 if mix == "MARBLE_DUST" else 0.50)

    props.vent_tip_diameter_mm = max(0.60, min(3.50, round(tip_base * scale, 2)))
    props.vent_shaft_diameter_mm = max(1.20, min(6.00, round((branch_base + visc_boost) * scale, 2)))
    props.vent_trunk_diameter_mm = max(1.80, min(8.00, round((trunk_base + visc_boost) * scale, 2)))
    props.vent_exit_flare_mm = max(
        props.vent_trunk_diameter_mm + 0.4,
        min(10.0, round(props.vent_trunk_diameter_mm * 1.22, 2)),
    )
    props.min_trap_volume_mm3 = min_vol
    props.vent_auto_threshold_mm3 = round(min_vol * 1.2, 1)


def apply_mold_strength_preset(context, props):
    """
    Applies Eco (minimum 0.4mm-nozzle PLA & print time), Balanced (workshop standard),
    or Heavy Duty (100+ casts) structural parameters scaled to the imported idol's height.
    """
    global _PRESET_LOCK
    if _PRESET_LOCK or props.mold_strength_preset == "CUSTOM":
        return

    h_mm = get_model_height_mm(context, props.target_object)
    # Size multiplier: small idols need thinner walls, large >160mm idols get extra stiffness
    size_s = 0.85 if h_mm < 90.0 else (1.0 if h_mm <= 160.0 else 1.20)
    mode = props.mold_strength_preset

    _PRESET_LOCK = True
    try:
        if mode == "ECO":
            props.shell_wall_mm = round(max(1.8, 2.0 * size_s), 1)  # 5 solid 0.4mm perimeters
            props.flange_width_mm = round(max(8.0, 9.5 * size_s), 1)
            props.flange_thickness_mm = round(max(3.2, 3.6 * size_s), 1)
            props.pin_diameter_mm = 4.2
            props.pin_height_mm = 2.2
            props.fastener_type = "BINDER_CLIPS"
            props.fastener_spacing_mm = round(36.0 * size_s, 1)
            props.add_flange_gussets = False
            props.add_external_ribs = False
            props.add_rim_lip = True
            props.rim_lip_width_mm = 2.8
            props.add_seal_bead = False
            props.add_flash_trough = True
            props.add_rim_hanging_lip = True
            props.add_alignment_pins = True
            props.add_pry_slots = True
            props.add_part_id_notches = True
            props.add_casting_cradle = True
            props.silicone_key_style = "RECESSED_DIMPLES"
            props.back_slit_style = "ZIGZAG"
            props.plinth_thickness_mm = 4.5
            props.infill_factor = 0.85

        elif mode == "BALANCED":
            props.shell_wall_mm = round(max(2.4, 2.8 * size_s), 1)  # 7 solid 0.4mm perimeters
            props.flange_width_mm = round(max(11.0, 12.2 * size_s), 1)
            props.flange_thickness_mm = round(max(4.4, 4.8 * size_s), 1)
            props.pin_diameter_mm = 4.8
            props.pin_height_mm = 3.0
            props.fastener_type = "BOLTS_M4"
            props.fastener_spacing_mm = round(32.0 * size_s, 1)
            props.add_flange_gussets = True
            props.add_external_ribs = False
            props.add_rim_lip = True
            props.rim_lip_width_mm = 3.2
            props.add_seal_bead = True
            props.add_flash_trough = True
            props.add_rim_hanging_lip = True
            props.add_alignment_pins = True
            props.add_pry_slots = True
            props.add_part_id_notches = True
            props.add_casting_cradle = True
            props.silicone_key_style = "RECESSED_DIMPLES"
            props.back_slit_style = "ZIGZAG"
            props.plinth_thickness_mm = 5.5
            props.infill_factor = 0.78

        elif mode == "HEAVY":
            props.shell_wall_mm = round(max(3.2, 3.6 * size_s), 1)
            props.flange_width_mm = round(max(13.5, 14.8 * size_s), 1)
            props.flange_thickness_mm = round(max(5.5, 6.0 * size_s), 1)
            props.pin_diameter_mm = 5.2
            props.pin_height_mm = 4.0
            props.fastener_type = "BOLTS_M5" if h_mm > 160.0 else "BOLTS_M4"
            props.fastener_spacing_mm = round(30.0 * size_s, 1)
            props.add_flange_gussets = True
            props.add_external_ribs = True
            props.add_rim_lip = True
            props.rim_lip_width_mm = 3.8
            props.add_seal_bead = True
            props.add_flash_trough = True
            props.add_rim_hanging_lip = True
            props.add_alignment_pins = True
            props.add_pry_slots = True
            props.add_part_id_notches = True
            props.add_casting_cradle = True
            props.silicone_key_style = "LOCKING_GROOVE"
            props.back_slit_style = "ZIGZAG"
            props.plinth_thickness_mm = 6.5
            props.infill_factor = 0.72
    finally:
        _PRESET_LOCK = False


def _cb_refresh_viewports(self, context):
    fn = globals().get("refresh_all_viewports")
    if fn:
        fn(context)


def _cb_on_shore_preset_changed(self, context):
    global _PRESET_LOCK
    if _PRESET_LOCK:
        return
    preset_data = SILICONE_SHORE_PRESETS.get(self.silicone_shore_preset)
    if not preset_data:
        return
    _PRESET_LOCK = True
    try:
        self.silicone_thickness_mm = preset_data["wall_mm"]
        self.key_radius_mm = preset_data["key_radius_mm"]
        self.key_spacing_mm = preset_data["key_spacing_mm"]
        self.seal_bead_radius_mm = preset_data["seal_bead_mm"]
        self.back_slit_ridge_mm = preset_data["slit_ridge_mm"]
        self.silicone_density_g_cm3 = preset_data["density"]
        if self.estimated_silicone_ml > 0.0:
            self.estimated_silicone_g = self.estimated_silicone_ml * self.silicone_density_g_cm3
            self.estimated_silicone_cost = (self.estimated_silicone_g / 1000.0) * self.silicone_cost_per_kg
    finally:
        _PRESET_LOCK = False


def _cb_on_mold_preset_changed(self, context):
    apply_mold_strength_preset(context, self)


def _cb_on_vent_calibration_changed(self, context):
    global _PRESET_LOCK
    if _PRESET_LOCK:
        return
    _PRESET_LOCK = True
    try:
        apply_vent_auto_calibration(context, self)
    finally:
        _PRESET_LOCK = False


def _cb_on_target_changed(self, context):
    clear_runtime_overlays()
    self.analysis_valid = False
    self.modifier_mismatch_warning = False
    self.envelope_desync_warning = False
    self.plinth_base_tilt_warning = False
    if self.target_object and self.target_object.type == "MESH":
        apply_vent_auto_calibration(context, self)
        apply_mold_strength_preset(context, self)
    _cb_refresh_viewports(self, context)


def _cb_on_active_trap_changed(self, context):
    _cb_refresh_viewports(self, context)


def _cb_on_viscous_toggle(self, context):
    fn = globals().get("repaint_air_trap_heatmap_from_cache")
    if fn:
        fn(context)


def _cb_on_parting_changed(self, context):
    fn = globals().get("update_parting_plane_gpu_preview")
    if fn:
        fn(context)


def _cb_on_brand_preview_changed(self, context):
    if not self.brand_live_update:
        return
    if not self.brand_preview_obj or self.brand_preview_obj.name not in bpy.data.objects:
        return
    fn = globals().get("rebuild_brand_stamp_preview")
    if fn:
        fn(context)


# ==============================================================================
# SECTION 1.7: INDUSTRIAL PROPERTY SCHEMA (DATA MODEL v1.3)
# ==============================================================================

class MoldCraftTrapItem(PropertyGroup):
    """Represents a single verified 3D volumetric air-trap pocket."""
    trap_id: IntProperty(name="ID", default=1)
    name: StringProperty(name="Pocket Name", default="Trap #1")
    severity: EnumProperty(
        name="Severity",
        items=[
            ("CRITICAL", "Critical", "Large enclosed air pocket — vent strongly recommended"),
            ("MODERATE", "Moderate", "Medium air trap — vent recommended for marble-dust resin"),
            ("MINOR", "Minor", "Small pocket — may clear with mold tilting/tapping"),
        ],
        default="MODERATE",
    )
    peak_co: FloatVectorProperty(name="Apex (World)", size=3, subtype="XYZ")
    peak_normal: FloatVectorProperty(name="Apex Normal", size=3, subtype="XYZ")
    centroid_co: FloatVectorProperty(name="Centroid", size=3, subtype="XYZ")
    volume_mm3: FloatProperty(name="Est. Volume (mm³)", default=0.0, precision=2)
    area_mm2: FloatProperty(name="Surface Area (mm²)", default=0.0, precision=2)
    face_count: IntProperty(name="Face Count", default=0)
    is_vented: BoolProperty(name="Vented", default=False)
    vent_object_name: StringProperty(name="Linked Vent", default="")


class MoldCraftVentItem(PropertyGroup):
    """Represents a generated air-vent branch, collector trunk, apex dimple, or pour sprue."""
    name: StringProperty(name="Vent Name", default="Vent_01")
    object_name: StringProperty(name="Object Name", default="")
    vent_kind: EnumProperty(
        name="Kind",
        items=[
            ("BRANCH", "Feeder Branch", "Breakaway branch from trap apex to collector or rim"),
            ("TRUNK", "Collector Trunk", "Master vertical collector pipe along parting seam"),
            ("DIMPLE", "Cut-Guide Dimple", "0.8 mm apex locator dimple for cut-after-demold"),
            ("SPRUE", "Base Pour Sprue", "Compact extruded pour hub on the open base"),
        ],
        default="BRANCH",
    )
    trap_id: IntProperty(name="Source Trap ID", default=-1)
    start_co: FloatVectorProperty(name="Start Point", size=3)
    end_co: FloatVectorProperty(name="End Point", size=3)
    tip_radius_mm: FloatProperty(name="Tip Radius (mm)", default=0.5)
    shaft_radius_mm: FloatProperty(name="Shaft Radius (mm)", default=1.15)
    min_slope_deg: FloatProperty(name="Min Climb Angle (°)", default=45.0)
    is_valid_monotonic: BoolProperty(name="Strictly Rising", default=True)


class MoldCraftBrandItem(PropertyGroup):
    """Tracks a baked custom text or logo brand stamp."""
    name: StringProperty(name="Stamp Name", default="Brand_Stamp_01")
    object_name: StringProperty(name="Stamp Object", default="")
    target_object_name: StringProperty(name="Target Object", default="")
    mode: StringProperty(name="Type", default="TEXT")
    operation: StringProperty(name="Relief", default="DEBOSS")
    is_applied: BoolProperty(name="Baked Into Mesh", default=False)


class MoldCraftPartItem(PropertyGroup):
    """Represents a generated mother-mold shell, bridge, plinth, plug, silicone liner, or master."""
    name: StringProperty(name="Part Name", default="Shell_Part_1")
    object_name: StringProperty(name="Object Name", default="")
    part_type: EnumProperty(
        name="Type",
        items=[
            ("SHELL", "Mother Mold Shell", "Rigid outer shell segment"),
            ("BRIDGE", "Suspension Bridge", "Slim snap-on bar holding master centered for open-base silicone pour"),
            ("PLINTH", "Master Base Plinth", "Conformal base plate locking master idol"),
            ("PLUG", "Pour Port Plug", "Flush printable plug for closed-plinth silicone pour counterbore"),
            ("SILICONE", "Silicone Envelope", "Reference flexible matrix silicone skin"),
            ("MASTER", "Master + Vents", "Merged resin-print master with air vents / sprue"),
            ("GAUGE", "Tolerance Gauge", "10-minute FDM snap-fit calibration test strip"),
        ],
        default="SHELL",
    )
    pull_vector: FloatVectorProperty(name="Pull Direction", size=3)
    undercut_pct: FloatProperty(name="Undercut %", default=0.0, precision=2)
    volume_cm3: FloatProperty(name="Volume (cm³)", default=0.0, precision=2)
    filament_g: FloatProperty(name="Est. Filament (g)", default=0.0, precision=1)


class MoldCraftSettings(PropertyGroup):
    """Master scene settings for MoldCraft Pro v1.3."""

    # --- 0. 3-Tier UI Complexity Mode ---
    ui_mode: EnumProperty(
        name="UI Mode",
        description="Switch between clean Basic mode, Intermediate controls, or full Advanced engineering",
        items=[
            ("BASIC", "Basic", "Simple 4-click workflow — auto-calibrated to model size & 15A silicone"),
            ("INTERMEDIATE", "Interm.", "Important workshop controls: seams, vents, key styles, clamping & brand"),
            ("ADVANCED", "Advanced", "All CAD tolerances, voxel precision, cost & tolerance gauge tools"),
        ],
        default="BASIC",
    )

    # --- 1. Target Object, Units, Silicone Shore & Mold Presets ---
    target_object: PointerProperty(
        name="Master Idol",
        description="Select the 3D figurine/statue mesh to analyze and build a mold for",
        type=bpy.types.Object,
        poll=poll_mesh_object,
        update=_cb_on_target_changed,
    )
    unit_mode: EnumProperty(
        name="Scale Units",
        items=[
            ("AUTO", "Auto-Detect", "Automatically detect mm vs meter scale from Master Idol size"),
            ("MILLIMETERS", "Millimeters (1 BU = 1 mm)", "Direct STL import scale"),
            ("METERS", "Meters (1 BU = 1000 mm)", "Standard Blender metric scale"),
        ],
        default="AUTO",
    )
    silicone_shore_preset: EnumProperty(
        name="Silicone Grade",
        description="Auto-tunes silicone wall, locking key density, seal bead & back-slit guide",
        items=[
            ("10A", "10 Shore A (Ultra-Soft)", "High stretch for extreme undercuts — 10mm liner"),
            ("15A", "15 Shore A (Flexible — Default)", "Balanced stretch & tear strength — 9mm liner"),
            ("20A", "20 Shore A (Standard Firm)", "Firm matrix casting — 8mm liner"),
            ("30A", "30 Shore A (Rigid Industrial)", "High-stiffness production silicone — 6.5mm liner"),
            ("CUSTOM", "Custom Shore A", "Manually set any custom Shore A grade"),
        ],
        default="15A",
        update=_cb_on_shore_preset_changed,
    )
    silicone_custom_shore: IntProperty(
        name="Custom Shore A",
        default=15, min=5, max=60,
    )
    mold_strength_preset: EnumProperty(
        name="Mold Preset",
        description="Auto-scales FDM shell wall, flanges & hardware for your model height & 0.4mm nozzle",
        items=[
            ("ECO", "Eco (Fast Print / Min PLA)", "2.0mm solid-wall shell, slim clip flanges — ~55% less PLA & print time"),
            ("BALANCED", "Balanced (Workshop Std)", "2.8mm shell, M4 bolts, gussets & seal bead — strong & economical"),
            ("HEAVY", "Heavy Duty (100+ Casts)", "3.6mm shell, wide bolted flanges, external ribs & locking groove"),
            ("CUSTOM", "Custom", "Manual engineering overrides"),
        ],
        default="ECO",
        update=_cb_on_mold_preset_changed,
    )
    pour_system_mode: EnumProperty(
        name="Pour System",
        description="Choose simple Open-Base pouring (no top hole/stopper) or Closed-Plinth top injection",
        items=[
            ("OPEN_BASE_BRIDGE", "Open-Base + Snap Bridge (Simple)", "Solid stand at head, ONE open base pour, fast 8g snap-on centering bridge"),
            ("CLOSED_PLINTH", "Closed Plinth + Top Silicone Port", "Base plinth locks master; pour silicone via top hole, cap with flush plug"),
        ],
        default="OPEN_BASE_BRIDGE",
    )
    silicone_density_g_cm3: FloatProperty(name="Silicone Density (g/cm³)", default=1.10, min=0.8, max=2.0, precision=2)
    filament_density_g_cm3: FloatProperty(name="Filament Density (g/cm³)", default=1.24, min=0.8, max=2.0, precision=2)
    infill_factor: FloatProperty(name="Effective Shell Fill", default=0.85, min=0.25, max=1.0, precision=2)
    silicone_cost_per_kg: FloatProperty(name="Silicone Cost (/kg)", default=950.0, min=0.0, max=50000.0, precision=1)
    filament_cost_per_kg: FloatProperty(name="Filament Cost (/kg)", default=1200.0, min=0.0, max=50000.0, precision=1)

    # --- 2. Orientation & Casting Tilt ---
    tilt_x_deg: FloatProperty(name="Tilt X (°)", default=0.0, min=-35.0, max=35.0, step=50, precision=1)
    tilt_y_deg: FloatProperty(name="Tilt Y (°)", default=0.0, min=-35.0, max=35.0, step=50, precision=1)
    auto_opt_max_tilt: FloatProperty(name="Max Auto-Tilt (°)", default=14.0, min=4.0, max=30.0, precision=1)
    auto_opt_grid_steps: IntProperty(name="Search Grid Steps", default=7, min=3, max=11)
    proxy_decimate_faces: IntProperty(name="Optimizer Proxy Faces", default=16000, min=4000, max=60000)
    base_rim_band_mm: FloatProperty(name="Open Pour Base Band (mm)", default=2.0, min=0.2, max=25.0, precision=1)

    # --- 3. 3D Volumetric Air-Trap Analysis ---
    viscous_slope_deg: FloatProperty(
        name="Viscous Cling Angle (°)",
        description="Shallow ceiling angle where thick marble-dust resin traps clinging micro-bubbles (Yellow)",
        default=18.0, min=2.0, max=45.0, precision=1,
    )
    min_trap_volume_mm3: FloatProperty(
        name="Min Pocket Filter (mm³)",
        description="Strict minimum pocket volume — filters out microscopic mesh noise",
        default=5.0, min=0.5, max=200.0, precision=1,
    )
    show_viscous_warnings: BoolProperty(name="Yellow Ceilings", default=True, update=_cb_on_viscous_toggle)
    show_gpu_markers: BoolProperty(name="3D Labels & Guides", default=True, update=_cb_refresh_viewports)
    analysis_valid: BoolProperty(default=False)
    modifier_mismatch_warning: BoolProperty(default=False)
    total_trap_count: IntProperty(default=0)
    total_trap_volume_mm3: FloatProperty(default=0.0, precision=2)
    viscous_face_pct: FloatProperty(default=0.0, precision=1)
    traps: CollectionProperty(type=MoldCraftTrapItem)
    active_trap_index: IntProperty(default=0, update=_cb_on_active_trap_changed)

    # --- 4. Model-Calibrated 3-Mode Air-Vent & Base Sprue System ---
    vent_strategy_mode: EnumProperty(
        name="Vent Strategy",
        description="How to vent red air pockets without trapping 15A silicone or breaking delicate tubes",
        items=[
            ("CUT_AFTER_DEMOLD", "Cut-After-Demold (Zero Pipes)", "No fragile pipes! Adds optional 0.8mm apex dimples + 3D cut-path guides (0% extra silicone)"),
            ("SEAM_TREE", "Seam-Aligned Compact Tree", "1–2 slim collector trunks on parting seam + short breakaway branches into base sprue"),
            ("HYBRID", "Hybrid (Selective Branches)", "Print branches only on selected deep pockets; dimple-mark outer pockets for easy cutting"),
        ],
        default="CUT_AFTER_DEMOLD",
    )
    vent_mix_preset: EnumProperty(
        name="Casting Mix",
        description="Auto-adjusts anti-clog vent shaft diameters for your resin/plaster viscosity",
        items=[
            ("FLUID_RESIN", "Fluid Casting Resin", "Slim vents for low-viscosity clear/PU resin"),
            ("MARBLE_DUST", "Resin + Marble Dust (Default)", "Balanced anti-clog sizing for marble-dust resin slurry"),
            ("PLASTER", "Thick Plaster / Gypsum", "Wider riser channels for heavy gypsum mixes"),
        ],
        default="MARBLE_DUST",
        update=_cb_on_vent_calibration_changed,
    )
    vent_scale_mult: FloatProperty(
        name="Vent Size Scale",
        description="Master slider scaling breakaway tip, feeder branches, and collector trunks proportionally",
        default=1.0, min=0.60, max=1.80, step=5, precision=2,
        update=_cb_on_vent_calibration_changed,
    )
    vent_tip_diameter_mm: FloatProperty(name="Breakaway Tip Dia (mm)", default=1.0, min=0.5, max=3.5, precision=2)
    vent_shaft_diameter_mm: FloatProperty(name="Feeder Branch Dia (mm)", default=2.3, min=1.0, max=6.0, precision=2)
    vent_trunk_diameter_mm: FloatProperty(name="Collector Trunk Dia (mm)", default=3.3, min=1.5, max=8.0, precision=2)
    vent_exit_flare_mm: FloatProperty(name="Top Exit Flare Dia (mm)", default=4.0, min=1.5, max=10.0, precision=2)
    vent_trunk_count: EnumProperty(
        name="Collector Trunks",
        items=[
            ("1", "1 Trunk (Rear Seam)", "Single collector trunk along the rear silicone cut line — min silicone waste"),
            ("2", "2 Trunks (Left + Right Seam)", "Two slim trunks aligned with the 2-part mold parting plane"),
        ],
        default="2",
    )
    vent_min_climb_deg: FloatProperty(name="Min Upward Climb (°)", default=40.0, min=15.0, max=75.0, precision=1)
    vent_clearance_mm: FloatProperty(name="Silhouette Clearance (mm)", default=2.0, min=0.8, max=10.0, precision=1)
    vent_penetration_mm: FloatProperty(name="Apex Anchor Depth (mm)", default=0.5, min=0.1, max=2.5, precision=2)
    vent_dimple_dia_mm: FloatProperty(name="Locator Dimple Dia (mm)", default=0.8, min=0.4, max=2.0, precision=2)
    vent_add_dimples: BoolProperty(
        name="Add 0.8mm Apex Locator Dimples",
        description="Molds tiny marker dots at each trap apex so you know exactly where to slice/punch vents",
        default=True,
    )
    vent_add_base_sprue: BoolProperty(
        name="Add Compact Base Pour Sprue Hub",
        description="Extrudes a low-waste pour hub on the flat base for resin head pressure & collector termination",
        default=False,
    )
    vent_sprue_style: EnumProperty(
        name="Sprue Style",
        items=[
            ("INSET_FUNNEL", "Inset Tapered Funnel (Min Waste)", "Compact inset funnel — minimal resin waste to sand off"),
            ("RIM_COLLAR", "Flush Outer Rim Collar", "Slim perimeter collar matching the base silhouette"),
        ],
        default="INSET_FUNNEL",
    )
    vent_sprue_height_mm: FloatProperty(name="Sprue Height (mm)", default=7.0, min=3.0, max=20.0, precision=1)
    vent_auto_threshold_mm3: FloatProperty(name="Auto-Vent Min Vol (mm³)", default=6.0, min=0.5, max=500.0, precision=1)
    vent_bevel_resolution: IntProperty(name="Pipe Smoothness", default=8, min=4, max=20)
    vents: CollectionProperty(type=MoldCraftVentItem)
    active_vent_index: IntProperty(default=0)

    # --- 5. Fast Local-Patch Brand Stamp Studio ---
    brand_mode: EnumProperty(
        name="Stamp Type",
        items=[
            ("TEXT", "Custom Text", "3D relief text with custom fonts, styles & circular arc"),
            ("SVG_LOGO", "SVG Logo", "Import a vector .svg logo file into 3D relief"),
            ("SCENE_LOGO", "Scene Obj", "Use an existing 2D Curve or Mesh logo in your scene"),
        ],
        default="TEXT",
        update=_cb_on_brand_preview_changed,
    )
    brand_target_surface: EnumProperty(
        name="Apply Onto",
        items=[
            ("MASTER_BASE", "Master Flat Base (+Z)", "Stamp onto flat idol bottom (visible on every cast)"),
            ("MASTER_BODY", "Master Idol Surface", "Stamp onto curved pedestal or back of Master Idol"),
            ("MOLD_SHELL", "Mother Mold Shell (Outer)", "Stamp part name/brand onto rigid 3D-printed shell"),
            ("BASE_PLINTH", "Base Plinth", "Stamp brand/ID onto Master-Locking Base Plinth"),
            ("CUSTOM_OBJECT", "Custom Object", "Pick any specific mesh object in the scene"),
        ],
        default="MASTER_BASE",
    )
    brand_custom_target: PointerProperty(name="Target Mesh", type=bpy.types.Object, poll=poll_mesh_object)
    brand_text: StringProperty(name="Brand Text", default="EKALAVYA RACNA", update=_cb_on_brand_preview_changed)
    brand_font_path: StringProperty(name="Font (.ttf/.otf)", subtype="FILE_PATH", default="", update=_cb_on_brand_preview_changed)
    brand_font_style: EnumProperty(
        name="Font Style",
        items=[
            ("REGULAR", "Regular", "Standard weight"),
            ("BOLD", "Bold", "Thickened bold strokes for crisp casting"),
            ("ITALIC", "Italic", "Slanted italic"),
            ("BOLD_ITALIC", "Bold Italic", "Thickened bold + italic"),
        ],
        default="BOLD",
        update=_cb_on_brand_preview_changed,
    )
    brand_font_size_mm: FloatProperty(name="Text Height (mm)", default=6.0, min=1.5, max=60.0, precision=1, update=_cb_on_brand_preview_changed)
    brand_letter_spacing: FloatProperty(name="Letter Spacing", default=1.08, min=0.60, max=2.50, precision=2, update=_cb_on_brand_preview_changed)
    brand_line_spacing: FloatProperty(name="Line Spacing", default=1.15, min=0.70, max=2.50, precision=2, update=_cb_on_brand_preview_changed)
    brand_align: EnumProperty(
        name="Alignment",
        items=[("CENTER", "Center", ""), ("LEFT", "Left", ""), ("RIGHT", "Right", "")],
        default="CENTER",
        update=_cb_on_brand_preview_changed,
    )
    brand_svg_filepath: StringProperty(name="SVG Logo File", subtype="FILE_PATH", default="")
    brand_logo_object: PointerProperty(name="Logo Object", type=bpy.types.Object, poll=poll_logo_object, update=_cb_on_brand_preview_changed)
    brand_logo_size_mm: FloatProperty(name="Logo Width (mm)", default=18.0, min=3.0, max=120.0, precision=1, update=_cb_on_brand_preview_changed)
    brand_operation: EnumProperty(
        name="Relief Direction",
        items=[
            ("DEBOSS", "Inward (Deboss)", "Carve inward — keeps flat base completely flush"),
            ("EMBOSS", "Outward (Emboss)", "Raise outward as bold 3D relief"),
        ],
        default="DEBOSS",
        update=_cb_on_brand_preview_changed,
    )
    brand_depth_mm: FloatProperty(name="Depth / Height (mm)", default=0.85, min=0.2, max=6.0, precision=2, update=_cb_on_brand_preview_changed)
    brand_bevel_draft_mm: FloatProperty(name="Draft Bevel (mm)", default=0.16, min=0.0, max=1.5, precision=2, update=_cb_on_brand_preview_changed)
    brand_mirror_text: BoolProperty(name="Mirror Horizontally (Mold Negative)", default=False, update=_cb_on_brand_preview_changed)
    brand_arc_enabled: BoolProperty(name="Curve Along Circular Arc", default=False, update=_cb_on_brand_preview_changed)
    brand_arc_radius_mm: FloatProperty(name="Arc Radius (mm)", default=22.0, min=4.0, max=200.0, precision=1, update=_cb_on_brand_preview_changed)
    brand_arc_invert: BoolProperty(name="Flip Arc", default=False, update=_cb_on_brand_preview_changed)
    brand_follow_surface: BoolProperty(
        name="Wrap Curved 3D Surface",
        description="Conforms stamp onto curved pedestals/walls (auto-skipped on flat bases for speed)",
        default=True,
        update=_cb_on_brand_preview_changed,
    )
    brand_rotation_deg: FloatProperty(name="Rotation (°)", default=0.0, min=-180.0, max=180.0, step=100, precision=1, update=_cb_on_brand_preview_changed)
    brand_offset_x_mm: FloatProperty(name="Move X (mm)", default=0.0, min=-100.0, max=100.0, step=50, precision=1, update=_cb_on_brand_preview_changed)
    brand_offset_y_mm: FloatProperty(name="Move Y (mm)", default=0.0, min=-100.0, max=100.0, step=50, precision=1, update=_cb_on_brand_preview_changed)
    brand_anchor_co: FloatVectorProperty(name="Anchor Pos", size=3, default=(0.0, 0.0, 0.0))
    brand_anchor_normal: FloatVectorProperty(name="Anchor Normal", size=3, default=(0.0, 0.0, 1.0))
    brand_anchor_valid: BoolProperty(default=False)
    brand_live_update: BoolProperty(name="Live Preview Update", default=True)
    brand_preview_obj: PointerProperty(name="Live Stamp Preview", type=bpy.types.Object)
    brand_items: CollectionProperty(type=MoldCraftBrandItem)
    active_brand_index: IntProperty(default=0)

    # --- 6. Matrix Silicone Envelope (15A Default) ---
    silicone_thickness_mm: FloatProperty(
        name="Silicone Wall (mm)",
        description="Uniform silicone wall (9mm ideal for 15A; 8mm for 20A; 6.5mm for 30A)",
        default=9.0, min=3.0, max=25.0, precision=1,
    )
    envelope_voxel_mm: FloatProperty(name="Envelope Precision (mm)", default=1.4, min=0.4, max=4.0, precision=2)
    envelope_smooth_iters: IntProperty(name="Outer Smoothing Passes", default=20, min=2, max=60)
    envelope_convex_bias: FloatProperty(name="Anti-Undercut Convex Bias", default=0.35, min=0.0, max=0.85, precision=2)
    include_vents_in_envelope: BoolProperty(name="Include Printed Vents in Silicone Envelope", default=True)
    silicone_envelope_obj: PointerProperty(name="Silicone Envelope", type=bpy.types.Object, poll=poll_mesh_object)
    envelope_desync_warning: BoolProperty(default=False)
    estimated_silicone_ml: FloatProperty(default=0.0, precision=1)
    estimated_silicone_g: FloatProperty(default=0.0, precision=1)
    estimated_silicone_cost: FloatProperty(default=0.0, precision=1)
    estimated_silicone_savings_pct: FloatProperty(default=0.0, precision=1)

    # --- 7. Parting Surface & Split Analyzer ---
    split_count_mode: EnumProperty(
        name="Mold Splits",
        items=[
            ("AUTO", "Auto-Recommend", "Select minimal undercut-free split count automatically"),
            ("2", "2-Part (180°)", "Two rigid halves — fastest to print & clamp"),
            ("3", "3-Part (120°)", "Three radial shells — ideal for complex bases/arms"),
            ("4", "4-Part (90°)", "Four shells — zero-lock release for heavy overhangs"),
        ],
        default="AUTO",
        update=_cb_on_parting_changed,
    )
    split_azimuth_deg: FloatProperty(
        name="Seam Rotation (°)",
        default=0.0, min=0.0, max=360.0, step=100, precision=1,
        update=_cb_on_parting_changed,
    )
    protect_front_face: BoolProperty(name="Avoid Seam on Front Face", default=True)
    front_axis: EnumProperty(
        name="Front Direction",
        items=[("-Y", "-Y (Front)", ""), ("+Y", "+Y (Back)", ""), ("+X", "+X (Right)", ""), ("-X", "-X (Left)", "")],
        default="-Y",
    )
    draft_tolerance_deg: FloatProperty(name="Min Draft Tolerance (°)", default=2.0, min=0.0, max=15.0, precision=1)
    show_parting_preview: BoolProperty(name="Show Parting Planes", default=True, update=_cb_on_parting_changed)
    recommended_splits: IntProperty(default=2)
    recommended_azimuth_deg: FloatProperty(default=0.0, precision=1)
    best_undercut_pct: FloatProperty(default=0.0, precision=2)

    # --- 8. Eco/Balanced/Heavy Mother Mold & Recessed Silicone Locking ---
    shell_wall_mm: FloatProperty(name="Shell Wall (mm)", default=2.0, min=1.6, max=10.0, precision=1)
    flange_width_mm: FloatProperty(name="Flange Width (mm)", default=9.5, min=6.0, max=30.0, precision=1)
    flange_thickness_mm: FloatProperty(name="Flange Thickness (mm)", default=3.6, min=2.4, max=14.0, precision=1)
    add_flange_gussets: BoolProperty(name="Tapered Root + 45° Bolt Gussets", default=False)
    add_rim_lip: BoolProperty(name="Reinforced Bed Rim Lip (+Z)", default=True)
    rim_lip_width_mm: FloatProperty(name="Rim Lip Width (mm)", default=2.8, min=1.6, max=10.0, precision=1)
    add_rim_hanging_lip: BoolProperty(
        name="Open-Rim Silicone Hanging Collar",
        description="Stepped 3.5mm inner rebate at open rim lets 15A silicone hang from rigid shell (zero slump)",
        default=True,
    )
    add_seal_bead: BoolProperty(name="Labyrinth Silicone Seal Bead", default=False)
    seal_bead_radius_mm: FloatProperty(name="Seal Bead Radius (mm)", default=1.1, min=0.6, max=2.5, precision=2)
    add_flash_trough: BoolProperty(
        name="Parting-Seam Flash Relief Trough",
        description="Shallow 1.2mm overflow groove traps excess squeezed silicone for razor-thin seams",
        default=True,
    )
    add_part_id_notches: BoolProperty(name="Part-ID Edge Notches (1–4)", default=True)
    add_alignment_pins: BoolProperty(name="Support-Free Eccentric Pins & Sockets", default=True)
    poka_yoke_pins: BoolProperty(
        name="Asymmetric Poka-Yoke Pin Offset",
        description="Offsets one seam pin vertically by 4mm so shell halves can only assemble one way",
        default=True,
    )
    pin_diameter_mm: FloatProperty(name="Pin Base Dia (mm)", default=4.2, min=2.5, max=10.0, precision=1)
    pin_height_mm: FloatProperty(name="Pin Height (mm)", default=2.2, min=1.6, max=10.0, precision=1)
    pin_tolerance_mm: FloatProperty(name="FDM Fit Clearance (mm)", default=0.30, min=0.05, max=0.80, precision=2)
    fastener_type: EnumProperty(
        name="Clamping Hardware",
        items=[
            ("STRAPS", "Rubber Bands / Strap Notches (Fastest)", "Slim 45° anti-slip notches on shell spine — zero bolts"),
            ("BINDER_CLIPS", "Binder Clip Flanges (Eco Default)", "Clean clamping recesses for heavy binder clips"),
            ("BOLTS_M4", "M4 Teardrop Bolt Holes (4.4 mm)", "Support-free teardrop bores for M4 bolts + wingnuts"),
            ("BOLTS_M5", "M5 Teardrop Bolt Holes (5.4 mm)", "Support-free teardrop bores for M5 bolts + wingnuts"),
            ("NONE", "None (Clean Flanges)", "Flat flanges without holes or notches"),
        ],
        default="BINDER_CLIPS",
    )
    fastener_spacing_mm: FloatProperty(name="Clamp Spacing (mm)", default=36.0, min=15.0, max=100.0, precision=1)
    add_pry_slots: BoolProperty(name="Corner Pry-Slots", default=True)

    # 3-Way Silicone Locking Key Selector (Default = Recessed Inward Pockets!)
    silicone_key_style: EnumProperty(
        name="Silicone Locking Keys",
        description="How the flexible silicone locks mechanically inside the rigid mother mold",
        items=[
            ("RECESSED_DIMPLES", "Recessed Pockets (Inward — Best for 15A)", "Blister-backed 45° inward dimples; silicone fills them into raised buttons (zero wall thinning)"),
            ("LOCKING_GROOVE", "Recessed Ring Groove (Heavy Hold)", "Continuous blister-backed horizontal channels forming raised rubber ribs"),
            ("PROTRUDING_BUMPS", "Protruding Bumps (Outward Keys)", "Rigid bumps protruding inward into the silicone (smooth outer shell)"),
            ("NONE", "None (Smooth Inner Wall)", "No mechanical silicone keys"),
        ],
        default="RECESSED_DIMPLES",
    )
    key_radius_mm: FloatProperty(name="Key Radius / Depth (mm)", default=2.8, min=1.2, max=6.0, precision=1)
    key_spacing_mm: FloatProperty(name="Key Spacing (mm)", default=18.0, min=10.0, max=60.0, precision=1)

    back_slit_style: EnumProperty(
        name="Back-Slit Cut Guide",
        description="Molds a rear cutting line into cured 15A silicone so halves self-align when closed",
        items=[
            ("ZIGZAG", "Zig-Zag Wave (Self-Locking — Default)", "Gentle ±2mm wave ridge so cut silicone halves lock back together without shifting"),
            ("STRAIGHT", "Straight Ridge", "Clean vertical cutting line on rear wall"),
            ("NONE", "None", "No rear cut guide ridge"),
        ],
        default="ZIGZAG",
    )
    back_slit_ridge_mm: FloatProperty(name="Slit Ridge Height (mm)", default=1.1, min=0.6, max=3.0, precision=2)
    add_external_ribs: BoolProperty(name="Washer-Clear 45° External Ribs", default=False)
    rib_height_mm: FloatProperty(name="Rib Depth (mm)", default=3.2, min=1.5, max=10.0, precision=1)
    rib_width_mm: FloatProperty(name="Rib Root Width (mm)", default=2.8, min=1.6, max=8.0, precision=1)
    add_casting_cradle: BoolProperty(name="Compact 45° Flat Casting Stand", default=True)

    # Closed-Plinth & Open-Base Bridge options
    plinth_thickness_mm: FloatProperty(name="Plinth Thickness (mm)", default=4.5, min=3.0, max=15.0, precision=1)
    add_plinth_dowels: BoolProperty(name="Vertical Rim Alignment Dowels", default=True)
    add_footprint_recess: BoolProperty(name="8°-Draft Master Footprint Pocket", default=True)
    footprint_recess_depth_mm: FloatProperty(name="Pocket Depth (mm)", default=1.2, min=0.4, max=3.5, precision=2)
    plinth_base_tilt_warning: BoolProperty(default=False)
    pour_port_dia_mm: FloatProperty(name="Silicone Pour Port Dia (mm)", default=14.0, min=6.0, max=30.0, precision=1)
    bleed_hole_dia_mm: FloatProperty(name="Bleed Vent Dia (mm)", default=2.5, min=1.2, max=6.0, precision=1)
    add_pour_counterbore: BoolProperty(name="Recessed Pour Counterbore + Plug", default=True)

    # --- 9. Parts Inventory, Shrinkage & Batch Export ---
    mold_parts: CollectionProperty(type=MoldCraftPartItem)
    active_part_index: IntProperty(default=0)
    estimated_filament_g: FloatProperty(default=0.0, precision=1)
    estimated_filament_cost: FloatProperty(default=0.0, precision=1)
    shrinkage_scale_pct: FloatProperty(
        name="Shrinkage Scale (%)",
        description="Optional mold enlargement % to compensate for casting resin/plaster shrinkage (0.0% = 1:1)",
        default=0.0, min=-2.0, max=5.0, precision=2,
    )
    export_directory: StringProperty(name="Export Folder", subtype="DIR_PATH", default="//MoldCraft_Exports/")
    export_orient_flat: BoolProperty(name="Auto-Orient Parts Flat for FDM Bed", default=True)
    export_master_with_vents: BoolProperty(name="Include Fused Master (+Vents) STL", default=True)
    ui_active_section: EnumProperty(
        name="Workflow Stage",
        items=[
            ("ANALYZE", "1. Traps", "Level base & 3D volumetric air-trap detector"),
            ("VENTS", "2. Vents", "Model-calibrated 3-mode venting & base pour sprue"),
            ("BRAND", "3. Brand", "Fast local-patch custom logo & text embossing/debossing"),
            ("ENVELOPE", "4. Split", "Shore-tunable matrix silicone envelope & split analyzer"),
            ("MOTHER", "5. Mold", "Eco/Balanced/Heavy mother mold, recessed keys & STL export"),
        ],
        default="ANALYZE",
    )

# ==============================================================================
# SECTION 1.8: LIVE PROGRESS BAR (CURSOR + WINDOWS TASKBAR + STATUS BAR) & ISLAND CLEANER
# ==============================================================================

_PROGRESS_DEPTH = 0

# Shared live UI progress state rendered as a visual bar in the N-Panel
_PROGRESS_STATE = {
    "active": False,
    "pct": 0.0,
    "text": "",
}


def _redraw_progress_areas(context):
    """Forces immediate repaint of the 3D Viewport sidebar, status bar & header."""
    if not context or not context.screen:
        return
    for area in context.screen.areas:
        if area.type in {"VIEW_3D", "STATUSBAR", "TOPBAR"}:
            area.tag_redraw()


def _set_ui_progress(context, pct, message):
    """Updates the visual N-Panel bar, cursor %, Windows taskbar bar, status bar & console."""
    pct_clamped = max(0.0, min(100.0, float(pct)))
    pct_int = int(round(pct_clamped))
    _PROGRESS_STATE["active"] = True
    _PROGRESS_STATE["pct"] = pct_clamped
    _PROGRESS_STATE["text"] = str(message)

    bar_fill = int(pct_int // 5)
    bar_str = ("#" * bar_fill) + ("-" * (20 - bar_fill))
    print(f"[MoldCraft Pro] [{bar_str}] {pct_int:3d}% | {message}")

    if context:
        if context.window_manager:
            context.window_manager.progress_update(pct_int)
        if getattr(context, "workspace", None):
            context.workspace.status_text_set(f"MoldCraft Pro [{pct_int}%]: {message}")
        _redraw_progress_areas(context)


def _clear_ui_progress(context):
    """Ends progress display cleanly and restores normal cursor & status bar."""
    _PROGRESS_STATE["active"] = False
    _PROGRESS_STATE["pct"] = 0.0
    _PROGRESS_STATE["text"] = ""
    if context:
        if context.window_manager:
            context.window_manager.progress_end()
        if getattr(context, "workspace", None):
            context.workspace.status_text_set(None)
        if context.window:
            context.window.cursor_set("DEFAULT")
        _redraw_progress_areas(context)


class MoldCraftProgress:
    """Nesting-safe progress context manager (used for STL batch export & script calls)."""

    def __init__(self, context, title, total_steps=10):
        self.context = context
        self.title = title
        self.total = max(1, int(total_steps))
        self.done = 0
        self.is_owner = False

    def __enter__(self):
        global _PROGRESS_DEPTH
        self.is_owner = (_PROGRESS_DEPTH == 0)
        _PROGRESS_DEPTH += 1
        if self.is_owner and self.context:
            if self.context.window_manager:
                self.context.window_manager.progress_begin(0, 100)
            _set_ui_progress(self.context, 1.0, f"{self.title}...")
        return self

    def step(self, message="", advance=1):
        self.done = min(self.total, self.done + advance)
        pct = (self.done / float(self.total)) * 100.0
        if self.is_owner:
            _set_ui_progress(self.context, pct, f"{self.title}: {message}")

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _PROGRESS_DEPTH
        _PROGRESS_DEPTH = max(0, _PROGRESS_DEPTH - 1)
        if self.is_owner:
            _clear_ui_progress(self.context)
        return False


def remove_detached_mesh_islands(obj, keep_single_largest=True, min_face_ratio=0.02):
    """
    Removes disconnected floating Boolean scraps/shards from a rigid mold shell.
    With `keep_single_largest=True`, retains strictly the single main solid shell half.
    """
    if not obj or obj.type != "MESH" or len(obj.data.polygons) == 0:
        return 0

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    visited = set()
    components = []

    for f in bm.faces:
        if f.index in visited:
            continue
        comp = []
        comp_area = 0.0
        q = deque([f])
        visited.add(f.index)
        while q:
            cf = q.popleft()
            comp.append(cf)
            comp_area += cf.calc_area()
            for e in cf.edges:
                for lf in e.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        q.append(lf)
        components.append((len(comp), comp_area, comp))

    if len(components) <= 1:
        bm.free()
        return 0

    components.sort(key=lambda item: (item[0], item[1]), reverse=True)
    max_faces = components[0][0]
    max_area = components[0][1]

    del_faces = []
    removed_islands = 0
    for idx, (f_cnt, area, comp) in enumerate(components):
        if idx == 0:
            continue
        if keep_single_largest or (f_cnt < max_faces * min_face_ratio) or (area < max_area * min_face_ratio):
            del_faces.extend(comp)
            removed_islands += 1

    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        loose_v = [v for v in bm.verts if len(v.link_faces) == 0]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        obj.data.update()

    bm.free()
    return removed_islands

# ==============================================================================
# === PART 1 END — APPEND PART 2 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 2 START (v1.3): 3D VOLUMETRIC AIR-TRAP SOLVER, LEVEL BASE & HUD =====
# ==============================================================================

# ==============================================================================
# SECTION 2.1: LIVE GPU VIEWPORT OVERLAY ENGINE (VULKAN-SAFE 3D + 2D HUD)
# ==============================================================================

def _build_circle_segments(center, normal, radius, segments=22):
    """Generates world-space line segments for a 3D ring oriented along `normal`."""
    n = normal.normalized() if normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    tangent = n.cross(ref).normalized()
    bitangent = n.cross(tangent).normalized()

    pts = []
    for i in range(segments):
        a0 = (2.0 * math.pi * i) / float(segments)
        a1 = (2.0 * math.pi * (i + 1)) / float(segments)
        p0 = center + ((tangent * math.cos(a0)) + (bitangent * math.sin(a0))) * radius
        p1 = center + ((tangent * math.cos(a1)) + (bitangent * math.sin(a1))) * radius
        pts.append(p0)
        pts.append(p1)
    return pts


def _draw_gpu_3d_callback():
    """Draws 3D air-trap apex rings, Cut-After-Demold guides, pour arrow, parting planes & rubber-band."""
    context = bpy.context
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or target.name not in bpy.data.objects:
        return

    active_cache_name = _RUNTIME_CACHE.get("active_object_name", "")
    if active_cache_name and active_cache_name != target.name:
        return

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")

    # 1. Air-Trap Apex Rings & Bubble-Rise Stems
    if props.show_gpu_markers and _RUNTIME_CACHE["trap_markers"]:
        ring_radius = mm_to_bu(context, 2.0, target)
        unvented_lines = []
        vented_lines = []
        active_lines = []
        stem_lines = []

        for idx, marker in enumerate(_RUNTIME_CACHE["trap_markers"]):
            pos = Vector(marker["pos"])
            nrm = Vector(marker["normal"])
            if nrm.length < 1e-6:
                nrm = Vector((0.0, 0.0, 1.0))
            nrm.normalize()

            ring_center = pos + (nrm * (ring_radius * 0.25))
            is_active = (idx == props.active_trap_index)
            scale_mult = 1.45 if is_active else 1.0
            segs = _build_circle_segments(ring_center, nrm, ring_radius * scale_mult, segments=24)

            if is_active:
                active_lines.extend(segs)
            elif marker.get("vented", False):
                vented_lines.extend(segs)
            else:
                unvented_lines.extend(segs)

            stem_lines.append(pos)
            stem_lines.append(pos + Vector((0.0, 0.0, ring_radius * 2.0)))

        if unvented_lines:
            draw_gpu_lines_safe(unvented_lines, (1.0, 0.14, 0.14, 0.95), line_width=2.5)
        if vented_lines:
            draw_gpu_lines_safe(vented_lines, (0.15, 0.92, 0.42, 0.90), line_width=2.0)
        if active_lines:
            draw_gpu_lines_safe(active_lines, (1.0, 0.94, 0.18, 1.0), line_width=3.2)
        if stem_lines:
            draw_gpu_lines_safe(stem_lines, (1.0, 0.85, 0.15, 0.85), line_width=1.5)

    # 2. Cut-After-Demold 3D Vent Slice Guides (Magenta)
    if props.show_gpu_markers and _RUNTIME_CACHE["cut_guides"]:
        draw_gpu_lines_safe(_RUNTIME_CACHE["cut_guides"], (1.0, 0.22, 0.82, 0.92), line_width=2.6)

    # 3. Live Cyan Parting Plane & Radial Pull Guides
    if props.show_parting_preview and _RUNTIME_CACHE["parting_preview"]:
        draw_gpu_lines_safe(_RUNTIME_CACHE["parting_preview"], (0.15, 0.78, 1.0, 0.78), line_width=2.0)

    # 4. Pour Direction Indicator (+Z Open Base Arrow)
    if _RUNTIME_CACHE["pour_arrow"]:
        p_start, p_end = _RUNTIME_CACHE["pour_arrow"]
        draw_gpu_lines_safe([p_start, p_end], (0.20, 0.95, 0.85, 0.92), line_width=3.0)

    # 5. Interactive 2-Click Vent Picker Rubber-Band Line (always on top)
    if _RUNTIME_CACHE["rubber_band_line"]:
        p0, p1 = _RUNTIME_CACHE["rubber_band_line"]
        gpu.state.depth_test_set("NONE")
        rb_col = (0.12, 0.96, 0.92, 0.95) if (p1.z > p0.z) else (1.0, 0.35, 0.12, 0.95)
        draw_gpu_lines_safe([p0, p1], rb_col, line_width=3.0)

    gpu.state.blend_set("NONE")
    gpu.state.depth_test_set("NONE")


def _draw_gpu_2d_callback():
    """Draws crisp screen-space pocket ID and volume callouts over the 3D viewport."""
    context = bpy.context
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or not props.show_gpu_markers or not _RUNTIME_CACHE["trap_markers"]:
        return

    active_cache_name = _RUNTIME_CACHE.get("active_object_name", "")
    if active_cache_name and active_cache_name != target.name:
        return

    region = context.region
    rv3d = context.region_data
    if not region or not rv3d:
        return

    font_id = 0
    blf.size(font_id, 13)
    z_lift = mm_to_bu(context, 4.0, target)

    for idx, marker in enumerate(_RUNTIME_CACHE["trap_markers"]):
        world_pos = Vector(marker["pos"]) + Vector((0.0, 0.0, z_lift))
        coord_2d = location_3d_to_region_2d(region, rv3d, world_pos)
        if coord_2d is None:
            continue

        is_active = (idx == props.active_trap_index)
        is_vented = marker.get("vented", False)

        if is_active:
            blf.color(font_id, 1.0, 0.95, 0.22, 1.0)
        elif is_vented:
            blf.color(font_id, 0.25, 1.0, 0.50, 0.95)
        else:
            blf.color(font_id, 1.0, 0.35, 0.35, 0.95)

        blf.position(font_id, coord_2d.x + 6.0, coord_2d.y + 4.0, 0.0)
        blf.draw(font_id, marker.get("label", f"#{marker['id']}"))


def ensure_gpu_handlers_registered():
    """Registers 3D & 2D viewport draw callbacks once."""
    if _RUNTIME_CACHE["gpu_draw_handler_3d"] is None:
        _RUNTIME_CACHE["gpu_draw_handler_3d"] = bpy.types.SpaceView3D.draw_handler_add(
            _draw_gpu_3d_callback, (), "WINDOW", "POST_VIEW"
        )
    if _RUNTIME_CACHE["gpu_draw_handler_2d"] is None:
        _RUNTIME_CACHE["gpu_draw_handler_2d"] = bpy.types.SpaceView3D.draw_handler_add(
            _draw_gpu_2d_callback, (), "WINDOW", "POST_PIXEL"
        )


def remove_gpu_handlers():
    """Cleanly removes viewport draw callbacks on addon unregister."""
    if _RUNTIME_CACHE["gpu_draw_handler_3d"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_RUNTIME_CACHE["gpu_draw_handler_3d"], "WINDOW")
        _RUNTIME_CACHE["gpu_draw_handler_3d"] = None
    if _RUNTIME_CACHE["gpu_draw_handler_2d"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_RUNTIME_CACHE["gpu_draw_handler_2d"], "WINDOW")
        _RUNTIME_CACHE["gpu_draw_handler_2d"] = None


def refresh_all_viewports(context):
    """Triggers immediate redraw of all 3D Viewports."""
    if not context or not context.screen:
        return
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            area.tag_redraw()


# ==============================================================================
# SECTION 2.2: 3D VOLUMETRIC LIQUID-FLOAT + SURFACE-CRAWL AIR-TRAP SOLVER
# ==============================================================================

def _analyze_bmesh_air_traps(
    bm,
    pour_rim_band_bu,
    viscous_slope_deg,
    z_eps_bu=1e-7,
    ray_eps_bu=1e-4,
):
    """
    3D Volumetric Air-Bubble Escape Solver on a world-space BMesh.

    True Casting Physics (Inverted Pour, Open Flat Base at +Z_max):
      1. The mesh volume represents liquid resin; outward normal `n` points from
         liquid resin INTO the surrounding silicone wall.
      2. A bubble at vertex `u` can escape upward via TWO physical mechanisms:
           (A) Surface-Crawl Uphill: along any mesh edge `(u -> w)` with `w.z >= u.z`.
           (B) 3D Volumetric Liquid-Float Straight Up (+Z): when `u` lies on a floor
               or sidewall (`u.normal.z <= 0.08`), a bubble floats straight up (+Z)
               through the open interior liquid until it meets a higher ceiling or
               the open pour base (`hit_normal.z > 0.05` on exit from interior).
         This completely eliminates false surface-cutoff traps (like a lotus-petal
         overhang disconnecting a statue's chest/legs from its flat open base) while
         catching every true dome trap (chins, flute tips, hands, hanging earrings).
      3. Reverse BFS from all open-base vertices (`z >= z_max - pour_rim_band_bu`)
         propagates reachability through BOTH surface edges and volumetric float links.
      4. Every trapped cluster's apex (`peak_co`) is chosen strictly among UNREACHABLE
         vertices so vents and dimples always anchor at the true bubble dome ceiling.
    """
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    n_verts = len(bm.verts)
    n_faces = len(bm.faces)
    if n_verts == 0 or n_faces == 0:
        return {
            "safe_faces": set(),
            "viscous_faces": set(),
            "trapped_faces": set(),
            "clusters": [],
            "z_min": 0.0,
            "z_max": 0.0,
        }

    # 1. Precompute vertex heights, normals & global Z bounds
    vert_z = [v.co.z for v in bm.verts]
    z_global_min = min(vert_z)
    z_global_max = max(vert_z)
    rim_threshold = z_global_max - max(pour_rim_band_bu, 1e-5)

    # 2. Build reverse-reachability graph: rev_adj[w] holds vertices `u` that can escape to `w`
    rev_adj = [[] for _ in range(n_verts)]

    # (A) Surface-crawl uphill links along mesh edges
    for e in bm.edges:
        a = e.verts[0].index
        b = e.verts[1].index
        if a == b:
            continue
        za = vert_z[a]
        zb = vert_z[b]
        if za <= zb + z_eps_bu:
            rev_adj[b].append(a)
        if zb <= za + z_eps_bu:
            rev_adj[a].append(b)

    # (B) 3D Volumetric Liquid-Float straight-up (+Z) links through open interior resin
    bvh = BVHTree.FromBMesh(bm)
    up_dir = Vector((0.0, 0.0, 1.0))
    step_eps = max(float(ray_eps_bu), 1e-5)
    min_hit_dist = step_eps * 0.25

    for v in bm.verts:
        vi = v.index
        if vert_z[vi] >= rim_threshold:
            continue
        vn = v.normal
        # Only floor / sidewall vertices have interior liquid directly above them (+Z);
        # upward-facing ceilings (vn.z > 0.08) have solid silicone above them.
        if vn.z > 0.08:
            continue

        if vn.z < -0.05:
            origin = Vector((v.co.x, v.co.y, v.co.z + step_eps))
        else:
            # Steep vertical wall: nudge half-step inward so ray stays strictly inside liquid
            origin = v.co - (vn * (step_eps * 0.5)) + Vector((0.0, 0.0, step_eps))

        hit_loc, hit_nrm, hit_f_idx, hit_dist = bvh.ray_cast(origin, up_dir)
        if hit_loc is None or hit_dist <= min_hit_dist:
            continue
        # Hitting a face with hit_nrm.z > 0.05 proves the ray traveled INSIDE the liquid
        # and exited at a higher ceiling or the open pour base.
        if hit_nrm is not None and hit_nrm.z > 0.05 and 0 <= hit_f_idx < n_faces:
            hit_face = bm.faces[hit_f_idx]
            # Connect to highest-Z vertex of the ceiling face that the rising bubble meets
            hi_v = max(hit_face.verts, key=lambda fv: vert_z[fv.index])
            if vert_z[hi_v.index] > vert_z[vi]:
                rev_adj[hi_v.index].append(vi)

    # 3. Reverse BFS from all vertices on the open pour base (+Z_max)
    vert_reachable = [False] * n_verts
    v_queue = deque()
    for vi in range(n_verts):
        if vert_z[vi] >= rim_threshold:
            vert_reachable[vi] = True
            v_queue.append(vi)

    while v_queue:
        curr = v_queue.popleft()
        for src in rev_adj[curr]:
            if not vert_reachable[src]:
                vert_reachable[src] = True
                v_queue.append(src)

    # 4. Classify every face: Trapped (Red), Viscous Ceiling (Yellow), or Safe (Ivory)
    cos_viscous = math.cos(math.radians(viscous_slope_deg))
    trapped_faces = set()
    viscous_faces = set()
    safe_faces = set()
    face_area = [0.0] * n_faces

    for f in bm.faces:
        fi = f.index
        face_area[fi] = f.calc_area()
        v_indices = [v.index for v in f.verts]

        if any(not vert_reachable[vi] for vi in v_indices):
            trapped_faces.add(fi)
            continue

        f_max_z = max(vert_z[vi] for vi in v_indices)
        nz = f.normal.z
        if f_max_z >= rim_threshold and nz > 0.70:
            safe_faces.add(fi)
            continue

        if nz > cos_viscous:
            viscous_faces.add(fi)
        else:
            safe_faces.add(fi)

    # 5. Group trapped faces into connected air-pocket clusters
    face_neighbors = {}
    for e in bm.edges:
        lfaces = e.link_faces
        if len(lfaces) < 2:
            continue
        t_linked = [lf.index for lf in lfaces if lf.index in trapped_faces]
        tk = len(t_linked)
        if tk >= 2:
            for ia in range(tk):
                fa = t_linked[ia]
                lst_a = face_neighbors.setdefault(fa, [])
                for ib in range(ia + 1, tk):
                    fb = t_linked[ib]
                    lst_a.append(fb)
                    face_neighbors.setdefault(fb, []).append(fa)

    visited_trap = set()
    clusters = []

    for f_idx in trapped_faces:
        if f_idx in visited_trap:
            continue

        comp = []
        c_queue = deque([f_idx])
        visited_trap.add(f_idx)

        while c_queue:
            ci = c_queue.popleft()
            comp.append(ci)
            for nb in face_neighbors.get(ci, ()):
                if nb not in visited_trap:
                    visited_trap.add(nb)
                    c_queue.append(nb)

        # Anchor apex strictly at highest +Z UNREACHABLE vertex (true dome peak)
        best_vert = None
        best_z = float("-inf")
        saddle_z = float("inf")
        area_sum_bu2 = 0.0
        weighted_centroid = Vector((0.0, 0.0, 0.0))

        for ci in comp:
            f = bm.faces[ci]
            a = face_area[ci]
            area_sum_bu2 += a
            weighted_centroid += f.calc_center_median() * a
            for v in f.verts:
                vz = v.co.z
                if (not vert_reachable[v.index]) and vz > best_z:
                    best_z = vz
                    best_vert = v
                if vz < saddle_z:
                    saddle_z = vz

        if area_sum_bu2 > 1e-12:
            weighted_centroid /= area_sum_bu2

        peak_co = best_vert.co.copy() if best_vert else weighted_centroid.copy()
        peak_nrm = best_vert.normal.copy() if best_vert else Vector((0.0, 0.0, 1.0))
        if peak_nrm.length > 1e-6:
            peak_nrm.normalize()

        pocket_depth = max(best_z - saddle_z, 0.0) if best_vert else 0.0
        est_vol_bu3 = (area_sum_bu2 * pocket_depth) / 3.0

        clusters.append({
            "face_indices": comp,
            "peak_co": peak_co,
            "peak_normal": peak_nrm,
            "centroid_co": weighted_centroid,
            "area_bu2": area_sum_bu2,
            "volume_bu3": est_vol_bu3,
            "face_count": len(comp),
        })

    clusters.sort(key=lambda c: c["volume_bu3"], reverse=True)

    return {
        "safe_faces": safe_faces,
        "viscous_faces": viscous_faces,
        "trapped_faces": trapped_faces,
        "clusters": clusters,
        "z_min": z_global_min,
        "z_max": z_global_max,
    }


def check_envelope_sync(context):
    """Updates `props.envelope_desync_warning` if the Master Idol moved after silicone generation."""
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return
    props = context.scene.moldcraft_props
    target = props.target_object
    env = props.silicone_envelope_obj
    if not target or not env or env.name not in bpy.data.objects:
        props.envelope_desync_warning = False
        return
    saved_fp = env.get("mc_master_fingerprint", "")
    curr_fp = compute_matrix_fingerprint(target)
    props.envelope_desync_warning = bool(saved_fp and saved_fp != curr_fp)


def _find_dominant_flat_base_normal(bm):
    """
    Locates the idol's dominant planar pedestal base normal (at +Z_max if inverted,
    or -Z_min if still upright). Returns (normal_vec, is_at_top) or (None, True).
    """
    bmin, bmax, _, bsize = get_world_bounds_from_bmesh(bm)
    if bsize.z <= 1e-6:
        return None, True

    tot_area = sum(f.calc_area() for f in bm.faces)
    if tot_area <= 1e-12:
        return None, True

    def _dominant_in_band(is_top):
        z_cut = (bmax.z - bsize.z * 0.24) if is_top else (bmin.z + bsize.z * 0.24)
        bins = {}  # Quantized normal key -> [area_sum, weighted_normal]
        for f in bm.faces:
            fc_z = f.calc_center_median().z
            nz = f.normal.z
            if is_top:
                if fc_z < z_cut or nz < 0.65:
                    continue
            else:
                if fc_z > z_cut or nz > -0.65:
                    continue
            a = f.calc_area()
            key = (round(f.normal.x * 16.0), round(f.normal.y * 16.0), round(nz * 16.0))
            entry = bins.get(key)
            if entry is None:
                bins[key] = [a, f.normal * a]
            else:
                entry[0] += a
                entry[1] += f.normal * a

        if not bins:
            return None, 0.0
        best_area, best_vec = max(bins.values(), key=lambda x: x[0])
        if best_vec.length < 1e-6:
            return None, 0.0
        seed_n = best_vec.normalized()

        # Refine with all coplanar faces within 3.5 deg of seed_n in the band
        cos_3_5 = math.cos(math.radians(3.5))
        ref_vec = Vector((0.0, 0.0, 0.0))
        ref_area = 0.0
        for f in bm.faces:
            fc_z = f.calc_center_median().z
            if is_top and fc_z < z_cut:
                continue
            if (not is_top) and fc_z > z_cut:
                continue
            if f.normal.dot(seed_n) >= cos_3_5:
                a = f.calc_area()
                ref_vec += f.normal * a
                ref_area += a

        if ref_area < (tot_area * 0.015) or ref_vec.length < 1e-6:
            return None, 0.0
        return ref_vec.normalized(), ref_area

    top_n, top_a = _dominant_in_band(is_top=True)
    bot_n, bot_a = _dominant_in_band(is_top=False)

    if top_n is not None and top_a >= (bot_a * 0.85):
        return top_n, True
    if bot_n is not None:
        return bot_n, False
    return None, True


def _detect_tilted_base_warning(target, bm):
    """Returns True if the idol's flat base is tilted > 2.0 deg from horizontal (+Z)."""
    base_n, is_top = _find_dominant_flat_base_normal(bm)
    if base_n is not None:
        target_z = Vector((0.0, 0.0, 1.0)) if is_top else Vector((0.0, 0.0, -1.0))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, base_n.dot(target_z)))))
        return ang > 2.0

    local_z = target.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
    if local_z.length > 1e-6:
        local_z.normalize()
        ang_obj = math.degrees(math.acos(max(-1.0, min(1.0, abs(local_z.z)))))
        return ang_obj > 2.0
    return False


def apply_air_trap_heatmap_to_object(context, obj, analysis_result):
    """Writes non-destructive Red/Yellow/Ivory colors onto `MoldCraft_AirTrap` & enables VERTEX shading."""
    props = context.scene.moldcraft_props
    mesh = obj.data
    attr = get_or_create_color_attribute(mesh, ATTR_TRAP_COLOR)

    trapped = analysis_result["trapped_faces"]
    viscous = analysis_result["viscous_faces"] if props.show_viscous_warnings else set()

    col_trapped = (0.96, 0.08, 0.08, 1.0)   # Bright Red: Guaranteed Air Trap
    col_viscous = (1.00, 0.78, 0.06, 1.0)   # Amber Yellow: Shallow Viscous Ceiling
    col_safe = (0.86, 0.85, 0.82, 1.0)      # Sculpting Clay Ivory: Clean Bubble Escape

    color_data = attr.data
    for poly in mesh.polygons:
        p_idx = poly.index
        if p_idx in trapped:
            rgba = col_trapped
        elif p_idx in viscous:
            rgba = col_viscous
        else:
            rgba = col_safe
        for loop_idx in poly.loop_indices:
            color_data[loop_idx].color = rgba

    mesh.update()
    set_viewport_attribute_shading(context, enable=True)


def repaint_air_trap_heatmap_from_cache(context):
    """Instantly repaints Red/Yellow heatmap when toggling `show_viscous_warnings`."""
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return
    props = context.scene.moldcraft_props
    target = props.target_object
    cached = _RUNTIME_CACHE.get("last_trap_result")
    if not target or not cached or props.modifier_mismatch_warning:
        return
    if _RUNTIME_CACHE.get("active_object_name") != target.name:
        return
    total_cached = (
        len(cached["safe_faces"])
        + len(cached["viscous_faces"])
        + len(cached["trapped_faces"])
    )
    if len(target.data.polygons) == total_cached:
        apply_air_trap_heatmap_to_object(context, target, cached)
        refresh_all_viewports(context)


def _transform_existing_vents_with_master(context, delta_mat):
    """Keeps all existing live vents/dimples/sprues synced when flipping, leveling, or tilting the idol."""
    props = context.scene.moldcraft_props
    for v_item in props.vents:
        v_obj = bpy.data.objects.get(v_item.object_name)
        if v_obj:
            v_obj.matrix_world = delta_mat @ v_obj.matrix_world
        v_item.start_co = delta_mat @ Vector(v_item.start_co)
        v_item.end_co = delta_mat @ Vector(v_item.end_co)
    _RUNTIME_CACHE["cut_guides"].clear()


def run_full_air_trap_analysis(context):
    """
    Executes full 3D volumetric air-trap detection on `props.target_object`,
    applies strict volume filtering, populates `props.traps`, updates heatmap,
    checks base tilt & envelope sync, and refreshes 3D GPU markers.
    """
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or target.type != "MESH":
        return False

    ensure_gpu_handlers_registered()

    bm = get_evaluated_world_bmesh(context, target, triangulate=False)
    rim_band_bu = mm_to_bu(context, props.base_rim_band_mm, target)
    ray_eps_bu = max(mm_to_bu(context, 0.05, target), 1e-5)

    result = _analyze_bmesh_air_traps(
        bm=bm,
        pour_rim_band_bu=rim_band_bu,
        viscous_slope_deg=props.viscous_slope_deg,
        z_eps_bu=1e-7,
        ray_eps_bu=ray_eps_bu,
    )
    bmin, bmax, bcenter, _ = get_world_bounds_from_bmesh(bm)
    props.plinth_base_tilt_warning = _detect_tilted_base_warning(target, bm)
    bm.free()

    _RUNTIME_CACHE["last_trap_result"] = {
        "safe_faces": result["safe_faces"],
        "viscous_faces": result["viscous_faces"],
        "trapped_faces": result["trapped_faces"],
    }

    eval_face_total = (
        len(result["safe_faces"])
        + len(result["viscous_faces"])
        + len(result["trapped_faces"])
    )

    if len(target.data.polygons) == eval_face_total:
        props.modifier_mismatch_warning = False
        apply_air_trap_heatmap_to_object(context, target, result)
    else:
        props.modifier_mismatch_warning = True

    min_vol_mm3 = props.min_trap_volume_mm3
    props.traps.clear()
    _RUNTIME_CACHE["trap_markers"].clear()

    total_vol_mm3 = 0.0
    kept_idx = 0
    mm_per_bu = detect_mm_per_bu(context, target)
    mm2_scale = mm_per_bu * mm_per_bu
    vent_snap_bu = mm_to_bu(context, 3.2, target)

    for cl in result["clusters"]:
        vol_mm3 = bu3_to_mm3(context, cl["volume_bu3"], target)
        area_mm2 = cl["area_bu2"] * mm2_scale
        # Strict volume filter eliminates 0.1 mm^3 mesh noise clutter completely
        if vol_mm3 < min_vol_mm3:
            continue

        kept_idx += 1
        total_vol_mm3 += vol_mm3

        item = props.traps.add()
        item.trap_id = kept_idx
        item.name = f"Air Pocket #{kept_idx}"
        item.peak_co = cl["peak_co"]
        item.peak_normal = cl["peak_normal"]
        item.centroid_co = cl["centroid_co"]
        item.volume_mm3 = vol_mm3
        item.area_mm2 = area_mm2
        item.face_count = cl["face_count"]

        if vol_mm3 >= 30.0:
            item.severity = "CRITICAL"
        elif vol_mm3 >= 8.0:
            item.severity = "MODERATE"
        else:
            item.severity = "MINOR"

        item.is_vented = False
        for v_item in props.vents:
            if v_item.vent_kind in {"BRANCH", "DIMPLE"}:
                if (Vector(v_item.start_co) - cl["peak_co"]).length <= vent_snap_bu:
                    item.is_vented = True
                    item.vent_object_name = v_item.object_name
                    break

        _RUNTIME_CACHE["trap_markers"].append({
            "id": kept_idx,
            "pos": tuple(cl["peak_co"]),
            "normal": tuple(cl["peak_normal"]),
            "vol_mm3": vol_mm3,
            "vented": item.is_vented,
            "label": f"#{kept_idx} ({vol_mm3:.1f} mm³)" + (" [OK]" if item.is_vented else ""),
        })

    total_faces = max(1, eval_face_total)
    props.total_trap_count = kept_idx
    props.total_trap_volume_mm3 = total_vol_mm3
    props.viscous_face_pct = (len(result["viscous_faces"]) / float(total_faces)) * 100.0
    props.analysis_valid = True
    props.active_trap_index = min(props.active_trap_index, max(0, kept_idx - 1))

    arrow_len = mm_to_bu(context, 20.0, target)
    arrow_base = Vector((bcenter.x, bcenter.y, bmax.z + mm_to_bu(context, 4.0, target)))
    _RUNTIME_CACHE["pour_arrow"] = (arrow_base, arrow_base + Vector((0.0, 0.0, arrow_len)))
    _RUNTIME_CACHE["active_object_name"] = target.name

    check_envelope_sync(context)
    refresh_all_viewports(context)
    return True


# ==============================================================================
# SECTION 2.3: ORIENTATION FLIPPER, LEVEL BASE, PROXY TILT OPTIMIZER & SCANNER
# ==============================================================================

class MOLDCRAFT_OT_SelectActiveObject(Operator):
    """Assign the currently selected 3D mesh object as the Master Idol & auto-calibrate presets"""
    bl_idname = "moldcraft.select_active_object"
    bl_label = "Use Selected Mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        obj = context.active_object
        if not obj or obj.type != "MESH":
            self.report({"WARNING"}, "Please select a 3D Mesh object in the viewport first.")
            return {"CANCELLED"}
        context.scene.moldcraft_props.target_object = obj
        h_mm = get_model_height_mm(context, obj)
        self.report({"INFO"}, f"Master Idol set to '{obj.name}' ({h_mm:.0f} mm tall — presets auto-calibrated).")
        return {"FINISHED"}


class MOLDCRAFT_OT_ApplyTargetModifiers(Operator):
    """Bake active modifiers on the Master Idol so the Red/Yellow Air-Trap Heatmap displays cleanly"""
    bl_idname = "moldcraft.apply_target_modifiers"
    bl_label = "Apply Idol Modifiers & Re-Scan"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            depsgraph = context.evaluated_depsgraph_get()
            eval_obj = target.evaluated_get(depsgraph)
            baked_mesh = bpy.data.meshes.new_from_object(eval_obj)

            for mod in list(target.modifiers):
                target.modifiers.remove(mod)

            old_mesh = target.data
            target.data = baked_mesh
            if old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)

            props.modifier_mismatch_warning = False
            run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report({"INFO"}, "Modifiers applied and 3D Volumetric Air-Trap Heatmap updated.")
        return {"FINISHED"}


class MOLDCRAFT_OT_FlipUpsideDown(Operator):
    """Flip the Master Idol 180° around X so its flat base faces +Z (Inverted Pour Orientation)"""
    bl_idname = "moldcraft.flip_upside_down"
    bl_label = "Flip Base-Up (+Z)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            bm_before = get_evaluated_world_bmesh(context, target)
            _, _, pivot_before, _ = get_world_bounds_from_bmesh(bm_before)
            bm_before.free()

            rot_flip = (
                Matrix.Translation(pivot_before)
                @ Matrix.Rotation(math.pi, 4, "X")
                @ Matrix.Translation(-pivot_before)
            )
            target.matrix_world = rot_flip @ target.matrix_world
            context.view_layer.update()

            bm_after = get_evaluated_world_bmesh(context, target)
            bmin_after, _, _, _ = get_world_bounds_from_bmesh(bm_after)
            bm_after.free()

            shift_z = Matrix.Translation(Vector((0.0, 0.0, -bmin_after.z)))
            target.matrix_world = shift_z @ target.matrix_world
            _transform_existing_vents_with_master(context, shift_z @ rot_flip)

            props.tilt_x_deg = 0.0
            props.tilt_y_deg = 0.0
            context.view_layer.update()

            run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Idol flipped base-up (+Z). Real 3D traps: {props.total_trap_count} ({props.total_trap_volume_mm3:.1f} mm³).",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_LevelFlatBase(Operator):
    """Automatically detect the sculpted flat base and snap it dead-horizontal at +Z (0° tilt)"""
    bl_idname = "moldcraft.level_flat_base"
    bl_label = "Level Flat Base (+Z)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            bm = get_evaluated_world_bmesh(context, target)
            _, _, pivot, _ = get_world_bounds_from_bmesh(bm)
            base_n, _ = _find_dominant_flat_base_normal(bm)
            bm.free()

            if base_n is None:
                self.report({"WARNING"}, "Could not detect a large flat base — use Flip Base-Up or manual Tilt.")
                return {"CANCELLED"}

            # Shortest-arc quaternion aligning the flat base normal strictly to world +Z
            up_z = Vector((0.0, 0.0, 1.0))
            if base_n.dot(up_z) < -0.9999:
                rot_mat = Matrix.Rotation(math.pi, 4, "X")
            else:
                rot_mat = base_n.rotation_difference(up_z).to_matrix().to_4x4()

            rot_world = Matrix.Translation(pivot) @ rot_mat @ Matrix.Translation(-pivot)
            target.matrix_world = rot_world @ target.matrix_world
            context.view_layer.update()

            bm_after = get_evaluated_world_bmesh(context, target)
            bmin_after, _, _, _ = get_world_bounds_from_bmesh(bm_after)
            bm_after.free()

            shift_z = Matrix.Translation(Vector((0.0, 0.0, -bmin_after.z)))
            target.matrix_world = shift_z @ target.matrix_world
            _transform_existing_vents_with_master(context, shift_z @ rot_world)

            props.tilt_x_deg = 0.0
            props.tilt_y_deg = 0.0
            context.view_layer.update()

            run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Flat base leveled dead-horizontal (+Z). Real 3D traps: {props.total_trap_count} ({props.total_trap_volume_mm3:.1f} mm³).",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_ApplyManualTilt(Operator):
    """Apply the X/Y Casting Tilt angles to the Master Idol (and synced vents) and re-scan air traps"""
    bl_idname = "moldcraft.apply_manual_tilt"
    bl_label = "Apply Tilt & Re-Scan"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            bm_before = get_evaluated_world_bmesh(context, target)
            bmin_before, _, pivot_before, _ = get_world_bounds_from_bmesh(bm_before)
            bm_before.free()

            rot_mat = Euler((math.radians(props.tilt_x_deg), math.radians(props.tilt_y_deg), 0.0), "XYZ").to_matrix().to_4x4()
            rot_world = Matrix.Translation(pivot_before) @ rot_mat @ Matrix.Translation(-pivot_before)

            target.matrix_world = rot_world @ target.matrix_world
            context.view_layer.update()

            bm_after = get_evaluated_world_bmesh(context, target)
            bmin_after, _, _, _ = get_world_bounds_from_bmesh(bm_after)
            bm_after.free()

            shift_z = Matrix.Translation(Vector((0.0, 0.0, bmin_before.z - bmin_after.z)))
            target.matrix_world = shift_z @ target.matrix_world
            _transform_existing_vents_with_master(context, shift_z @ rot_world)

            props.tilt_x_deg = 0.0
            props.tilt_y_deg = 0.0
            context.view_layer.update()

            run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Tilt applied. Remaining 3D traps: {props.total_trap_count} ({props.total_trap_volume_mm3:.1f} mm³).",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_OptimizePourOrientation(Operator):
    """Fast proxy-accelerated 3D volumetric X/Y tilt search to find the lowest-bubble pour orientation"""
    bl_idname = "moldcraft.optimize_pour_orientation"
    bl_label = "Auto-Optimize Pour Tilt"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            proxy_bm = create_decimated_proxy_bmesh(context, target, target_faces=props.proxy_decimate_faces)
            bmin_base, _, pivot_center, _ = get_world_bounds_from_bmesh(proxy_bm)

            max_ang = props.auto_opt_max_tilt
            steps = props.auto_opt_grid_steps
            rim_band_bu = mm_to_bu(context, props.base_rim_band_mm, target)
            ray_eps_bu = max(mm_to_bu(context, 0.08, target), 1e-5)

            angles = [
                -max_ang + (2.0 * max_ang * i) / float(max(1, steps - 1))
                for i in range(steps)
            ]
            if 0.0 not in angles:
                angles.append(0.0)

            best_score = float("inf")
            best_rx = 0.0
            best_ry = 0.0

            for rx_deg in angles:
                for ry_deg in angles:
                    test_bm = proxy_bm.copy()
                    rot_mat = Euler((math.radians(rx_deg), math.radians(ry_deg), 0.0), "XYZ").to_matrix().to_4x4()
                    xform = Matrix.Translation(pivot_center) @ rot_mat @ Matrix.Translation(-pivot_center)
                    test_bm.transform(xform)

                    res = _analyze_bmesh_air_traps(
                        bm=test_bm,
                        pour_rim_band_bu=rim_band_bu,
                        viscous_slope_deg=props.viscous_slope_deg,
                        z_eps_bu=1e-7,
                        ray_eps_bu=ray_eps_bu,
                    )
                    test_bm.free()

                    trap_vol_mm3 = sum(
                        bu3_to_mm3(context, c["volume_bu3"], target)
                        for c in res["clusters"]
                        if bu3_to_mm3(context, c["volume_bu3"], target) >= props.min_trap_volume_mm3
                    )
                    viscous_total = len(res["viscous_faces"])
                    total_f = max(1, len(res["safe_faces"]) + viscous_total + len(res["trapped_faces"]))
                    viscous_pct = (viscous_total / float(total_f)) * 100.0
                    tilt_penalty = (abs(rx_deg) + abs(ry_deg)) * 0.25

                    score = (trap_vol_mm3 * 12.0) + (viscous_pct * 0.45) + tilt_penalty
                    if score < best_score:
                        best_score = score
                        best_rx = rx_deg
                        best_ry = ry_deg

            proxy_bm.free()

            rot_best = Euler((math.radians(best_rx), math.radians(best_ry), 0.0), "XYZ").to_matrix().to_4x4()
            rot_world = Matrix.Translation(pivot_center) @ rot_best @ Matrix.Translation(-pivot_center)
            target.matrix_world = rot_world @ target.matrix_world
            context.view_layer.update()

            bm_after = get_evaluated_world_bmesh(context, target)
            bmin_after, _, _, _ = get_world_bounds_from_bmesh(bm_after)
            bm_after.free()

            shift_z = Matrix.Translation(Vector((0.0, 0.0, bmin_base.z - bmin_after.z)))
            target.matrix_world = shift_z @ target.matrix_world
            _transform_existing_vents_with_master(context, shift_z @ rot_world)
            context.view_layer.update()

            run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Optimal tilt: X={best_rx:+.1f}°, Y={best_ry:+.1f}° | "
            f"3D Traps: {props.total_trap_count} ({props.total_trap_volume_mm3:.1f} mm³)",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_AnalyzeAirTraps(Operator):
    """Run 3D volumetric liquid-float air-bubble analysis on the Master Idol"""
    bl_idname = "moldcraft.analyze_air_traps"
    bl_label = "Scan Air-Trap Pockets"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        if not props.target_object:
            if context.active_object and context.active_object.type == "MESH":
                props.target_object = context.active_object
            else:
                self.report({"WARNING"}, "Select a Master Idol mesh first.")
                return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            ok = run_full_air_trap_analysis(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        if not ok:
            self.report({"ERROR"}, "Could not analyze target mesh.")
            return {"CANCELLED"}

        if props.modifier_mismatch_warning:
            self.report(
                {"WARNING"},
                f"Found {props.total_trap_count} pockets — click 'Apply Idol Modifiers' to display the Red/Yellow heatmap.",
            )
        else:
            self.report(
                {"INFO"},
                f"3D Scan complete: {props.total_trap_count} real air pockets ({props.total_trap_volume_mm3:.1f} mm³) | "
                f"Viscous ceilings: {props.viscous_face_pct:.1f}%.",
            )
        return {"FINISHED"}


class MOLDCRAFT_OT_FocusTrapPocket(Operator):
    """Snap the 3D Cursor to the selected air-trap pocket's highest bubble apex"""
    bl_idname = "moldcraft.focus_trap_pocket"
    bl_label = "Snap Cursor to Trap Apex"
    bl_options = {"REGISTER", "UNDO"}

    trap_index: IntProperty(default=-1)

    def execute(self, context):
        props = context.scene.moldcraft_props
        idx = self.trap_index if self.trap_index >= 0 else props.active_trap_index
        if idx < 0 or idx >= len(props.traps):
            return {"CANCELLED"}

        props.active_trap_index = idx
        trap = props.traps[idx]
        context.scene.cursor.location = Vector(trap.peak_co)
        refresh_all_viewports(context)
        self.report({"INFO"}, f"3D Cursor snapped to {trap.name} apex ({trap.volume_mm3:.1f} mm³).")
        return {"FINISHED"}


class MOLDCRAFT_OT_ClearHeatmap(Operator):
    """Restore standard material shading and clear air-trap diagnostic overlays"""
    bl_idname = "moldcraft.clear_heatmap"
    bl_label = "Clear Overlay"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        clear_runtime_overlays()
        props.analysis_valid = False
        props.modifier_mismatch_warning = False
        set_viewport_attribute_shading(context, enable=False)
        refresh_all_viewports(context)
        return {"FINISHED"}


# ==============================================================================
# === PART 2 END — APPEND PART 3 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 3 START (v1.3): 3-MODE VENTING, SEAM COLLECTOR TREE & BASE SPRUE ====
# ==============================================================================

# ==============================================================================
# SECTION 3.1: CLEAN TRIANGULATED PLANAR CAP HELPER (SHARED BY PARTS 3, 4 & 5)
# ==============================================================================

def bisect_and_cap_mesh_plane(
    context,
    obj,
    plane_co,
    plane_no,
    clear_outer=True,
    clear_inner=False,
    smooth=True,
    target_ref=None,
):
    """
    Bisects `obj` along a world-space plane `(plane_co, plane_no)`, caps any
    newly opened boundary loops, and triangulates + angle-beautifies cap faces
    so concave idol footprints never leave unstable giant N-gons.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mat_w = obj.matrix_world
    inv_w = mat_w.inverted()
    local_co = inv_w @ Vector(plane_co)
    local_no = mat_w.to_3x3().transposed() @ Vector(plane_no)
    if local_no.length > 1e-9:
        local_no.normalize()
    else:
        local_no = Vector((0.0, 0.0, 1.0))

    obj_scale = mat_w.to_scale()
    avg_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    world_eps = mm_to_bu(context, 0.005, target_ref or obj)
    local_eps = max(world_eps / max(avg_scale, 1e-6), 1e-7)

    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        dist=local_eps,
        plane_co=local_co,
        plane_no=local_no,
        use_snap_center=False,
        clear_outer=clear_outer,
        clear_inner=clear_inner,
    )

    boundary_edges = [e for e in bm.edges if e.is_boundary]
    if boundary_edges:
        fill_res = bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=0)
        new_faces = [f for f in fill_res.get("faces", []) if f.is_valid and len(f.verts) > 3]
        if new_faces:
            tri_res = bmesh.ops.triangulate(bm, faces=new_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
            tri_faces = [f for f in tri_res.get("faces", []) if f.is_valid]
            if tri_faces:
                try:
                    bmesh.ops.beautify_fill(bm, faces=tri_faces, method="ANGLE")
                except Exception:
                    pass

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=local_eps)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    set_mesh_smooth(obj.data, smooth=smooth)


# ==============================================================================
# SECTION 3.2: RADIAL SILHOUETTE PROFILER & ZERO-PIERCE VENT GEOMETRY ENGINE
# ==============================================================================

def _front_vec_from_enum(front_enum):
    """Local front-axis helper safe across module load order."""
    return {
        "-Y": Vector((0.0, -1.0, 0.0)),
        "+Y": Vector((0.0, 1.0, 0.0)),
        "+X": Vector((1.0, 0.0, 0.0)),
        "-X": Vector((-1.0, 0.0, 0.0)),
    }.get(front_enum, Vector((0.0, -1.0, 0.0))).copy()


def _sync_trap_vent_markers(context):
    """Synchronizes GPU viewport marker states (red=unvented, green=vented) with props.traps."""
    props = context.scene.moldcraft_props
    target = props.target_object
    _RUNTIME_CACHE["trap_markers"].clear()

    # Prune deleted objects from props.vents
    for i in range(len(props.vents) - 1, -1, -1):
        v_obj_name = props.vents[i].object_name
        if not v_obj_name or v_obj_name not in bpy.data.objects:
            props.vents.remove(i)

    tol_bu = mm_to_bu(context, 3.2, target)
    for trap in props.traps:
        trap.is_vented = False
        trap.vent_object_name = ""
        trap_pos = Vector(trap.peak_co)

        for v_item in props.vents:
            if v_item.vent_kind not in {"BRANCH", "DIMPLE"}:
                continue
            if v_item.trap_id == trap.trap_id or (Vector(v_item.start_co) - trap_pos).length <= tol_bu:
                trap.is_vented = True
                trap.vent_object_name = v_item.object_name
                break

        _RUNTIME_CACHE["trap_markers"].append({
            "id": trap.trap_id,
            "pos": tuple(trap.peak_co),
            "normal": tuple(trap.peak_normal),
            "vol_mm3": trap.volume_mm3,
            "vented": trap.is_vented,
            "label": f"#{trap.trap_id} ({trap.volume_mm3:.1f} mm³)" + (" [OK]" if trap.is_vented else ""),
        })

    if target:
        _RUNTIME_CACHE["active_object_name"] = target.name
    refresh_all_viewports(context)


def _compute_silhouette_profile(bm, rim_band_bu, n_ang=72, n_z=24):
    """
    Builds a 72-sector × 24-height radial silhouette map of the Master Idol plus
    strictly OUTERMOST perimeter points along the flat +Z base rim (ignoring all
    interior flat-base vertices so vents can NEVER pierce the base or petals).
    """
    bmin, bmax, bcenter, bsize = get_world_bounds_from_bmesh(bm)
    cx, cy = bcenter.x, bcenter.y
    z_min = bmin.z
    z_max = bmax.z
    z_span = max(z_max - z_min, 1e-6)
    z_rim_cut = z_max - max(rim_band_bu, 1e-5)

    two_pi = 2.0 * math.pi
    grid_r = [[0.0] * n_z for _ in range(n_ang)]
    rim_r = [0.0] * n_ang
    rim_pts = [None] * n_ang

    for v in bm.verts:
        dx = v.co.x - cx
        dy = v.co.y - cy
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx) % two_pi
        ai = int((ang / two_pi) * n_ang) % n_ang
        zi = int(((v.co.z - z_min) / z_span) * (n_z - 1))
        zi = max(0, min(n_z - 1, zi))

        if r > grid_r[ai][zi]:
            grid_r[ai][zi] = r

        if v.co.z >= z_rim_cut and r > rim_r[ai]:
            rim_r[ai] = r
            rim_pts[ai] = v.co.copy()

    # Fill any empty angular rim bins by circular interpolation
    valid_rim = [r for r in rim_r if r > 1e-6]
    fallback_r = (sum(valid_rim) / float(len(valid_rim))) if valid_rim else (max(bsize.x, bsize.y) * 0.48)
    for ai in range(n_ang):
        if rim_r[ai] <= 1e-6:
            # Find nearest populated bin
            best_r = fallback_r
            for off in range(1, n_ang // 2):
                r_p = rim_r[(ai + off) % n_ang]
                r_m = rim_r[(ai - off) % n_ang]
                if r_p > 1e-6 and r_m > 1e-6:
                    best_r = 0.5 * (r_p + r_m)
                    break
                if r_p > 1e-6:
                    best_r = r_p
                    break
                if r_m > 1e-6:
                    best_r = r_m
                    break
            ang = (two_pi * (ai + 0.5)) / float(n_ang)
            rim_r[ai] = best_r
            rim_pts[ai] = Vector((cx + math.cos(ang) * best_r, cy + math.sin(ang) * best_r, z_max))

    # Fill sparse vertical slices from adjacent slices so overhang lookup never dips to 0
    for ai in range(n_ang):
        for zi in range(n_z):
            if grid_r[ai][zi] <= 1e-6:
                lo = grid_r[ai][zi - 1] if zi > 0 else 0.0
                hi = grid_r[ai][zi + 1] if zi < (n_z - 1) else rim_r[ai]
                grid_r[ai][zi] = max(lo, hi)

    return {
        "bmin": bmin,
        "bmax": bmax,
        "bcenter": bcenter,
        "bsize": bsize,
        "n_ang": n_ang,
        "n_z": n_z,
        "grid_r": grid_r,
        "rim_r": rim_r,
        "rim_pts": rim_pts,
    }


def _query_silhouette_radius(profile, ang_rad, z_val, ang_window=1, z_window=1):
    """Returns the maximum idol radius near `(ang_rad, z_val)` across a small safety window."""
    n_ang = profile["n_ang"]
    n_z = profile["n_z"]
    z_min = profile["bmin"].z
    z_max = profile["bmax"].z
    z_span = max(z_max - z_min, 1e-6)

    two_pi = 2.0 * math.pi
    ai0 = int(((ang_rad % two_pi) / two_pi) * n_ang) % n_ang
    zi0 = int(((z_val - z_min) / z_span) * (n_z - 1))
    zi0 = max(0, min(n_z - 1, zi0))

    max_r = 0.0
    for da in range(-ang_window, ang_window + 1):
        ai = (ai0 + da) % n_ang
        if z_val >= z_max - (z_span * 0.04):
            if profile["rim_r"][ai] > max_r:
                max_r = profile["rim_r"][ai]
        for dz in range(-z_window, z_window + 1):
            zi = max(0, min(n_z - 1, zi0 + dz))
            if profile["grid_r"][ai][zi] > max_r:
                max_r = profile["grid_r"][ai][zi]
    return max_r


def _is_point_inside_mesh(bvh, point, eps=1e-4):
    """Unit-aware 3-axis odd-even ray parity test for inside-mesh collision safety."""
    step_eps = max(float(eps), 1e-5)
    inside_votes = 0
    for d in (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))):
        hits = 0
        origin = point.copy()
        for _ in range(16):
            loc, _, _, _ = bvh.ray_cast(origin, d)
            if loc is None:
                break
            hits += 1
            origin = loc + (d * step_eps)
        if (hits % 2) == 1:
            inside_votes += 1
    return inside_votes >= 2


def _get_seam_trunk_angles(props):
    """
    Returns the 1 or 2 Collector Trunk azimuth angles (radians) aligned cleanly
    with the Mother Mold parting seam / rear silicone cut slit.
    """
    if props.vent_trunk_count == "1":
        back = (-_front_vec_from_enum(props.front_axis)).normalized()
        return [math.atan2(back.y, back.x) % (2.0 * math.pi)]

    az = math.radians(props.split_azimuth_deg) % (2.0 * math.pi)
    return [az, (az + math.pi) % (2.0 * math.pi)]


def _shortest_angle_delta(a_from, a_to):
    """Signed shortest angular difference (radians) in [-pi, +pi]."""
    return ((a_to - a_from + math.pi) % (2.0 * math.pi)) - math.pi


def _pick_clear_launch_direction(bvh, start_co, start_nrm, bcenter, target_ang, clear_bu):
    """
    Tests 10 candidate outward-and-upward launch directions from the trap apex via
    raycasts so the breakaway cone exits through open air instead of grazing a fold.
    """
    out_xy = Vector((start_co.x - bcenter.x, start_co.y - bcenter.y, 0.0))
    if out_xy.length < 1e-5:
        out_xy = Vector((math.cos(target_ang), math.sin(target_ang), 0.0))
    out_xy.normalize()

    trunk_xy = Vector((math.cos(target_ang), math.sin(target_ang), 0.0))
    nrm_xy = Vector((start_nrm.x, start_nrm.y, 0.0))
    base_xy = (out_xy * 0.60 + trunk_xy * 0.25 + (nrm_xy.normalized() * 0.15 if nrm_xy.length > 0.1 else Vector((0, 0, 0)))).normalized()
    perp_xy = Vector((-base_xy.y, base_xy.x, 0.0))

    candidates = [
        (base_xy * 0.72 + Vector((0.0, 0.0, 0.69))).normalized(),
        (base_xy * 0.85 + Vector((0.0, 0.0, 0.52))).normalized(),
        (base_xy * 0.55 + Vector((0.0, 0.0, 0.83))).normalized(),
        ((base_xy + perp_xy * 0.45).normalized() * 0.75 + Vector((0.0, 0.0, 0.66))).normalized(),
        ((base_xy - perp_xy * 0.45).normalized() * 0.75 + Vector((0.0, 0.0, 0.66))).normalized(),
        (out_xy * 0.80 + Vector((0.0, 0.0, 0.60))).normalized(),
        (trunk_xy * 0.78 + Vector((0.0, 0.0, 0.62))).normalized(),
        ((base_xy + perp_xy * 0.80).normalized() * 0.75 + Vector((0.0, 0.0, 0.66))).normalized(),
        ((base_xy - perp_xy * 0.80).normalized() * 0.75 + Vector((0.0, 0.0, 0.66))).normalized(),
        (base_xy * 0.94 + Vector((0.0, 0.0, 0.34))).normalized(),
    ]

    probe_len = clear_bu * 2.8
    best_dir = candidates[0]
    best_clear = -1.0
    eps = max(clear_bu * 0.06, 1e-4)

    for idx, d in enumerate(candidates):
        hit_loc, _, _, dist = bvh.ray_cast(start_co + (d * eps), d, probe_len)
        clear_dist = probe_len if hit_loc is None else dist
        # Slight preference for earlier (better-aligned) candidates when equally clear
        score = clear_dist - (idx * eps * 0.5)
        if score > best_clear:
            best_clear = score
            best_dir = d
        if hit_loc is None and idx <= 2:
            return d

    return best_dir


def _build_collector_trunk_points(context, target, profile, bvh, trunk_ang, z_start, has_sprue):
    """
    Builds a sleek, silhouette-hugging vertical Master Collector Trunk directly
    along `trunk_ang` (the parting seam). Hugs the idol at `clearance + trunk_r`,
    expands smoothly around wide lotus petals without piercing them, and if a
    Base Pour Sprue exists, turns gently inward ABOVE `bmax.z` into the sprue wall.
    """
    props = context.scene.moldcraft_props
    bcenter = profile["bcenter"]
    bmax_z = profile["bmax"].z
    clear_bu = mm_to_bu(context, props.vent_clearance_mm, target)
    trunk_r = mm_to_bu(context, props.vent_trunk_diameter_mm * 0.5, target)
    sprue_h = mm_to_bu(context, props.vent_sprue_height_mm, target) if has_sprue else 0.0
    ray_eps = max(mm_to_bu(context, 0.02, target), 1e-5)

    z_top = (bmax_z + sprue_h + mm_to_bu(context, 1.0, target)) if has_sprue else (bmax_z + mm_to_bu(context, 1.5, target))
    z_lo = min(z_start, bmax_z - mm_to_bu(context, 6.0, target))

    n_steps = 16
    ca = math.cos(trunk_ang)
    sa = math.sin(trunk_ang)
    rad_dir = Vector((ca, sa, 0.0))

    raw_r = []
    zs = []
    for i in range(n_steps + 1):
        t = i / float(n_steps)
        zv = z_lo + ((z_top - z_lo) * t)
        zs.append(zv)
        if zv <= bmax_z + mm_to_bu(context, 0.5, target):
            r_sil = _query_silhouette_radius(profile, trunk_ang, zv, ang_window=2, z_window=1)
            raw_r.append(r_sil + clear_bu + trunk_r)
        else:
            # Above the flat base: hold rim clearance (or curve gently into sprue if enabled)
            r_rim = _query_silhouette_radius(profile, trunk_ang, bmax_z, ang_window=2, z_window=1)
            raw_r.append(r_rim + clear_bu + trunk_r)

    # Smooth outward envelope so the trunk forms a graceful arc without kinks or inward dips
    smooth_r = list(raw_r)
    for _ in range(4):
        nxt = [smooth_r[0]]
        for i in range(1, len(smooth_r) - 1):
            avg = 0.25 * smooth_r[i - 1] + 0.50 * smooth_r[i] + 0.25 * smooth_r[i + 1]
            nxt.append(max(avg, raw_r[i]))  # Never dip closer than required silhouette clearance!
        nxt.append(max(smooth_r[-1], raw_r[-1]))
        smooth_r = nxt

    pts = [
        Vector((bcenter.x + ca * r_val, bcenter.y + sa * r_val, zv))
        for zv, r_val in zip(zs, smooth_r)
    ]

    # If a Base Pour Sprue is active, smoothly guide the top 2 waypoints ABOVE bmax_z into the sprue hub
    if has_sprue and sprue_h >= mm_to_bu(context, 3.0, target):
        r_rim = _query_silhouette_radius(profile, trunk_ang, bmax_z, ang_window=1, z_window=1)
        r_sprue_target = (r_rim * 0.52) if (props.vent_sprue_style == "INSET_FUNNEL") else (r_rim * 0.90)
        z_turn = bmax_z + (sprue_h * 0.35)
        z_join = bmax_z + (sprue_h * 0.85)
        pts = [p for p in pts if p.z <= bmax_z + mm_to_bu(context, 0.4, target)]
        r_last = math.hypot(pts[-1].x - bcenter.x, pts[-1].y - bcenter.y) if pts else (r_rim + clear_bu)
        pts.append(Vector((bcenter.x + ca * r_last, bcenter.y + sa * r_last, z_turn)))
        pts.append(Vector((bcenter.x + ca * (0.5 * (r_last + r_sprue_target)), bcenter.y + sa * (0.5 * (r_last + r_sprue_target)), 0.5 * (z_turn + z_join))))
        pts.append(Vector((bcenter.x + ca * r_sprue_target, bcenter.y + sa * r_sprue_target, z_join)))

    # Final BVH safety verification on every point below bmax_z
    req_d = clear_bu + trunk_r
    for i in range(len(pts)):
        if pts[i].z > bmax_z + mm_to_bu(context, 1.0, target):
            continue
        loc, _, _, dist = bvh.find_nearest(pts[i])
        if loc is not None:
            inside = _is_point_inside_mesh(bvh, pts[i], eps=ray_eps)
            if inside or dist < req_d:
                push = (req_d + dist) if inside else (req_d - dist)
                pts[i] = pts[i] + (rad_dir * (push * 1.08))

    return pts


def _sample_polyline_at_z(pts, z_target):
    """Evaluates a strictly rising 3D polyline at height `z_target`."""
    if not pts:
        return Vector((0.0, 0.0, z_target))
    if z_target <= pts[0].z:
        return pts[0].copy()
    if z_target >= pts[-1].z:
        return pts[-1].copy()
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        if p0.z <= z_target <= p1.z:
            u = (z_target - p0.z) / max(p1.z - p0.z, 1e-8)
            return p0.lerp(p1, u)
    return pts[-1].copy()


def _compute_zero_pierce_branch_path(
    context,
    target,
    profile,
    bvh,
    start_co,
    start_normal,
    end_co,
    num_segments=14,
):
    """
    Computes a sleek, zero-pierce, strictly monotonic rising breakaway branch
    from a red air-trap apex (`start_co`) to `end_co` (either a Collector Trunk
    junction or an outer-rim exit point).

    Uses cylindrical silhouette-wrapping around `(bcenter.x, bcenter.y)` so the
    branch sweeps cleanly outside overhanging petals & body folds without ever
    stabbing through the idol or flat base.
    """
    props = context.scene.moldcraft_props
    bcenter = profile["bcenter"]
    bmax_z = profile["bmax"].z
    pen_bu = mm_to_bu(context, props.vent_penetration_mm, target)
    clear_bu = mm_to_bu(context, props.vent_clearance_mm, target)
    tip_r = mm_to_bu(context, props.vent_tip_diameter_mm * 0.5, target)
    branch_r = mm_to_bu(context, props.vent_shaft_diameter_mm * 0.5, target)
    ray_eps = max(mm_to_bu(context, 0.02, target), 1e-5)

    end_co = end_co.copy()
    nrm = start_normal.normalized() if start_normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))

    ang_start = math.atan2(start_co.y - bcenter.y, start_co.x - bcenter.x)
    ang_end = math.atan2(end_co.y - bcenter.y, end_co.x - bcenter.x)
    d_ang = _shortest_angle_delta(ang_start, ang_end)

    # 1. Pick unobstructed breakaway launch direction from trap apex
    launch_dir = _pick_clear_launch_direction(bvh, start_co, nrm, bcenter, ang_end, clear_bu)
    p_embed = start_co - (nrm * pen_bu)
    p_neck = start_co + (launch_dir * max(tip_r * 1.15, mm_to_bu(context, 0.5, target)))

    # Smooth 3.5–5.5 mm tapered breakaway shoulder clearing local detail
    taper_len = max(clear_bu * 1.15, branch_r * 2.5, mm_to_bu(context, 3.0, target))
    p_shoulder = start_co + (launch_dir * taper_len)
    if p_shoulder.z <= p_neck.z + mm_to_bu(context, 0.8, target):
        p_shoulder.z = p_neck.z + mm_to_bu(context, 1.4, target)

    # Guarantee exit sits strictly above shoulder
    min_end_z = p_shoulder.z + mm_to_bu(context, 2.2, target)
    if end_co.z < min_end_z:
        end_co.z = min_end_z

    # 2. Build silhouette-hugging cylindrical sweep from p_shoulder -> end_co
    ang_sh = math.atan2(p_shoulder.y - bcenter.y, p_shoulder.x - bcenter.x)
    r_sh = math.hypot(p_shoulder.x - bcenter.x, p_shoulder.y - bcenter.y)
    r_end = math.hypot(end_co.x - bcenter.x, end_co.y - bcenter.y)
    d_ang_sh = _shortest_angle_delta(ang_sh, ang_end)

    req_clear = clear_bu + branch_r
    body_pts = []
    for i in range(num_segments + 1):
        t = i / float(num_segments)
        # Smooth cubic ease for angle so branch exits radially before curving toward trunk
        t_ang = (t * t) * (3.0 - 2.0 * t)
        ang_i = ang_sh + (d_ang_sh * t_ang)
        z_i = p_shoulder.z + ((end_co.z - p_shoulder.z) * t)
        r_lerp = r_sh + ((r_end - r_sh) * t)

        if 0 < i < num_segments and z_i <= bmax_z + mm_to_bu(context, 0.5, target):
            r_sil = _query_silhouette_radius(profile, ang_i, z_i, ang_window=1, z_window=1)
            r_i = max(r_lerp, r_sil + req_clear)
        else:
            r_i = r_lerp

        body_pts.append(Vector((
            bcenter.x + math.cos(ang_i) * r_i,
            bcenter.y + math.sin(ang_i) * r_i,
            z_i,
        )))

    body_pts[0] = p_shoulder.copy()
    body_pts[-1] = end_co.copy()

    # 3. Iterative BVH clearance + strict monotonic Z polish
    z_start = body_pts[0].z
    z_end = body_pts[-1].z
    n_body = len(body_pts)
    min_step_z = min(mm_to_bu(context, 0.12, target), (z_end - z_start) / float(max(2, n_body * 2)))

    for _it in range(8):
        for i in range(1, n_body - 1):
            pt = body_pts[i]
            if pt.z > bmax_z + mm_to_bu(context, 1.0, target):
                continue
            loc, face_n, _, dist = bvh.find_nearest(pt)
            if loc is None:
                continue
            inside = _is_point_inside_mesh(bvh, pt, eps=ray_eps)
            if inside or dist < req_clear:
                out_xy = Vector((pt.x - bcenter.x, pt.y - bcenter.y, 0.0))
                if out_xy.length < 1e-6:
                    out_xy = Vector((face_n.x, face_n.y, 0.0)) if face_n else Vector((1.0, 0.0, 0.0))
                out_xy.normalize()
                push = (req_clear + dist) if inside else (req_clear - dist)
                body_pts[i] = pt + (out_xy * (push * 1.06))

        # Smooth XY gently while keeping Z strictly monotonic in [z_start, z_end]
        smoothed = [body_pts[0].copy()]
        for i in range(1, n_body - 1):
            avg = (body_pts[i - 1] + (body_pts[i] * 2.0) + body_pts[i + 1]) * 0.25
            lo_z = smoothed[-1].z + min_step_z
            hi_z = z_end - (min_step_z * float(n_body - 1 - i))
            avg.z = lo_z if hi_z < lo_z else max(lo_z, min(hi_z, avg.z))
            # Never pull smoothed point back inside silhouette
            loc, _, _, dist = bvh.find_nearest(avg)
            if loc is not None and dist < req_clear * 0.92:
                avg.x, avg.y = body_pts[i].x, body_pts[i].y
            smoothed.append(avg)
        smoothed.append(body_pts[-1].copy())
        body_pts = smoothed

    full_pts = [p_embed, p_neck] + body_pts

    min_slope = 90.0
    is_valid = True
    for i in range(1, len(full_pts) - 1):
        dz = full_pts[i + 1].z - full_pts[i].z
        dxy = math.hypot(full_pts[i + 1].x - full_pts[i].x, full_pts[i + 1].y - full_pts[i].y)
        ang = math.degrees(math.atan2(dz, max(dxy, 1e-9)))
        if dz <= 0.0:
            is_valid = False
        if ang < min_slope:
            min_slope = ang

    if min_slope < (props.vent_min_climb_deg * 0.65):
        is_valid = False

    return full_pts, min_slope, is_valid


def _apply_vent_curve_radii(curve_data, kind, tip_r, shaft_r, trunk_r, exit_r, bevel_res):
    """Applies clean normalized radii (`bevel_depth = main_r`) for intuitive Alt+S Edit Mode tweaks."""
    curve_data.bevel_resolution = bevel_res
    curve_data.use_fill_caps = True

    if kind == "TRUNK":
        base_r = max(trunk_r, 1e-6)
        exit_scale = exit_r / base_r
        curve_data.bevel_depth = base_r
        for spline in curve_data.splines:
            pts = spline.points if spline.type in {"NURBS", "POLY"} else spline.bezier_points
            n = len(pts)
            for i, p in enumerate(pts):
                if i == 0:
                    p.radius = 0.72  # Neat tapered bottom start of trunk
                elif i == n - 1:
                    p.radius = exit_scale
                elif i == n - 2:
                    p.radius = 0.5 * (1.0 + exit_scale)
                else:
                    p.radius = 1.0
    else:
        base_r = max(shaft_r, 1e-6)
        tip_scale = tip_r / base_r
        curve_data.bevel_depth = base_r
        for spline in curve_data.splines:
            pts = spline.points if spline.type in {"NURBS", "POLY"} else spline.bezier_points
            n = len(pts)
            for i, p in enumerate(pts):
                if i == 0:
                    p.radius = tip_scale * 1.15
                elif i == 1:
                    p.radius = tip_scale
                elif i == 2:
                    p.radius = (tip_scale + 1.0) * 0.55
                elif i == n - 1:
                    p.radius = 1.05
                else:
                    p.radius = 1.0


def _create_vent_curve_obj(context, target, points, kind="BRANCH", trap_id=-1, label=None):
    """Creates a live editable NURBS curve vent (BRANCH or TRUNK) and registers it in `props.vents`."""
    props = context.scene.moldcraft_props
    cols = get_project_collections(target)

    tip_r = mm_to_bu(context, props.vent_tip_diameter_mm * 0.5, target)
    shaft_r = mm_to_bu(context, props.vent_shaft_diameter_mm * 0.5, target)
    trunk_r = mm_to_bu(context, props.vent_trunk_diameter_mm * 0.5, target)
    exit_r = mm_to_bu(context, props.vent_exit_flare_mm * 0.5, target)

    idx = len(props.vents) + 1
    obj_name = label or f"{target.name}_{kind.title()}_{idx:02d}"

    curve_data = bpy.data.curves.new(name=obj_name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 14

    spline = curve_data.splines.new(type="NURBS")
    spline.points.add(len(points) - 1)
    for i, co in enumerate(points):
        spline.points[i].co = (co.x, co.y, co.z, 1.0)

    spline.use_endpoint_u = True
    spline.order_u = min(4, len(points))
    _apply_vent_curve_radii(curve_data, kind, tip_r, shaft_r, trunk_r, exit_r, props.vent_bevel_resolution)

    vent_obj = bpy.data.objects.new(obj_name, curve_data)
    cols["vents"].objects.link(vent_obj)
    if kind == "TRUNK":
        assign_preview_material(vent_obj, "MoldCraft_Trunk_Mat", (0.08, 0.58, 0.92, 1.0), roughness=0.32)
    else:
        assign_preview_material(vent_obj, "MoldCraft_AirVent_Mat", (0.10, 0.84, 0.88, 1.0), roughness=0.35)

    min_slope = 90.0
    for i in range(1, len(points) - 1):
        dz = points[i + 1].z - points[i].z
        dxy = math.hypot(points[i + 1].x - points[i].x, points[i + 1].y - points[i].y)
        ang = math.degrees(math.atan2(dz, max(dxy, 1e-9)))
        if ang < min_slope:
            min_slope = ang

    v_item = props.vents.add()
    v_item.name = obj_name
    v_item.object_name = vent_obj.name
    v_item.vent_kind = kind
    v_item.trap_id = trap_id
    v_item.start_co = points[1] if len(points) > 1 else points[0]
    v_item.end_co = points[-1]
    v_item.tip_radius_mm = props.vent_tip_diameter_mm * 0.5
    v_item.shaft_radius_mm = (props.vent_trunk_diameter_mm if kind == "TRUNK" else props.vent_shaft_diameter_mm) * 0.5
    v_item.min_slope_deg = min_slope
    v_item.is_valid_monotonic = (min_slope >= props.vent_min_climb_deg * 0.65 and min_slope > 5.0)
    props.active_vent_index = len(props.vents) - 1

    _sync_trap_vent_markers(context)
    return vent_obj


def _create_apex_dimple_obj(context, target, trap_co, trap_nrm, trap_id):
    """
    Creates a tiny 0.8 mm smooth locator dot at a trap apex for Cut-After-Demold mode.
    Zero overhangs, zero trapped 15A silicone, and gives an unmistakable reference dot
    inside the cured silicone cavity for fast post-demold slicing/punching.
    """
    props = context.scene.moldcraft_props
    cols = get_project_collections(target)
    r_bu = mm_to_bu(context, props.vent_dimple_dia_mm * 0.5, target)
    nrm = trap_nrm.normalized() if trap_nrm.length > 1e-6 else Vector((0.0, 0.0, 1.0))

    bm = bmesh.new()
    center = trap_co + (nrm * (r_bu * 0.25))
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r_bu, matrix=Matrix.Translation(center))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    name = f"{target.name}_Dimple_T{trap_id:02d}"
    obj = create_mesh_object_from_bmesh(name, bm, cols["vents"], smooth=True)
    bm.free()
    assign_preview_material(obj, "MoldCraft_Dimple_Mat", (0.98, 0.28, 0.78, 1.0), roughness=0.35)

    v_item = props.vents.add()
    v_item.name = name
    v_item.object_name = obj.name
    v_item.vent_kind = "DIMPLE"
    v_item.trap_id = trap_id
    v_item.start_co = trap_co
    v_item.end_co = trap_co
    v_item.tip_radius_mm = props.vent_dimple_dia_mm * 0.5
    v_item.shaft_radius_mm = props.vent_dimple_dia_mm * 0.5
    v_item.min_slope_deg = 90.0
    v_item.is_valid_monotonic = True
    return obj


def _build_base_pour_sprue_object(context, target, profile):
    """
    Creates a low-waste Base Pour Sprue Hub extruded upward from the flat +Z base:
      - INSET_FUNNEL: Compact elliptical tapered funnel (~58% of base width) —
        provides resin head pressure while minimizing grinding waste.
      - RIM_COLLAR: Slim conformal perimeter hub hugging the outer base contour —
        lets seam-aligned collector trunks join cleanly above the idol's bottom.
    """
    props = context.scene.moldcraft_props
    cols = get_project_collections(target)

    # Remove any previous sprue
    for i in range(len(props.vents) - 1, -1, -1):
        if props.vents[i].vent_kind == "SPRUE":
            old = bpy.data.objects.get(props.vents[i].object_name)
            if old:
                remove_object_safely(old)
            props.vents.remove(i)

    bcenter = profile["bcenter"]
    bmax_z = profile["bmax"].z
    sprue_h = mm_to_bu(context, props.vent_sprue_height_mm, target)
    embed_z = mm_to_bu(context, 0.8, target)
    z0 = bmax_z - embed_z
    z1 = bmax_z + sprue_h

    n_ang = profile["n_ang"]
    rim_r = profile["rim_r"]
    two_pi = 2.0 * math.pi

    bm = bmesh.new()
    v_bot_c = bm.verts.new(Vector((bcenter.x, bcenter.y, z0)))
    v_top_c = bm.verts.new(Vector((bcenter.x, bcenter.y, z1)))

    ring_bot = []
    ring_top = []
    min_r = mm_to_bu(context, 4.0, target)

    if props.vent_sprue_style == "INSET_FUNNEL":
        scale_bot = 0.56
        scale_top = 0.72
    else:
        scale_bot = 0.94
        scale_top = 0.98

    # Smooth rim radii so the sprue walls are crisp and sleek
    sm_r = [
        0.25 * rim_r[(i - 1) % n_ang] + 0.50 * rim_r[i] + 0.25 * rim_r[(i + 1) % n_ang]
        for i in range(n_ang)
    ]

    for i in range(n_ang):
        ang = (two_pi * (i + 0.5)) / float(n_ang)
        ca, sa = math.cos(ang), math.sin(ang)
        rb = max(min_r, sm_r[i] * scale_bot)
        rt = max(min_r, sm_r[i] * scale_top)
        ring_bot.append(bm.verts.new(Vector((bcenter.x + ca * rb, bcenter.y + sa * rb, z0))))
        ring_top.append(bm.verts.new(Vector((bcenter.x + ca * rt, bcenter.y + sa * rt, z1))))

    for i in range(n_ang):
        nxt = (i + 1) % n_ang
        bm.faces.new((v_bot_c, ring_bot[nxt], ring_bot[i]))
        bm.faces.new((v_top_c, ring_top[i], ring_top[nxt]))
        bm.faces.new((ring_bot[i], ring_bot[nxt], ring_top[nxt], ring_top[i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    name = f"{target.name}_Base_Pour_Sprue"
    obj = create_mesh_object_from_bmesh(name, bm, cols["vents"], smooth=False)
    bm.free()
    assign_preview_material(obj, "MoldCraft_BaseSprue_Mat", (0.16, 0.74, 0.56, 1.0), roughness=0.38)

    v_item = props.vents.add()
    v_item.name = name
    v_item.object_name = obj.name
    v_item.vent_kind = "SPRUE"
    v_item.trap_id = -1
    v_item.start_co = Vector((bcenter.x, bcenter.y, bmax_z))
    v_item.end_co = Vector((bcenter.x, bcenter.y, z1))
    v_item.is_valid_monotonic = True
    return obj


def _rebuild_cut_after_demold_guides(context, target, profile, traps_list):
    """Populates 3D magenta Cut-After-Demold guide lines from each trap apex to the nearest rim/seam."""
    props = context.scene.moldcraft_props
    bcenter = profile["bcenter"]
    bmax_z = profile["bmax"].z
    clear_bu = mm_to_bu(context, props.vent_clearance_mm + 1.5, target)

    lines = []
    for trap in traps_list:
        p_apex = Vector(trap.peak_co)
        ang = math.atan2(p_apex.y - bcenter.y, p_apex.x - bcenter.x)
        r_out = max(
            math.hypot(p_apex.x - bcenter.x, p_apex.y - bcenter.y) + clear_bu,
            _query_silhouette_radius(profile, ang, p_apex.z, ang_window=1, z_window=1) + clear_bu,
        )
        r_rim = _query_silhouette_radius(profile, ang, bmax_z, ang_window=1, z_window=1) + clear_bu

        p_mid = Vector((bcenter.x + math.cos(ang) * r_out, bcenter.y + math.sin(ang) * r_out, min(bmax_z, p_apex.z + clear_bu)))
        p_top = Vector((bcenter.x + math.cos(ang) * max(r_out, r_rim), bcenter.y + math.sin(ang) * max(r_out, r_rim), bmax_z + mm_to_bu(context, 2.0, target)))

        lines.extend([p_apex, p_mid, p_mid, p_top])

    _RUNTIME_CACHE["cut_guides"] = lines
    _RUNTIME_CACHE["active_object_name"] = target.name
    ensure_gpu_handlers_registered()
    refresh_all_viewports(context)


# ==============================================================================
# SECTION 3.3: VENTING OPERATORS (CALIBRATE, 3-MODE AUTO, PICKER, SPRUE & FUSE)
# ==============================================================================

class MOLDCRAFT_OT_AutoCalibrateVents(Operator):
    """Auto-calibrate vent tip, branch, collector trunk & noise filter to your imported idol's exact size"""
    bl_idname = "moldcraft.auto_calibrate_vents"
    bl_label = "Auto-Calibrate to Model"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        if not props.target_object:
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        apply_vent_auto_calibration(context, props)
        # Immediately update existing curves too
        bpy.ops.moldcraft.update_vent_dimensions()
        h_mm = get_model_height_mm(context, props.target_object)
        self.report(
            {"INFO"},
            f"Calibrated for {h_mm:.0f}mm idol ({props.vent_mix_preset}): "
            f"Tip {props.vent_tip_diameter_mm:.2f}mm | Branch {props.vent_shaft_diameter_mm:.2f}mm | "
            f"Trunk {props.vent_trunk_diameter_mm:.2f}mm.",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_GenerateVentsByStrategy(Operator):
    """Build vents using active Strategy: Cut-After-Demold (Zero Pipes), Seam-Aligned Tree, or Hybrid"""
    bl_idname = "moldcraft.generate_vents_by_strategy"
    bl_label = "Generate Vents (Active Mode)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        created_count = 0
        try:
            if not props.analysis_valid:
                run_full_air_trap_analysis(context)

            major_traps = [t for t in props.traps if t.volume_mm3 >= props.vent_auto_threshold_mm3]
            if not major_traps and len(props.traps) > 0:
                major_traps = list(props.traps)

            if not major_traps:
                self.report({"INFO"}, "Zero major air pockets detected — no vents needed!")
                return {"FINISHED"}

            bm = get_evaluated_world_bmesh(context, target, triangulate=True)
            profile = _compute_silhouette_profile(bm, mm_to_bu(context, props.base_rim_band_mm, target))
            bvh = BVHTree.FromBMesh(bm)
            bm.free()

            mode = props.vent_strategy_mode

            # MODE 1: CUT-AFTER-DEMOLD (Zero pipes, optional 0.8mm dimples + 3D cut guides)
            if mode == "CUT_AFTER_DEMOLD":
                cols = get_project_collections(target)
                clear_collection_objects(cols["vents"])
                props.vents.clear()

                if props.vent_add_base_sprue:
                    _build_base_pour_sprue_object(context, target, profile)

                if props.vent_add_dimples:
                    for trap in major_traps:
                        _create_apex_dimple_obj(context, target, Vector(trap.peak_co), Vector(trap.peak_normal), trap.trap_id)
                        created_count += 1

                _rebuild_cut_after_demold_guides(context, target, profile, major_traps)
                _sync_trap_vent_markers(context)
                msg = (
                    f"Cut-After-Demold ready: {len(major_traps)} 3D magenta slice guides"
                    + (f" + {created_count} apex dimples (0% extra silicone)." if props.vent_add_dimples else " (zero pipes).")
                )
                self.report({"INFO"}, msg)
                return {"FINISHED"}

            # MODE 3: HYBRID (Keep existing custom branches, mark remaining major pockets with dimples + guides)
            if mode == "HYBRID":
                unvented = [t for t in major_traps if not t.is_vented]
                if props.vent_add_base_sprue and not any(v.vent_kind == "SPRUE" for v in props.vents):
                    _build_base_pour_sprue_object(context, target, profile)

                if props.vent_add_dimples:
                    for trap in unvented:
                        _create_apex_dimple_obj(context, target, Vector(trap.peak_co), Vector(trap.peak_normal), trap.trap_id)
                        created_count += 1
                _rebuild_cut_after_demold_guides(context, target, profile, unvented)
                _sync_trap_vent_markers(context)
                self.report(
                    {"INFO"},
                    f"Hybrid Mode: {created_count} outer traps dimple-marked + guided (existing printed branches preserved).",
                )
                return {"FINISHED"}

            # MODE 2: SEAM-ALIGNED COMPACT COLLECTOR TREE
            cols = get_project_collections(target)
            clear_collection_objects(cols["vents"])
            props.vents.clear()
            _RUNTIME_CACHE["cut_guides"].clear()

            has_sprue = props.vent_add_base_sprue
            if has_sprue:
                _build_base_pour_sprue_object(context, target, profile)

            trunk_angles = _get_seam_trunk_angles(props)
            bcenter = profile["bcenter"]
            bmax_z = profile["bmax"].z
            tan_min = math.tan(math.radians(props.vent_min_climb_deg))

            # Assign each major trap to the closest seam trunk angularly
            groups = {ti: [] for ti in range(len(trunk_angles))}
            for trap in major_traps:
                p = Vector(trap.peak_co)
                ang_p = math.atan2(p.y - bcenter.y, p.x - bcenter.x)
                best_ti = min(range(len(trunk_angles)), key=lambda ti: abs(_shortest_angle_delta(ang_p, trunk_angles[ti])))
                groups[best_ti].append(trap)

            trunk_count_built = 0
            for ti, t_list in groups.items():
                if not t_list:
                    continue
                t_ang = trunk_angles[ti]
                min_trap_z = min(t.peak_co[2] for t in t_list)
                z_trunk_start = min_trap_z + mm_to_bu(context, 4.0, target)

                trunk_pts = _build_collector_trunk_points(
                    context, target, profile, bvh, t_ang, z_trunk_start, has_sprue=has_sprue
                )
                _create_vent_curve_obj(
                    context, target, trunk_pts, kind="TRUNK", trap_id=-1,
                    label=f"{target.name}_Collector_Trunk_{ti + 1:02d}",
                )
                trunk_count_built += 1

                # Route each trap's slim breakaway branch cleanly upward into this collector trunk
                for trap in t_list:
                    start_co = Vector(trap.peak_co)
                    start_nrm = Vector(trap.peak_normal)

                    # Estimate horizontal arc distance from trap to trunk to pick a natural rising junction Z
                    p_same_z = _sample_polyline_at_z(trunk_pts, start_co.z)
                    dxy = math.hypot(p_same_z.x - start_co.x, p_same_z.y - start_co.y)
                    z_rise = max(mm_to_bu(context, 6.0, target), dxy * tan_min * 0.72)
                    z_join_cap = trunk_pts[-1].z - mm_to_bu(context, 2.5, target)
                    z_join = min(z_join_cap, max(trunk_pts[0].z + mm_to_bu(context, 1.5, target), start_co.z + z_rise))
                    end_co = _sample_polyline_at_z(trunk_pts, z_join)

                    pts, _, _ = _compute_zero_pierce_branch_path(
                        context, target, profile, bvh, start_co, start_nrm, end_co
                    )
                    _create_vent_curve_obj(
                        context, target, pts, kind="BRANCH", trap_id=trap.trap_id,
                        label=f"{target.name}_Branch_T{trap.trap_id:02d}",
                    )
                    created_count += 1

            _sync_trap_vent_markers(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Built Seam-Aligned Tree: {trunk_count_built} Collector Trunk(s) + {created_count} zero-pierce breakaway branch(es).",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_AddVentForActiveTrap(Operator):
    """Add a single zero-pierce breakaway vent branch for the currently selected air pocket"""
    bl_idname = "moldcraft.add_vent_for_active_trap"
    bl_label = "Vent Selected Pocket"
    bl_options = {"REGISTER", "UNDO"}

    trap_index: IntProperty(default=-1)

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        idx = self.trap_index if self.trap_index >= 0 else props.active_trap_index
        if idx < 0 or idx >= len(props.traps):
            self.report({"WARNING"}, "Run Air-Trap Scan and select a pocket first.")
            return {"CANCELLED"}

        trap = props.traps[idx]
        bm = get_evaluated_world_bmesh(context, target, triangulate=True)
        profile = _compute_silhouette_profile(bm, mm_to_bu(context, props.base_rim_band_mm, target))
        bvh = BVHTree.FromBMesh(bm)
        bm.free()

        start_co = Vector(trap.peak_co)
        start_nrm = Vector(trap.peak_normal)
        bcenter = profile["bcenter"]
        bmax_z = profile["bmax"].z
        clear_bu = mm_to_bu(context, props.vent_clearance_mm, target)
        branch_r = mm_to_bu(context, props.vent_shaft_diameter_mm * 0.5, target)

        # Exit strictly OUTSIDE the outermost rim perimeter radially outward from this pocket
        ang = math.atan2(start_co.y - bcenter.y, start_co.x - bcenter.x)
        r_rim = _query_silhouette_radius(profile, ang, bmax_z, ang_window=1, z_window=1)
        r_exit = r_rim + clear_bu + branch_r
        end_co = Vector((
            bcenter.x + math.cos(ang) * r_exit,
            bcenter.y + math.sin(ang) * r_exit,
            bmax_z + mm_to_bu(context, 1.5, target),
        ))

        pts, min_slope, valid = _compute_zero_pierce_branch_path(
            context, target, profile, bvh, start_co, start_nrm, end_co
        )
        vent_obj = _create_vent_curve_obj(
            context, target, pts, kind="BRANCH", trap_id=trap.trap_id,
            label=f"{target.name}_Branch_T{trap.trap_id:02d}",
        )
        status = "Monotonic OK" if valid else f"Shallow ({min_slope:.1f}°)"
        self.report({"INFO"}, f"Created zero-pierce {vent_obj.name} ({status}).")
        return {"FINISHED"}


class MOLDCRAFT_OT_BuildBasePourSprue(Operator):
    """Build or refresh the compact Base Pour Sprue Hub on the flat +Z casting base"""
    bl_idname = "moldcraft.build_base_pour_sprue"
    bl_label = "Build Base Pour Sprue"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        bm = get_evaluated_world_bmesh(context, target, triangulate=True)
        profile = _compute_silhouette_profile(bm, mm_to_bu(context, props.base_rim_band_mm, target))
        bm.free()

        sprue_obj = _build_base_pour_sprue_object(context, target, profile)
        props.vent_add_base_sprue = True
        self.report({"INFO"}, f"Created compact Base Pour Sprue '{sprue_obj.name}' ({props.vent_sprue_height_mm:.1f}mm tall).")
        return {"FINISHED"}


class MOLDCRAFT_OT_InteractiveVentPicker(Operator):
    """2-Click Custom Vent: Click Start (Trap Spot) -> Click End on Outer Rim / Pour Plane (or ENTER)"""
    bl_idname = "moldcraft.interactive_vent_picker"
    bl_label = "2-Click Route Custom Branch"
    bl_options = {"REGISTER", "UNDO"}

    def _is_inside_viewport(self, context, event):
        region = context.region
        if not region:
            return False
        return (0 <= event.mouse_region_x <= region.width) and (0 <= event.mouse_region_y <= region.height)

    def _raycast_target(self, context, event):
        region = context.region
        rv3d = context.region_data
        coord = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = region_2d_to_vector_3d(region, rv3d, coord)
        loc, nrm, _, _ = self._bvh.ray_cast(ray_origin, ray_dir)
        return loc, nrm, ray_origin, ray_dir

    def _intersect_pour_plane(self, context, ray_origin, ray_dir, target):
        z_plane = self._profile["bmax"].z + mm_to_bu(context, 1.5, target)
        if abs(ray_dir.z) <= 1e-6:
            return None
        t = (z_plane - ray_origin.z) / ray_dir.z
        if t <= 0.0:
            return None
        pt = ray_origin + (ray_dir * t)
        bcenter = self._profile["bcenter"]
        bsize = self._profile["bsize"]
        max_rad = (max(bsize.x, bsize.y) * 1.35) + mm_to_bu(context, 32.0, target)
        if math.hypot(pt.x - bcenter.x, pt.y - bcenter.y) > max_rad:
            return None
        return pt

    def invoke(self, context, event):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol mesh first.")
            return {"CANCELLED"}
        if not context.area or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run this tool from the 3D Viewport sidebar.")
            return {"CANCELLED"}

        ensure_gpu_handlers_registered()
        bm = get_evaluated_world_bmesh(context, target, triangulate=True)
        self._profile = _compute_silhouette_profile(bm, mm_to_bu(context, props.base_rim_band_mm, target))
        self._bvh = BVHTree.FromBMesh(bm)
        bm.free()

        self._step = 1
        self._start_co = None
        self._start_nrm = None
        self._matched_trap_id = -1
        _RUNTIME_CACHE["rubber_band_line"] = None
        _RUNTIME_CACHE["active_object_name"] = target.name

        context.area.header_text_set(
            "MoldCraft Vent Router [1/2]: LEFT-CLICK a RED air-trap spot on the idol | ESC/RIGHT-CLICK to cancel"
        )
        if context.window:
            context.window.cursor_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _cleanup(self, context):
        _RUNTIME_CACHE["rubber_band_line"] = None
        if context.area:
            context.area.header_text_set(None)
        if context.window:
            context.window.cursor_set("DEFAULT")
        refresh_all_viewports(context)

    def _push_exit_outside_rim(self, context, target, pt):
        """Guarantees Step 2 exits sit strictly OUTSIDE the flat base perimeter (zero base piercing)."""
        props = context.scene.moldcraft_props
        bcenter = self._profile["bcenter"]
        bmax_z = self._profile["bmax"].z
        clear_bu = mm_to_bu(context, props.vent_clearance_mm, target)
        branch_r = mm_to_bu(context, props.vent_shaft_diameter_mm * 0.5, target)

        ang = math.atan2(pt.y - bcenter.y, pt.x - bcenter.x)
        r_click = math.hypot(pt.x - bcenter.x, pt.y - bcenter.y)
        r_min = _query_silhouette_radius(self._profile, ang, bmax_z, ang_window=1, z_window=1) + clear_bu + branch_r
        r_final = max(r_click, r_min)
        return Vector((
            bcenter.x + math.cos(ang) * r_final,
            bcenter.y + math.sin(ang) * r_final,
            bmax_z + mm_to_bu(context, 1.5, target),
        ))

    def modal(self, context, event):
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.name not in bpy.data.objects:
            self._cleanup(context)
            return {"CANCELLED"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        if event.type in {"RIGHTMOUSE", "ESC"}:
            self._cleanup(context)
            return {"CANCELLED"}

        if self._step == 2 and event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS":
            end_co = self._push_exit_outside_rim(context, target, self._start_co)
            pts, min_slope, _ = _compute_zero_pierce_branch_path(
                context, target, self._profile, self._bvh, self._start_co, self._start_nrm, end_co
            )
            vent_obj = _create_vent_curve_obj(context, target, pts, kind="BRANCH", trap_id=self._matched_trap_id)
            self._cleanup(context)
            self.report({"INFO"}, f"Auto-routed zero-pierce {vent_obj.name} (min climb {min_slope:.1f}°).")
            return {"FINISHED"}

        if not self._is_inside_viewport(context, event):
            return {"PASS_THROUGH"}

        if self._step == 2 and event.type == "MOUSEMOVE":
            hit_loc, _, ray_origin, ray_dir = self._raycast_target(context, event)
            plane_pt = self._intersect_pour_plane(context, ray_origin, ray_dir, target)
            if plane_pt is not None:
                hover_pt = self._push_exit_outside_rim(context, target, plane_pt)
            elif hit_loc is not None:
                hover_pt = self._push_exit_outside_rim(context, target, hit_loc)
            else:
                hover_pt = self._start_co + Vector((0.0, 0.0, mm_to_bu(context, 15.0, target)))
            _RUNTIME_CACHE["rubber_band_line"] = (self._start_co.copy(), hover_pt)
            refresh_all_viewports(context)
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            hit_loc, hit_nrm, ray_origin, ray_dir = self._raycast_target(context, event)

            if self._step == 1:
                if hit_loc is None:
                    self.report({"WARNING"}, "Step 1: Click directly on a red air-trap spot on the Master Idol.")
                    return {"RUNNING_MODAL"}

                snap_bu = mm_to_bu(context, 4.0, target)
                self._start_co = hit_loc.copy()
                self._start_nrm = hit_nrm.copy() if hit_nrm else Vector((0.0, 0.0, 1.0))
                self._matched_trap_id = -1

                for trap in props.traps:
                    if (Vector(trap.peak_co) - hit_loc).length <= snap_bu:
                        self._start_co = Vector(trap.peak_co)
                        self._start_nrm = Vector(trap.peak_normal)
                        self._matched_trap_id = trap.trap_id
                        break

                context.scene.cursor.location = self._start_co
                self._step = 2
                _RUNTIME_CACHE["rubber_band_line"] = (self._start_co.copy(), self._start_co.copy())
                context.area.header_text_set(
                    "MoldCraft Vent Router [2/2]: LEFT-CLICK exit direction on +Z Rim/Plane (or ENTER for Auto) | ESC to cancel"
                )
                refresh_all_viewports(context)
                return {"RUNNING_MODAL"}

            elif self._step == 2:
                plane_pt = self._intersect_pour_plane(context, ray_origin, ray_dir, target)
                raw_end = plane_pt if plane_pt is not None else hit_loc
                if raw_end is None:
                    self.report({"WARNING"}, "Click near the outer rim or press ENTER.")
                    return {"RUNNING_MODAL"}

                end_co = self._push_exit_outside_rim(context, target, raw_end)
                pts, min_slope, _ = _compute_zero_pierce_branch_path(
                    context, target, self._profile, self._bvh, self._start_co, self._start_nrm, end_co
                )
                vent_obj = _create_vent_curve_obj(context, target, pts, kind="BRANCH", trap_id=self._matched_trap_id)
                self._cleanup(context)
                self.report({"INFO"}, f"Created custom zero-pierce {vent_obj.name} (min climb {min_slope:.1f}°).")
                return {"FINISHED"}

        return {"RUNNING_MODAL"}


class MOLDCRAFT_OT_UpdateVentDimensions(Operator):
    """Apply updated Breakaway Tip, Feeder Branch, and Collector Trunk diameters to all existing vent curves"""
    bl_idname = "moldcraft.update_vent_dimensions"
    bl_label = "Apply Vent Sizes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target:
            return {"CANCELLED"}

        tip_r = mm_to_bu(context, props.vent_tip_diameter_mm * 0.5, target)
        shaft_r = mm_to_bu(context, props.vent_shaft_diameter_mm * 0.5, target)
        trunk_r = mm_to_bu(context, props.vent_trunk_diameter_mm * 0.5, target)
        exit_r = mm_to_bu(context, props.vent_exit_flare_mm * 0.5, target)

        updated = 0
        for v_item in props.vents:
            obj = bpy.data.objects.get(v_item.object_name)
            if not obj or obj.type != "CURVE":
                continue
            _apply_vent_curve_radii(
                obj.data, v_item.vent_kind, tip_r, shaft_r, trunk_r, exit_r, props.vent_bevel_resolution
            )
            v_item.tip_radius_mm = props.vent_tip_diameter_mm * 0.5
            v_item.shaft_radius_mm = (props.vent_trunk_diameter_mm if v_item.vent_kind == "TRUNK" else props.vent_shaft_diameter_mm) * 0.5
            updated += 1

        if updated > 0:
            self.report({"INFO"}, f"Updated diameters on {updated} vent curve(s).")
        return {"FINISHED"}


class MOLDCRAFT_OT_RemoveSelectedVent(Operator):
    """Delete the selected vent/dimple/sprue and restore its pocket marker"""
    bl_idname = "moldcraft.remove_selected_vent"
    bl_label = "Remove Vent"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        idx = props.active_vent_index
        if idx < 0 or idx >= len(props.vents):
            return {"CANCELLED"}

        v_item = props.vents[idx]
        obj = bpy.data.objects.get(v_item.object_name)
        if obj:
            remove_object_safely(obj)
        props.vents.remove(idx)
        props.active_vent_index = min(idx, max(0, len(props.vents) - 1))
        _sync_trap_vent_markers(context)
        return {"FINISHED"}


class MOLDCRAFT_OT_ClearAllVents(Operator):
    """Delete all generated vents, collector trunks, locator dimples, sprues & cut guides"""
    bl_idname = "moldcraft.clear_all_vents"
    bl_label = "Clear All Vents"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if target:
            cols = get_project_collections(target)
            clear_collection_objects(cols["vents"])
        props.vents.clear()
        props.active_vent_index = 0
        _RUNTIME_CACHE["cut_guides"].clear()
        _sync_trap_vent_markers(context)
        self.report({"INFO"}, "All air vents, dimples, sprues & cut guides cleared.")
        return {"FINISHED"}


def convert_vent_curves_to_combined_mesh(
    context,
    target,
    temp_name="__MC_CombinedVents",
    include_dimples=True,
    include_sprue=True,
):
    """
    Converts all active vent assets (CURVE branches/trunks + MESH dimples/sprues)
    into a single watertight world-space mesh ready for Boolean union.
    """
    props = context.scene.moldcraft_props
    vent_objs = []
    for v in props.vents:
        if not v.object_name or v.object_name not in bpy.data.objects:
            continue
        if v.vent_kind == "DIMPLE" and not include_dimples:
            continue
        if v.vent_kind == "SPRUE" and not include_sprue:
            continue
        vent_objs.append(bpy.data.objects[v.object_name])

    if not vent_objs:
        return None

    depsgraph = context.evaluated_depsgraph_get()
    combined_bm = bmesh.new()
    weld_dist = max(mm_to_bu(context, 0.02, target), 1e-7)

    for v_obj in vent_objs:
        eval_v = v_obj.evaluated_get(depsgraph)
        m = bpy.data.meshes.new_from_object(eval_v)
        if len(m.polygons) > 0:
            bm_part = bmesh.new()
            bm_part.from_mesh(m)
            bm_part.transform(v_obj.matrix_world)
            if v_obj.matrix_world.determinant() < 0.0:
                bmesh.ops.reverse_faces(bm_part, faces=bm_part.faces)
            bmesh.ops.remove_doubles(bm_part, verts=bm_part.verts, dist=weld_dist)
            bmesh.ops.recalc_face_normals(bm_part, faces=bm_part.faces)

            temp_m = bpy.data.meshes.new("__mc_vtmp")
            bm_part.to_mesh(temp_m)
            bm_part.free()
            combined_bm.from_mesh(temp_m)
            bpy.data.meshes.remove(temp_m)
        bpy.data.meshes.remove(m)

    if len(combined_bm.faces) == 0:
        combined_bm.free()
        return None

    bmesh.ops.recalc_face_normals(combined_bm, faces=combined_bm.faces)
    cols = get_project_collections(target)
    vent_mesh_obj = create_mesh_object_from_bmesh(temp_name, combined_bm, cols["plinth"], smooth=True)
    combined_bm.free()
    return vent_mesh_obj


class MOLDCRAFT_OT_FuseVentsToMaster(Operator):
    """Non-destructively fuse all vents, dimples & optional Base Sprue into a flush Print Master"""
    bl_idname = "moldcraft.fuse_vents_to_master"
    bl_label = "Fuse Vents to Print Master (Flush)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}
        if len(props.vents) == 0:
            self.report({"WARNING"}, "Generate vents, dimples, or a base sprue before fusing.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        fused_obj = None
        existing = None
        try:
            cols = get_project_collections(target)
            fused_name = f"{target.name}_Master_With_Vents"

            old_fused = bpy.data.objects.get(fused_name)
            if old_fused:
                remove_object_safely(old_fused)

            bm_master = get_evaluated_world_bmesh(context, target, triangulate=False)
            _, bmax_m, _, _ = get_world_bounds_from_bmesh(bm_master)
            fused_obj = create_mesh_object_from_bmesh(fused_name, bm_master, cols["plinth"], smooth=True)
            bm_master.free()

            has_sprue = any(v.vent_kind == "SPRUE" for v in props.vents)
            trim_z = bmax_m.z + (mm_to_bu(context, props.vent_sprue_height_mm, target) if has_sprue else 0.0)

            vent_mesh_obj = convert_vent_curves_to_combined_mesh(
                context, target, temp_name="__MC_VentsUnionTmp", include_dimples=True, include_sprue=True
            )
            if not vent_mesh_obj:
                remove_object_safely(fused_obj)
                self.report({"WARNING"}, "Could not convert vent objects to mesh geometry.")
                return {"CANCELLED"}

            ok = apply_boolean_op(fused_obj, vent_mesh_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(vent_mesh_obj)

            if not ok:
                remove_object_safely(fused_obj)
                self.report({"ERROR"}, "Boolean union failed — verify Master Idol is watertight.")
                return {"CANCELLED"}

            # Trim exits dead-flat at the open pour plane (bmax.z or top of Base Pour Sprue)
            bisect_and_cap_mesh_plane(
                context=context,
                obj=fused_obj,
                plane_co=Vector((0.0, 0.0, trim_z)),
                plane_no=Vector((0.0, 0.0, 1.0)),
                clear_outer=True,
                clear_inner=False,
                smooth=True,
                target_ref=target,
            )

            assign_preview_material(fused_obj, "MoldCraft_MasterPrint_Mat", (0.76, 0.72, 0.65, 1.0), roughness=0.4)

            existing = next((p for p in props.mold_parts if p.part_type == "MASTER"), None)
            if existing is None:
                existing = props.mold_parts.add()
            existing.name = "Resin Print Master (+Vents)"
            existing.object_name = fused_obj.name
            existing.part_type = "MASTER"

            bm_check = get_evaluated_world_bmesh(context, fused_obj)
            vol_bu3, _ = compute_bmesh_volume_and_area(bm_check)
            bm_check.free()
            existing.volume_cm3 = bu3_to_cm3(context, vol_bu3, target)
            existing.filament_g = existing.volume_cm3 * 1.15
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Fused flush Print Master '{fused_obj.name}' ({existing.volume_cm3:.1f} mL resin).",
        )
        return {"FINISHED"}


# ==============================================================================
# === PART 3 END — APPEND PART 4 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 4 START (v1.3): MATRIX SILICONE ENVELOPE & FAST SPLIT ANALYZER ======
# ==============================================================================

# ==============================================================================
# SECTION 4.1: SPLIT GEOMETRY & FRONT-FACE PROTECTION HELPERS
# ==============================================================================

def get_front_axis_vector(front_axis_enum):
    """Converts UI front-face enum into a normalized XY world vector."""
    mapping = {
        "-Y": Vector((0.0, -1.0, 0.0)),
        "+Y": Vector((0.0, 1.0, 0.0)),
        "+X": Vector((1.0, 0.0, 0.0)),
        "-X": Vector((-1.0, 0.0, 0.0)),
    }
    return mapping.get(front_axis_enum, Vector((0.0, -1.0, 0.0))).copy()


def get_effective_split_count(props):
    """Resolves the active mother mold split count (2, 3, or 4)."""
    if props.split_count_mode == "AUTO":
        return max(2, min(4, int(props.recommended_splits)))
    try:
        return max(2, min(4, int(props.split_count_mode)))
    except ValueError:
        return 2


def get_split_sector_definitions(split_count, azimuth_deg):
    """
    Divides 360° around the Z-axis into `split_count` equal radial sectors.
    Used identically by both the Part 4 Draft Analyzer and Part 5 Mother Mold Builder.
    """
    n = max(2, min(4, int(split_count)))
    az_rad = math.radians(azimuth_deg)
    step = (2.0 * math.pi) / float(n)

    sectors = []
    for k in range(n):
        a0 = az_rad + (k * step)
        a1 = az_rad + ((k + 1) * step)
        mid = 0.5 * (a0 + a1)
        sectors.append({
            "index": k,
            "a0_rad": a0,
            "a1_rad": a1,
            "mid_rad": mid,
            "seam0_dir": Vector((math.cos(a0), math.sin(a0), 0.0)).normalized(),
            "seam1_dir": Vector((math.cos(a1), math.sin(a1), 0.0)).normalized(),
            "pull_dir": Vector((math.cos(mid), math.sin(mid), 0.0)).normalized(),
        })
    return sectors


def _classify_point_sector(pt, bcenter, split_count, azimuth_rad):
    """Returns radial sector index k in [0, split_count - 1] for a world-space point."""
    dx = pt.x - bcenter.x
    dy = pt.y - bcenter.y
    ang = math.atan2(dy, dx)
    rel = (ang - azimuth_rad) % (2.0 * math.pi)
    step = (2.0 * math.pi) / float(split_count)
    idx = int(rel // step)
    return max(0, min(split_count - 1, idx))


# ==============================================================================
# SECTION 4.2: MATRIX SILICONE ENVELOPE GENERATOR (ZERO DETAIL LOCKING)
# ==============================================================================

def _inflate_bmesh_along_normals(obj, offset_bu):
    """Displaces all vertices of `obj` outward along smoothed vertex normals."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    smooth_norms = []
    for v in bm.verts:
        n_acc = v.normal.copy() * 2.0
        for e in v.link_edges:
            n_acc += e.other_vert(v).normal
        if n_acc.length > 1e-6:
            n_acc.normalize()
        else:
            n_acc = v.normal.copy()
        smooth_norms.append(n_acc)

    for v, n in zip(bm.verts, smooth_norms):
        v.co += n * offset_bu

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _clamp_verts_min_distance(bm, master_bvh, min_thickness_bu, bcenter):
    """Pushes any envelope vertex closer than `min_thickness_bu` back outward safely."""
    pushed = 0
    for v in bm.verts:
        loc, face_n, _, dist = master_bvh.find_nearest(v.co)
        if loc is None:
            continue
        if dist < min_thickness_bu:
            out_dir = v.co - loc
            if out_dir.length < 1e-6:
                out_dir = face_n.copy() if (face_n and face_n.length > 1e-6) else (v.co - bcenter)
            if out_dir.length < 1e-6:
                out_dir = v.normal.copy()
            out_dir.normalize()
            v.co = loc + (out_dir * min_thickness_bu)
            pushed += 1
    return pushed


def _enforce_minimum_silicone_thickness(env_obj, master_bvh, min_thickness_bu, bcenter):
    """
    Guarantees no outer vertex of the silicone envelope drifts closer than
    `min_thickness_bu` to the master idol after smoothing, blending clamped
    crests with volume-preserving Taubin polish + final verify clamp.
    """
    bm = bmesh.new()
    bm.from_mesh(env_obj.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    pushed = _clamp_verts_min_distance(bm, master_bvh, min_thickness_bu, bcenter)
    if pushed > 0:
        for _ in range(2):
            _laplacian_jacobi_pass(bm, 0.32)
            _laplacian_jacobi_pass(bm, -0.33)
        bm.normal_update()
        _clamp_verts_min_distance(bm, master_bvh, min_thickness_bu, bcenter)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(env_obj.data)

    bm.free()
    env_obj.data.update()
    return pushed


def _bridge_envelope_release_creases(context, env_obj, bcenter, target, strength=0.80):
    """
    Radial Pull-Draft & Crease-Bridging Pass on the outer Silicone Envelope:
      1. Azimuthal Valley Bridging: fills narrow vertical crevices (e.g., between
         twin heads/arms) so rigid mother mold halves never form deep locking fins.
      2. Vertical Crease Bridging: spans recessed horizontal waist grooves (e.g.,
         under sculpted lotus petals) with smooth draft slopes while leaving broad
         tapers untouched so silicone stays economical.
      3. Outward-only radial displacement + 4-pass Taubin polish guarantees minimum
         silicone wall thickness is preserved and inner shell walls stay silky smooth.
    """
    if strength <= 1e-4:
        return

    bm = bmesh.new()
    bm.from_mesh(env_obj.data)
    bm.verts.ensure_lookup_table()
    if len(bm.verts) < 16:
        bm.free()
        return

    bmin, bmax, _, _ = get_world_bounds_from_bmesh(bm)
    z_min = bmin.z
    z_max = bmax.z
    z_span = max(z_max - z_min, 1e-6)
    cx, cy = bcenter.x, bcenter.y
    two_pi = 2.0 * math.pi

    n_ang = 72
    n_z = 40
    grid_r = [[0.0] * n_ang for _ in range(n_z)]

    for v in bm.verts:
        r = math.hypot(v.co.x - cx, v.co.y - cy)
        ang = math.atan2(v.co.y - cy, v.co.x - cx) % two_pi
        ai = int((ang / two_pi) * n_ang) % n_ang
        zi = int(((v.co.z - z_min) / z_span) * (n_z - 1))
        zi = max(0, min(n_z - 1, zi))
        if r > grid_r[zi][ai]:
            grid_r[zi][ai] = r

    # Fill any unpopulated bins smoothly from neighboring angular/vertical bins
    for zi in range(n_z):
        row = grid_r[zi]
        for ai in range(n_ang):
            if row[ai] <= 1e-6:
                for off in range(1, n_ang // 2):
                    rp = row[(ai + off) % n_ang]
                    rm = row[(ai - off) % n_ang]
                    if rp > 1e-6 and rm > 1e-6:
                        row[ai] = 0.5 * (rp + rm)
                        break
                    if rp > 1e-6:
                        row[ai] = rp
                        break
                    if rm > 1e-6:
                        row[ai] = rm
                        break
    for ai in range(n_ang):
        for zi in range(n_z):
            if grid_r[zi][ai] <= 1e-6:
                lo = grid_r[zi - 1][ai] if zi > 0 else 0.0
                hi = grid_r[zi + 1][ai] if zi < (n_z - 1) else 0.0
                grid_r[zi][ai] = max(lo, hi)

    # Pass A: Azimuthal valley bridging (fills narrow vertical slots up to +-20 deg)
    az_blend = min(0.88, 0.80 * strength)
    for zi in range(n_z):
        row = grid_r[zi]
        out_row = list(row)
        for ai in range(n_ang):
            best_c = row[ai]
            for k in (1, 2, 3, 4):
                c_val = 0.5 * (row[(ai - k) % n_ang] + row[(ai + k) % n_ang])
                if c_val > best_c:
                    best_c = c_val
            if best_c > row[ai]:
                out_row[ai] = row[ai] + ((best_c - row[ai]) * az_blend)
        grid_r[zi] = out_row

    # Pass B: Asymmetric vertical groove bridging (eliminates deep horizontal undercuts)
    z_blend = min(0.90, 0.85 * strength)
    new_grid = [list(row) for row in grid_r]
    for ai in range(n_ang):
        for zi in range(1, n_z - 1):
            r_curr = grid_r[zi][ai]
            best_c = r_curr
            for k_lo in range(1, 6):
                z_lo_i = zi - k_lo
                if z_lo_i < 0:
                    break
                r_lo = grid_r[z_lo_i][ai]
                for k_hi in range(1, 6):
                    z_hi_i = zi + k_hi
                    if z_hi_i >= n_z:
                        break
                    r_hi = grid_r[z_hi_i][ai]
                    u = float(k_lo) / float(k_lo + k_hi)
                    c_val = (r_lo * (1.0 - u)) + (r_hi * u)
                    if c_val > best_c:
                        best_c = c_val
            if best_c > r_curr:
                new_grid[zi][ai] = r_curr + ((best_c - r_curr) * z_blend)
    grid_r = new_grid

    # Pass C: Two gentle 2D smoothing passes on the radial target field
    for _ in range(2):
        sm_grid = [list(row) for row in grid_r]
        for zi in range(1, n_z - 1):
            for ai in range(n_ang):
                avg = (
                    (grid_r[zi][ai] * 4.0)
                    + grid_r[zi][(ai - 1) % n_ang]
                    + grid_r[zi][(ai + 1) % n_ang]
                    + grid_r[zi - 1][ai]
                    + grid_r[zi + 1][ai]
                ) / 8.0
                sm_grid[zi][ai] = max(grid_r[zi][ai], avg)
        grid_r = sm_grid

    # Apply strictly outward radial lift with smooth fade at the bottom dome center
    dome_fade_h = mm_to_bu(context, 7.5, target)
    rad_fade_lo = mm_to_bu(context, 2.5, target)
    rad_fade_hi = mm_to_bu(context, 9.0, target)
    max_lift_bu = mm_to_bu(context, 14.0, target)

    for v in bm.verts:
        dx = v.co.x - cx
        dy = v.co.y - cy
        r_curr = math.hypot(dx, dy)
        if r_curr <= rad_fade_lo:
            continue

        z_fade = min(1.0, max(0.0, (v.co.z - z_min) / max(dome_fade_h, 1e-6)))
        if z_fade <= 1e-4:
            continue
        r_fade = min(1.0, (r_curr - rad_fade_lo) / max(rad_fade_hi - rad_fade_lo, 1e-6))

        ang = math.atan2(dy, dx) % two_pi
        af = (ang / two_pi) * n_ang
        a0 = int(af) % n_ang
        a1 = (a0 + 1) % n_ang
        fa = af - math.floor(af)

        zf = max(0.0, min(float(n_z - 1), ((v.co.z - z_min) / z_span) * (n_z - 1)))
        z0 = int(zf)
        z1 = min(n_z - 1, z0 + 1)
        fz = zf - float(z0)

        r00 = grid_r[z0][a0]
        r10 = grid_r[z0][a1]
        r01 = grid_r[z1][a0]
        r11 = grid_r[z1][a1]
        r_top = r00 + ((r10 - r00) * fa)
        r_bot = r01 + ((r11 - r01) * fa)
        r_target = r_top + ((r_bot - r_top) * fz)

        if r_target > r_curr:
            lift = min(r_target - r_curr, max_lift_bu) * z_fade * r_fade
            scale = (r_curr + lift) / r_curr
            v.co.x = cx + (dx * scale)
            v.co.y = cy + (dy * scale)

    # Final volume-preserving Taubin polish for silky-smooth inner mother-mold walls
    for _ in range(4):
        _laplacian_jacobi_pass(bm, 0.38)
        _laplacian_jacobi_pass(bm, -0.39)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(env_obj.data)
    bm.free()
    env_obj.data.update()


def _trim_envelope_flush_at_pour_plane(context, env_obj, z_cut_bu, target_ref=None):
    """
    Cleanly trims the top (+Z) of an envelope or shell flush with the open
    pour plane and fills it with angle-beautified triangulated caps.
    """
    bisect_and_cap_mesh_plane(
        context=context,
        obj=env_obj,
        plane_co=Vector((0.0, 0.0, z_cut_bu)),
        plane_no=Vector((0.0, 0.0, 1.0)),
        clear_outer=True,
        clear_inner=False,
        smooth=True,
        target_ref=target_ref or env_obj,
    )


def build_matrix_silicone_envelope(context):
    """
    Creates the uniform, undercut-free outer silicone envelope around the Master
    Idol (plus printed branch/trunk/sprue vents when present, skipping tiny
    Cut-After-Demold dimples for 0% wasted silicone), stamps the Master transform
    fingerprint, computes exact silicone mL / g / cost and block-mold savings %,
    and returns (env_obj, stats_dict).
    """
    ensure_object_mode(context)
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or target.type != "MESH":
        return None, {}

    cols = get_project_collections(target)
    clear_collection_objects(cols["silicone"])

    thick_bu = mm_to_bu(context, props.silicone_thickness_mm, target)
    voxel_bu = mm_to_bu(context, props.envelope_voxel_mm, target)
    voxel_bu = max(voxel_bu, mm_to_bu(context, 0.45, target))

    # 1. Build clean world-space source mesh (Master + printed pipes/sprue only)
    bm_master = get_evaluated_world_bmesh(context, target, triangulate=False)
    bmin_m, bmax_m, bcenter_m, bsize_m = get_world_bounds_from_bmesh(bm_master)
    master_vol_bu3, _ = compute_bmesh_volume_and_area(bm_master)
    props.plinth_base_tilt_warning = _detect_tilted_base_warning(target, bm_master)

    env_name = f"{target.name}_Silicone_Envelope"
    env_obj = create_mesh_object_from_bmesh(env_name, bm_master, cols["silicone"], smooth=True)
    bm_master.free()

    trim_z = bmax_m.z
    has_printed_vents = any(
        v.vent_kind in {"BRANCH", "TRUNK", "SPRUE"} and v.object_name in bpy.data.objects
        for v in props.vents
    )
    has_sprue = any(
        v.vent_kind == "SPRUE" and v.object_name in bpy.data.objects
        for v in props.vents
    )

    if props.include_vents_in_envelope and has_printed_vents:
        vent_tmp = convert_vent_curves_to_combined_mesh(
            context,
            target,
            temp_name="__MC_EnvVentsTmp",
            include_dimples=False,
            include_sprue=True,
        )
        if vent_tmp:
            bm_v = get_evaluated_world_bmesh(context, vent_tmp)
            v_vol_bu3, _ = compute_bmesh_volume_and_area(bm_v)
            master_vol_bu3 += v_vol_bu3
            bm_v.free()

            apply_boolean_op(env_obj, vent_tmp, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(vent_tmp)
            if has_sprue:
                trim_z = bmax_m.z + mm_to_bu(context, props.vent_sprue_height_mm, target)

    source_bvh = build_world_bvh(context, env_obj)

    # 2. Progressive 2-stage inflation + OpenVDB voxel healing (zero self-intersections)
    voxel_remesh_object(context, env_obj, voxel_size_bu=voxel_bu, smooth_normals=True)
    _inflate_bmesh_along_normals(env_obj, thick_bu * 0.52)

    voxel_remesh_object(context, env_obj, voxel_size_bu=voxel_bu * 1.15, smooth_normals=True)
    _inflate_bmesh_along_normals(env_obj, thick_bu * 0.50)

    voxel_remesh_object(context, env_obj, voxel_size_bu=voxel_bu * 1.10, smooth_normals=True)

    # 3. Volume-preserving Taubin polish + pure vertex-only Convex-Hull bridging
    smooth_mesh_laplacian_and_convex(
        env_obj,
        iterations=props.envelope_smooth_iters,
        factor=0.50,
        convex_bias=props.envelope_convex_bias,
    )

    # 3B. Radial Pull-Draft & Crease-Bridging Pass (eliminates horizontal locking grooves)
    crease_strength = min(1.0, max(0.0, props.envelope_convex_bias * 2.25))
    _bridge_envelope_release_creases(
        context=context,
        env_obj=env_obj,
        bcenter=bcenter_m,
        target=target,
        strength=crease_strength,
    )

    # 4. Enforce strict minimum wall thickness (90% of nominal silicone thickness)
    _enforce_minimum_silicone_thickness(
        env_obj=env_obj,
        master_bvh=source_bvh,
        min_thickness_bu=thick_bu * 0.90,
        bcenter=bcenter_m,
    )

    # 5. Trim top open pour plane cleanly flush with flat base (or Base Pour Sprue top)
    _trim_envelope_flush_at_pour_plane(context, env_obj, z_cut_bu=trim_z, target_ref=target)

    # Stamp Master Idol transform fingerprint & pour-plane Z for Stage 5
    env_obj["mc_master_fingerprint"] = compute_matrix_fingerprint(target)
    env_obj["mc_pour_plane_z"] = float(trim_z)
    props.envelope_desync_warning = False

    assign_preview_material(
        env_obj,
        "MoldCraft_SiliconeLiner_Mat",
        (0.18, 0.78, 0.72, 0.55),
        roughness=0.28,
    )
    env_obj.show_wire = False

    # 6. Compute exact silicone volume, weight, cost & block-mold savings %
    bm_env = get_evaluated_world_bmesh(context, env_obj)
    env_vol_bu3, _ = compute_bmesh_volume_and_area(bm_env)
    bm_env.free()

    env_cm3 = bu3_to_cm3(context, env_vol_bu3, target)
    master_cm3 = bu3_to_cm3(context, master_vol_bu3, target)
    silicone_cm3 = max(1.0, env_cm3 - master_cm3)
    silicone_g = silicone_cm3 * props.silicone_density_g_cm3
    silicone_cost = (silicone_g / 1000.0) * props.silicone_cost_per_kg

    # Rectangular block mold baseline (12 mm wall on 4 sides + 12 mm bottom)
    margin_bu = mm_to_bu(context, 12.0, target)
    bx = bsize_m.x + (2.0 * margin_bu)
    by = bsize_m.y + (2.0 * margin_bu)
    bz = (trim_z - bmin_m.z) + margin_bu
    block_box_bu3 = bx * by * bz
    block_silicone_cm3 = max(silicone_cm3, bu3_to_cm3(context, block_box_bu3, target) - master_cm3)
    savings_pct = max(0.0, (1.0 - (silicone_cm3 / max(block_silicone_cm3, 1e-6))) * 100.0)

    props.silicone_envelope_obj = env_obj
    props.estimated_silicone_ml = silicone_cm3
    props.estimated_silicone_g = silicone_g
    props.estimated_silicone_cost = silicone_cost
    props.estimated_silicone_savings_pct = savings_pct

    shore_lbl = get_silicone_shore_label(props)
    existing = next((p for p in props.mold_parts if p.part_type == "SILICONE"), None)
    if existing is None:
        existing = props.mold_parts.add()
    existing.name = f"{shore_lbl} Silicone Liner ({props.silicone_thickness_mm:.1f} mm)"
    existing.object_name = env_obj.name
    existing.part_type = "SILICONE"
    existing.volume_cm3 = silicone_cm3
    existing.filament_g = silicone_g

    stats = {
        "silicone_ml": silicone_cm3,
        "silicone_g": silicone_g,
        "silicone_cost": silicone_cost,
        "block_ml": block_silicone_cm3,
        "savings_pct": savings_pct,
    }
    return env_obj, stats


# ==============================================================================
# SECTION 4.3: FAST MULTI-PART RADIAL SPLIT & DRAFT ANGLE ANALYZER
# ==============================================================================

def _precompute_envelope_face_data(bm, bmin, bmax):
    """Precomputes per-face tuples once before sweeping split counts & azimuth angles."""
    cap_eps = max((bmax.z - bmin.z) * 0.015, 1e-4)
    z_cap_cut = bmax.z - cap_eps
    face_records = []

    for f in bm.faces:
        area = f.calc_area()
        if area <= 1e-12:
            continue
        fc = f.calc_center_median()
        nrm = f.normal.copy()
        is_cap = (fc.z >= z_cap_cut and nrm.z > 0.85)
        face_records.append((f.index, fc, nrm, area, is_cap))

    return face_records


def evaluate_envelope_split_draft(
    bm,
    bcenter,
    bmin,
    bmax,
    split_count,
    azimuth_deg,
    draft_tol_deg=2.0,
    front_vec=None,
    precomputed_faces=None,
):
    """
    Evaluates mechanical release (draft vs. die-lock undercuts) of an N-part radial
    rigid mother mold split around the Z-axis.
    """
    sectors = get_split_sector_definitions(split_count, azimuth_deg)
    az_rad = math.radians(azimuth_deg)
    sin_tol = math.sin(math.radians(max(0.1, draft_tol_deg)))

    if precomputed_faces is None:
        precomputed_faces = _precompute_envelope_face_data(bm, bmin, bmax)

    total_area = 0.0
    undercut_area = 0.0
    marginal_area = 0.0

    sector_total_area = [0.0] * split_count
    sector_undercut_area = [0.0] * split_count

    undercut_faces = set()
    marginal_faces = set()
    clean_faces = set()

    pull_dirs = [sec["pull_dir"] for sec in sectors]
    two_pi = 2.0 * math.pi
    step = two_pi / float(split_count)
    cx = bcenter.x
    cy = bcenter.y

    for f_idx, fc, nrm, area, is_cap in precomputed_faces:
        if is_cap:
            clean_faces.add(f_idx)
            continue

        ang = math.atan2(fc.y - cy, fc.x - cx)
        rel = (ang - az_rad) % two_pi
        sec_idx = int(rel // step)
        if sec_idx >= split_count:
            sec_idx = split_count - 1

        dot_val = nrm.dot(pull_dirs[sec_idx])
        total_area += area
        sector_total_area[sec_idx] += area

        if dot_val < -sin_tol:
            undercut_area += area
            sector_undercut_area[sec_idx] += area
            undercut_faces.add(f_idx)
        elif dot_val < sin_tol:
            marginal_area += area
            marginal_faces.add(f_idx)
        else:
            clean_faces.add(f_idx)

    undercut_pct = (undercut_area / max(total_area, 1e-12)) * 100.0
    marginal_pct = (marginal_area / max(total_area, 1e-12)) * 100.0
    sector_pcts = [
        (sector_undercut_area[k] / max(sector_total_area[k], 1e-12)) * 100.0
        for k in range(split_count)
    ]

    front_penalty = 0.0
    if front_vec is not None and front_vec.length > 1e-6:
        f_unit = front_vec.normalized()
        for sec in sectors:
            seam_align = sec["seam0_dir"].dot(f_unit)
            if seam_align > 0.78:
                front_penalty += ((seam_align - 0.78) / 0.22) * 18.0

    return {
        "split_count": split_count,
        "azimuth_deg": azimuth_deg,
        "undercut_pct": undercut_pct,
        "marginal_pct": marginal_pct,
        "sector_undercut_pcts": sector_pcts,
        "front_penalty": front_penalty,
        "undercut_faces": undercut_faces,
        "marginal_faces": marginal_faces,
        "clean_faces": clean_faces,
        "sectors": sectors,
    }


def apply_draft_heatmap_to_envelope(context, env_obj, eval_result):
    """Paints Green (clean draft) / Yellow (zero-draft slide) / Red (die-lock undercut) onto envelope."""
    mesh = env_obj.data
    attr = get_or_create_color_attribute(mesh, ATTR_DRAFT_COLOR)

    undercut = eval_result["undercut_faces"]
    marginal = eval_result["marginal_faces"]

    col_clean = (0.16, 0.82, 0.48, 1.0)
    col_marginal = (0.98, 0.80, 0.14, 1.0)
    col_undercut = (0.96, 0.12, 0.12, 1.0)

    color_data = attr.data
    for poly in mesh.polygons:
        idx = poly.index
        if idx in undercut:
            rgba = col_undercut
        elif idx in marginal:
            rgba = col_marginal
        else:
            rgba = col_clean
        for loop_idx in poly.loop_indices:
            color_data[loop_idx].color = rgba

    mesh.update()
    set_viewport_attribute_shading(context, enable=True)


def update_parting_plane_gpu_preview(context):
    """Rebuilds live 3D cyan parting-plane frames and radial shell pull arrows."""
    if not context or not context.scene or not hasattr(context.scene, "moldcraft_props"):
        return
    props = context.scene.moldcraft_props

    if not props.show_parting_preview:
        _RUNTIME_CACHE["parting_preview"].clear()
        refresh_all_viewports(context)
        return

    ref_obj = props.silicone_envelope_obj
    if not ref_obj or ref_obj.name not in bpy.data.objects:
        ref_obj = props.target_object
    if not ref_obj or ref_obj.name not in bpy.data.objects:
        _RUNTIME_CACHE["parting_preview"].clear()
        refresh_all_viewports(context)
        return

    ensure_gpu_handlers_registered()

    bm = get_evaluated_world_bmesh(context, ref_obj)
    bmin, bmax, bcenter, bsize = get_world_bounds_from_bmesh(bm)
    bm.free()

    split_count = get_effective_split_count(props)
    sectors = get_split_sector_definitions(split_count, props.split_azimuth_deg)

    pad_z = mm_to_bu(context, 10.0, ref_obj)
    rad_outer = (
        max(bsize.x, bsize.y) * 0.52
        + mm_to_bu(context, props.shell_wall_mm + props.flange_width_mm + 4.0, ref_obj)
    )
    z0 = bmin.z - pad_z
    z1 = bmax.z + pad_z
    z_mid = 0.5 * (z0 + z1)

    lines = []
    lines.extend([Vector((bcenter.x, bcenter.y, z0)), Vector((bcenter.x, bcenter.y, z1))])

    for sec in sectors:
        sdir = sec["seam0_dir"]
        p_in_bot = Vector((bcenter.x, bcenter.y, z0))
        p_in_top = Vector((bcenter.x, bcenter.y, z1))
        p_out_bot = p_in_bot + (sdir * rad_outer)
        p_out_top = p_in_top + (sdir * rad_outer)

        lines.extend([p_in_bot, p_out_bot])
        lines.extend([p_out_bot, p_out_top])
        lines.extend([p_out_top, p_in_top])
        lines.extend([
            Vector((bcenter.x, bcenter.y, z_mid)),
            Vector((bcenter.x, bcenter.y, z_mid)) + (sdir * rad_outer),
        ])

        pdir = sec["pull_dir"]
        arrow_start = Vector((bcenter.x, bcenter.y, z_mid)) + (pdir * (rad_outer * 0.85))
        arrow_tip = arrow_start + (pdir * mm_to_bu(context, 18.0, ref_obj))
        perp = Vector((-pdir.y, pdir.x, 0.0))
        barb_len = mm_to_bu(context, 5.5, ref_obj)

        lines.extend([arrow_start, arrow_tip])
        lines.extend([arrow_tip, arrow_tip - (pdir * barb_len) + (perp * (barb_len * 0.6))])
        lines.extend([arrow_tip, arrow_tip - (pdir * barb_len) - (perp * (barb_len * 0.6))])

    _RUNTIME_CACHE["parting_preview"] = lines
    if props.target_object:
        _RUNTIME_CACHE["active_object_name"] = props.target_object.name
    refresh_all_viewports(context)


# ==============================================================================
# SECTION 4.4: SILICONE ENVELOPE & SPLIT ANALYZER OPERATORS
# ==============================================================================

class MOLDCRAFT_OT_GenerateSiliconeEnvelope(Operator):
    """Generate a uniform, undercut-free Matrix Silicone Liner around the Master Idol and calculate silicone savings"""
    bl_idname = "moldcraft.generate_silicone_envelope"
    bl_label = "Generate Silicone Envelope"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        if not props.target_object or props.target_object.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            env_obj, stats = build_matrix_silicone_envelope(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        if not env_obj:
            self.report({"ERROR"}, "Failed to generate silicone envelope.")
            return {"CANCELLED"}

        shore_lbl = get_silicone_shore_label(props)
        update_parting_plane_gpu_preview(context)
        self.report(
            {"INFO"},
            f"{shore_lbl} Silicone Liner ready: {stats['silicone_ml']:.1f} mL ({stats['silicone_g']:.0f} g, "
            f"est. ₹{stats['silicone_cost']:.0f}) — saves {stats['savings_pct']:.0f}% vs block mold!",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_AnalyzePartingSplits(Operator):
    """Automatically analyze 2, 3, and 4-part radial splits to find the lowest-undercut, front-safe parting seams"""
    bl_idname = "moldcraft.analyze_parting_splits"
    bl_label = "Auto-Analyze Best Split & Seam Angle"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        env_obj = props.silicone_envelope_obj

        if context.window:
            context.window.cursor_set("WAIT")
        best_overall = None
        summary_per_n = {}
        try:
            if not env_obj or env_obj.name not in bpy.data.objects:
                if props.target_object and props.target_object.type == "MESH":
                    env_obj, _ = build_matrix_silicone_envelope(context)
                else:
                    self.report({"WARNING"}, "Generate a Silicone Envelope first.")
                    return {"CANCELLED"}

            bm = get_evaluated_world_bmesh(context, env_obj, triangulate=False)
            bmin, bmax, bcenter, _ = get_world_bounds_from_bmesh(bm)
            front_vec = get_front_axis_vector(props.front_axis) if props.protect_front_face else None
            precomputed = _precompute_envelope_face_data(bm, bmin, bmax)

            candidates = [2, 3, 4] if (props.split_count_mode == "AUTO") else [get_effective_split_count(props)]
            best_overall_score = float("inf")

            for n_splits in candidates:
                period_deg = 360.0 / float(n_splits)
                best_for_n = None
                best_n_score = float("inf")

                angle = 0.0
                while angle < period_deg - 1e-4:
                    ev = evaluate_envelope_split_draft(
                        bm=bm,
                        bcenter=bcenter,
                        bmin=bmin,
                        bmax=bmax,
                        split_count=n_splits,
                        azimuth_deg=angle,
                        draft_tol_deg=props.draft_tolerance_deg,
                        front_vec=front_vec,
                        precomputed_faces=precomputed,
                    )
                    part_complexity_penalty = (n_splits - 2) * 1.65
                    score = (
                        (ev["undercut_pct"] * 2.5)
                        + (ev["marginal_pct"] * 0.08)
                        + ev["front_penalty"]
                        + part_complexity_penalty
                    )

                    if score < best_n_score:
                        best_n_score = score
                        best_for_n = ev

                    angle += 10.0

                summary_per_n[n_splits] = best_for_n
                if best_n_score < best_overall_score:
                    best_overall_score = best_n_score
                    best_overall = best_for_n

            bm.free()

            if best_overall is None:
                self.report({"ERROR"}, "Draft analysis failed on silicone envelope.")
                return {"CANCELLED"}

            props.recommended_splits = best_overall["split_count"]
            props.recommended_azimuth_deg = best_overall["azimuth_deg"]
            props.split_azimuth_deg = best_overall["azimuth_deg"]
            props.best_undercut_pct = best_overall["undercut_pct"]

            env_obj.hide_viewport = False
            apply_draft_heatmap_to_envelope(context, env_obj, best_overall)
            update_parting_plane_gpu_preview(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        summary_str = " | ".join(
            f"{n}P: {summary_per_n[n]['undercut_pct']:.1f}%"
            for n in sorted(summary_per_n.keys())
        )
        self.report(
            {"INFO"},
            f"Best Split: {best_overall['split_count']}-Part @ {best_overall['azimuth_deg']:.0f}° "
            f"(Undercut {best_overall['undercut_pct']:.2f}%) [{summary_str}]",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_UpdatePartingPreview(Operator):
    """Re-evaluate Draft Heatmap and 3D Parting Plane Guides for your manual split count & seam angle"""
    bl_idname = "moldcraft.update_parting_preview"
    bl_label = "Update Draft Heatmap"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        env_obj = props.silicone_envelope_obj
        if not env_obj or env_obj.name not in bpy.data.objects:
            update_parting_plane_gpu_preview(context)
            self.report({"WARNING"}, "Generate Silicone Envelope to inspect draft heatmap.")
            return {"FINISHED"}

        bm = get_evaluated_world_bmesh(context, env_obj, triangulate=False)
        bmin, bmax, bcenter, _ = get_world_bounds_from_bmesh(bm)
        front_vec = get_front_axis_vector(props.front_axis) if props.protect_front_face else None

        n_splits = get_effective_split_count(props)
        ev = evaluate_envelope_split_draft(
            bm=bm,
            bcenter=bcenter,
            bmin=bmin,
            bmax=bmax,
            split_count=n_splits,
            azimuth_deg=props.split_azimuth_deg,
            draft_tol_deg=props.draft_tolerance_deg,
            front_vec=front_vec,
        )
        bm.free()

        props.best_undercut_pct = ev["undercut_pct"]
        env_obj.hide_viewport = False
        apply_draft_heatmap_to_envelope(context, env_obj, ev)
        update_parting_plane_gpu_preview(context)

        self.report(
            {"INFO"},
            f"Draft updated: {n_splits}-Part @ {props.split_azimuth_deg:.0f}° | "
            f"Undercut: {ev['undercut_pct']:.2f}%",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_ToggleEnvelopeVisibility(Operator):
    """Toggle viewport visibility of the Matrix Silicone Envelope for clear inspection"""
    bl_idname = "moldcraft.toggle_envelope_visibility"
    bl_label = "Toggle Silicone View"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.moldcraft_props
        env_obj = props.silicone_envelope_obj
        if not env_obj or env_obj.name not in bpy.data.objects:
            return {"CANCELLED"}
        env_obj.hide_viewport = not env_obj.hide_viewport
        refresh_all_viewports(context)
        return {"FINISHED"}


# ==============================================================================
# === PART 4 END — APPEND PART 5 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 5 START (v1.3.1): FLANGE-BEFORE-HOLLOW MOTHER MOLD & LEAKPROOF PORTS =
# ==============================================================================

# ==============================================================================
# SECTION 5.1: PROCEDURAL CAD BMesh PRIMITIVES (REVOLVED PORTS, TEARDROPS, PINS)
# ==============================================================================

def _build_orthonormal_basis(axis_z):
    """Returns right-handed orthonormal (ax, ay, az) basis with az aligned to axis_z."""
    az = axis_z.normalized() if axis_z.length > 1e-8 else Vector((0.0, 0.0, 1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(az.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    ax = ref.cross(az).normalized()
    ay = az.cross(ax).normalized()
    return ax, ay, az


def _add_frustum_to_bmesh(bm, p0, p1, r0, r1, segments=20):
    """Appends a manifold capped frustum/cylinder/cone from p0 (radius r0) to p1 (radius r1)."""
    vec = p1 - p0
    if vec.length < 1e-7:
        return
    ax, ay, _ = _build_orthonormal_basis(vec)

    ring0, ring1 = [], []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        radial = (ax * math.cos(ang)) + (ay * math.sin(ang))
        ring0.append(bm.verts.new(p0 + (radial * r0)))
        ring1.append(bm.verts.new(p1 + (radial * r1)))

    for i in range(segments):
        nxt = (i + 1) % segments
        bm.faces.new((ring0[i], ring0[nxt], ring1[nxt], ring1[i]))

    bm.faces.new(tuple(reversed(ring0)))
    bm.faces.new(tuple(ring1))


def _add_stepped_pour_funnel_to_bmesh(
    bm,
    cx,
    cy,
    z_out,
    z_cb_top,
    z_in,
    r_cb,
    r_pour_out,
    r_pour_in,
    use_cb=True,
    segments=28,
):
    """
    Appends ONE single continuous manifold revolved solid for the recessed
    counterbore + tapered silicone pour funnel (zero overlapping cylinders,
    zero coplanar caps, zero phantom planes during Booleans).
    """
    if (not use_cb) or (r_cb <= r_pour_out + 1e-5) or (z_cb_top <= z_out + 1e-5):
        _add_frustum_to_bmesh(
            bm,
            Vector((cx, cy, z_out)),
            Vector((cx, cy, max(z_in, z_out + 1e-4))),
            r_pour_out,
            r_pour_in,
            segments=segments,
        )
        return

    z_top_eff = max(z_in, z_cb_top + 1e-4)
    ring0, ring1, ring2, ring3 = [], [], [], []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        ca, sa = math.cos(ang), math.sin(ang)
        ring0.append(bm.verts.new(Vector((cx + ca * r_cb, cy + sa * r_cb, z_out))))
        ring1.append(bm.verts.new(Vector((cx + ca * r_cb, cy + sa * r_cb, z_cb_top))))
        ring2.append(bm.verts.new(Vector((cx + ca * r_pour_out, cy + sa * r_pour_out, z_cb_top))))
        ring3.append(bm.verts.new(Vector((cx + ca * r_pour_in, cy + sa * r_pour_in, z_top_eff))))

    for i in range(segments):
        nxt = (i + 1) % segments
        bm.faces.new((ring0[i], ring0[nxt], ring1[nxt], ring1[i]))  # Counterbore outer wall
        bm.faces.new((ring1[i], ring1[nxt], ring2[nxt], ring2[i]))  # Counterbore seat ledge (+Z)
        bm.faces.new((ring2[i], ring2[nxt], ring3[nxt], ring3[i]))  # Tapered funnel wall

    bm.faces.new(tuple(reversed(ring0)))  # Bottom cap (-Z)
    bm.faces.new(tuple(ring3))            # Top cap (+Z)


def _add_teardrop_horizontal_hole_to_bmesh(bm, p0, p1, radius, segments=20):
    """Appends a support-free horizontal FDM teardrop bore (45-deg roof toward printer UP = world -Z)."""
    vec = p1 - p0
    if vec.length < 1e-7:
        return
    az = vec.normalized()
    up_printer = Vector((0.0, 0.0, -1.0))
    up_proj = up_printer - (az * up_printer.dot(az))
    if up_proj.length < 1e-5:
        _add_frustum_to_bmesh(bm, p0, p1, radius, radius, segments=segments)
        return
    ay = up_proj.normalized()
    ax = ay.cross(az).normalized()

    pts_2d = [(0.0, radius * math.sqrt(2.0))]
    arc_steps = max(12, segments)
    ang_start = math.radians(45.0)
    ang_end = math.radians(315.0)
    for i in range(arc_steps + 1):
        th = ang_start + (ang_end - ang_start) * (i / float(arc_steps))
        pts_2d.append((math.sin(th) * radius, math.cos(th) * radius))

    ring0 = [bm.verts.new(p0 + (ax * ux) + (ay * uy)) for ux, uy in pts_2d]
    ring1 = [bm.verts.new(p1 + (ax * ux) + (ay * uy)) for ux, uy in pts_2d]

    n = len(pts_2d)
    for i in range(n):
        nxt = (i + 1) % n
        bm.faces.new((ring0[i], ring0[nxt], ring1[nxt], ring1[i]))

    bm.faces.new(tuple(reversed(ring0)))
    bm.faces.new(tuple(ring1))


def _add_support_free_pin_to_bmesh(bm, base_pt, axis_dir, back_len, front_len, r0, r1, segments=20):
    """Appends a right-handed, support-free horizontal eccentric conical pin or matched blind socket."""
    if axis_dir.length < 1e-8 or front_len < 1e-7:
        return
    az = axis_dir.normalized()
    up_printer = Vector((0.0, 0.0, -1.0))
    up_proj = up_printer - (az * up_printer.dot(az))
    if up_proj.length < 1e-5:
        _add_frustum_to_bmesh(bm, base_pt - (az * back_len), base_pt + (az * front_len), r0, r1, segments=segments)
        return

    ay = up_proj.normalized()
    ax = ay.cross(az).normalized()

    p_back = base_pt - (az * back_len)
    p_mid = base_pt
    ecc_shift = max(0.0, r0 - r1)
    p_tip = base_pt + (az * front_len) + (ay * ecc_shift)

    ring_back, ring_mid, ring_tip = [], [], []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        radial = (ax * math.cos(ang)) + (ay * math.sin(ang))
        ring_back.append(bm.verts.new(p_back + (radial * r0)))
        ring_mid.append(bm.verts.new(p_mid + (radial * r0)))
        ring_tip.append(bm.verts.new(p_tip + (radial * r1)))

    for i in range(segments):
        nxt = (i + 1) % segments
        bm.faces.new((ring_back[i], ring_back[nxt], ring_mid[nxt], ring_mid[i]))
        bm.faces.new((ring_mid[i], ring_mid[nxt], ring_tip[nxt], ring_tip[i]))

    bm.faces.new(tuple(reversed(ring_back)))
    bm.faces.new(tuple(ring_tip))


def _add_oriented_box_to_bmesh(bm, center, axis_x, axis_y, axis_z, sx, sy, sz):
    """Appends a manifold oriented box centered at `center` with full dimensions (sx, sy, sz)."""
    ax = axis_x.normalized()
    ay = axis_y.normalized()
    az = axis_z.normalized()
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5

    corners = [
        center - (ax * hx) - (ay * hy) - (az * hz),
        center + (ax * hx) - (ay * hy) - (az * hz),
        center + (ax * hx) + (ay * hy) - (az * hz),
        center - (ax * hx) + (ay * hy) - (az * hz),
        center - (ax * hx) - (ay * hy) + (az * hz),
        center + (ax * hx) - (ay * hy) + (az * hz),
        center + (ax * hx) + (ay * hy) + (az * hz),
        center - (ax * hx) + (ay * hy) + (az * hz),
    ]
    v = [bm.verts.new(c) for c in corners]
    for fidx in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)):
        bm.faces.new(tuple(v[i] for i in fidx))


def _add_uv_sphere_to_bmesh(bm, center, radius, u_segs=14, v_segs=8):
    """Appends a manifold sphere (used for smooth silicone keys & outer blisters)."""
    bmesh.ops.create_uvsphere(
        bm, u_segments=u_segs, v_segments=v_segs, radius=radius, matrix=Matrix.Translation(center)
    )


def _create_sector_wedge_object(name, collection, bcenter, z_min, z_max, a0_rad, a1_rad, outer_rad, arc_segs=32):
    """Creates a watertight pie-slice solid spanning [a0_rad, a1_rad] from z_min to z_max."""
    bm = bmesh.new()
    span = a1_rad - a0_rad
    cx, cy = bcenter.x, bcenter.y

    v_bot_c = bm.verts.new(Vector((cx, cy, z_min)))
    v_top_c = bm.verts.new(Vector((cx, cy, z_max)))

    bot_arc, top_arc = [], []
    for i in range(arc_segs + 1):
        ang = a0_rad + (span * i) / float(arc_segs)
        px = cx + math.cos(ang) * outer_rad
        py = cy + math.sin(ang) * outer_rad
        bot_arc.append(bm.verts.new(Vector((px, py, z_min))))
        top_arc.append(bm.verts.new(Vector((px, py, z_max))))

    for i in range(arc_segs):
        bm.faces.new((v_bot_c, bot_arc[i + 1], bot_arc[i]))
        bm.faces.new((v_top_c, top_arc[i], top_arc[i + 1]))
        bm.faces.new((bot_arc[i], bot_arc[i + 1], top_arc[i + 1], top_arc[i]))

    bm.faces.new((v_bot_c, bot_arc[0], top_arc[0], v_top_c))
    bm.faces.new((v_bot_c, v_top_c, top_arc[-1], bot_arc[-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh(name, bm, collection, smooth=False)
    bm.free()
    return obj


def _sample_radial_surface_radius(bvh, bcenter, dir_xy, z_val, max_probe_rad):
    """Casts an inward ray toward central Z-axis at height `z_val` along `dir_xy`."""
    d = Vector((dir_xy.x, dir_xy.y, 0.0)).normalized()
    origin = Vector((bcenter.x + d.x * max_probe_rad, bcenter.y + d.y * max_probe_rad, z_val))
    loc, _, _, _ = bvh.ray_cast(origin, -d, max_probe_rad * 1.15)
    if loc is None:
        return None
    return math.hypot(loc.x - bcenter.x, loc.y - bcenter.y)


# ==============================================================================
# SECTION 5.2: LEAKPROOF COMPACT STAND, RIM LIP, HANGING COLLAR, RIBS & 3-WAY KEYS
# ==============================================================================

def _build_compact_casting_stand_object(context, target, shell_bvh, bmin, bmax, bmin_env_z, bcenter, bsize, collection):
    """
    Creates a compact, support-free 45-degree lofted flat casting stand sized to
    the lower head-dome contour. In `CLOSED_PLINTH` mode, enforces a solid >= 3.6mm
    neck wall around the pour tunnel & counterbore so the pour port NEVER breaches
    the outer shell wall.
    Returns `(stand_obj, z_bot, cradle_rad, r_top)`.
    """
    props = context.scene.moldcraft_props
    is_closed = (props.pour_system_mode == "CLOSED_PLINTH")
    is_closed_cb = (is_closed and props.add_pour_counterbore)
    extra_drop = mm_to_bu(context, 5.8 if is_closed_cb else (4.2 if is_closed else 3.2), target)
    height = max(bmax.z - bmin.z, mm_to_bu(context, 20.0, target))
    max_probe = max(bsize.x, bsize.y) * 0.95 + mm_to_bu(context, 25.0, target)
    z_bot = bmin.z - extra_drop

    # Minimum solid radii required to encase pour port + counterbore without leaks
    min_r_top_port = mm_to_bu(context, 6.0, target)
    min_r_base_port = mm_to_bu(context, 14.0, target)
    if is_closed:
        r_pour_in = mm_to_bu(context, props.pour_port_dia_mm * 0.5, target)
        r_pour_out = r_pour_in * 1.22
        r_cb = (r_pour_out + mm_to_bu(context, 2.2, target)) if is_closed_cb else r_pour_out
        min_r_top_port = r_pour_out + mm_to_bu(context, 3.8, target)
        min_r_base_port = r_cb + mm_to_bu(context, 4.4, target)

    sampled = []
    for frac in (0.14, 0.24):
        z_chk = bmin.z + (height * frac)
        for i in range(24):
            ang = (2.0 * math.pi * i) / 24.0
            rh = _sample_radial_surface_radius(shell_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_chk, max_probe)
            if rh is not None:
                sampled.append(rh)

    if sampled:
        sampled.sort()
        r_p25 = sampled[len(sampled) // 4]
        r_p75 = sampled[(len(sampled) * 3) // 4]
        cradle_rad = max(min_r_base_port, min(r_p75 * 0.88, r_p25 * 1.18))
        r_top = max(min_r_top_port, min(cradle_rad * 0.88, r_p25 * 0.88))
    else:
        cradle_rad = max(min_r_base_port, min(bsize.x, bsize.y) * 0.30)
        r_top = max(min_r_top_port, cradle_rad * 0.78)

    if r_top > cradle_rad:
        cradle_rad = r_top

    dr = max(0.0, cradle_rad - r_top)
    min_loft_h = max(extra_drop + mm_to_bu(context, 5.5, target), dr / 0.92)
    z_top = min(bmin.z + height * 0.48, z_bot + min_loft_h)
    # In Closed-Plinth mode, ensure solid stand neck extends comfortably above cavity floor
    if is_closed:
        z_top = max(z_top, min(bmin.z + height * 0.50, bmin_env_z + mm_to_bu(context, 6.5, target)))

    avail_dz = max(z_top - z_bot, mm_to_bu(context, 4.0, target))
    if (cradle_rad - r_top) > (avail_dz * 0.92):
        cradle_rad = r_top + (avail_dz * 0.92)

    bm = bmesh.new()
    _add_frustum_to_bmesh(
        bm,
        Vector((bcenter.x, bcenter.y, z_bot)),
        Vector((bcenter.x, bcenter.y, z_top)),
        cradle_rad,
        r_top,
        segments=48,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh("__MC_CastingStand", bm, collection, smooth=False)
    bm.free()
    return obj, z_bot, cradle_rad, r_top


def _build_reinforced_bed_rim_lip_object(context, target, shell_bvh, bmin, bmax, bcenter, bsize, collection):
    """Creates a continuous 45-degree chamfered stiffening collar around the open pour mouth (+Z_max)."""
    props = context.scene.moldcraft_props
    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    lip_w = mm_to_bu(context, props.rim_lip_width_mm, target)
    if props.add_rim_hanging_lip:
        min_lip_for_hang = max(mm_to_bu(context, 2.6, target), mm_to_bu(context, 4.4, target) - shell_w)
        lip_w = max(lip_w, min_lip_for_hang)

    lip_flat_h = mm_to_bu(context, 2.4, target)
    lip_taper_h = lip_w * 1.05
    embed = min(mm_to_bu(context, 1.6, target), shell_w * 0.65)

    z_top = bmax.z
    z_mid = bmax.z - lip_flat_h
    z_bot = bmax.z - lip_flat_h - lip_taper_h
    if z_bot <= bmin.z + mm_to_bu(context, 4.0, target):
        return None

    max_probe = max(bsize.x, bsize.y) * 0.95 + mm_to_bu(context, 25.0, target)
    segs = 64
    z_probe = bmax.z - mm_to_bu(context, 1.5, target)

    radii = []
    valid = 0
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        rh = _sample_radial_surface_radius(shell_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_probe, max_probe)
        if rh is not None:
            valid += 1
        radii.append(rh)

    if valid < segs // 2:
        return None
    avg_r = sum(r for r in radii if r is not None) / float(valid)
    radii = [r if r is not None else avg_r for r in radii]
    smooth_r = [0.25 * radii[(i - 1) % segs] + 0.50 * radii[i] + 0.25 * radii[(i + 1) % segs] for i in range(segs)]

    bm = bmesh.new()
    min_r = mm_to_bu(context, 2.0, target)
    in_bot, in_top, out_top, out_mid = [], [], [], []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        ca, sa = math.cos(ang), math.sin(ang)
        r_in = max(min_r, smooth_r[i] - embed)
        r_out = smooth_r[i] + lip_w
        in_bot.append(bm.verts.new(Vector((bcenter.x + ca * r_in, bcenter.y + sa * r_in, z_bot))))
        in_top.append(bm.verts.new(Vector((bcenter.x + ca * r_in, bcenter.y + sa * r_in, z_top))))
        out_top.append(bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_top))))
        out_mid.append(bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_mid))))

    for i in range(segs):
        nxt = (i + 1) % segs
        bm.faces.new((in_bot[i], out_mid[i], out_mid[nxt], in_bot[nxt]))
        bm.faces.new((out_mid[i], out_top[i], out_top[nxt], out_mid[nxt]))
        bm.faces.new((out_top[i], in_top[i], in_top[nxt], out_top[nxt]))
        bm.faces.new((in_top[i], in_bot[i], in_bot[nxt], in_top[nxt]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh("__MC_RimLip", bm, collection, smooth=False)
    bm.free()
    return obj


def _build_open_rim_hanging_collar_cutter(context, target, env_bvh, bmax_env, bcenter, bsize_env, collection):
    """Creates a 45-degree chamfered inner rebate at +Z_max so soft 15A silicone hangs without slumping."""
    props = context.scene.moldcraft_props
    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    lip_w = mm_to_bu(context, props.rim_lip_width_mm, target) if props.add_rim_lip else 0.0
    total_rim = shell_w + lip_w
    rebate_w = min(mm_to_bu(context, 2.6, target), max(0.0, total_rim - mm_to_bu(context, 2.0, target)))
    if rebate_w < mm_to_bu(context, 1.2, target):
        return None

    rebate_flat_h = mm_to_bu(context, 2.4, target)
    rebate_taper_h = rebate_w * 1.05
    z_top = bmax_env.z + mm_to_bu(context, 2.0, target)
    z_shelf = bmax_env.z - rebate_flat_h
    z_bot = z_shelf - rebate_taper_h

    max_probe = max(bsize_env.x, bsize_env.y) * 0.95 + mm_to_bu(context, 25.0, target)
    segs = 64
    z_probe = bmax_env.z - mm_to_bu(context, 1.5, target)

    radii = []
    valid = 0
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        rh = _sample_radial_surface_radius(env_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_probe, max_probe)
        if rh is not None:
            valid += 1
        radii.append(rh)

    if valid < segs // 2:
        return None
    avg_r = sum(r for r in radii if r is not None) / float(valid)
    radii = [r if r is not None else avg_r for r in radii]
    smooth_r = [0.25 * radii[(i - 1) % segs] + 0.50 * radii[i] + 0.25 * radii[(i + 1) % segs] for i in range(segs)]

    bm = bmesh.new()
    v_bot_c = bm.verts.new(Vector((bcenter.x, bcenter.y, z_bot)))
    v_top_c = bm.verts.new(Vector((bcenter.x, bcenter.y, z_top)))
    r_bot_v, r_sh_v, r_top_v = [], [], []
    in_pad = mm_to_bu(context, 0.8, target)

    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        ca, sa = math.cos(ang), math.sin(ang)
        r_in = max(mm_to_bu(context, 2.0, target), smooth_r[i] - in_pad)
        r_out = smooth_r[i] + rebate_w
        r_bot_v.append(bm.verts.new(Vector((bcenter.x + ca * r_in, bcenter.y + sa * r_in, z_bot))))
        r_sh_v.append(bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_shelf))))
        r_top_v.append(bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_top))))

    for i in range(segs):
        nxt = (i + 1) % segs
        bm.faces.new((v_bot_c, r_bot_v[nxt], r_bot_v[i]))
        bm.faces.new((r_bot_v[i], r_bot_v[nxt], r_sh_v[nxt], r_sh_v[i]))
        bm.faces.new((r_sh_v[i], r_sh_v[nxt], r_top_v[nxt], r_top_v[i]))
        bm.faces.new((v_top_c, r_top_v[i], r_top_v[nxt]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh("__MC_RimHangingRebate", bm, collection, smooth=False)
    bm.free()
    return obj


def _build_external_ribs_object(context, target, outer_bvh, bmin, bmax, bcenter, bsize, sectors, collection):
    """Creates washer-clear 45-degree chamfered stiffening bands + vertical spine ribs."""
    props = context.scene.moldcraft_props
    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    rib_h = mm_to_bu(context, props.rib_height_mm, target)
    rib_w = mm_to_bu(context, props.rib_width_mm, target)
    embed = min(mm_to_bu(context, 1.2, target), shell_w * 0.55)
    max_probe = max(bsize.x, bsize.y) * 0.95 + mm_to_bu(context, 25.0, target)
    height = max(bmax.z - bmin.z, 1e-5)
    washer_clear_bu = mm_to_bu(context, props.flange_thickness_mm + 9.5, target)

    bm = bmesh.new()
    hz_out = max(rib_w * 0.32, mm_to_bu(context, 0.65, target))
    hz_in = hz_out + rib_h
    min_r_guard = mm_to_bu(context, 2.0, target)

    for frac in (0.32, 0.68):
        z_ring = bmin.z + (height * frac)
        if (z_ring - hz_in) < (bmin.z + mm_to_bu(context, 3.0, target)):
            continue
        if (z_ring + hz_in) > (bmax.z - mm_to_bu(context, 8.0, target)):
            continue

        for sec in sectors:
            r_mid_probe = _sample_radial_surface_radius(outer_bvh, bcenter, sec["pull_dir"], z_ring, max_probe)
            if r_mid_probe is None or r_mid_probe < mm_to_bu(context, 8.0, target):
                continue

            ang_margin = min(math.radians(26.0), washer_clear_bu / max(r_mid_probe, 1e-5))
            a_start = sec["a0_rad"] + ang_margin
            a_end = sec["a1_rad"] - ang_margin
            if (a_end - a_start) < math.radians(14.0):
                continue

            arc_steps = max(8, int(round(math.degrees(a_end - a_start) / 7.5)))
            pts_r = []
            for i in range(arc_steps + 1):
                ang = a_start + (a_end - a_start) * (i / float(arc_steps))
                rh = _sample_radial_surface_radius(outer_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_ring, max_probe)
                pts_r.append((ang, rh))

            valid_r = [r for _, r in pts_r if r is not None]
            if len(valid_r) < 3:
                continue
            avg_r = sum(valid_r) / float(len(valid_r))
            pts_r = [(ang, r if r is not None else avg_r) for ang, r in pts_r]

            rings = []
            n_pts = len(pts_r)
            for i, (ang, r_val) in enumerate(pts_r):
                ca, sa = math.cos(ang), math.sin(ang)
                r_in = max(min_r_guard, r_val - embed)
                end_scale = 0.12 if (i == 0 or i == n_pts - 1) else 1.0
                r_out = r_val + (rib_h * end_scale)
                hz_o = hz_out * (0.45 if end_scale < 0.5 else 1.0)
                hz_i = hz_o + (rib_h * end_scale)
                rings.append((
                    bm.verts.new(Vector((bcenter.x + ca * r_in, bcenter.y + sa * r_in, z_ring - hz_i))),
                    bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_ring - hz_o))),
                    bm.verts.new(Vector((bcenter.x + ca * r_out, bcenter.y + sa * r_out, z_ring + hz_o))),
                    bm.verts.new(Vector((bcenter.x + ca * r_in, bcenter.y + sa * r_in, z_ring + hz_i))),
                ))

            for i in range(len(rings) - 1):
                a, b = rings[i], rings[i + 1]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm.faces.new((a[k], a[kn], b[kn], b[k]))
            bm.faces.new(tuple(reversed(rings[0])))
            bm.faces.new(tuple(rings[-1]))

    z_samples = 16
    z_lo = bmin.z + height * 0.10
    z_hi = bmax.z - height * 0.06
    for sec in sectors:
        pdir = sec["pull_dir"]
        perp = Vector((-pdir.y, pdir.x, 0.0)).normalized()
        hw = rib_w * 0.5
        profile_rings = []
        for j in range(z_samples):
            z_val = z_lo + (z_hi - z_lo) * (j / float(z_samples - 1))
            r_hit = _sample_radial_surface_radius(outer_bvh, bcenter, pdir, z_val, max_probe)
            if r_hit is None:
                continue
            r_in = max(min_r_guard, r_hit - embed)
            end_taper = 1.0 if (0 < j < z_samples - 1) else 0.15
            r_out_eff = r_in + ((r_hit + rib_h) - r_in) * end_taper
            c_in = Vector((bcenter.x + pdir.x * r_in, bcenter.y + pdir.y * r_in, z_val))
            c_out = Vector((bcenter.x + pdir.x * r_out_eff, bcenter.y + pdir.y * r_out_eff, z_val))
            profile_rings.append((
                bm.verts.new(c_in - (perp * hw)),
                bm.verts.new(c_out - (perp * (hw * 0.68))),
                bm.verts.new(c_out + (perp * (hw * 0.68))),
                bm.verts.new(c_in + (perp * hw)),
            ))
        if len(profile_rings) >= 2:
            for j in range(len(profile_rings) - 1):
                a, b = profile_rings[j], profile_rings[j + 1]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm.faces.new((a[k], a[kn], b[kn], b[k]))
            bm.faces.new(tuple(reversed(profile_rings[0])))
            bm.faces.new(tuple(profile_rings[-1]))

    if len(bm.faces) == 0:
        bm.free()
        return None

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh("__MC_ExternalRibs", bm, collection, smooth=False)
    bm.free()
    return obj


def _build_3way_silicone_keys(
    context,
    target,
    env_bvh,
    master_bvh,
    bmin_env,
    bmax_env,
    bcenter,
    bsize_env,
    sectors,
    collection,
):
    """
    Generates leakproof, per-sector 3-Way Silicone Locking Keys:
      - RECESSED_DIMPLES / LOCKING_GROOVE: Returns `(blister_union_obj, pockets_by_sector_dict, {})`.
        Uses coaxial solid frustum blisters (`>= 2.4 mm` backing on every side & cap),
        radius-aware seam keep-out, strict pull-axis alignment, and fold checks so
        recessed keys NEVER punch through thin Eco shells or clip parting seams.
      - PROTRUDING_BUMPS: Returns `(None, {}, bumps_by_sector_dict)`.
      - NONE: Returns `(None, {}, {})`.
    """
    props = context.scene.moldcraft_props
    style = props.silicone_key_style
    if style == "NONE":
        return None, {}, {}

    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    key_r = mm_to_bu(context, props.key_radius_mm, target)
    spacing = mm_to_bu(context, props.key_spacing_mm, target)
    max_probe = max(bsize_env.x, bsize_env.y) * 0.95 + mm_to_bu(context, 25.0, target)
    base_seam_guard = math.radians(24.0)

    z_margin = mm_to_bu(context, 15.0, target)
    z_lo = bmin_env.z + z_margin
    z_hi = bmax_env.z - z_margin
    if z_hi <= z_lo:
        return None, {}, {}

    # STYLE 1: COAXIAL BLISTER-BACKED RECESSED DIMPLES (BEST FOR 15A)
    if style == "RECESSED_DIMPLES":
        pocket_depth = min(key_r * 0.72, mm_to_bu(context, 2.2, target))
        mouth_r = key_r * 0.90
        tip_r = key_r * 0.48
        wall_pad = max(shell_w * 1.25, mm_to_bu(context, 2.4, target))
        blister_r0 = mouth_r + wall_pad
        blister_r1 = tip_r + (wall_pad * 0.90)
        num_z = max(2, int((z_hi - z_lo) / max(spacing, 1e-5)) + 1)

        bm_blister = bmesh.new()
        pockets_by_sector = {}
        placed_total = 0

        for sec in sectors:
            pull_dir = sec["pull_dir"]
            bm_sec_p = bmesh.new()
            placed_sec = 0

            for iz in range(num_z):
                z_val = z_lo + ((z_hi - z_lo) * (iz / float(max(1, num_z - 1))))
                r_sample = _sample_radial_surface_radius(env_bvh, bcenter, pull_dir, z_val, max_probe)
                if r_sample is None or r_sample < mm_to_bu(context, 10.0, target):
                    continue

                # Radius-aware seam guard keeps blisters completely clear of flanges even on narrow necks
                ang_guard = max(base_seam_guard, (blister_r0 + mm_to_bu(context, 3.0, target)) / max(r_sample, 1e-5))
                a_start = sec["a0_rad"] + ang_guard
                a_end = sec["a1_rad"] - ang_guard
                if a_end <= a_start:
                    continue

                n_ang = max(1, int((r_sample * (a_end - a_start)) / max(spacing, 1e-5)))

                for ia in range(n_ang):
                    ang = a_start + (a_end - a_start) * ((ia + 0.5) / float(n_ang))
                    d = Vector((math.cos(ang), math.sin(ang), 0.0))
                    origin = Vector((bcenter.x + d.x * max_probe, bcenter.y + d.y * max_probe, z_val))
                    loc, nrm, _, _ = env_bvh.ray_cast(origin, -d, max_probe * 1.15)
                    if loc is None:
                        continue

                    out_n = nrm.normalized() if (nrm and nrm.length > 1e-6) else d
                    if out_n.dot(d) < 0.0:
                        out_n = -out_n
                    # Require clean pull-axis wall alignment & skip steep horizontal domes/ceilings
                    if out_n.dot(pull_dir) < 0.62 or abs(out_n.z) > 0.60:
                        continue

                    p_inner = loc - (pull_dir * mm_to_bu(context, 0.55, target))
                    p_outer = loc + (pull_dir * pocket_depth)

                    # Ensure outer pocket tip stays strictly outside any adjacent cavity fold
                    near_loc, _, _, near_dist = env_bvh.find_nearest(p_outer)
                    if near_loc is not None and near_dist < (pocket_depth * 0.65):
                        continue

                    _add_frustum_to_bmesh(bm_sec_p, p_inner, p_outer, mouth_r, tip_r, segments=16)

                    # Coaxial solid frustum blister guarantees >= 2.2 mm wall around every pocket edge & cap
                    b_in = loc - (pull_dir * mm_to_bu(context, 1.4, target))
                    b_out = p_outer + (pull_dir * (wall_pad * 0.92))
                    _add_frustum_to_bmesh(bm_blister, b_in, b_out, blister_r0, blister_r1, segments=16)

                    placed_sec += 1
                    placed_total += 1

            if placed_sec > 0:
                bmesh.ops.recalc_face_normals(bm_sec_p, faces=bm_sec_p.faces)
                pockets_by_sector[sec["index"]] = create_mesh_object_from_bmesh(
                    f"__MC_KeyPockets_{sec['index']}", bm_sec_p, collection, smooth=False
                )
            bm_sec_p.free()

        if placed_total == 0:
            bm_blister.free()
            return None, {}, {}

        bmesh.ops.recalc_face_normals(bm_blister, faces=bm_blister.faces)
        blister_obj = create_mesh_object_from_bmesh("__MC_KeyBlisters", bm_blister, collection, smooth=False)
        bm_blister.free()
        return blister_obj, pockets_by_sector, {}

    # STYLE 2: CONTINUOUS RECESSED LOCKING RING GROOVE (PER-SECTOR)
    if style == "LOCKING_GROOVE":
        groove_d = min(key_r * 0.72, mm_to_bu(context, 2.2, target))
        hz_mouth = groove_d * 1.15
        hz_back = max(mm_to_bu(context, 0.65, target), groove_d * 0.35)
        blister_extra = max(shell_w * 1.25, mm_to_bu(context, 2.4, target))

        span_z = z_hi - z_lo
        ring_zs = [z_lo + span_z * 0.50] if span_z < mm_to_bu(context, 48.0, target) else [
            z_lo + span_z * 0.32, z_lo + span_z * 0.68
        ]

        bm_blister = bmesh.new()
        pockets_by_sector = {}
        placed_total = 0

        for sec in sectors:
            bm_sec_g = bmesh.new()
            placed_sec = 0

            for z_ring in ring_zs:
                r_mid_g = _sample_radial_surface_radius(env_bvh, bcenter, sec["pull_dir"], z_ring, max_probe)
                if r_mid_g is None or r_mid_g < mm_to_bu(context, 10.0, target):
                    continue
                ang_guard = max(base_seam_guard, mm_to_bu(context, 8.5, target) / max(r_mid_g, 1e-5))
                a_start = sec["a0_rad"] + ang_guard
                a_end = sec["a1_rad"] - ang_guard
                if (a_end - a_start) < math.radians(18.0):
                    continue

                arc_steps = max(8, int(round(math.degrees(a_end - a_start) / 8.0)))
                pts_r = []
                for i in range(arc_steps + 1):
                    ang = a_start + (a_end - a_start) * (i / float(arc_steps))
                    rh = _sample_radial_surface_radius(env_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_ring, max_probe)
                    if rh is not None:
                        pts_r.append((ang, rh))
                if len(pts_r) < 3:
                    continue

                g_rings, b_rings = [], []
                n_pts = len(pts_r)
                in_over = mm_to_bu(context, 0.85, target)
                b_in_embed = mm_to_bu(context, 1.2, target)

                for i, (ang, r_val) in enumerate(pts_r):
                    ca, sa = math.cos(ang), math.sin(ang)
                    taper = 0.25 if (i == 0 or i == n_pts - 1) else 1.0
                    d_eff = groove_d * taper

                    r_g0 = max(mm_to_bu(context, 2.0, target), r_val - in_over)
                    r_g1 = r_val + d_eff
                    g_rings.append((
                        bm_sec_g.verts.new(Vector((bcenter.x + ca * r_g0, bcenter.y + sa * r_g0, z_ring - hz_mouth))),
                        bm_sec_g.verts.new(Vector((bcenter.x + ca * r_g1, bcenter.y + sa * r_g1, z_ring - hz_back))),
                        bm_sec_g.verts.new(Vector((bcenter.x + ca * r_g1, bcenter.y + sa * r_g1, z_ring + hz_back))),
                        bm_sec_g.verts.new(Vector((bcenter.x + ca * r_g0, bcenter.y + sa * r_g0, z_ring + hz_mouth))),
                    ))

                    r_b0 = max(mm_to_bu(context, 2.0, target), r_val - b_in_embed)
                    r_b1 = r_val + d_eff + blister_extra
                    hz_b_out = hz_back + (blister_extra * 0.65)
                    hz_b_in = hz_b_out + (d_eff + blister_extra) * 0.85
                    b_rings.append((
                        bm_blister.verts.new(Vector((bcenter.x + ca * r_b0, bcenter.y + sa * r_b0, z_ring - hz_b_in))),
                        bm_blister.verts.new(Vector((bcenter.x + ca * r_b1, bcenter.y + sa * r_b1, z_ring - hz_b_out))),
                        bm_blister.verts.new(Vector((bcenter.x + ca * r_b1, bcenter.y + sa * r_b1, z_ring + hz_b_out))),
                        bm_blister.verts.new(Vector((bcenter.x + ca * r_b0, bcenter.y + sa * r_b0, z_ring + hz_b_in))),
                    ))

                for bm_t, r_list in ((bm_sec_g, g_rings), (bm_blister, b_rings)):
                    for i in range(len(r_list) - 1):
                        a, b = r_list[i], r_list[i + 1]
                        for k in range(4):
                            kn = (k + 1) % 4
                            bm_t.faces.new((a[k], a[kn], b[kn], b[k]))
                    bm_t.faces.new(tuple(reversed(r_list[0])))
                    bm_t.faces.new(tuple(r_list[-1]))
                placed_sec += 1
                placed_total += 1

            if placed_sec > 0:
                bmesh.ops.recalc_face_normals(bm_sec_g, faces=bm_sec_g.faces)
                pockets_by_sector[sec["index"]] = create_mesh_object_from_bmesh(
                    f"__MC_LockingGrooves_{sec['index']}", bm_sec_g, collection, smooth=False
                )
            bm_sec_g.free()

        if placed_total == 0:
            bm_blister.free()
            return None, {}, {}

        bmesh.ops.recalc_face_normals(bm_blister, faces=bm_blister.faces)
        blister_obj = create_mesh_object_from_bmesh("__MC_GrooveBlisters", bm_blister, collection, smooth=False)
        bm_blister.free()
        return blister_obj, pockets_by_sector, {}

    # STYLE 3: PROTRUDING INWARD BUMPS (BUILT STRICTLY PER SECTOR)
    cushion_bu = mm_to_bu(context, get_silicone_min_key_cushion_mm(props), target)
    min_master_clear = cushion_bu + key_r
    num_z = max(2, int((z_hi - z_lo) / max(spacing, 1e-5)) + 1)
    bumps_by_sector = {}

    for sec in sectors:
        a_start = sec["a0_rad"] + base_seam_guard
        a_end = sec["a1_rad"] - base_seam_guard
        if a_end <= a_start:
            continue
        pull_dir = sec["pull_dir"]
        bm_sec = bmesh.new()
        placed_sec = 0

        for iz in range(num_z):
            z_val = z_lo + ((z_hi - z_lo) * (iz / float(max(1, num_z - 1))))
            r_sample = _sample_radial_surface_radius(env_bvh, bcenter, pull_dir, z_val, max_probe)
            if r_sample is None:
                continue
            n_ang = max(1, int((r_sample * (a_end - a_start)) / max(spacing, 1e-5)))

            for ia in range(n_ang):
                ang = a_start + (a_end - a_start) * ((ia + 0.5) / float(n_ang))
                d = Vector((math.cos(ang), math.sin(ang), 0.0))
                origin = Vector((bcenter.x + d.x * max_probe, bcenter.y + d.y * max_probe, z_val))
                loc, nrm, _, _ = env_bvh.ray_cast(origin, -d, max_probe * 1.15)
                if loc is None:
                    continue
                out_n = nrm.normalized() if (nrm and nrm.length > 1e-6) else d
                if out_n.dot(d) < 0.0:
                    out_n = -out_n
                if out_n.dot(pull_dir) < 0.52 or abs(out_n.z) > 0.65:
                    continue
                key_center = loc + (out_n * (key_r * 0.12))
                m_loc, _, _, m_dist = master_bvh.find_nearest(key_center)
                if m_loc is not None and m_dist < min_master_clear:
                    continue
                _add_uv_sphere_to_bmesh(bm_sec, key_center, key_r, u_segs=12, v_segs=7)
                placed_sec += 1

        if placed_sec > 0:
            bmesh.ops.recalc_face_normals(bm_sec, faces=bm_sec.faces)
            bumps_by_sector[sec["index"]] = create_mesh_object_from_bmesh(
                f"__MC_SiliconeBumps_{sec['index']}", bm_sec, collection, smooth=True
            )
        bm_sec.free()

    return None, {}, bumps_by_sector


def _build_back_slit_guide_ridge_object(
    context,
    target,
    env_bvh,
    master_bvh,
    bmin_env,
    bmax_env,
    bcenter,
    bsize_env,
    sectors,
    collection,
):
    """
    Creates either a self-locking ZIG-ZAG WAVE or STRAIGHT rear cut-guide ridge
    and returns `(ridge_obj, owner_sector_index)` so it unions strictly onto its
    own shell half with zero floating fragments on other halves.
    """
    props = context.scene.moldcraft_props
    if props.back_slit_style == "NONE":
        return None, -1

    ridge_h = mm_to_bu(context, props.back_slit_ridge_mm, target)
    ridge_w = mm_to_bu(context, max(1.5, props.back_slit_ridge_mm * 1.25), target)
    embed = mm_to_bu(context, 1.2, target)
    min_master_clear = mm_to_bu(context, get_silicone_min_key_cushion_mm(props), target) + ridge_h

    back_dir = (-get_front_axis_vector(props.front_axis)).normalized()
    back_ang = math.atan2(back_dir.y, back_dir.x)

    for sec in sectors:
        seam_ang = math.atan2(sec["seam0_dir"].y, sec["seam0_dir"].x)
        diff = abs(((back_ang - seam_ang + math.pi) % (2.0 * math.pi)) - math.pi)
        if diff < math.radians(14.0):
            back_ang += math.radians(18.0)
            back_dir = Vector((math.cos(back_ang), math.sin(back_ang), 0.0)).normalized()
            break

    owner_idx = _classify_point_sector(
        bcenter + back_dir, bcenter, len(sectors), math.radians(props.split_azimuth_deg)
    )

    max_probe = max(bsize_env.x, bsize_env.y) * 0.95 + mm_to_bu(context, 25.0, target)
    z_lo = bmin_env.z + mm_to_bu(context, 10.0, target)
    z_hi = bmax_env.z - mm_to_bu(context, 5.0, target)
    if z_hi <= z_lo:
        return None, -1

    is_zigzag = (props.back_slit_style == "ZIGZAG")
    wave_amp_bu = mm_to_bu(context, 2.0, target) if is_zigzag else 0.0
    wave_cycles = max(2.0, min(4.0, (z_hi - z_lo) / mm_to_bu(context, 26.0, target)))
    samples = 34 if is_zigzag else 18

    r_mid_est = _sample_radial_surface_radius(env_bvh, bcenter, back_dir, 0.5 * (z_lo + z_hi), max_probe)
    r_mid_est = max(r_mid_est or mm_to_bu(context, 25.0, target), mm_to_bu(context, 10.0, target))
    ang_amp = min(math.radians(7.0), wave_amp_bu / r_mid_est)

    rings = []
    hw = ridge_w * 0.5

    for j in range(samples):
        t = j / float(samples - 1)
        z_val = z_lo + ((z_hi - z_lo) * t)
        env_fade = math.sin(math.pi * t)
        ang_j = back_ang + (ang_amp * math.sin(2.0 * math.pi * wave_cycles * t) * env_fade)
        d_j = Vector((math.cos(ang_j), math.sin(ang_j), 0.0)).normalized()
        perp_j = Vector((-d_j.y, d_j.x, 0.0)).normalized()

        origin = Vector((bcenter.x + d_j.x * max_probe, bcenter.y + d_j.y * max_probe, z_val))
        loc, _, _, _ = env_bvh.ray_cast(origin, -d_j, max_probe * 1.15)
        if loc is None:
            continue

        tip_pt = loc - (d_j * ridge_h)
        m_loc, _, _, m_dist = master_bvh.find_nearest(tip_pt)
        if m_loc is not None and m_dist < min_master_clear:
            continue

        root_pt = loc + (d_j * embed)
        rings.append((root_pt, tip_pt, perp_j))

    if len(rings) < 2:
        return None, -1

    bm = bmesh.new()
    quad_rings = []
    for root_pt, tip_pt, perp_j in rings:
        quad_rings.append((
            bm.verts.new(root_pt - (perp_j * hw)),
            bm.verts.new(tip_pt - (perp_j * (hw * 0.30))),
            bm.verts.new(tip_pt + (perp_j * (hw * 0.30))),
            bm.verts.new(root_pt + (perp_j * hw)),
        ))

    for j in range(len(quad_rings) - 1):
        a, b = quad_rings[j], quad_rings[j + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((a[k], a[kn], b[kn], b[k]))
    bm.faces.new(tuple(reversed(quad_rings[0])))
    bm.faces.new(tuple(quad_rings[-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = create_mesh_object_from_bmesh("__MC_BackSlitRidge", bm, collection, smooth=False)
    bm.free()
    return obj, owner_idx


# ==============================================================================
# SECTION 5.3: FLANGES, FLASH TROUGH, POKA-YOKE PINS & STRAP/CLIP/BOLT HARDWARE
# ==============================================================================

def _build_contoured_flange_and_hardware_plan(
    context,
    target,
    post_cradle_bvh,
    bmin_z,
    bmax_z,
    bcenter,
    bsize,
    seam_dir,
    seam_index=0,
):
    """Samples outer shell contour along `seam_dir` and plans stations for fasteners, pins & sealing."""
    props = context.scene.moldcraft_props
    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    flange_w = mm_to_bu(context, props.flange_width_mm, target)
    # Bury inner flange root well inside the cavity before hollowing -> cavity_cutter trims it 100% flush!
    deep_embed = max(mm_to_bu(context, 6.5, target), shell_w + mm_to_bu(context, 3.8, target))
    max_probe = max(bsize.x, bsize.y) * 0.95 + mm_to_bu(context, 34.0, target)

    n_profile = 36
    raw_hits = []
    for i in range(n_profile):
        t = i / float(n_profile - 1)
        z_val = bmin_z + ((bmax_z - bmin_z) * t)
        z_probe = min(bmax_z - mm_to_bu(context, 0.35, target), max(bmin_z + mm_to_bu(context, 0.35, target), z_val))
        r_hit = _sample_radial_surface_radius(post_cradle_bvh, bcenter, seam_dir, z_probe, max_probe)
        raw_hits.append((z_val, r_hit))

    valid_vals = [r for _, r in raw_hits if r is not None]
    fallback_r = (sum(valid_vals) / float(len(valid_vals))) if valid_vals else (max(bsize.x, bsize.y) * 0.38)
    hits_clean = [(z_val, r_hit if r_hit is not None else fallback_r) for z_val, r_hit in raw_hits]

    min_r_in_guard = mm_to_bu(context, 1.8, target)
    min_r_out_guard = min_r_in_guard + flange_w

    # Use local min across neighbors for r_in (no stepped shelves on inward shoulders)
    # and local max for r_hit_safe (flash trough & seal bead never graze the shell wall)
    r_in_arr = []
    r_hit_safe_arr = []
    r_out_arr = []
    for i in range(n_profile):
        r_prev = hits_clean[max(0, i - 1)][1]
        r_curr = hits_clean[i][1]
        r_next = hits_clean[min(n_profile - 1, i + 1)][1]
        r_in_arr.append(max(min_r_in_guard, min(r_prev, r_curr, r_next) - deep_embed))
        r_hit_safe = max(r_prev, r_curr, r_next)
        r_hit_safe_arr.append(r_hit_safe)
        r_out_arr.append(max(min_r_out_guard, r_hit_safe + flange_w))

    # Two outward-preserving smoothing passes on outer flange edge for crisp flat hardware seats
    r_out_smooth = list(r_out_arr)
    for _ in range(2):
        r_out_smooth = [
            max(
                r_out_arr[i],
                0.25 * r_out_smooth[max(0, i - 1)] + 0.50 * r_out_smooth[i] + 0.25 * r_out_smooth[min(n_profile - 1, i + 1)],
            )
            for i in range(n_profile)
        ]

    smooth_profile = [
        (hits_clean[i][0], r_in_arr[i], r_hit_safe_arr[i], r_out_smooth[i])
        for i in range(n_profile)
    ]

    def eval_profile(z_q):
        if z_q <= smooth_profile[0][0]:
            return smooth_profile[0][1], smooth_profile[0][2], smooth_profile[0][3]
        if z_q >= smooth_profile[-1][0]:
            return smooth_profile[-1][1], smooth_profile[-1][2], smooth_profile[-1][3]
        for i in range(len(smooth_profile) - 1):
            z0, ri0, rh0, ro0 = smooth_profile[i]
            z1, ri1, rh1, ro1 = smooth_profile[i + 1]
            if z0 <= z_q <= z1:
                u = (z_q - z0) / max(z1 - z0, 1e-8)
                return ri0 + (ri1 - ri0) * u, rh0 + (rh1 - rh0) * u, ro0 + (ro1 - ro0) * u
        return smooth_profile[-1][1], smooth_profile[-1][2], smooth_profile[-1][3]

    margin_z = mm_to_bu(context, 9.5, target)
    z_lo = bmin_z + margin_z
    z_hi = bmax_z - margin_z
    spacing = mm_to_bu(context, props.fastener_spacing_mm, target)

    pin_stations, fastener_stations = [], []
    if z_hi > z_lo:
        span_z = z_hi - z_lo
        n_fasteners = max(2, int(round(span_z / max(spacing, 1e-5))) + 1)
        for i in range(n_fasteners):
            z_f = z_lo + (span_z * (i / float(max(1, n_fasteners - 1))))
            ri, rh, ro = eval_profile(z_f)
            fastener_stations.append((z_f, ro - (flange_w * 0.44), ri, rh, ro))

        for i in range(len(fastener_stations) - 1):
            z_p = 0.5 * (fastener_stations[i][0] + fastener_stations[i + 1][0])
            if props.poka_yoke_pins and seam_index == 0 and i == (len(fastener_stations) - 2):
                half_gap = 0.5 * (fastener_stations[i + 1][0] - fastener_stations[i][0])
                z_p += min(mm_to_bu(context, 3.5, target), max(0.0, half_gap - mm_to_bu(context, 6.5, target)))
            ri, rh, ro = eval_profile(z_p)
            pin_stations.append((z_p, ro - (flange_w * 0.44), ri, rh, ro))

        if len(pin_stations) < 2 and span_z > mm_to_bu(context, 14.0, target):
            pin_stations = []
            for idx_f, frac in enumerate((0.30, 0.70)):
                z_p = z_lo + (span_z * frac)
                if props.poka_yoke_pins and seam_index == 0 and idx_f == 1:
                    z_p = min(z_hi - mm_to_bu(context, 4.0, target), z_p + mm_to_bu(context, 3.0, target))
                ri, rh, ro = eval_profile(z_p)
                pin_stations.append((z_p, ro - (flange_w * 0.44), ri, rh, ro))

    return {
        "profile": smooth_profile,
        "pin_stations": pin_stations,
        "fastener_stations": fastener_stations,
        "z_min": bmin_z,
        "z_max": bmax_z,
    }


def _create_flange_fin_object(
    context,
    target,
    name,
    collection,
    bcenter,
    seam_dir,
    side_normal,
    flange_thick_bu,
    plan,
    seam_overshoot_bu=0.0,
    add_gussets=True,
):
    """Builds a contoured mating flange with optional tapered root & true 45-deg buttress gussets."""
    profile = plan["profile"]
    sdir = seam_dir.normalized()
    snorm = side_normal.normalized()
    root_extra_t = flange_thick_bu * 0.35 if add_gussets else 0.0
    root_taper_r = mm_to_bu(context, 3.0, target)

    bm = bmesh.new()
    rings = []

    if add_gussets:
        for z_val, r_in, r_hit, r_out in profile:
            r_shoulder = min(r_out - mm_to_bu(context, 7.0, target), r_hit + root_taper_r)
            r_shoulder = max(r_in + mm_to_bu(context, 0.6, target), r_shoulder)
            rings.append((
                bm.verts.new(Vector((bcenter.x + sdir.x * r_in, bcenter.y + sdir.y * r_in, z_val)) - (snorm * seam_overshoot_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_out, bcenter.y + sdir.y * r_out, z_val)) - (snorm * seam_overshoot_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_out, bcenter.y + sdir.y * r_out, z_val)) + (snorm * flange_thick_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_shoulder, bcenter.y + sdir.y * r_shoulder, z_val)) + (snorm * flange_thick_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_in, bcenter.y + sdir.y * r_in, z_val)) + (snorm * (flange_thick_bu + root_extra_t))),
            ))
    else:
        for z_val, r_in, _, r_out in profile:
            rings.append((
                bm.verts.new(Vector((bcenter.x + sdir.x * r_in, bcenter.y + sdir.y * r_in, z_val)) - (snorm * seam_overshoot_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_out, bcenter.y + sdir.y * r_out, z_val)) - (snorm * seam_overshoot_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_out, bcenter.y + sdir.y * r_out, z_val)) + (snorm * flange_thick_bu)),
                bm.verts.new(Vector((bcenter.x + sdir.x * r_in, bcenter.y + sdir.y * r_in, z_val)) + (snorm * flange_thick_bu)),
            ))

    n_ring = len(rings[0])
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            bm.faces.new((a[k], a[kn], b[kn], b[k]))
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(tuple(rings[-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    flange_obj = create_mesh_object_from_bmesh(name, bm, collection, smooth=False)
    bm.free()

    if add_gussets and plan["pin_stations"]:
        gusset_t = mm_to_bu(context, 2.5, target)
        gusset_max_ext = mm_to_bu(context, 5.2, target)
        washer_r_guard = mm_to_bu(context, 6.0, target)
        z_up = Vector((0.0, 0.0, 1.0))
        hz = gusset_t * 0.5
        bm_g = bmesh.new()
        has_g = False

        for z_p, _, r_in, r_hit, r_out in plan["pin_stations"]:
            z_room = min(
                z_p - (plan["z_min"] + mm_to_bu(context, 1.0, target)),
                (plan["z_max"] - mm_to_bu(context, 1.0, target)) - z_p,
            )
            for z_f, _, _, _, _ in plan["fastener_stations"]:
                z_room = min(z_room, abs(z_p - z_f) - washer_r_guard)

            max_45_ext = z_room - hz
            if max_45_ext < mm_to_bu(context, 1.6, target):
                continue

            shell_anchor = min(mm_to_bu(context, 1.4, target), mm_to_bu(context, context.scene.moldcraft_props.shell_wall_mm * 0.55, target))
            r_g_in = max(r_in + mm_to_bu(context, 0.3, target), r_hit - shell_anchor)
            r_g_out = min(r_out - mm_to_bu(context, 1.8, target), r_hit + gusset_max_ext)
            rad_avail = r_g_out - r_g_in
            if rad_avail < mm_to_bu(context, 2.0, target):
                continue

            g_ext = min(gusset_max_ext, rad_avail * 0.90, max_45_ext)
            z_root_half = hz + g_ext

            p_base_in = Vector((bcenter.x + sdir.x * r_g_in, bcenter.y + sdir.y * r_g_in, z_p)) + (snorm * (flange_thick_bu - mm_to_bu(context, 0.6, target)))
            p_base_out = Vector((bcenter.x + sdir.x * r_g_out, bcenter.y + sdir.y * r_g_out, z_p)) + (snorm * (flange_thick_bu - mm_to_bu(context, 0.6, target)))
            p_apex = p_base_in + (snorm * (g_ext + mm_to_bu(context, 0.6, target)))

            v_b0 = bm_g.verts.new(p_base_in - (z_up * z_root_half))
            v_b1 = bm_g.verts.new(p_base_out - (z_up * hz))
            v_b2 = bm_g.verts.new(p_apex - (z_up * hz))
            v_t0 = bm_g.verts.new(p_base_in + (z_up * z_root_half))
            v_t1 = bm_g.verts.new(p_base_out + (z_up * hz))
            v_t2 = bm_g.verts.new(p_apex + (z_up * hz))

            bm_g.faces.new((v_b0, v_b2, v_b1))
            bm_g.faces.new((v_t0, v_t1, v_t2))
            bm_g.faces.new((v_b0, v_b1, v_t1, v_t0))
            bm_g.faces.new((v_b1, v_b2, v_t2, v_t1))
            bm_g.faces.new((v_b2, v_b0, v_t0, v_t2))
            has_g = True

        if has_g:
            bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
            g_obj = create_mesh_object_from_bmesh(f"{name}_Gussets", bm_g, collection, smooth=False)
            bm_g.free()
            apply_boolean_op(flange_obj, g_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(g_obj)
        else:
            bm_g.free()

    return flange_obj


def _get_safe_pin_height_mm(props):
    """Hardware guard: guarantees blind sockets preserve >= 1.1 mm solid flange backing."""
    max_safe_pin = max(1.4, props.flange_thickness_mm - (props.pin_tolerance_mm * 1.5) - 1.1)
    return min(props.pin_height_mm, max_safe_pin)


def _apply_seam_hardware_to_part(
    context,
    target,
    part_obj,
    part_index,
    bcenter,
    seam_dir,
    into_sector_normal,
    plan,
    is_male_seam,
    collection,
):
    """Applies Pins/Sockets, Flash Trough, Seal Bead, Clamping Hardware, Pry-Slots & Part-ID Notches."""
    props = context.scene.moldcraft_props
    sdir = seam_dir.normalized()
    snorm = into_sector_normal.normalized()
    out_of_sector = -snorm
    flange_t = mm_to_bu(context, props.flange_thickness_mm, target)
    flange_w = mm_to_bu(context, props.flange_width_mm, target)
    tol = mm_to_bu(context, props.pin_tolerance_mm, target)

    # 1. Support-Free Eccentric Conical Pins (Male) / Concentric Blind Sockets (Female)
    if props.add_alignment_pins and plan["pin_stations"]:
        safe_pin_h_mm = _get_safe_pin_height_mm(props)
        pin_r0 = mm_to_bu(context, props.pin_diameter_mm * 0.5, target)
        pin_r1 = pin_r0 * 0.56
        pin_h = mm_to_bu(context, safe_pin_h_mm, target)

        bm_pins = bmesh.new()
        for z_p, r_mid, _, _, _ in plan["pin_stations"]:
            base_pt = Vector((bcenter.x + sdir.x * r_mid, bcenter.y + sdir.y * r_mid, z_p))
            if is_male_seam:
                back_embed = min(mm_to_bu(context, 1.1, target), flange_t * 0.35)
                _add_support_free_pin_to_bmesh(
                    bm_pins, base_pt=base_pt, axis_dir=out_of_sector,
                    back_len=back_embed, front_len=pin_h, r0=pin_r0, r1=pin_r1, segments=20,
                )
            else:
                socket_depth = max(mm_to_bu(context, 1.1, target), min(pin_h + (tol * 1.5), flange_t - mm_to_bu(context, 0.85, target)))
                slope = (pin_r0 - pin_r1) / max(pin_h, 1e-6)
                sock_r0 = pin_r0 + tol
                sock_r1 = max(pin_r0 * 0.35, sock_r0 - (slope * socket_depth))
                _add_support_free_pin_to_bmesh(
                    bm_pins, base_pt=base_pt, axis_dir=snorm,
                    back_len=mm_to_bu(context, 0.8, target), front_len=socket_depth,
                    r0=sock_r0, r1=sock_r1, segments=20,
                )

        bmesh.ops.recalc_face_normals(bm_pins, faces=bm_pins.faces)
        pin_obj = create_mesh_object_from_bmesh("__MC_SeamPins", bm_pins, collection, smooth=False)
        bm_pins.free()
        apply_boolean_op(part_obj, pin_obj, operation=("UNION" if is_male_seam else "DIFFERENCE"), preferred_solver="MANIFOLD", use_self=False)
        remove_object_safely(pin_obj)

    if props.fastener_type == "BOLTS_M5":
        hw_r = mm_to_bu(context, 2.7, target)
    elif props.fastener_type == "BOLTS_M4":
        hw_r = mm_to_bu(context, 2.2, target)
    else:
        hw_r = 0.0
    if props.add_alignment_pins:
        hw_r = max(hw_r, mm_to_bu(context, props.pin_diameter_mm * 0.5, target) + tol)

    z_pad = mm_to_bu(context, 3.2, target)
    z_lo = plan["z_min"] + z_pad
    z_hi = plan["z_max"] - z_pad

    # 2. Parting-Seam Flash Relief Trough
    trough_end_offset = 0.0
    if props.add_flash_trough and len(plan["profile"]) >= 4:
        tr_hw = mm_to_bu(context, 0.55, target)
        tr_depth = min(mm_to_bu(context, 0.75, target), flange_t * 0.22)
        trough_pts = []
        for z_val, r_in, r_hit, r_out in plan["profile"]:
            if z_val < z_lo or z_val > z_hi:
                continue
            r_tr = r_hit + mm_to_bu(context, 1.8, target)
            r_hw_center = r_out - (flange_w * 0.44)
            if (r_tr + tr_hw + mm_to_bu(context, 0.9, target)) < (r_hw_center - hw_r):
                trough_pts.append((z_val, r_tr))

        if len(trough_pts) >= 2:
            bm_tr = bmesh.new()
            rings = []
            d_over = mm_to_bu(context, 0.5, target)
            for z_val, r_t in trough_pts:
                c = Vector((bcenter.x + sdir.x * r_t, bcenter.y + sdir.y * r_t, z_val))
                rings.append((
                    bm_tr.verts.new(c - (sdir * tr_hw) + (out_of_sector * d_over)),
                    bm_tr.verts.new(c - (sdir * (tr_hw * 0.45)) + (snorm * tr_depth)),
                    bm_tr.verts.new(c + (sdir * (tr_hw * 0.45)) + (snorm * tr_depth)),
                    bm_tr.verts.new(c + (sdir * tr_hw) + (out_of_sector * d_over)),
                ))
            for i in range(len(rings) - 1):
                a, b = rings[i], rings[i + 1]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm_tr.faces.new((a[k], a[kn], b[kn], b[k]))
            bm_tr.faces.new(tuple(reversed(rings[0])))
            bm_tr.faces.new(tuple(rings[-1]))
            bmesh.ops.recalc_face_normals(bm_tr, faces=bm_tr.faces)
            tr_obj = create_mesh_object_from_bmesh("__MC_FlashTrough", bm_tr, collection, smooth=False)
            bm_tr.free()
            apply_boolean_op(part_obj, tr_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(tr_obj)
            trough_end_offset = mm_to_bu(context, 2.2, target)

    # 3. Bolt-Safe Continuous Labyrinth Silicone Seal Bead
    if props.add_seal_bead and len(plan["profile"]) >= 4:
        bead_r = mm_to_bu(context, props.seal_bead_radius_mm, target)
        bead_h = min(bead_r, flange_t * 0.28)
        hw_clear = hw_r + bead_r + tol + mm_to_bu(context, 1.2, target)

        bead_pts = []
        for z_val, r_in, r_hit, r_out in plan["profile"]:
            if z_val < z_lo or z_val > z_hi:
                continue
            r_hw_center = r_out - (flange_w * 0.44)
            r_bead_max = r_hw_center - hw_clear
            r_bead_min = r_hit + trough_end_offset + bead_r + mm_to_bu(context, 0.7, target)
            if r_bead_max >= r_bead_min:
                bead_pts.append((z_val, r_bead_min + (r_bead_max - r_bead_min) * 0.45))

        if len(bead_pts) >= 2:
            bm_bead = bmesh.new()
            rings = []
            if is_male_seam:
                hw_base, hw_tip = bead_r, bead_r * 0.45
                d_root, d_tip = mm_to_bu(context, 0.8, target), bead_h
                for z_val, r_b in bead_pts:
                    c = Vector((bcenter.x + sdir.x * r_b, bcenter.y + sdir.y * r_b, z_val))
                    rings.append((
                        bm_bead.verts.new(c - (sdir * hw_base) + (snorm * d_root)),
                        bm_bead.verts.new(c - (sdir * hw_tip) + (out_of_sector * d_tip)),
                        bm_bead.verts.new(c + (sdir * hw_tip) + (out_of_sector * d_tip)),
                        bm_bead.verts.new(c + (sdir * hw_base) + (snorm * d_root)),
                    ))
            else:
                hw_base = bead_r + (tol * 0.85)
                hw_tip = (bead_r * 0.45) + (tol * 0.85)
                d_over = mm_to_bu(context, 0.6, target)
                d_in = bead_h + (tol * 1.1)
                for z_val, r_b in bead_pts:
                    c = Vector((bcenter.x + sdir.x * r_b, bcenter.y + sdir.y * r_b, z_val))
                    rings.append((
                        bm_bead.verts.new(c - (sdir * hw_base) + (out_of_sector * d_over)),
                        bm_bead.verts.new(c - (sdir * hw_tip) + (snorm * d_in)),
                        bm_bead.verts.new(c + (sdir * hw_tip) + (snorm * d_in)),
                        bm_bead.verts.new(c + (sdir * hw_base) + (out_of_sector * d_over)),
                    ))

            for i in range(len(rings) - 1):
                a, b = rings[i], rings[i + 1]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm_bead.faces.new((a[k], a[kn], b[kn], b[k]))
            bm_bead.faces.new(tuple(reversed(rings[0])))
            bm_bead.faces.new(tuple(rings[-1]))

            bmesh.ops.recalc_face_normals(bm_bead, faces=bm_bead.faces)
            bead_obj = create_mesh_object_from_bmesh("__MC_SealBead", bm_bead, collection, smooth=False)
            bm_bead.free()
            apply_boolean_op(part_obj, bead_obj, operation=("UNION" if is_male_seam else "DIFFERENCE"), preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(bead_obj)

    # 4. Clamping Hardware + Pry-Slots + Tactile Part-ID Edge Notches
    bm_cuts = bmesh.new()
    has_cuts = False
    z_up = Vector((0.0, 0.0, 1.0))

    if props.fastener_type in {"BOLTS_M4", "BOLTS_M5"} and plan["fastener_stations"]:
        hole_r = mm_to_bu(context, (4.4 if props.fastener_type == "BOLTS_M4" else 5.4) * 0.5, target)
        over = mm_to_bu(context, 3.0, target)
        for z_f, r_mid, _, _, _ in plan["fastener_stations"]:
            pt = Vector((bcenter.x + sdir.x * r_mid, bcenter.y + sdir.y * r_mid, z_f))
            _add_teardrop_horizontal_hole_to_bmesh(bm_cuts, pt - (snorm * over), pt + (snorm * (flange_t + over)), hole_r, segments=18)
            has_cuts = True

    elif props.fastener_type == "BINDER_CLIPS" and plan["fastener_stations"]:
        seat_z = mm_to_bu(context, 13.0, target)
        seat_r = mm_to_bu(context, 5.5, target)
        seat_depth = min(flange_t * 0.22, mm_to_bu(context, 1.0, target))
        for z_f, _, _, _, r_out in plan["fastener_stations"]:
            c = Vector((bcenter.x + sdir.x * (r_out - seat_r * 0.4), bcenter.y + sdir.y * (r_out - seat_r * 0.4), z_f))
            c += snorm * (flange_t - (seat_depth * 0.2))
            _add_oriented_box_to_bmesh(bm_cuts, c, sdir, snorm, z_up, seat_r, seat_depth * 2.0, seat_z)
            has_cuts = True

    elif props.fastener_type == "STRAPS" and plan["fastener_stations"]:
        strap_diag = mm_to_bu(context, 4.2, target)
        diag_a = (sdir + z_up).normalized()
        diag_b = (sdir - z_up).normalized()
        for z_f, _, _, _, r_out in plan["fastener_stations"]:
            c_s = Vector((bcenter.x + sdir.x * r_out, bcenter.y + sdir.y * r_out, z_f)) + (snorm * (flange_t * 0.5))
            _add_oriented_box_to_bmesh(bm_cuts, c_s, diag_a, snorm, diag_b, strap_diag, flange_t + mm_to_bu(context, 4.0, target), strap_diag)
            has_cuts = True

    if props.add_pry_slots:
        pry_w = mm_to_bu(context, 6.5, target)
        pry_h = mm_to_bu(context, 4.5, target)
        pry_d = min(flange_t * 0.32, mm_to_bu(context, 1.8, target))
        _, _, _, r_out_bot = plan["profile"][0]
        _, _, _, r_out_top = plan["profile"][-1]
        for z_corner, r_out_c in ((plan["z_min"] + pry_h * 0.5, r_out_bot), (plan["z_max"] - pry_h * 0.5, r_out_top)):
            c = Vector((bcenter.x + sdir.x * (r_out_c - pry_w * 0.35), bcenter.y + sdir.y * (r_out_c - pry_w * 0.35), z_corner))
            _add_oriented_box_to_bmesh(bm_cuts, c, sdir, snorm, z_up, pry_w, pry_d * 2.0, pry_h)
            has_cuts = True

    if props.add_part_id_notches and is_male_seam:
        n_notches = part_index + 1
        notch_diag = mm_to_bu(context, 2.4, target)
        notch_step = mm_to_bu(context, 4.0, target)
        z_anchor = plan["z_max"] - mm_to_bu(context, 15.0, target)
        _, _, _, r_edge = min(plan["profile"], key=lambda row: abs(row[0] - z_anchor))
        diag_a = (sdir + z_up).normalized()
        diag_b = (sdir - z_up).normalized()

        for ni in range(n_notches):
            z_n = z_anchor - (ni * notch_step)
            if z_n <= plan["z_min"] + mm_to_bu(context, 12.0, target):
                break
            if any(abs(z_n - z_f) < mm_to_bu(context, 5.5, target) for z_f, _, _, _, _ in plan["fastener_stations"]):
                z_n -= mm_to_bu(context, 6.2, target)
            c_n = Vector((bcenter.x + sdir.x * r_edge, bcenter.y + sdir.y * r_edge, z_n)) + (snorm * (flange_t * 0.5))
            _add_oriented_box_to_bmesh(bm_cuts, c_n, diag_a, snorm, diag_b, notch_diag, flange_t + mm_to_bu(context, 4.0, target), notch_diag)
            has_cuts = True

    if has_cuts:
        bmesh.ops.recalc_face_normals(bm_cuts, faces=bm_cuts.faces)
        cut_obj = create_mesh_object_from_bmesh("__MC_SeamHardwareCut", bm_cuts, collection, smooth=False)
        bm_cuts.free()
        apply_boolean_op(part_obj, cut_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
        remove_object_safely(cut_obj)
    else:
        bm_cuts.free()


# ==============================================================================
# SECTION 5.4: SNAP-ON BRIDGE, CONFORMAL PLINTH & LEAKPROOF CLOSED-PLINTH PORTS
# ==============================================================================

def _build_snap_on_suspension_bridge(context, target, rim_bvh, bmax_env, bcenter, bsize_env, sectors, collection):
    """Creates a ~10g support-free Snap-On Suspension Bridge for Open-Base silicone pouring."""
    props = context.scene.moldcraft_props
    tol = mm_to_bu(context, props.pin_tolerance_mm, target)
    bar_w = mm_to_bu(context, 13.0, target)
    bar_t = mm_to_bu(context, 4.2, target)
    jaw_drop = mm_to_bu(context, 5.0, target)
    jaw_wall = mm_to_bu(context, 4.0, target)
    max_probe = max(bsize_env.x, bsize_env.y) * 0.95 + mm_to_bu(context, 38.0, target)
    z_probe = bmax_env.z - mm_to_bu(context, 1.4, target)

    bar_dir = sectors[0]["pull_dir"].normalized()
    perp_dir = Vector((-bar_dir.y, bar_dir.x, 0.0)).normalized()
    z_up = Vector((0.0, 0.0, 1.0))

    r_pos = _sample_radial_surface_radius(rim_bvh, bcenter, bar_dir, z_probe, max_probe)
    r_neg = _sample_radial_surface_radius(rim_bvh, bcenter, -bar_dir, z_probe, max_probe)
    fallback = max(bsize_env.x, bsize_env.y) * 0.52
    r_pos = (r_pos if r_pos is not None else fallback) + tol
    r_neg = (r_neg if r_neg is not None else fallback) + tol

    span_len = r_pos + r_neg + (jaw_wall * 2.0)
    mid_shift = 0.5 * (r_pos - r_neg)
    z_bar_c = bmax_env.z + (bar_t * 0.5)

    bm = bmesh.new()
    c_bar = Vector((bcenter.x + bar_dir.x * mid_shift, bcenter.y + bar_dir.y * mid_shift, z_bar_c))
    _add_oriented_box_to_bmesh(bm, c_bar, bar_dir, perp_dir, z_up, span_len, bar_w, bar_t)
    _add_frustum_to_bmesh(bm, Vector((bcenter.x, bcenter.y, bmax_env.z)), Vector((bcenter.x, bcenter.y, bmax_env.z + bar_t)), mm_to_bu(context, 10.0, target), mm_to_bu(context, 10.0, target), segments=28)

    c_jaw_p = Vector((bcenter.x + bar_dir.x * (r_pos + jaw_wall * 0.5), bcenter.y + bar_dir.y * (r_pos + jaw_wall * 0.5), bmax_env.z - (jaw_drop * 0.5) + mm_to_bu(context, 0.5, target)))
    c_jaw_n = Vector((bcenter.x - bar_dir.x * (r_neg + jaw_wall * 0.5), bcenter.y - bar_dir.y * (r_neg + jaw_wall * 0.5), bmax_env.z - (jaw_drop * 0.5) + mm_to_bu(context, 0.5, target)))
    _add_oriented_box_to_bmesh(bm, c_jaw_p, bar_dir, perp_dir, z_up, jaw_wall, bar_w, jaw_drop + mm_to_bu(context, 1.0, target))
    _add_oriented_box_to_bmesh(bm, c_jaw_n, bar_dir, perp_dir, z_up, jaw_wall, bar_w, jaw_drop + mm_to_bu(context, 1.0, target))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bridge_obj = create_mesh_object_from_bmesh(f"{target.name}_Suspension_Bridge", bm, collection, smooth=False)
    bm.free()

    bm_hole = bmesh.new()
    _add_frustum_to_bmesh(bm_hole, Vector((bcenter.x, bcenter.y, bmax_env.z - mm_to_bu(context, 2.0, target))), Vector((bcenter.x, bcenter.y, bmax_env.z + bar_t + mm_to_bu(context, 2.0, target))), mm_to_bu(context, 2.2, target), mm_to_bu(context, 2.2, target), segments=20)
    bmesh.ops.recalc_face_normals(bm_hole, faces=bm_hole.faces)
    h_obj = create_mesh_object_from_bmesh("__MC_BridgeHole", bm_hole, collection, smooth=False)
    bm_hole.free()
    apply_boolean_op(bridge_obj, h_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
    remove_object_safely(h_obj)

    assign_preview_material(bridge_obj, "MoldCraft_Bridge_Mat", (0.20, 0.72, 0.42, 1.0), roughness=0.40)
    return bridge_obj


def _build_undercut_free_footprint_cutter(context, target, bmax_env_z, recess_depth_bu, tol_bu, collection):
    """Creates an undercut-free 8-deg drafted base footprint stamp (skipping base brand engravings)."""
    props = context.scene.moldcraft_props
    bm = get_evaluated_world_bmesh(context, target, triangulate=False)
    _, bmax_m, bcenter_m, bsize_m = get_world_bounds_from_bmesh(bm)
    eps = max(mm_to_bu(context, 0.005, target), 1e-7)

    has_base_deboss = any((b.target_object_name == target.name and b.operation == "DEBOSS" and b.is_applied) for b in props.brand_items)
    wafer_h = mm_to_bu(context, 0.9, target)
    top_trim = min(bsize_m.z * 0.15, mm_to_bu(context, props.brand_depth_mm + 0.35, target)) if has_base_deboss else 0.0
    z_wafer_top = bmax_m.z - top_trim
    z_wafer_bot = z_wafer_top - min(wafer_h, bsize_m.z * 0.15)

    if top_trim > 1e-6:
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, dist=eps, plane_co=Vector((0.0, 0.0, z_wafer_top)), plane_no=Vector((0.0, 0.0, 1.0)), clear_outer=True, clear_inner=False)
        be = [e for e in bm.edges if e.is_boundary]
        if be:
            res = bmesh.ops.holes_fill(bm, edges=be, sides=0)
            nf = [f for f in res.get("faces", []) if f.is_valid and len(f.verts) > 3]
            if nf:
                bmesh.ops.triangulate(bm, faces=nf, quad_method="BEAUTY", ngon_method="BEAUTY")

    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(bm, geom=geom, dist=eps, plane_co=Vector((0.0, 0.0, z_wafer_bot)), plane_no=Vector((0.0, 0.0, 1.0)), clear_outer=False, clear_inner=True)
    be = [e for e in bm.edges if e.is_boundary]
    if be:
        res = bmesh.ops.holes_fill(bm, edges=be, sides=0)
        nf = [f for f in res.get("faces", []) if f.is_valid and len(f.verts) > 3]
        if nf:
            bmesh.ops.triangulate(bm, faces=nf, quad_method="BEAUTY", ngon_method="BEAUTY")

    if len(bm.faces) == 0:
        bm.free()
        return None

    z_floor = bmax_env_z + recess_depth_bu
    z_mouth = bmax_env_z - mm_to_bu(context, 1.5, target)
    z_mid_src = 0.5 * (z_wafer_top + z_wafer_bot)
    for v in bm.verts:
        v.co.z = z_floor if (v.co.z >= z_mid_src) else z_mouth

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cutter = create_mesh_object_from_bmesh("__MC_FootprintCutter", bm, collection, smooth=False)
    bm.free()

    voxel_remesh_object(context, cutter, voxel_size_bu=mm_to_bu(context, 0.55, target), smooth_normals=False)
    bm_c = bmesh.new()
    bm_c.from_mesh(cutter.data)
    bm_c.verts.ensure_lookup_table()
    bm_c.normal_update()

    tan_draft = math.tan(math.radians(8.0))
    for v in bm_c.verts:
        xy_expand = tol_bu + (max(0.0, z_floor - v.co.z) * tan_draft)
        n_xy = Vector((v.normal.x, v.normal.y, 0.0))
        if n_xy.length > 0.15:
            n_xy.normalize()
            v.co.x += n_xy.x * xy_expand
            v.co.y += n_xy.y * xy_expand
        else:
            rad_xy = Vector((v.co.x - bcenter_m.x, v.co.y - bcenter_m.y, 0.0))
            if rad_xy.length > 1e-5:
                rad_xy.normalize()
                v.co.x += rad_xy.x * xy_expand
                v.co.y += rad_xy.y * xy_expand

    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    bm_c.to_mesh(cutter.data)
    bm_c.free()
    cutter.data.update()
    return cutter


def _build_conformal_base_plinth_and_dowels(context, target, rim_bvh, bmax_env, bcenter, bsize_env, sectors, collection):
    """Constructs a slim, tightly contoured 64-point Base Plinth for `CLOSED_PLINTH` mode."""
    props = context.scene.moldcraft_props
    plinth_t = mm_to_bu(context, props.plinth_thickness_mm, target)
    collar_h = mm_to_bu(context, 4.2, target)
    collar_wall = mm_to_bu(context, 3.0, target)
    tol = mm_to_bu(context, props.pin_tolerance_mm, target)
    max_probe = max(bsize_env.x, bsize_env.y) * 0.95 + mm_to_bu(context, 38.0, target)

    segs = 64
    z_probe = bmax_env.z - mm_to_bu(context, 1.4, target)
    raw_r = []
    valid = 0
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        rh = _sample_radial_surface_radius(rim_bvh, bcenter, Vector((math.cos(ang), math.sin(ang), 0.0)), z_probe, max_probe)
        if rh is not None:
            valid += 1
        raw_r.append(rh)

    fallback_r = (sum(r for r in raw_r if r is not None) / float(valid)) if valid > 0 else (max(bsize_env.x, bsize_env.y) * 0.55)
    raw_r = [r if r is not None else fallback_r for r in raw_r]
    smooth_r = list(raw_r)
    for _ in range(2):
        smooth_r = [max(0.25 * smooth_r[(i - 1) % segs] + 0.50 * smooth_r[i] + 0.25 * smooth_r[(i + 1) % segs], raw_r[i]) for i in range(segs)]

    r_in_arr = [r + tol for r in smooth_r]
    r_out_arr = [ri + collar_wall + mm_to_bu(context, 1.0, target) for ri in r_in_arr]

    bm_plate = bmesh.new()
    v_bot_c = bm_plate.verts.new(Vector((bcenter.x, bcenter.y, bmax_env.z)))
    v_top_c = bm_plate.verts.new(Vector((bcenter.x, bcenter.y, bmax_env.z + plinth_t)))
    p_bot, p_top = [], []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        ca, sa = math.cos(ang), math.sin(ang)
        ro = r_out_arr[i]
        p_bot.append(bm_plate.verts.new(Vector((bcenter.x + ca * ro, bcenter.y + sa * ro, bmax_env.z))))
        p_top.append(bm_plate.verts.new(Vector((bcenter.x + ca * ro, bcenter.y + sa * ro, bmax_env.z + plinth_t))))

    for i in range(segs):
        nxt = (i + 1) % segs
        bm_plate.faces.new((v_bot_c, p_bot[nxt], p_bot[i]))
        bm_plate.faces.new((v_top_c, p_top[i], p_top[nxt]))
        bm_plate.faces.new((p_bot[i], p_bot[nxt], p_top[nxt], p_top[i]))

    bmesh.ops.recalc_face_normals(bm_plate, faces=bm_plate.faces)
    plinth_obj = create_mesh_object_from_bmesh(f"{target.name}_Base_Plinth", bm_plate, collection, smooth=False)
    bm_plate.free()

    bm_collar = bmesh.new()
    z0 = bmax_env.z - collar_h
    z1 = bmax_env.z + mm_to_bu(context, 1.0, target)
    in_b, in_t, out_b, out_t = [], [], [], []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / float(segs)
        ca, sa = math.cos(ang), math.sin(ang)
        ri, ro = r_in_arr[i], r_out_arr[i]
        in_b.append(bm_collar.verts.new(Vector((bcenter.x + ca * ri, bcenter.y + sa * ri, z0))))
        in_t.append(bm_collar.verts.new(Vector((bcenter.x + ca * ri, bcenter.y + sa * ri, z1))))
        out_b.append(bm_collar.verts.new(Vector((bcenter.x + ca * ro, bcenter.y + sa * ro, z0))))
        out_t.append(bm_collar.verts.new(Vector((bcenter.x + ca * ro, bcenter.y + sa * ro, z1))))

    for i in range(segs):
        nxt = (i + 1) % segs
        bm_collar.faces.new((in_b[i], out_b[i], out_b[nxt], in_b[nxt]))
        bm_collar.faces.new((out_b[i], out_t[i], out_t[nxt], out_b[nxt]))
        bm_collar.faces.new((out_t[i], in_t[i], in_t[nxt], out_t[nxt]))
        bm_collar.faces.new((in_t[i], in_b[i], in_b[nxt], in_t[nxt]))

    bmesh.ops.recalc_face_normals(bm_collar, faces=bm_collar.faces)
    collar_obj = create_mesh_object_from_bmesh("__MC_PlinthCollar", bm_collar, collection, smooth=False)
    bm_collar.free()

    root_mult = 2.75 if props.add_flange_gussets else 2.05
    flange_slot_w = mm_to_bu(context, (props.flange_thickness_mm * root_mult) + (props.pin_tolerance_mm * 4.0), target)
    bm_slots = bmesh.new()
    for sec in sectors:
        sdir = sec["seam0_dir"]
        perp = Vector((-sdir.y, sdir.x, 0.0)).normalized()
        ang_idx = int(round((math.atan2(sdir.y, sdir.x) % (2.0 * math.pi)) / (2.0 * math.pi) * segs)) % segs
        wall_rad = r_out_arr[ang_idx] - r_in_arr[ang_idx]
        r_mid_c = 0.5 * (r_in_arr[ang_idx] + r_out_arr[ang_idx])
        c = Vector((bcenter.x + sdir.x * r_mid_c, bcenter.y + sdir.y * r_mid_c, bmax_env.z - collar_h * 0.5))
        _add_oriented_box_to_bmesh(bm_slots, c, sdir, perp, Vector((0.0, 0.0, 1.0)), wall_rad + mm_to_bu(context, 4.0, target), flange_slot_w, collar_h + mm_to_bu(context, 3.0, target))
    bmesh.ops.recalc_face_normals(bm_slots, faces=bm_slots.faces)
    slot_obj = create_mesh_object_from_bmesh("__MC_CollarSlots", bm_slots, collection, smooth=False)
    bm_slots.free()

    apply_boolean_op(collar_obj, slot_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
    remove_object_safely(slot_obj)
    apply_boolean_op(plinth_obj, collar_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
    remove_object_safely(collar_obj)

    dowel_specs = []
    if props.add_plinth_dowels and props.add_rim_lip:
        rebate_w = mm_to_bu(context, 2.6, target) if props.add_rim_hanging_lip else 0.0
        total_rim = mm_to_bu(context, props.shell_wall_mm + props.rim_lip_width_mm, target)
        outer_land = total_rim - rebate_w
        if outer_land >= mm_to_bu(context, 4.2, target):
            dowel_r_base = mm_to_bu(context, 1.65, target)
            dowel_r_tip = dowel_r_base * 0.68
            dowel_h = mm_to_bu(context, 3.0, target)
            bm_dow = bmesh.new()
            for sec in sectors:
                pdir = sec["pull_dir"]
                rh = _sample_radial_surface_radius(rim_bvh, bcenter, pdir, z_probe, max_probe)
                if rh is None:
                    continue
                r_dowel = rh - (outer_land * 0.48)
                dx, dy = bcenter.x + pdir.x * r_dowel, bcenter.y + pdir.y * r_dowel
                _add_frustum_to_bmesh(bm_dow, Vector((dx, dy, bmax_env.z + mm_to_bu(context, 1.0, target))), Vector((dx, dy, bmax_env.z - dowel_h)), dowel_r_base, dowel_r_tip, segments=18)
                dowel_specs.append((sec["index"], Vector((dx, dy, bmax_env.z)), dowel_r_base, dowel_r_tip, dowel_h))
            if dowel_specs:
                bmesh.ops.recalc_face_normals(bm_dow, faces=bm_dow.faces)
                dow_obj = create_mesh_object_from_bmesh("__MC_PlinthDowels", bm_dow, collection, smooth=False)
                bm_dow.free()
                apply_boolean_op(plinth_obj, dow_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
                remove_object_safely(dow_obj)
            else:
                bm_dow.free()

    if props.add_footprint_recess:
        max_rec_mm = max(0.4, props.plinth_thickness_mm - 2.0)
        rec_bu = mm_to_bu(context, min(props.footprint_recess_depth_mm, max_rec_mm), target)
        fp_cutter = _build_undercut_free_footprint_cutter(context, target, bmax_env.z, rec_bu, tol, collection)
        if fp_cutter:
            apply_boolean_op(plinth_obj, fp_cutter, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(fp_cutter)

    bm_hole = bmesh.new()
    _add_frustum_to_bmesh(bm_hole, Vector((bcenter.x, bcenter.y, bmax_env.z - mm_to_bu(context, 2.0, target))), Vector((bcenter.x, bcenter.y, bmax_env.z + plinth_t + mm_to_bu(context, 2.0, target))), mm_to_bu(context, 2.1, target), mm_to_bu(context, 2.1, target), segments=20)
    bmesh.ops.recalc_face_normals(bm_hole, faces=bm_hole.faces)
    hole_obj = create_mesh_object_from_bmesh("__MC_PlinthPilot", bm_hole, collection, smooth=False)
    bm_hole.free()
    apply_boolean_op(plinth_obj, hole_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
    remove_object_safely(hole_obj)

    assign_preview_material(plinth_obj, "MoldCraft_BasePlinth_Mat", (0.28, 0.34, 0.42, 1.0), roughness=0.45)
    return plinth_obj, dowel_specs


def _build_flush_pour_plug(context, target, bcenter, shell_z_min, r_cb, cb_depth, r_pour_out, r_pour_in, collection):
    """Creates a single continuous revolved tolerance-compensated Flush Pour Plug (zero overlapping shells)."""
    props = context.scene.moldcraft_props
    tol = mm_to_bu(context, props.pin_tolerance_mm, target)
    plug_stem = mm_to_bu(context, 4.0, target)

    r_cap = max(mm_to_bu(context, 3.0, target), r_cb - tol)
    r_stem_base = max(mm_to_bu(context, 2.0, target), r_pour_out - (tol * 1.15))
    r_stem_tip = max(mm_to_bu(context, 1.5, target), r_pour_in - (tol * 1.25))

    z0 = shell_z_min + mm_to_bu(context, 0.25, target)
    z1 = shell_z_min + cb_depth
    z2 = z1 + plug_stem

    bm = bmesh.new()
    _add_stepped_pour_funnel_to_bmesh(
        bm, bcenter.x, bcenter.y, z0, z1, z2, r_cap, r_stem_base, r_stem_tip, use_cb=True, segments=28
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    plug_obj = create_mesh_object_from_bmesh(f"{target.name}_Pour_Plug", bm, collection, smooth=False)
    bm.free()
    assign_preview_material(plug_obj, "MoldCraft_PourPlug_Mat", (0.20, 0.72, 0.42, 1.0), roughness=0.40)
    return plug_obj


def _build_closed_plinth_ports_cutter(
    context,
    target,
    env_bvh,
    bmin_env,
    bmax_env,
    bcenter_env,
    bsize_env,
    shell_z_min,
    stand_r_base,
    stand_r_top,
    sectors,
    collection,
):
    """
    Builds BOTH:
      1. `pour_boss_obj`: A solid, support-free reinforcement collar unioned onto
         the shell BEFORE hollowing so the entire pour tunnel is encased in
         >= 3.6 mm solid plastic with zero side-wall blowouts or knife-edge spikes.
      2. `ports_cutter`: A single revolved counterbore + tapered funnel reaching
         the full cavity ceiling across BOTH halves (100% open circle matching plug).
    Returns `(ports_cutter, pour_boss_obj, pour_plug_params)`.
    """
    props = context.scene.moldcraft_props
    shell_w = mm_to_bu(context, props.shell_wall_mm, target)
    bm_ports = bmesh.new()
    z_port_out = shell_z_min - mm_to_bu(context, 5.0, target)
    r_pour_in = mm_to_bu(context, props.pour_port_dia_mm * 0.5, target)
    r_pour_out = r_pour_in * 1.22
    ray_max_len = (bmax_env.z - z_port_out) + mm_to_bu(context, 10.0, target)

    # 13-point full-circle footprint probe so BOTH shell halves break cleanly into the cavity
    probe_offsets = [(0.0, 0.0)]
    for i in range(4):
        ang = (2.0 * math.pi * i) / 4.0
        probe_offsets.append((math.cos(ang) * r_pour_in * 0.50, math.sin(ang) * r_pour_in * 0.50))
    for i in range(8):
        ang = (2.0 * math.pi * i) / 8.0
        probe_offsets.append((math.cos(ang) * r_pour_in * 0.92, math.sin(ang) * r_pour_in * 0.92))

    z_valid_cap = bmin_env.z + max(mm_to_bu(context, 34.0, target), bsize_env.z * 0.42)
    hit_zs = []
    for ox, oy in probe_offsets:
        loc_p, _, _, _ = env_bvh.ray_cast(
            Vector((bcenter_env.x + ox, bcenter_env.y + oy, z_port_out)),
            Vector((0.0, 0.0, 1.0)),
            ray_max_len,
        )
        if loc_p is not None and loc_p.z <= z_valid_cap:
            hit_zs.append(loc_p.z)

    # Use highest valid cavity entry across the pour circle -> full open funnel on BOTH halves
    entry_z = max(hit_zs) if hit_zs else (bmin_env.z + mm_to_bu(context, 4.0, target))

    use_cb = props.add_pour_counterbore and props.add_casting_cradle
    cb_depth = mm_to_bu(context, 2.6, target) if use_cb else 0.0
    z_cb_top = shell_z_min + cb_depth
    r_cb = (r_pour_out + mm_to_bu(context, 2.2, target)) if use_cb else r_pour_out

    z_pour_in = max(entry_z + mm_to_bu(context, 2.5, target), z_cb_top + mm_to_bu(context, 2.5, target))
    z_pour_in = min(z_pour_in, bmax_env.z - mm_to_bu(context, 3.0, target))

    # Build solid Pour Boss Collar (unioned BEFORE hollowing -> zero leaks, zero thin spikes)
    boss_wall = max(mm_to_bu(context, 3.6, target), shell_w + mm_to_bu(context, 0.8, target))
    r_boss_top = r_pour_out + boss_wall
    r_boss_bot = max(r_cb + mm_to_bu(context, 3.0, target), r_boss_top)
    z_boss_top = min(bmax_env.z - mm_to_bu(context, 2.0, target), z_pour_in + mm_to_bu(context, 4.5, target))
    boss_h = max(z_boss_top - shell_z_min, mm_to_bu(context, 4.0, target))
    if (r_boss_bot - r_boss_top) > (boss_h * 0.85):
        r_boss_top = max(r_boss_top, r_boss_bot - (boss_h * 0.85))

    bm_boss = bmesh.new()
    _add_frustum_to_bmesh(
        bm_boss,
        Vector((bcenter_env.x, bcenter_env.y, shell_z_min)),
        Vector((bcenter_env.x, bcenter_env.y, z_boss_top)),
        r_boss_bot,
        r_boss_top,
        segments=36,
    )
    bmesh.ops.recalc_face_normals(bm_boss, faces=bm_boss.faces)
    pour_boss_obj = create_mesh_object_from_bmesh("__MC_PourBossCollar", bm_boss, collection, smooth=False)
    bm_boss.free()

    # ONE continuous revolved manifold solid for counterbore + funnel
    _add_stepped_pour_funnel_to_bmesh(
        bm_ports,
        cx=bcenter_env.x,
        cy=bcenter_env.y,
        z_out=z_port_out,
        z_cb_top=z_cb_top,
        z_in=z_pour_in,
        r_cb=r_cb,
        r_pour_out=r_pour_out,
        r_pour_in=r_pour_in,
        use_cb=use_cb,
        segments=28,
    )

    pour_plug_params = (r_cb, cb_depth, r_pour_out, r_pour_in) if use_cb else None

    # Bleed holes strictly inside solid stand footprint with >= 3.2 mm wall from counterbore
    r_bleed = mm_to_bu(context, props.bleed_hole_dia_mm * 0.5, target)
    min_bleed_off = r_cb + r_bleed + mm_to_bu(context, 3.2, target)
    max_bleed_off = min(
        stand_r_base - r_bleed - mm_to_bu(context, 2.4, target),
        stand_r_top - r_bleed - mm_to_bu(context, 1.4, target),
    )
    z_height_cap = bmin_env.z + max(mm_to_bu(context, 22.0, target), bsize_env.z * 0.30)

    if max_bleed_off >= min_bleed_off:
        for sec in sectors:
            pdir = sec["pull_dir"]
            hit_b = None
            bx, by = bcenter_env.x, bcenter_env.y
            for step_frac in (0.75, 0.50, 0.25, 0.0):
                off = min_bleed_off + (max_bleed_off - min_bleed_off) * step_frac
                tx = bcenter_env.x + pdir.x * off
                ty = bcenter_env.y + pdir.y * off
                loc_b, _, _, _ = env_bvh.ray_cast(Vector((tx, ty, z_port_out)), Vector((0.0, 0.0, 1.0)), ray_max_len)
                if loc_b is not None and loc_b.z <= z_height_cap:
                    hit_b = loc_b
                    bx, by = tx, ty
                    break
            if hit_b is not None:
                _add_frustum_to_bmesh(
                    bm_ports,
                    Vector((bx, by, z_port_out)),
                    Vector((bx, by, hit_b.z + mm_to_bu(context, 2.4, target))),
                    r_bleed, r_bleed, segments=14,
                )

    bmesh.ops.recalc_face_normals(bm_ports, faces=bm_ports.faces)
    ports_cutter = create_mesh_object_from_bmesh("__MC_SiliconePorts", bm_ports, collection, smooth=False)
    bm_ports.free()
    return ports_cutter, pour_boss_obj, pour_plug_params


# ==============================================================================
# SECTION 5.5: MOTHER MOLD BUILDER (FLANGE-BEFORE-HOLLOW), EXPLODE & GAUGE
# ==============================================================================

_SHELL_PREVIEW_COLORS = (
    (0.92, 0.44, 0.16, 1.0),
    (0.18, 0.56, 0.88, 1.0),
    (0.86, 0.68, 0.16, 1.0),
    (0.54, 0.36, 0.82, 1.0),
)


def _iter_mother_mold_steps(context, result_box, pct_start=0.0, pct_end=100.0):
    """
    Generator yielding `(pct, message)` before every heavy Mother Mold step so
    Blender repaints the sidebar progress bar, cursor %, Windows taskbar & 3D
    viewport cleanly between stages without freezing.
    """
    ensure_object_mode(context)
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or target.type != "MESH":
        result_box["ok"] = False
        result_box["msg"] = "Select a Master Idol first."
        return

    pct_span = max(1.0, float(pct_end) - float(pct_start))

    def _p(frac):
        return pct_start + (pct_span * frac)

    cavity_cutter = None
    unified_shell = None
    ports_cutter = None
    key_blister_obj = None
    pockets_by_sector = {}
    bumps_by_sector = {}
    ridge_obj = None
    hang_cutter = None
    split_count = 2
    total_filament_g = 0.0
    cleaned_islands_total = 0

    try:
        yield (_p(0.02), "Verifying Silicone Envelope...")
        check_envelope_sync(context)
        env_obj = props.silicone_envelope_obj
        if (not env_obj) or (env_obj.name not in bpy.data.objects) or props.envelope_desync_warning:
            env_obj, _ = build_matrix_silicone_envelope(context)
            if not env_obj:
                result_box["ok"] = False
                result_box["msg"] = "Could not generate Silicone Envelope."
                return

        cols = get_project_collections(target)
        clear_collection_objects(cols["mold"])

        for i in range(len(props.mold_parts) - 1, -1, -1):
            if props.mold_parts[i].part_type in {"SHELL", "BRIDGE", "PLINTH", "PLUG"}:
                old_obj = bpy.data.objects.get(props.mold_parts[i].object_name)
                if old_obj:
                    remove_object_safely(old_obj)
                props.mold_parts.remove(i)

        shell_w_bu = mm_to_bu(context, props.shell_wall_mm, target)
        voxel_bu = max(mm_to_bu(context, props.envelope_voxel_mm, target), mm_to_bu(context, 0.55, target))
        split_count = get_effective_split_count(props)
        sectors = get_split_sector_definitions(split_count, props.split_azimuth_deg)

        bm_env = get_evaluated_world_bmesh(context, env_obj, triangulate=True)
        bmin_env, bmax_env, bcenter_env, bsize_env = get_world_bounds_from_bmesh(bm_env)
        env_bvh = BVHTree.FromBMesh(bm_env)
        bm_env.free()
        master_bvh = build_world_bvh(context, target)

        # STEP 1: Build SOLID Conformal Outer Shell
        yield (_p(0.10), "Inflating solid outer shell...")
        bm_outer = get_evaluated_world_bmesh(context, env_obj, triangulate=False)
        unified_shell = create_mesh_object_from_bmesh("__MC_UnifiedShell", bm_outer, cols["mold"], smooth=True)
        bm_outer.free()

        _inflate_bmesh_along_normals(unified_shell, shell_w_bu)
        voxel_remesh_object(context, unified_shell, voxel_size_bu=voxel_bu, smooth_normals=True)
        _trim_envelope_flush_at_pour_plane(context, unified_shell, z_cut_bu=bmax_env.z, target_ref=target)

        bm_u = get_evaluated_world_bmesh(context, unified_shell, triangulate=True)
        bmin_u, bmax_u, _, bsize_u = get_world_bounds_from_bmesh(bm_u)
        pre_cradle_bvh = BVHTree.FromBMesh(bm_u)
        bm_u.free()

        # STEP 2: Union Leakproof Compact Stand + Reinforced Bed Rim Lip
        yield (_p(0.20), "Adding casting stand & bed rim lip...")
        stand_r_base = min(bsize_u.x, bsize_u.y) * 0.35
        stand_r_top = stand_r_base * 0.80
        if props.add_casting_cradle:
            stand_obj, _, stand_r_base, stand_r_top = _build_compact_casting_stand_object(
                context, target, pre_cradle_bvh, bmin_u, bmax_u, bmin_env.z, bcenter_env, bsize_u, cols["mold"]
            )
            apply_boolean_op(unified_shell, stand_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(stand_obj)

        if props.add_rim_lip:
            lip_obj = _build_reinforced_bed_rim_lip_object(
                context, target, pre_cradle_bvh, bmin_u, bmax_u, bcenter_env, bsize_u, cols["mold"]
            )
            if lip_obj:
                apply_boolean_op(unified_shell, lip_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
                remove_object_safely(lip_obj)

        bm_pc = get_evaluated_world_bmesh(context, unified_shell, triangulate=True)
        bmin_pc, _, _, bsize_pc = get_world_bounds_from_bmesh(bm_pc)
        post_cradle_bvh = BVHTree.FromBMesh(bm_pc)
        bm_pc.free()
        shell_z_min = bmin_pc.z

        # STEP 3: Precompute 3-Way Silicone Keys & Union Outer Blisters + Ribs
        yield (_p(0.30), "Building coaxial silicone key blisters...")
        key_blister_obj, pockets_by_sector, bumps_by_sector = _build_3way_silicone_keys(
            context, target, env_bvh, master_bvh, bmin_env, bmax_env, bcenter_env, bsize_env, sectors, cols["mold"]
        )
        if key_blister_obj is not None:
            apply_boolean_op(unified_shell, key_blister_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(key_blister_obj)
            key_blister_obj = None

        if props.add_external_ribs:
            ribs_obj = _build_external_ribs_object(
                context, target, pre_cradle_bvh, bmin_u, bmax_u, bcenter_env, bsize_u, sectors, cols["mold"]
            )
            if ribs_obj:
                apply_boolean_op(unified_shell, ribs_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
                remove_object_safely(ribs_obj)

        # STEP 4: Prepare Cavity, Hanging Collar, Back-Slit, Bridge/Plinth & Pour Boss
        yield (_p(0.40), "Preparing cavity, bridge/plinth & pour boss...")
        bm_cav = get_evaluated_world_bmesh(context, env_obj, triangulate=False)
        z_cap_band = mm_to_bu(context, 0.35, target)
        z_extend = mm_to_bu(context, 3.0, target)
        for v in bm_cav.verts:
            if v.co.z >= bmax_env.z - z_cap_band:
                v.co.z = bmax_env.z + z_extend
        bmesh.ops.recalc_face_normals(bm_cav, faces=bm_cav.faces)
        cavity_cutter = create_mesh_object_from_bmesh("__MC_CavityCutter", bm_cav, cols["mold"], smooth=False)
        bm_cav.free()

        if props.add_rim_hanging_lip:
            hang_cutter = _build_open_rim_hanging_collar_cutter(
                context, target, env_bvh, bmax_env, bcenter_env, bsize_env, cols["mold"]
            )

        ridge_owner_idx = -1
        if props.back_slit_style != "NONE":
            ridge_obj, ridge_owner_idx = _build_back_slit_guide_ridge_object(
                context, target, env_bvh, master_bvh, bmin_env, bmax_env, bcenter_env, bsize_env, sectors, cols["mold"]
            )

        bridge_obj = None
        plinth_obj = None
        dowel_specs = []
        pour_plug_params = None

        if props.pour_system_mode == "OPEN_BASE_BRIDGE":
            bridge_obj = _build_snap_on_suspension_bridge(
                context, target, post_cradle_bvh, bmax_env, bcenter_env, bsize_env, sectors, cols["plinth"]
            )
        else:
            plinth_obj, dowel_specs = _build_conformal_base_plinth_and_dowels(
                context, target, post_cradle_bvh, bmax_env, bcenter_env, bsize_env, sectors, cols["plinth"]
            )
            ports_cutter, pour_boss_obj, pour_plug_params = _build_closed_plinth_ports_cutter(
                context, target, env_bvh, bmin_env, bmax_env, bcenter_env, bsize_env,
                shell_z_min, stand_r_base, stand_r_top, sectors, cols["mold"]
            )
            if pour_boss_obj is not None:
                apply_boolean_op(unified_shell, pour_boss_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
                remove_object_safely(pour_boss_obj)

        # STEP 5: Plan Flanges & Draft Metrics
        yield (_p(0.48), "Planning mating flanges & seam hardware...")
        seam_plans = [
            _build_contoured_flange_and_hardware_plan(
                context, target, post_cradle_bvh, shell_z_min, bmax_env.z,
                bcenter_env, bsize_pc, sectors[k]["seam0_dir"], seam_index=k,
            )
            for k in range(split_count)
        ]

        wedge_rad = (
            max(bsize_pc.x, bsize_pc.y) * 0.95
            + mm_to_bu(context, props.flange_width_mm + props.rib_height_mm + 26.0, target)
        )
        wedge_z0 = shell_z_min - mm_to_bu(context, 8.0, target)
        wedge_z1 = bmax_env.z + mm_to_bu(context, 8.0, target)
        flange_t_bu = mm_to_bu(context, props.flange_thickness_mm, target)
        seam_overshoot = mm_to_bu(context, 0.45, target)
        tol_bu = mm_to_bu(context, props.pin_tolerance_mm, target)

        bm_env_draft = get_evaluated_world_bmesh(context, env_obj, triangulate=False)
        front_vec = get_front_axis_vector(props.front_axis) if props.protect_front_face else None
        draft_eval = evaluate_envelope_split_draft(
            bm=bm_env_draft, bcenter=bcenter_env, bmin=bmin_env, bmax=bmax_env,
            split_count=split_count, azimuth_deg=props.split_azimuth_deg,
            draft_tol_deg=props.draft_tolerance_deg, front_vec=front_vec,
        )
        bm_env_draft.free()

        # STEP 6: FLANGE-BEFORE-HOLLOW PER SHELL HALF (2 live progress ticks per shell)
        for k, sec in enumerate(sectors):
            f_base = 0.50 + (0.42 * (k / float(split_count)))
            f_mid = 0.50 + (0.42 * ((k + 0.5) / float(split_count)))

            yield (_p(f_base), f"Shell {k + 1}/{split_count}: Merging flanges & slicing...")
            part_name = f"{target.name}_MotherMold_Part_{k + 1}"
            part_obj = bpy.data.objects.new(part_name, unified_shell.data.copy())
            cols["mold"].objects.link(part_obj)

            s0 = sec["seam0_dir"]
            n0_into = Vector((-s0.y, s0.x, 0.0)).normalized()
            plan0 = seam_plans[k]

            s1 = sec["seam1_dir"]
            n1_into = Vector((s1.y, -s1.x, 0.0)).normalized()
            plan1 = seam_plans[(k + 1) % split_count]

            flange0 = _create_flange_fin_object(
                context, target, f"__MC_Flange_{k}_A", cols["mold"],
                bcenter_env, s0, n0_into, flange_t_bu, plan0,
                seam_overshoot_bu=seam_overshoot, add_gussets=props.add_flange_gussets,
            )
            apply_boolean_op(part_obj, flange0, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(flange0)

            flange1 = _create_flange_fin_object(
                context, target, f"__MC_Flange_{k}_B", cols["mold"],
                bcenter_env, s1, n1_into, flange_t_bu, plan1,
                seam_overshoot_bu=seam_overshoot, add_gussets=props.add_flange_gussets,
            )
            apply_boolean_op(part_obj, flange1, operation="UNION", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(flange1)

            wedge_obj = _create_sector_wedge_object(
                f"__MC_Wedge_{k}", cols["mold"], bcenter_env, wedge_z0, wedge_z1,
                sec["a0_rad"], sec["a1_rad"], wedge_rad,
            )
            apply_boolean_op(part_obj, wedge_obj, operation="INTERSECT", preferred_solver="MANIFOLD", use_self=False)
            remove_object_safely(wedge_obj)

            yield (_p(f_mid), f"Shell {k + 1}/{split_count}: Hollowing cavity, keys & pins...")
            apply_boolean_op(part_obj, cavity_cutter, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)

            sec_pockets = pockets_by_sector.get(k)
            if sec_pockets is not None:
                apply_boolean_op(part_obj, sec_pockets, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)

            if hang_cutter is not None:
                apply_boolean_op(part_obj, hang_cutter, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)

            if ports_cutter is not None:
                apply_boolean_op(part_obj, ports_cutter, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)

            sec_bumps = bumps_by_sector.get(k)
            if sec_bumps is not None:
                apply_boolean_op(part_obj, sec_bumps, operation="UNION", preferred_solver="MANIFOLD", use_self=False)

            if ridge_obj is not None and k == ridge_owner_idx:
                apply_boolean_op(part_obj, ridge_obj, operation="UNION", preferred_solver="MANIFOLD", use_self=False)

            _apply_seam_hardware_to_part(
                context, target, part_obj, k, bcenter_env, s0, n0_into, plan0, is_male_seam=True, collection=cols["mold"]
            )
            _apply_seam_hardware_to_part(
                context, target, part_obj, k, bcenter_env, s1, n1_into, plan1, is_male_seam=False, collection=cols["mold"]
            )

            for sec_i, d_pos, dr_base, dr_tip, d_h in dowel_specs:
                if sec_i == k:
                    bm_ds = bmesh.new()
                    _add_frustum_to_bmesh(
                        bm_ds,
                        Vector((d_pos.x, d_pos.y, d_pos.z + mm_to_bu(context, 1.0, target))),
                        Vector((d_pos.x, d_pos.y, d_pos.z - (d_h + tol_bu * 1.5))),
                        dr_base + tol_bu, dr_tip + tol_bu, segments=18,
                    )
                    bmesh.ops.recalc_face_normals(bm_ds, faces=bm_ds.faces)
                    ds_obj = create_mesh_object_from_bmesh("__MC_RimDowelSock", bm_ds, cols["mold"], smooth=False)
                    bm_ds.free()
                    apply_boolean_op(part_obj, ds_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
                    remove_object_safely(ds_obj)

            cleaned_islands_total += remove_detached_mesh_islands(part_obj, keep_single_largest=True)

            part_obj["mc_pull_dir"] = tuple(sec["pull_dir"])
            part_obj["mc_exploded"] = False
            part_obj["mc_home_loc"] = tuple(part_obj.location)
            assign_preview_material(part_obj, f"MoldCraft_Shell_{k + 1}_Mat", _SHELL_PREVIEW_COLORS[k % len(_SHELL_PREVIEW_COLORS)], roughness=0.42)

            bm_p = get_evaluated_world_bmesh(context, part_obj)
            vol_bu3, _ = compute_bmesh_volume_and_area(bm_p)
            bm_p.free()

            vol_cm3 = bu3_to_cm3(context, vol_bu3, target)
            fil_g = vol_cm3 * props.filament_density_g_cm3 * props.infill_factor
            total_filament_g += fil_g

            p_item = props.mold_parts.add()
            p_item.name = f"Mother Shell {k + 1}/{split_count}"
            p_item.object_name = part_obj.name
            p_item.part_type = "SHELL"
            p_item.pull_vector = sec["pull_dir"]
            p_item.undercut_pct = draft_eval["sector_undercut_pcts"][k]
            p_item.volume_cm3 = vol_cm3
            p_item.filament_g = fil_g

        # STEP 7: Register Bridge / Plinth / Flush Pour Plug
        yield (_p(0.95), "Finalizing bridge/plinth & build costs...")
        if bridge_obj is not None:
            bridge_obj["mc_pull_dir"] = (0.0, 0.0, 1.0)
            bridge_obj["mc_exploded"] = False
            bridge_obj["mc_home_loc"] = tuple(bridge_obj.location)
            bm_br = get_evaluated_world_bmesh(context, bridge_obj)
            br_cm3 = bu3_to_cm3(context, compute_bmesh_volume_and_area(bm_br)[0], target)
            bm_br.free()
            br_g = br_cm3 * props.filament_density_g_cm3 * 0.90
            total_filament_g += br_g

            br_item = props.mold_parts.add()
            br_item.name = "Snap-On Suspension Bridge"
            br_item.object_name = bridge_obj.name
            br_item.part_type = "BRIDGE"
            br_item.pull_vector = Vector((0.0, 0.0, 1.0))
            br_item.volume_cm3 = br_cm3
            br_item.filament_g = br_g

        if plinth_obj is not None:
            plinth_obj["mc_pull_dir"] = (0.0, 0.0, 1.0)
            plinth_obj["mc_exploded"] = False
            plinth_obj["mc_home_loc"] = tuple(plinth_obj.location)
            bm_pl = get_evaluated_world_bmesh(context, plinth_obj)
            pl_cm3 = bu3_to_cm3(context, compute_bmesh_volume_and_area(bm_pl)[0], target)
            bm_pl.free()
            pl_g = pl_cm3 * props.filament_density_g_cm3 * props.infill_factor
            total_filament_g += pl_g

            pl_item = props.mold_parts.add()
            pl_item.name = "Conformal Base Plinth"
            pl_item.object_name = plinth_obj.name
            pl_item.part_type = "PLINTH"
            pl_item.pull_vector = Vector((0.0, 0.0, 1.0))
            pl_item.volume_cm3 = pl_cm3
            pl_item.filament_g = pl_g

        if pour_plug_params is not None:
            r_cb, cb_depth, r_pour_out, r_pour_in = pour_plug_params
            plug_obj = _build_flush_pour_plug(
                context, target, bcenter_env, shell_z_min, r_cb, cb_depth, r_pour_out, r_pour_in, cols["plinth"]
            )
            plug_obj["mc_pull_dir"] = (0.0, 0.0, -1.0)
            plug_obj["mc_exploded"] = False
            plug_obj["mc_home_loc"] = tuple(plug_obj.location)
            bm_pg = get_evaluated_world_bmesh(context, plug_obj)
            pg_cm3 = bu3_to_cm3(context, compute_bmesh_volume_and_area(bm_pg)[0], target)
            bm_pg.free()
            pg_g = pg_cm3 * props.filament_density_g_cm3 * 0.90
            total_filament_g += pg_g

            pg_item = props.mold_parts.add()
            pg_item.name = "Flush Pour Port Plug"
            pg_item.object_name = plug_obj.name
            pg_item.part_type = "PLUG"
            pg_item.pull_vector = Vector((0.0, 0.0, -1.0))
            pg_item.volume_cm3 = pg_cm3
            pg_item.filament_g = pg_g

        props.estimated_filament_g = total_filament_g
        props.estimated_filament_cost = (total_filament_g / 1000.0) * props.filament_cost_per_kg

        set_viewport_attribute_shading(context, enable=False)
        env_obj.hide_viewport = True
        _RUNTIME_CACHE["parting_preview"].clear()
        refresh_all_viewports(context)

        shore_lbl = get_silicone_shore_label(props)
        mode_lbl = "Open-Base + Bridge" if props.pour_system_mode == "OPEN_BASE_BRIDGE" else "Closed-Plinth"
        island_note = f" (cleaned {cleaned_islands_total} scrap island(s))" if cleaned_islands_total > 0 else ""
        result_box["ok"] = True
        result_box["msg"] = (
            f"Built clean {split_count}-Part {props.mold_strength_preset} Mold ({mode_lbl}){island_note}! "
            f"FDM: {total_filament_g:.0f}g (₹{props.estimated_filament_cost:.0f}) | "
            f"{shore_lbl}: {props.estimated_silicone_g:.0f}g (-{props.estimated_silicone_savings_pct:.0f}% vs block)."
        )
    finally:
        for tmp in (cavity_cutter, unified_shell, ports_cutter, key_blister_obj, ridge_obj, hang_cutter):
            if tmp is not None:
                remove_object_safely(tmp)
        for p_obj in pockets_by_sector.values():
            if p_obj is not None:
                remove_object_safely(p_obj)
        for b_obj in bumps_by_sector.values():
            if b_obj is not None:
                remove_object_safely(b_obj)


class MOLDCRAFT_OT_GenerateMotherMold(Operator):
    """Build clean, leakproof Mother Mold Shells with a live non-freezing progress bar"""
    bl_idname = "moldcraft.generate_mother_mold"
    bl_label = "Generate Mother Mold"
    bl_options = {"REGISTER", "UNDO"}

    def _cleanup_modal(self, context):
        if getattr(self, "_timer", None) is not None and context.window_manager:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        _clear_ui_progress(context)

    def invoke(self, context, event):
        if _PROGRESS_STATE["active"]:
            self.report({"WARNING"}, "A MoldCraft build is already running.")
            return {"CANCELLED"}
        ensure_object_mode(context)
        target = context.scene.moldcraft_props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        self._result = {"ok": False, "msg": ""}
        self._gen = _iter_mother_mold_steps(context, self._result, pct_start=0.0, pct_end=100.0)
        self._busy = False
        self._timer = None

        if context.window_manager:
            context.window_manager.progress_begin(0, 100)
        try:
            pct, msg = next(self._gen)
        except StopIteration:
            self._cleanup_modal(context)
            return {"CANCELLED"}

        _set_ui_progress(context, pct, msg)
        self._timer = context.window_manager.event_timer_add(0.03, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            self._cleanup_modal(context)
            self.report({"WARNING"}, "Mother Mold build cancelled.")
            return {"CANCELLED"}

        if event.type != "TIMER" or self._busy:
            return {"RUNNING_MODAL"}

        self._busy = True
        try:
            pct, msg = next(self._gen)
            _set_ui_progress(context, pct, msg)
            self._busy = False
            return {"RUNNING_MODAL"}
        except StopIteration:
            self._cleanup_modal(context)
            try:
                bpy.ops.ed.undo_push(message="Generate Mother Mold")
            except Exception:
                pass
            if self._result["ok"]:
                self.report({"INFO"}, self._result["msg"])
                return {"FINISHED"}
            self.report({"ERROR"}, self._result["msg"] or "Mother Mold build failed.")
            return {"CANCELLED"}
        except Exception as exc:
            self._cleanup_modal(context)
            self.report({"ERROR"}, f"Mother Mold error: {exc}")
            raise

    def execute(self, context):
        result_box = {"ok": False, "msg": ""}
        gen = _iter_mother_mold_steps(context, result_box, pct_start=0.0, pct_end=100.0)
        if context.window_manager:
            context.window_manager.progress_begin(0, 100)
        try:
            for pct, msg in gen:
                _set_ui_progress(context, pct, msg)
        finally:
            gen.close()
            _clear_ui_progress(context)
        if result_box["ok"]:
            self.report({"INFO"}, result_box["msg"])
            return {"FINISHED"}
        self.report({"ERROR"}, result_box["msg"] or "Mother Mold build failed.")
        return {"CANCELLED"}


class MOLDCRAFT_OT_ToggleExplodedView(Operator):
    """Toggle Exploded Assembly View to inspect recessed keys, hanging lip, bridge/plinth & hardware"""
    bl_idname = "moldcraft.toggle_exploded_view"
    bl_label = "Toggle Exploded View"
    bl_options = {"REGISTER", "UNDO"}

    explode_distance_mm: FloatProperty(name="Explode Offset (mm)", default=26.0, min=5.0, max=120.0)

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        offset_bu = mm_to_bu(context, self.explode_distance_mm, target)

        any_exploded = False
        movable_parts = []
        for p_item in props.mold_parts:
            if p_item.part_type not in {"SHELL", "BRIDGE", "PLINTH", "PLUG"}:
                continue
            obj = bpy.data.objects.get(p_item.object_name)
            if obj:
                movable_parts.append((obj, p_item))
                if obj.get("mc_exploded", False):
                    any_exploded = True

        if not movable_parts:
            self.report({"WARNING"}, "Generate a Mother Mold first.")
            return {"CANCELLED"}

        for obj, p_item in movable_parts:
            home = Vector(obj.get("mc_home_loc", tuple(obj.location)))
            if any_exploded:
                obj.location = home
                obj["mc_exploded"] = False
            else:
                obj["mc_home_loc"] = tuple(obj.location)
                pdir = Vector(obj.get("mc_pull_dir", tuple(p_item.pull_vector)))
                if pdir.length < 1e-6:
                    pdir = Vector((0.0, 0.0, 1.0))
                pdir.normalize()
                obj.location = home + (pdir * offset_bu)
                obj["mc_exploded"] = True

        refresh_all_viewports(context)
        self.report({"INFO"}, f"Mother Mold view: {'Assembled' if any_exploded else 'Exploded'} ({len(movable_parts)} parts).")
        return {"FINISHED"}


class MOLDCRAFT_OT_GenerateToleranceGauge(Operator):
    """Create a 10-minute (~5g PLA) FDM snap-fit calibration strip testing 0.20 / 0.25 / 0.30 / 0.35 mm pin tolerances"""
    bl_idname = "moldcraft.generate_tolerance_gauge"
    bl_label = "Generate 10-Min Tolerance Gauge"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        cols = get_project_collections(target)

        for i in range(len(props.mold_parts) - 1, -1, -1):
            if props.mold_parts[i].part_type == "GAUGE":
                old = bpy.data.objects.get(props.mold_parts[i].object_name)
                if old:
                    remove_object_safely(old)
                props.mold_parts.remove(i)

        pin_r0 = mm_to_bu(context, props.pin_diameter_mm * 0.5, target)
        pin_r1 = pin_r0 * 0.56
        pin_h = mm_to_bu(context, _get_safe_pin_height_mm(props), target)
        tols_mm = (0.20, 0.25, 0.30, 0.35)

        step_x = mm_to_bu(context, 14.0, target)
        bar_len = step_x * 4.4
        bar_w = mm_to_bu(context, 14.0, target)
        bar_h = mm_to_bu(context, max(5.2, _get_safe_pin_height_mm(props) + 2.2), target)

        offset_x = mm_to_bu(context, 65.0, target)
        if target and target.type == "MESH":
            offset_x = (target.dimensions.x * 0.65) + mm_to_bu(context, 38.0, target)

        ax_x, ax_y, ax_z = Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))

        bm_strip = bmesh.new()
        _add_oriented_box_to_bmesh(bm_strip, Vector((offset_x, 0.0, bar_h * 0.5)), ax_x, ax_y, ax_z, bar_len, bar_w, bar_h)

        pin_tab_y = -mm_to_bu(context, 18.0, target)
        tab_w = mm_to_bu(context, 12.0, target)
        tab_h = mm_to_bu(context, 3.0, target)
        _add_oriented_box_to_bmesh(bm_strip, Vector((offset_x, pin_tab_y, tab_h * 0.5)), ax_x, ax_y, ax_z, tab_w, tab_w, tab_h)
        _add_frustum_to_bmesh(
            bm_strip,
            Vector((offset_x, pin_tab_y, tab_h - mm_to_bu(context, 0.5, target))),
            Vector((offset_x, pin_tab_y, tab_h + pin_h)),
            pin_r0, pin_r1, segments=20,
        )
        bmesh.ops.recalc_face_normals(bm_strip, faces=bm_strip.faces)
        gauge_obj = create_mesh_object_from_bmesh("MoldCraft_Tolerance_Gauge_020_035", bm_strip, cols["plinth"], smooth=False)
        bm_strip.free()

        bm_cut = bmesh.new()
        slope = (pin_r0 - pin_r1) / max(pin_h, 1e-6)
        start_x = offset_x - (step_x * 1.5)
        notch_w = mm_to_bu(context, 1.3, target)

        for idx, t_mm in enumerate(tols_mm):
            cx = start_x + (step_x * idx)
            tol_bu = mm_to_bu(context, t_mm, target)
            sock_d = min(pin_h + tol_bu * 1.4, bar_h - mm_to_bu(context, 1.0, target))
            sr0 = pin_r0 + tol_bu
            sr1 = max(pin_r0 * 0.35, sr0 - (slope * sock_d))
            _add_frustum_to_bmesh(
                bm_cut,
                Vector((cx, 0.0, bar_h + mm_to_bu(context, 0.6, target))),
                Vector((cx, 0.0, bar_h - sock_d)),
                sr0, sr1, segments=20,
            )
            n_ticks = idx + 1
            for ti in range(n_ticks):
                tx = cx + ((ti - 0.5 * (n_ticks - 1)) * mm_to_bu(context, 2.3, target))
                _add_oriented_box_to_bmesh(
                    bm_cut,
                    Vector((tx, -bar_w * 0.5, bar_h * 0.5)),
                    ax_x, ax_y, ax_z, notch_w, mm_to_bu(context, 2.2, target), bar_h + mm_to_bu(context, 2.0, target),
                )

        bmesh.ops.recalc_face_normals(bm_cut, faces=bm_cut.faces)
        cut_obj = create_mesh_object_from_bmesh("__MC_GaugeCuts", bm_cut, cols["plinth"], smooth=False)
        bm_cut.free()
        apply_boolean_op(gauge_obj, cut_obj, operation="DIFFERENCE", preferred_solver="MANIFOLD", use_self=False)
        remove_object_safely(cut_obj)

        assign_preview_material(gauge_obj, "MoldCraft_Gauge_Mat", (0.95, 0.72, 0.16, 1.0), roughness=0.40)

        bm_g = get_evaluated_world_bmesh(context, gauge_obj)
        g_cm3 = bu3_to_cm3(context, compute_bmesh_volume_and_area(bm_g)[0], target)
        bm_g.free()

        g_item = props.mold_parts.add()
        g_item.name = "FDM Tolerance Gauge (1-4 = .20-.35mm)"
        g_item.object_name = gauge_obj.name
        g_item.part_type = "GAUGE"
        g_item.volume_cm3 = g_cm3
        g_item.filament_g = g_cm3 * props.filament_density_g_cm3 * 0.85

        self.report(
            {"INFO"},
            "Generated 10-Min FDM Tolerance Gauge (~5g PLA): 1 notch=0.20mm, 2=0.25mm, 3=0.30mm, 4=0.35mm.",
        )
        return {"FINISHED"}


# ==============================================================================
# === PART 5 END — APPEND PART 6 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 6 START (v1.3): FAST LOCAL-PATCH BRAND STAMP STUDIO =================
# ==============================================================================

_BRAND_REBUILD_LOCK = False


# ==============================================================================
# SECTION 6.1: TARGET RESOLUTION, MESH CLEANUP & TANGENT-FRAME ANCHORING
# ==============================================================================

def _clean_stamp_bmesh(context, bm, ref_obj):
    """
    Welds micro-duplicate vertices, dissolves zero-length/degenerate edges & faces
    (common in sharp serif fonts like A/M/W and SVGs), and unifies outward normals.
    """
    weld_bu = max(mm_to_bu(context, 0.008, ref_obj), 1e-7)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_bu)
    if len(bm.edges) > 0:
        bmesh.ops.dissolve_degenerate(bm, dist=weld_bu, edges=bm.edges)
    if len(bm.faces) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def resolve_brand_target_object(context):
    """
    Resolves which scene mesh object the Brand Stamp should preview/bake onto
    based on `props.brand_target_surface`.
    """
    props = context.scene.moldcraft_props

    if props.brand_target_surface in {"MASTER_BASE", "MASTER_BODY"}:
        obj = props.target_object
        return obj if (obj and obj.type == "MESH" and obj.name in bpy.data.objects) else None

    if props.brand_target_surface == "BASE_PLINTH":
        for p in props.mold_parts:
            if p.part_type == "PLINTH":
                obj = bpy.data.objects.get(p.object_name)
                if obj and obj.type == "MESH":
                    return obj
        return None

    if props.brand_target_surface == "MOLD_SHELL":
        act = context.active_object
        shell_names = {p.object_name for p in props.mold_parts if p.part_type == "SHELL"}
        if act and act.name in shell_names:
            return act
        if 0 <= props.active_part_index < len(props.mold_parts):
            p_act = props.mold_parts[props.active_part_index]
            if p_act.part_type == "SHELL":
                obj = bpy.data.objects.get(p_act.object_name)
                if obj and obj.type == "MESH":
                    return obj
        for p in props.mold_parts:
            if p.part_type == "SHELL":
                obj = bpy.data.objects.get(p.object_name)
                if obj and obj.type == "MESH":
                    return obj
        return None

    if props.brand_target_surface == "CUSTOM_OBJECT":
        obj = props.brand_custom_target
        return obj if (obj and obj.type == "MESH" and obj.name in bpy.data.objects) else None

    return props.target_object


def compute_default_brand_anchor(context, target_obj):
    """Computes an intelligent default world-space (anchor_co, anchor_normal) on `target_obj`."""
    props = context.scene.moldcraft_props
    bm = get_evaluated_world_bmesh(context, target_obj, triangulate=True)
    _, bmax, bcenter, bsize = get_world_bounds_from_bmesh(bm)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()

    surf = props.brand_target_surface
    probe_pad = mm_to_bu(context, 30.0, target_obj)

    if surf == "MASTER_BASE":
        origin = Vector((bcenter.x, bcenter.y, bmax.z + probe_pad))
        loc, nrm, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), bsize.z + (probe_pad * 2.0))
        if loc is not None:
            out_n = nrm.normalized() if (nrm and nrm.length > 1e-6) else Vector((0.0, 0.0, 1.0))
            if out_n.z < 0.0:
                out_n = -out_n
            return loc, out_n
        return Vector((bcenter.x, bcenter.y, bmax.z)), Vector((0.0, 0.0, 1.0))

    if surf == "BASE_PLINTH":
        off_y = min(bsize.y * 0.22, mm_to_bu(context, 14.0, target_obj))
        origin = Vector((bcenter.x, bcenter.y - off_y, bmax.z + probe_pad))
        loc, _, _, _ = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), bsize.z + (probe_pad * 2.0))
        if loc is not None:
            return loc, Vector((0.0, 0.0, 1.0))
        return Vector((bcenter.x, bcenter.y - off_y, bmax.z)), Vector((0.0, 0.0, 1.0))

    if surf == "MOLD_SHELL" and "mc_pull_dir" in target_obj:
        probe_dir = Vector(target_obj["mc_pull_dir"]).normalized()
    else:
        probe_dir = (-get_front_axis_vector(props.front_axis)).normalized()

    max_rad = (max(bsize.x, bsize.y) * 0.95) + probe_pad
    origin = Vector((bcenter.x + probe_dir.x * max_rad, bcenter.y + probe_dir.y * max_rad, bcenter.z))
    loc, nrm, _, _ = bvh.ray_cast(origin, -probe_dir, max_rad * 2.0)
    if loc is not None:
        out_n = nrm.normalized() if (nrm and nrm.length > 1e-6) else probe_dir
        if out_n.dot(probe_dir) < 0.0:
            out_n = -out_n
        return loc, out_n

    return Vector((bcenter.x, bcenter.y, bmax.z)), Vector((0.0, 0.0, 1.0))


def _build_stamp_tangent_frame(anchor_normal, rotation_deg=0.0):
    """Constructs a right-handed tangent basis (T, B, N) and applies user rotation around N."""
    n = anchor_normal.normalized() if anchor_normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))

    if abs(n.z) > 0.90:
        t_raw = Vector((1.0, 0.0, 0.0))
        t_vec = (t_raw - (n * t_raw.dot(n))).normalized()
        b_vec = n.cross(t_vec).normalized()
    else:
        z_up = Vector((0.0, 0.0, 1.0))
        b_vec = (z_up - (n * z_up.dot(n))).normalized()
        t_vec = b_vec.cross(n).normalized()

    if abs(rotation_deg) > 1e-4:
        rot_q = Matrix.Rotation(math.radians(rotation_deg), 3, n)
        t_vec = (rot_q @ t_vec).normalized()
        b_vec = (rot_q @ b_vec).normalized()

    return t_vec, b_vec, n


# ==============================================================================
# SECTION 6.2: TEXT, FONT, SVG & SCENE-LOGO 3D RELIEF BUILDER
# ==============================================================================

def _load_brand_font(props):
    """Loads custom .ttf/.otf font file if specified, else returns None (Blender default)."""
    raw_path = props.brand_font_path.strip()
    if not raw_path:
        return None
    abs_path = bpy.path.abspath(raw_path)
    if os.path.isfile(abs_path):
        try:
            return bpy.data.fonts.load(abs_path, check_existing=True)
        except Exception as exc:
            print(f"[MoldCraft Pro] Could not load font '{abs_path}': {exc}")
    return None


def _subdivide_long_edges_for_bending(bm, max_edge_len_bu, max_verts_cap=12000):
    """Subdivides long flat glyph/logo edges moderately for arc bending or 3D curved wrapping."""
    if max_edge_len_bu <= 1e-6:
        return
    for _ in range(2):
        if len(bm.verts) >= max_verts_cap:
            break
        long_edges = [e for e in bm.edges if e.calc_length() > max_edge_len_bu]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=False)
    bmesh.ops.triangulate(bm, faces=bm.faces)


def _create_text_relief_bmesh(context, props, ref_obj, total_thick_bu, draft_bu):
    """Creates a clean, low-poly watertight BMesh from Brand Text & Font settings."""
    text_body = props.brand_text.replace("\\n", "\n").strip()
    if not text_body:
        return None

    font_size_bu = mm_to_bu(context, props.brand_font_size_mm, ref_obj)
    safe_draft = min(draft_bu, total_thick_bu * 0.35, font_size_bu * 0.04)

    font_curve = bpy.data.curves.new(name="__MC_BrandFontTmp", type="FONT")
    font_curve.body = text_body
    font_curve.size = font_size_bu
    font_curve.space_character = props.brand_letter_spacing
    font_curve.space_line = props.brand_line_spacing
    font_curve.align_x = props.brand_align
    font_curve.align_y = "CENTER"
    font_curve.resolution_u = 5

    loaded_font = _load_brand_font(props)
    if loaded_font is not None:
        font_curve.font = loaded_font

    font_curve.offset = (font_size_bu * 0.020) if props.brand_font_style in {"BOLD", "BOLD_ITALIC"} else 0.0
    font_curve.shear = 0.20 if props.brand_font_style in {"ITALIC", "BOLD_ITALIC"} else 0.0

    font_curve.bevel_depth = max(0.0, safe_draft)
    font_curve.bevel_resolution = 1 if safe_draft > 1e-6 else 0
    font_curve.extrude = max((total_thick_bu * 0.5) - safe_draft, mm_to_bu(context, 0.08, ref_obj))

    tmp_obj = bpy.data.objects.new("__MC_BrandTextObj", font_curve)
    context.scene.collection.objects.link(tmp_obj)

    depsgraph = context.evaluated_depsgraph_get()
    depsgraph.update()
    eval_obj = tmp_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj)
    remove_object_safely(tmp_obj)

    if len(mesh.polygons) == 0:
        bpy.data.meshes.remove(mesh)
        return None

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    _clean_stamp_bmesh(context, bm, ref_obj)
    return bm


def _ensure_svg_importer_available():
    """Checks for Blender's built-in SVG curve importer, enabling it automatically if needed."""
    if hasattr(bpy.ops.import_curve, "svg"):
        return True
    try:
        bpy.ops.preferences.addon_enable(module="io_curve_svg")
        return hasattr(bpy.ops.import_curve, "svg")
    except Exception:
        return False


def _create_svg_logo_relief_bmesh(context, props, ref_obj, total_thick_bu, draft_bu):
    """Imports a vector .svg logo file, scales to `brand_logo_size_mm`, and extrudes a clean 3D relief."""
    raw_path = props.brand_svg_filepath.strip()
    if not raw_path:
        return None
    abs_path = bpy.path.abspath(raw_path)
    if not os.path.isfile(abs_path):
        return None
    if not _ensure_svg_importer_available():
        print("[MoldCraft Pro] Blender's io_curve_svg importer is unavailable.")
        return None

    prev_active = context.view_layer.objects.active
    prev_selected = list(context.selected_objects)
    before_objs = set(bpy.data.objects)
    before_cols = set(bpy.data.collections)

    try:
        bpy.ops.import_curve.svg(filepath=abs_path)
    except Exception as exc:
        print(f"[MoldCraft Pro] SVG import failed: {exc}")
        return None

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    new_cols = [c for c in bpy.data.collections if c not in before_cols]
    curve_objs = [o for o in new_objs if o.type == "CURVE"]

    combined_bm = None
    try:
        if not curve_objs:
            return None

        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        raw_xs, raw_ys = [], []
        for c_obj in curve_objs:
            for corner in c_obj.bound_box:
                wc = c_obj.matrix_world @ Vector(corner)
                raw_xs.append(wc.x)
                raw_ys.append(wc.y)
        if not raw_xs:
            return None

        max_span = max(max(raw_xs) - min(raw_xs), max(raw_ys) - min(raw_ys), 1e-6)
        cx = 0.5 * (min(raw_xs) + max(raw_xs))
        cy = 0.5 * (min(raw_ys) + max(raw_ys))

        target_size_bu = mm_to_bu(context, props.brand_logo_size_mm, ref_obj)
        scale_factor = target_size_bu / max_span
        safe_draft = min(draft_bu, total_thick_bu * 0.35, target_size_bu * 0.03)
        raw_extrude = max(((total_thick_bu * 0.5) - safe_draft) / scale_factor, 1e-6)
        raw_bevel = max(0.0, safe_draft / scale_factor)

        combined_bm = bmesh.new()
        for c_obj in curve_objs:
            cd = c_obj.data
            cd.dimensions = "2D"
            cd.fill_mode = "BOTH"
            cd.resolution_u = 6
            cd.bevel_depth = raw_bevel
            cd.bevel_resolution = 1 if raw_bevel > 1e-7 else 0
            cd.extrude = raw_extrude

        depsgraph.update()
        for c_obj in curve_objs:
            ev = c_obj.evaluated_get(depsgraph)
            m = bpy.data.meshes.new_from_object(ev)
            if len(m.polygons) > 0:
                bm_p = bmesh.new()
                bm_p.from_mesh(m)
                bm_p.transform(c_obj.matrix_world)
                for v in bm_p.verts:
                    v.co.x = (v.co.x - cx) * scale_factor
                    v.co.y = (v.co.y - cy) * scale_factor
                    v.co.z = v.co.z * scale_factor
                _clean_stamp_bmesh(context, bm_p, ref_obj)
                if len(bm_p.faces) > 0:
                    tmp_m = bpy.data.meshes.new("__mc_svg_part")
                    bm_p.to_mesh(tmp_m)
                    combined_bm.from_mesh(tmp_m)
                    bpy.data.meshes.remove(tmp_m)
                bm_p.free()
            bpy.data.meshes.remove(m)

        if len(combined_bm.faces) == 0:
            combined_bm.free()
            combined_bm = None
        else:
            _clean_stamp_bmesh(context, combined_bm, ref_obj)
    finally:
        for o in new_objs:
            remove_object_safely(o)
        for c in new_cols:
            if c.name in bpy.data.collections and len(c.objects) == 0:
                bpy.data.collections.remove(c)
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_selected:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active

    return combined_bm


def _create_scene_logo_relief_bmesh(context, props, ref_obj, total_thick_bu, draft_bu):
    """Converts an existing Scene Curve, Font, or Mesh logo into a normalized local-space relief BMesh."""
    src_obj = props.brand_logo_object
    if not src_obj or src_obj.name not in bpy.data.objects:
        return None

    target_size_bu = mm_to_bu(context, props.brand_logo_size_mm, ref_obj)

    if src_obj.type in {"CURVE", "FONT"}:
        tmp_data = src_obj.data.copy()
        if src_obj.type == "CURVE":
            tmp_data.dimensions = "2D"
            tmp_data.fill_mode = "BOTH"
        dims = src_obj.dimensions
        raw_max_xy = max(dims.x, dims.y, 1e-5)
        scale_f = target_size_bu / raw_max_xy
        safe_draft = min(draft_bu, total_thick_bu * 0.35, target_size_bu * 0.03)

        tmp_data.bevel_depth = max(0.0, safe_draft / scale_f)
        tmp_data.bevel_resolution = 1 if safe_draft > 1e-6 else 0
        tmp_data.extrude = max(((total_thick_bu * 0.5) - safe_draft) / scale_f, 1e-6)

        tmp_obj = bpy.data.objects.new("__MC_SceneLogoTmp", tmp_data)
        tmp_obj.scale = tuple(abs(s) if abs(s) > 1e-6 else 1.0 for s in src_obj.scale)
        context.scene.collection.objects.link(tmp_obj)

        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        ev = tmp_obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(ev)
        remove_object_safely(tmp_obj)

        if len(mesh.polygons) == 0:
            bpy.data.meshes.remove(mesh)
            return None
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bpy.data.meshes.remove(mesh)
    elif src_obj.type == "MESH":
        bm = get_evaluated_world_bmesh(context, src_obj, triangulate=False)
        if len(bm.faces) == 0:
            bm.free()
            return None
    else:
        return None

    _, _, bcenter, bsize = get_world_bounds_from_bmesh(bm)
    s_xy = target_size_bu / max(bsize.x, bsize.y, 1e-6)
    s_z = (total_thick_bu / bsize.z) if bsize.z > 1e-6 else 1.0
    for v in bm.verts:
        v.co.x = (v.co.x - bcenter.x) * s_xy
        v.co.y = (v.co.y - bcenter.y) * s_xy
        v.co.z = (v.co.z - bcenter.z) * s_z

    _clean_stamp_bmesh(context, bm, ref_obj)
    return bm


def _apply_arc_mirror_and_surface_wrap(
    context,
    props,
    bm,
    target_obj,
    anchor_co,
    anchor_normal,
    depth_bu,
    embed_bu,
):
    """
    Positions, mirrors, arc-bends, and optionally BVH-wraps the Brand Stamp BMesh.
    Automatically skips expensive subdivision & ray-wrapping on flat surfaces
    (`MASTER_BASE` and `BASE_PLINTH`) so stamping stays crisp and instant.
    """
    bmin, bmax, bcenter, bsize = get_world_bounds_from_bmesh(bm)
    z_span = max(bmax.z - bmin.z, 1e-6)
    target_span = depth_bu + embed_bu
    z_target_min = (-embed_bu) if (props.brand_operation == "EMBOSS") else (-depth_bu)

    for v in bm.verts:
        v.co.x -= bcenter.x
        v.co.y -= bcenter.y
        u_z = (v.co.z - bmin.z) / z_span
        v.co.z = z_target_min + (u_z * target_span)

    if props.brand_mirror_text:
        for v in bm.verts:
            v.co.x = -v.co.x
        bmesh.ops.reverse_faces(bm, faces=bm.faces)

    # Smart flat-surface skip: flat bases & plinths never need 3D surface ray-wrapping
    is_flat_target = props.brand_target_surface in {"MASTER_BASE", "BASE_PLINTH"}
    do_wrap = props.brand_follow_surface and (not is_flat_target)

    if props.brand_arc_enabled or do_wrap:
        max_seg = max(mm_to_bu(context, 1.4, target_obj), max(bsize.x, bsize.y) / 26.0)
        _subdivide_long_edges_for_bending(bm, max_edge_len_bu=max_seg, max_verts_cap=12000)

    if props.brand_arc_enabled:
        r_arc = max(mm_to_bu(context, props.brand_arc_radius_mm, target_obj), mm_to_bu(context, 4.0, target_obj))
        min_r = r_arc * 0.12
        invert = props.brand_arc_invert
        for v in bm.verts:
            x, y = v.co.x, v.co.y
            theta = x / r_arc
            if not invert:
                r_eff = max(min_r, r_arc + y)
                v.co.x = r_eff * math.sin(theta)
                v.co.y = (r_eff * math.cos(theta)) - r_arc
            else:
                r_eff = max(min_r, r_arc - y)
                v.co.x = r_eff * math.sin(theta)
                v.co.y = r_arc - (r_eff * math.cos(theta))

    t_vec, b_vec, n_vec = _build_stamp_tangent_frame(anchor_normal, rotation_deg=props.brand_rotation_deg)
    off_x = mm_to_bu(context, props.brand_offset_x_mm, target_obj)
    off_y = mm_to_bu(context, props.brand_offset_y_mm, target_obj)
    frame_origin = anchor_co + (t_vec * off_x) + (b_vec * off_y)

    if not do_wrap:
        for v in bm.verts:
            v.co = frame_origin + (t_vec * v.co.x) + (b_vec * v.co.y) + (n_vec * v.co.z)
    else:
        target_bvh = build_world_bvh(context, target_obj)
        probe_out = max(mm_to_bu(context, 18.0, target_obj), max(bsize.x, bsize.y) * 0.55)
        ray_len = probe_out * 2.4

        for v in bm.verts:
            p_flat = frame_origin + (t_vec * v.co.x) + (b_vec * v.co.y)
            lz = v.co.z
            hit_loc, hit_nrm, _, _ = target_bvh.ray_cast(p_flat + (n_vec * probe_out), -n_vec, ray_len)
            if hit_loc is not None:
                if hit_nrm and hit_nrm.length > 1e-6:
                    hn = hit_nrm.normalized()
                    if hn.dot(n_vec) < 0.0:
                        hn = -hn
                    eff_n = ((hn * 0.72) + (n_vec * 0.28)).normalized()
                else:
                    eff_n = n_vec
                v.co = hit_loc + (eff_n * lz)
            else:
                near_loc, near_nrm, _, near_dist = target_bvh.find_nearest(p_flat)
                if near_loc is not None and near_dist <= probe_out:
                    eff_n = n_vec
                    if near_nrm and near_nrm.length > 1e-6:
                        nn = near_nrm.normalized()
                        if nn.dot(n_vec) > 0.20:
                            eff_n = ((nn * 0.65) + (n_vec * 0.35)).normalized()
                    v.co = near_loc + (eff_n * lz)
                else:
                    v.co = p_flat + (n_vec * lz)

    _clean_stamp_bmesh(context, bm, target_obj)


def rebuild_brand_stamp_preview(context):
    """Builds or live-updates the non-destructive 3D Brand Stamp Preview object."""
    global _BRAND_REBUILD_LOCK
    if _BRAND_REBUILD_LOCK:
        return None
    _BRAND_REBUILD_LOCK = True

    try:
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target_obj = resolve_brand_target_object(context)
        if not target_obj:
            return None

        prev_obj = props.brand_preview_obj
        has_prev = bool(prev_obj and prev_obj.name in bpy.data.objects and prev_obj.type == "MESH")
        prev_target_name = prev_obj.get("mc_brand_target", "") if has_prev else ""
        prev_surf_mode = prev_obj.get("mc_brand_surface", "") if has_prev else ""

        # Auto-recompute anchor whenever target mesh or surface mode changed
        if (
            (not props.brand_anchor_valid)
            or (prev_target_name and prev_target_name != target_obj.name)
            or (prev_surf_mode and prev_surf_mode != props.brand_target_surface)
        ):
            a_co, a_nrm = compute_default_brand_anchor(context, target_obj)
            props.brand_anchor_co = a_co
            props.brand_anchor_normal = a_nrm
            props.brand_anchor_valid = True

        anchor_co = Vector(props.brand_anchor_co)
        anchor_nrm = Vector(props.brand_anchor_normal)

        depth_bu = mm_to_bu(context, props.brand_depth_mm, target_obj)
        embed_mm = min(1.4, max(0.55, props.brand_depth_mm * 0.65))
        embed_bu = mm_to_bu(context, embed_mm, target_obj)
        total_thick_bu = depth_bu + embed_bu
        draft_bu = mm_to_bu(context, props.brand_bevel_draft_mm, target_obj)

        if props.brand_mode == "TEXT":
            bm = _create_text_relief_bmesh(context, props, target_obj, total_thick_bu, draft_bu)
        elif props.brand_mode == "SVG_LOGO":
            bm = _create_svg_logo_relief_bmesh(context, props, target_obj, total_thick_bu, draft_bu)
        else:
            bm = _create_scene_logo_relief_bmesh(context, props, target_obj, total_thick_bu, draft_bu)

        if bm is None or len(bm.faces) == 0:
            if bm is not None:
                bm.free()
            return None

        _apply_arc_mirror_and_surface_wrap(
            context=context,
            props=props,
            bm=bm,
            target_obj=target_obj,
            anchor_co=anchor_co,
            anchor_normal=anchor_nrm,
            depth_bu=depth_bu,
            embed_bu=embed_bu,
        )

        ref_master = props.target_object or target_obj
        cols = get_project_collections(ref_master)

        if has_prev:
            prev_obj.matrix_world = Matrix.Identity(4)
            bm.to_mesh(prev_obj.data)
            bm.free()
            prev_obj.data.update()
            set_mesh_smooth(prev_obj.data, smooth=False)
            prev_obj.hide_viewport = False
            stamp_obj = prev_obj
        else:
            stamp_obj = create_mesh_object_from_bmesh(
                f"{ref_master.name}_BrandStamp_Preview", bm, cols["brand"], smooth=False
            )
            bm.free()
            props.brand_preview_obj = stamp_obj

        stamp_obj["mc_brand_target"] = target_obj.name
        stamp_obj["mc_brand_surface"] = props.brand_target_surface
        if props.brand_operation == "DEBOSS":
            assign_preview_material(stamp_obj, "MoldCraft_BrandDeboss_Mat", (0.95, 0.24, 0.16, 1.0), roughness=0.35)
        else:
            assign_preview_material(stamp_obj, "MoldCraft_BrandEmboss_Mat", (0.95, 0.76, 0.16, 1.0), roughness=0.30)

        refresh_all_viewports(context)
        return stamp_obj
    finally:
        _BRAND_REBUILD_LOCK = False


# ==============================================================================
# SECTION 6.3: BRAND STAMP OPERATORS (SURFACE PICKER, FLIP 180 & FAST BAKE)
# ==============================================================================

class MOLDCRAFT_OT_PickBrandSurface(Operator):
    """Click directly on the Master Base, Statue, Mother Mold Shell, or Plinth to place your Logo/Text"""
    bl_idname = "moldcraft.pick_brand_surface"
    bl_label = "Click Surface to Place"
    bl_options = {"REGISTER", "UNDO"}

    def _is_inside_viewport(self, context, event):
        region = context.region
        if not region:
            return False
        return (0 <= event.mouse_region_x <= region.width) and (0 <= event.mouse_region_y <= region.height)

    def invoke(self, context, event):
        ensure_object_mode(context)
        target_obj = resolve_brand_target_object(context)
        if not target_obj:
            self.report({"WARNING"}, "Target surface mesh not found. Generate or select it first.")
            return {"CANCELLED"}
        if not context.area or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run this picker from the 3D Viewport sidebar.")
            return {"CANCELLED"}

        target_obj.hide_viewport = False
        self._target_obj = target_obj
        self._bvh = build_world_bvh(context, target_obj)

        context.area.header_text_set(
            f"MoldCraft Brand Picker: LEFT-CLICK anywhere on '{target_obj.name}' | ESC/RIGHT-CLICK to cancel"
        )
        if context.window:
            context.window.cursor_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _cleanup(self, context):
        if context.area:
            context.area.header_text_set(None)
        if context.window:
            context.window.cursor_set("DEFAULT")

    def modal(self, context, event):
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if event.type in {"RIGHTMOUSE", "ESC"}:
            self._cleanup(context)
            return {"CANCELLED"}
        if not self._is_inside_viewport(context, event):
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            region = context.region
            rv3d = context.region_data
            coord = (event.mouse_region_x, event.mouse_region_y)
            ray_origin = region_2d_to_origin_3d(region, rv3d, coord)
            ray_dir = region_2d_to_vector_3d(region, rv3d, coord)

            loc, nrm, _, _ = self._bvh.ray_cast(ray_origin, ray_dir)
            if loc is None:
                self.report({"WARNING"}, f"Click directly on '{self._target_obj.name}'.")
                return {"RUNNING_MODAL"}

            props = context.scene.moldcraft_props
            out_n = nrm.normalized() if (nrm and nrm.length > 1e-6) else Vector((0.0, 0.0, 1.0))
            if out_n.dot(ray_dir) > 0.0:
                out_n = -out_n

            prev_live = props.brand_live_update
            props.brand_live_update = False
            props.brand_anchor_co = loc
            props.brand_anchor_normal = out_n
            props.brand_anchor_valid = True
            props.brand_offset_x_mm = 0.0
            props.brand_offset_y_mm = 0.0
            if props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
                props.brand_preview_obj["mc_brand_target"] = self._target_obj.name
                props.brand_preview_obj["mc_brand_surface"] = props.brand_target_surface
            props.brand_live_update = prev_live

            context.scene.cursor.location = loc
            stamp_obj = rebuild_brand_stamp_preview(context)
            self._cleanup(context)

            if stamp_obj:
                self.report({"INFO"}, f"Placed Brand Stamp preview on '{self._target_obj.name}'.")
            else:
                self.report({"WARNING"}, "Anchor set, but Brand Text / SVG / Logo source is empty.")
            return {"FINISHED"}

        return {"RUNNING_MODAL"}


class MOLDCRAFT_OT_CenterBrandOnTarget(Operator):
    """Auto-center the Brand Stamp cleanly onto the selected Target Surface"""
    bl_idname = "moldcraft.center_brand_on_target"
    bl_label = "Auto-Center"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target_obj = resolve_brand_target_object(context)
        if not target_obj:
            self.report({"WARNING"}, "Target surface mesh not found. Generate or select it first.")
            return {"CANCELLED"}

        a_co, a_nrm = compute_default_brand_anchor(context, target_obj)
        prev_live = props.brand_live_update
        props.brand_live_update = False
        props.brand_anchor_co = a_co
        props.brand_anchor_normal = a_nrm
        props.brand_anchor_valid = True
        props.brand_offset_x_mm = 0.0
        props.brand_offset_y_mm = 0.0
        if props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
            props.brand_preview_obj["mc_brand_target"] = target_obj.name
            props.brand_preview_obj["mc_brand_surface"] = props.brand_target_surface
        props.brand_live_update = prev_live

        stamp_obj = rebuild_brand_stamp_preview(context)
        if not stamp_obj:
            self.report({"WARNING"}, "Could not generate stamp preview — verify Brand Text, SVG path, or Logo object.")
            return {"CANCELLED"}

        self.report({"INFO"}, f"Brand Stamp centered on '{target_obj.name}'. Adjust sliders, then click Bake.")
        return {"FINISHED"}


class MOLDCRAFT_OT_FlipBrand180(Operator):
    """Rotate the Brand Stamp by 180° (ideal for flipping text upright on an inverted-casting idol wall)"""
    bl_idname = "moldcraft.flip_brand_180"
    bl_label = "Flip 180°"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.moldcraft_props
        new_ang = props.brand_rotation_deg + 180.0
        if new_ang > 180.0:
            new_ang -= 360.0
        props.brand_rotation_deg = new_ang
        if not props.brand_live_update and props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
            rebuild_brand_stamp_preview(context)
        return {"FINISHED"}


class MOLDCRAFT_OT_PreviewBrandStamp(Operator):
    """Generate or refresh the live 3D Brand Stamp Preview"""
    bl_idname = "moldcraft.preview_brand_stamp"
    bl_label = "Update Preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        stamp_obj = rebuild_brand_stamp_preview(context)
        if not stamp_obj:
            self.report({"WARNING"}, "Check target surface and Text / SVG / Logo source before previewing.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Updated live preview '{stamp_obj.name}'.")
        return {"FINISHED"}


class MOLDCRAFT_OT_DeleteBrandPreview(Operator):
    """Remove the unbaked live Brand Stamp Preview object"""
    bl_idname = "moldcraft.delete_brand_preview"
    bl_label = "Clear Preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        if props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
            remove_object_safely(props.brand_preview_obj)
        props.brand_preview_obj = None
        refresh_all_viewports(context)
        self.report({"INFO"}, "Live Brand Stamp preview removed.")
        return {"FINISHED"}


class MOLDCRAFT_OT_ApplyBrandStamp(Operator):
    """RAM-safe ~1-second Local-Patch Boolean bake of the Brand Stamp permanently into the target surface"""
    bl_idname = "moldcraft.apply_brand_stamp"
    bl_label = "Bake Stamp (Fast Local Patch)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props

        stamp_obj = props.brand_preview_obj
        if not stamp_obj or stamp_obj.name not in bpy.data.objects:
            stamp_obj = rebuild_brand_stamp_preview(context)
        if not stamp_obj:
            self.report({"WARNING"}, "Generate a Brand Stamp Preview before baking.")
            return {"CANCELLED"}

        target_name = stamp_obj.get("mc_brand_target", "")
        target_obj = bpy.data.objects.get(target_name) if target_name else resolve_brand_target_object(context)
        if not target_obj or target_obj.type != "MESH":
            self.report({"WARNING"}, "Target surface mesh no longer exists.")
            return {"CANCELLED"}

        bool_op = "UNION" if props.brand_operation == "EMBOSS" else "DIFFERENCE"

        if context.window:
            context.window.cursor_set("WAIT")
        try:
            orig_polys = len(target_obj.data.polygons)
            orig_verts = len(target_obj.data.vertices)

            # Fast Local-Patch Boolean keeps RAM < 50MB and finishes in ~1-2s even on 300k-face statues!
            ok = apply_local_patch_boolean_op(
                context=context,
                target_obj=target_obj,
                cutter_obj=stamp_obj,
                operation=bool_op,
                margin_mm=3.0,
            )

            # Guard against oversized flat base triangles whose vertices sat outside the small stamp AABB
            if ok and len(target_obj.data.polygons) == orig_polys and len(target_obj.data.vertices) == orig_verts:
                ok = apply_boolean_op(
                    target_obj,
                    stamp_obj,
                    operation=bool_op,
                    preferred_solver="MANIFOLD",
                    use_self=False,
                )

            if not ok:
                self.report({"ERROR"}, "Boolean bake failed — try lowering Draft Bevel slightly or verify mesh is watertight.")
                return {"CANCELLED"}

            item = props.brand_items.add()
            label_src = (
                props.brand_text.replace("\\n", " ")[:18]
                if props.brand_mode == "TEXT"
                else (os.path.basename(props.brand_svg_filepath)[:18] if props.brand_mode == "SVG_LOGO" else "Scene Logo")
            )
            item.name = f"{label_src} ({props.brand_operation.title()})"
            item.object_name = stamp_obj.name
            item.target_object_name = target_obj.name
            item.mode = props.brand_mode
            item.operation = props.brand_operation
            item.is_applied = True
            props.active_brand_index = len(props.brand_items) - 1

            remove_object_safely(stamp_obj)
            props.brand_preview_obj = None

            if target_obj == props.target_object:
                check_envelope_sync(context)
            refresh_all_viewports(context)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self.report(
            {"INFO"},
            f"Baked {props.brand_operation.title()} stamp cleanly into '{target_obj.name}'!",
        )
        return {"FINISHED"}


# ==============================================================================
# === PART 6 END — APPEND PART 7 DIRECTLY BELOW THIS LINE ======================
# ==============================================================================
# ==============================================================================
# === PART 7 START (v1.3): 3-TIER UI, 1-CLICK AUTO-BUILD & BATCH STL EXPORTER ==
# ==============================================================================

# ==============================================================================
# SECTION 7.1: 1-CLICK AUTO-BUILD, BATCH STL EXPORTER & WORKSPACE OPERATORS
# ==============================================================================

def _create_export_ready_copy(context, src_obj, part_type, orient_flat=True):
    """
    Creates a temporary world-space duplicate ready for mm-scale STL export:
      - Always collapses any active Exploded View offset back to home coords.
      - When `orient_flat` is True:
          * SHELL, BRIDGE & PLINTH flip 180 deg around X so their wide flat
            mouth / bridge top / plinth back sits dead-flat at Z = 0 (100% support-free!).
          * PLUG & GAUGE keep native orientation (flat bottom at Z = 0, stem/pins up).
          * MASTER keeps casting orientation, centered at XY = (0, 0), Z = 0.
    """
    bm = get_evaluated_world_bmesh(context, src_obj, triangulate=False)

    if src_obj.get("mc_exploded", False):
        home = Vector(src_obj.get("mc_home_loc", tuple(src_obj.location)))
        delta = home - src_obj.location
        bm.transform(Matrix.Translation(delta))

    if orient_flat:
        if part_type in {"SHELL", "BRIDGE", "PLINTH"}:
            bm.transform(Matrix.Rotation(math.pi, 4, "X"))

        bmin, _, bcenter, _ = get_world_bounds_from_bmesh(bm)
        bm.transform(Matrix.Translation(Vector((-bcenter.x, -bcenter.y, -bmin.z))))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    temp_obj = create_mesh_object_from_bmesh(
        f"__MC_ExportTmp_{src_obj.name}", bm, context.scene.collection, smooth=False
    )
    bm.free()
    return temp_obj


def _iter_one_click_autobuild_steps(context, result_box):
    """Full 0–100% step generator for Auto-Build Complete Mold with live UI repaints."""
    ensure_object_mode(context)
    props = context.scene.moldcraft_props
    target = props.target_object
    if not target or target.type != "MESH":
        result_box["ok"] = False
        result_box["msg"] = "Select a Master Idol first."
        return

    yield (4.0, "Scanning 3D volumetric air traps...")
    if not props.analysis_valid:
        run_full_air_trap_analysis(context)

    yield (16.0, "Generating air vents / cut guides...")
    if props.total_trap_count > 0 or props.vent_add_base_sprue:
        bpy.ops.moldcraft.generate_vents_by_strategy()
        if len(props.vents) > 0:
            yield (24.0, "Fusing vents to flush print master...")
            bpy.ops.moldcraft.fuse_vents_to_master()

    yield (32.0, "Building matrix silicone envelope & release draft...")
    env_obj, _ = build_matrix_silicone_envelope(context)
    if not env_obj:
        result_box["ok"] = False
        result_box["msg"] = "Auto-Build stopped: Silicone Envelope failed."
        return

    yield (44.0, "Analyzing best front-safe parting split...")
    if props.split_count_mode == "AUTO":
        bpy.ops.moldcraft.analyze_parting_splits()

    # Stream all granular Mother Mold sub-steps smoothly from 52% -> 99%
    mold_res = {"ok": False, "msg": ""}
    yield from _iter_mother_mold_steps(context, mold_res, pct_start=52.0, pct_end=99.0)
    if not mold_res["ok"]:
        result_box["ok"] = False
        result_box["msg"] = mold_res["msg"] or "Auto-Build stopped during Mother Mold generation."
        return

    shore_lbl = get_silicone_shore_label(props)
    n_splits = get_effective_split_count(props)
    result_box["ok"] = True
    result_box["msg"] = (
        f"Complete {n_splits}-Part {props.mold_strength_preset} Mold ready! "
        f"FDM: {props.estimated_filament_g:.0f}g (₹{props.estimated_filament_cost:.0f}) | "
        f"{shore_lbl}: {props.estimated_silicone_g:.0f}g (-{props.estimated_silicone_savings_pct:.0f}% vs block)."
    )


class MOLDCRAFT_OT_OneClickAutoBuild(Operator):
    """1-Click Pipeline with Live Non-Freezing Progress Bar (0–100% + ESC cancel)"""
    bl_idname = "moldcraft.one_click_auto_build"
    bl_label = "Auto-Build Complete Mold"
    bl_options = {"REGISTER", "UNDO"}

    def _cleanup_modal(self, context):
        if getattr(self, "_timer", None) is not None and context.window_manager:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if getattr(self, "_gen", None) is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        _clear_ui_progress(context)

    def invoke(self, context, event):
        if _PROGRESS_STATE["active"]:
            self.report({"WARNING"}, "A MoldCraft build is already running.")
            return {"CANCELLED"}
        ensure_object_mode(context)
        target = context.scene.moldcraft_props.target_object
        if not target or target.type != "MESH":
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        self._result = {"ok": False, "msg": ""}
        self._gen = _iter_one_click_autobuild_steps(context, self._result)
        self._busy = False
        self._timer = None

        if context.window_manager:
            context.window_manager.progress_begin(0, 100)
        try:
            pct, msg = next(self._gen)
        except StopIteration:
            self._cleanup_modal(context)
            return {"CANCELLED"}

        _set_ui_progress(context, pct, msg)
        self._timer = context.window_manager.event_timer_add(0.03, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            self._cleanup_modal(context)
            self.report({"WARNING"}, "Auto-Build cancelled.")
            return {"CANCELLED"}

        if event.type != "TIMER" or self._busy:
            return {"RUNNING_MODAL"}

        self._busy = True
        try:
            pct, msg = next(self._gen)
            _set_ui_progress(context, pct, msg)
            self._busy = False
            return {"RUNNING_MODAL"}
        except StopIteration:
            self._cleanup_modal(context)
            try:
                bpy.ops.ed.undo_push(message="Auto-Build Complete Mold")
            except Exception:
                pass
            if self._result["ok"]:
                self.report({"INFO"}, self._result["msg"])
                return {"FINISHED"}
            self.report({"ERROR"}, self._result["msg"] or "Auto-Build failed.")
            return {"CANCELLED"}
        except Exception as exc:
            self._cleanup_modal(context)
            self.report({"ERROR"}, f"Auto-Build error: {exc}")
            raise

    def execute(self, context):
        result_box = {"ok": False, "msg": ""}
        gen = _iter_one_click_autobuild_steps(context, result_box)
        if context.window_manager:
            context.window_manager.progress_begin(0, 100)
        try:
            for pct, msg in gen:
                _set_ui_progress(context, pct, msg)
        finally:
            gen.close()
            _clear_ui_progress(context)
        if result_box["ok"]:
            self.report({"INFO"}, result_box["msg"])
            return {"FINISHED"}
        self.report({"ERROR"}, result_box["msg"] or "Auto-Build failed.")
        return {"CANCELLED"}

class MOLDCRAFT_OT_ExportBatchSTL(Operator):
    """Export all Mother Mold Shells, Bridge/Plinth, Pour Plug, Fused Master & Tolerance Gauge as mm STLs"""
    bl_idname = "moldcraft.export_batch_stl"
    bl_label = "Batch Export Print-Ready STLs"
    bl_options = {"REGISTER"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object
        if not target:
            self.report({"WARNING"}, "Select a Master Idol first.")
            return {"CANCELLED"}

        raw_dir = props.export_directory.strip() or "//MoldCraft_Exports/"
        if raw_dir.startswith("//") and not bpy.data.filepath:
            export_dir = os.path.join(os.path.expanduser("~"), "Desktop", "MoldCraft_Exports")
        else:
            export_dir = bpy.path.abspath(raw_dir)

        try:
            os.makedirs(export_dir, exist_ok=True)
        except OSError as exc:
            self.report({"ERROR"}, f"Could not create export folder '{export_dir}': {exc}")
            return {"CANCELLED"}

        export_queue = []
        for p_item in props.mold_parts:
            if p_item.part_type == "SILICONE":
                continue
            if p_item.part_type == "MASTER" and not props.export_master_with_vents:
                continue
            src_obj = bpy.data.objects.get(p_item.object_name)
            if src_obj and src_obj.type == "MESH":
                export_queue.append((p_item, src_obj))

        if not export_queue:
            self.report({"WARNING"}, "No Mother Mold parts, Bridge, Plinth, Gauge, or Master available to export yet.")
            return {"CANCELLED"}

        base_mm_scale = float(detect_mm_per_bu(context, target))
        shrink_mult = 1.0 + (props.shrinkage_scale_pct / 100.0)
        exported_files = []

        with MoldCraftProgress(context, "Exporting STLs", total_steps=len(export_queue)) as prog:
            for p_item, src_obj in export_queue:
                safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in src_obj.name)
                prog.step(f"Writing {safe_name}.stl")
                out_path = os.path.join(export_dir, f"{safe_name}.stl")
                part_scale = base_mm_scale if (p_item.part_type == "GAUGE") else (base_mm_scale * shrink_mult)

                temp_obj = _create_export_ready_copy(
                    context, src_obj, p_item.part_type, orient_flat=props.export_orient_flat
                )
                ok = export_object_stl_safe(context, temp_obj, out_path, global_scale=part_scale)
                remove_object_safely(temp_obj)
                if ok:
                    exported_files.append(safe_name + ".stl")

        shrink_note = f" (scale {props.shrinkage_scale_pct:+.2f}%)" if abs(props.shrinkage_scale_pct) > 1e-4 else ""
        self.report(
            {"INFO"},
            f"Exported {len(exported_files)} mm-scale STL file(s){shrink_note} to: {export_dir}",
        )
        return {"FINISHED"}


class MOLDCRAFT_OT_SelectListObject(Operator):
    """Select and focus the chosen Vent or Mold Part in the 3D Viewport"""
    bl_idname = "moldcraft.select_list_object"
    bl_label = "Select Part"
    bl_options = {"REGISTER", "UNDO"}

    object_name: StringProperty(default="")

    def execute(self, context):
        ensure_object_mode(context)
        obj = bpy.data.objects.get(self.object_name)
        if not obj:
            self.report({"WARNING"}, "Object no longer exists in scene.")
            return {"CANCELLED"}
        obj.hide_viewport = False
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj
        refresh_all_viewports(context)
        return {"FINISHED"}


class MOLDCRAFT_OT_TogglePartHide(Operator):
    """Show or hide an individual generated mold part in the 3D Viewport"""
    bl_idname = "moldcraft.toggle_part_hide"
    bl_label = "Toggle Visibility"
    bl_options = {"REGISTER", "UNDO"}

    object_name: StringProperty(default="")

    def execute(self, context):
        obj = bpy.data.objects.get(self.object_name)
        if not obj:
            return {"CANCELLED"}
        obj.hide_viewport = not obj.hide_viewport
        refresh_all_viewports(context)
        return {"FINISHED"}


class MOLDCRAFT_OT_ResetProject(Operator):
    """Clear all generated MoldCraft vents, brand previews, silicone envelope & mold parts (preserves Master Idol)"""
    bl_idname = "moldcraft.reset_project"
    bl_label = "Reset Generated Mold Project"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ensure_object_mode(context)
        props = context.scene.moldcraft_props
        target = props.target_object

        if target:
            target.hide_viewport = False
            cols = get_project_collections(target)
            for key in ("vents", "brand", "silicone", "mold", "plinth"):
                clear_collection_objects(cols[key])

        if props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
            remove_object_safely(props.brand_preview_obj)

        props.traps.clear()
        props.vents.clear()
        props.brand_items.clear()
        props.mold_parts.clear()

        props.brand_preview_obj = None
        props.brand_anchor_valid = False
        props.silicone_envelope_obj = None
        props.analysis_valid = False
        props.modifier_mismatch_warning = False
        props.envelope_desync_warning = False
        props.plinth_base_tilt_warning = False

        props.total_trap_count = 0
        props.total_trap_volume_mm3 = 0.0
        props.viscous_face_pct = 0.0
        props.estimated_silicone_ml = 0.0
        props.estimated_silicone_g = 0.0
        props.estimated_silicone_cost = 0.0
        props.estimated_silicone_savings_pct = 0.0
        props.estimated_filament_g = 0.0
        props.estimated_filament_cost = 0.0
        props.active_trap_index = 0
        props.active_vent_index = 0
        props.active_brand_index = 0
        props.active_part_index = 0

        clear_runtime_overlays()
        set_viewport_attribute_shading(context, enable=False)
        refresh_all_viewports(context)
        self.report({"INFO"}, "MoldCraft generated assets cleared. Master Idol preserved.")
        return {"FINISHED"}


# ==============================================================================
# SECTION 7.2: INTERACTIVE UI LISTS (TRAPS, VENTS, BRAND STAMPS, MOLD PARTS)
# ==============================================================================

class MOLDCRAFT_UL_Traps(UIList):
    """Scrollable list of verified 3D volumetric air-trap pockets."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            if item.is_vented:
                sev_icon = "CHECKMARK"
            elif item.severity == "CRITICAL":
                sev_icon = "ERROR"
            elif item.severity == "MODERATE":
                sev_icon = "INFO"
            else:
                sev_icon = "DOT"

            row.label(text=item.name, icon=sev_icon)
            row.label(text=f"{item.volume_mm3:.1f} mm³")

            op_focus = row.operator("moldcraft.focus_trap_pocket", text="", icon="PIVOT_CURSOR")
            op_focus.trap_index = index

            op_vent = row.operator(
                "moldcraft.add_vent_for_active_trap",
                text="",
                icon="CHECKBOX_HLT" if item.is_vented else "CURVE_PATH",
            )
            op_vent.trap_index = index
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=f"#{item.trap_id}")


class MOLDCRAFT_UL_Vents(UIList):
    """Scrollable list of generated branches, collector trunks, dimples & base pour sprue."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            kind_icons = {
                "TRUNK": "MOD_ARRAY",
                "BRANCH": "CHECKMARK" if item.is_valid_monotonic else "ERROR",
                "DIMPLE": "DOT",
                "SPRUE": "MESH_CYLINDER",
            }
            row.label(text=item.name, icon=kind_icons.get(item.vent_kind, "CURVE_PATH"))
            if item.vent_kind in {"BRANCH", "TRUNK"}:
                row.label(text=f"{item.min_slope_deg:.0f}°")
            else:
                row.label(text=item.vent_kind.title())

            op_sel = row.operator("moldcraft.select_list_object", text="", icon="RESTRICT_SELECT_OFF")
            op_sel.object_name = item.object_name
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


class MOLDCRAFT_UL_BrandStamps(UIList):
    """History list of baked custom Text / SVG / Mesh Brand Stamps."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            src_icon = "FONT_DATA" if item.mode == "TEXT" else "OUTLINER_DATA_CURVE"
            row.label(text=item.name, icon=src_icon)
            row.label(text=item.target_object_name, icon="CHECKMARK" if item.is_applied else "DOT")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


class MOLDCRAFT_UL_Parts(UIList):
    """Scrollable inventory of generated Mother Mold shells, bridge, plinth, plug, gauge & master."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            icon_map = {
                "SHELL": "MOD_SOLIDIFY",
                "BRIDGE": "LINKED",
                "PLINTH": "MESH_CYLINDER",
                "PLUG": "MESH_CIRCLE",
                "SILICONE": "MATFLUID",
                "MASTER": "MESH_MONKEY",
                "GAUGE": "PREFERENCES",
            }
            row.label(text=item.name, icon=icon_map.get(item.part_type, "OBJECT_DATA"))

            if item.part_type == "SHELL":
                row.label(text=f"{item.filament_g:.0f}g | UC:{item.undercut_pct:.1f}%")
            elif item.part_type == "SILICONE":
                row.label(text=f"{item.volume_cm3:.0f}mL ({item.filament_g:.0f}g)")
            else:
                row.label(text=f"{item.filament_g:.0f}g")

            obj = bpy.data.objects.get(item.object_name)
            is_hidden = obj.hide_viewport if obj else False
            op_eye = row.operator(
                "moldcraft.toggle_part_hide",
                text="",
                icon="HIDE_ON" if is_hidden else "HIDE_OFF",
            )
            op_eye.object_name = item.object_name

            op_sel = row.operator("moldcraft.select_list_object", text="", icon="RESTRICT_SELECT_OFF")
            op_sel.object_name = item.object_name
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


# ==============================================================================
# SECTION 7.3: 3-TIER INDUSTRIAL N-PANEL SIDEBAR (MoldCraft Pro v1.3)
# ==============================================================================

class MOLDCRAFT_PT_MainPanel(Panel):
    """Primary Sidebar Panel for MoldCraft Pro v1.3 with Basic / Intermediate / Advanced Modes."""
    bl_label = "MoldCraft Pro v1.3"
    bl_idname = "MOLDCRAFT_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MoldCraft Pro"

    def draw(self, context):
        layout = self.layout
        props = context.scene.moldcraft_props
        target = props.target_object
        shore_lbl = get_silicone_shore_label(props)

        # --- Live Non-Freezing Progress Bar (Visible During Build) ---
        if _PROGRESS_STATE["active"]:
            pbox = layout.box()
            pct_val = _PROGRESS_STATE["pct"]
            lbl = f"{int(round(pct_val))}% — {_PROGRESS_STATE['text']}"
            try:
                pbox.progress(
                    factor=max(0.0, min(1.0, pct_val / 100.0)),
                    type="BAR",
                    text=lbl,
                )
            except Exception:
                pbox.label(text=lbl, icon="TIME")
            pbox.label(text="Press ESC to cancel after current step.", icon="INFO")

        # --- Top 3-Tier Complexity Switch (Basic | Interm. | Advanced) ---
        mode_row = layout.row(align=True)
        mode_row.prop(props, "ui_mode", expand=True)

        # --- Master Target Header Box ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(props, "target_object", text="Idol")
        row.operator("moldcraft.select_active_object", text="", icon="EYEDROPPER")

        if props.ui_mode == "ADVANCED":
            box.prop(props, "unit_mode", text="Units")

        if target and target.type == "MESH":
            mm_per_bu = detect_mm_per_bu(context, target)
            dx = bu_to_mm(context, target.dimensions.x, target)
            dy = bu_to_mm(context, target.dimensions.y, target)
            dz = bu_to_mm(context, target.dimensions.z, target)
            box.label(
                text=f"{dx:.0f} × {dy:.0f} × {dz:.0f} mm  |  {shore_lbl}  |  {props.mold_strength_preset}",
                icon="ORIENTATION_GLOBAL",
            )
            if props.ui_mode != "BASIC":
                box.label(
                    text=f"{len(target.data.polygons):,} faces  |  1 BU = {mm_per_bu:.0f} mm",
                    icon="MESH_DATA",
                )
        else:
            box.label(text="Select your idol mesh to auto-calibrate.", icon="INFO")

        # --- BASIC MODE: Clean 4-Step Guided Production Panel ---
        if props.ui_mode == "BASIC":
            self._draw_basic_workflow(context, layout, props)
            return

        # --- INTERMEDIATE / ADVANCED MODE: 5-Stage Engineering Tabs ---
        tab_row = layout.row(align=True)
        tab_row.prop(props, "ui_active_section", expand=True)

        if props.ui_active_section == "ANALYZE":
            self._draw_stage_analyze(context, layout, props)
        elif props.ui_active_section == "VENTS":
            self._draw_stage_vents(context, layout, props)
        elif props.ui_active_section == "BRAND":
            self._draw_stage_brand(context, layout, props)
        elif props.ui_active_section == "ENVELOPE":
            self._draw_stage_envelope(context, layout, props)
        elif props.ui_active_section == "MOTHER":
            self._draw_stage_mother_mold(context, layout, props)

    # ------------------------------------------------------------------
    # BASIC MODE: EFFORTLESS 4-STEP PRODUCTION WORKFLOW
    # ------------------------------------------------------------------
    def _draw_basic_workflow(self, context, layout, props):
        shore_lbl = get_silicone_shore_label(props)

        # STEP 1: Orient & Scan
        s1 = layout.box()
        s1.label(text="Step 1: Orient Flat Base Up (+Z) & Scan", icon="ORIENTATION_LOCAL")
        r1 = s1.row(align=True)
        r1.scale_y = 1.25
        r1.operator("moldcraft.level_flat_base", text="Level Base (+Z)", icon="ALIGN_TOP")
        r1.operator("moldcraft.flip_upside_down", text="Flip 180°", icon="FILE_REFRESH")

        r_sc = s1.row(align=True)
        r_sc.operator("moldcraft.analyze_air_traps", text="Scan 3D Air Traps", icon="SHADING_RENDERED")
        r_sc.operator("moldcraft.clear_heatmap", text="", icon="X")

        if props.modifier_mismatch_warning:
            w = s1.row()
            w.alert = True
            w.operator("moldcraft.apply_target_modifiers", icon="MODIFIER")

        if props.analysis_valid:
            if props.total_trap_count == 0:
                s1.label(text="Zero major air traps detected!", icon="CHECKMARK")
            else:
                s1.label(
                    text=f"Found {props.total_trap_count} real pockets ({props.total_trap_volume_mm3:.1f} mm³)",
                    icon="INFO",
                )

        # STEP 2: Auto-Calibrated Mold & Vent Presets
        s2 = layout.box()
        s2.label(text="Step 2: Choose Silicone & Mold Preset", icon="PREFERENCES")
        col2 = s2.column(align=True)
        col2.prop(props, "silicone_shore_preset", text="Silicone")
        if props.silicone_shore_preset == "CUSTOM":
            col2.prop(props, "silicone_custom_shore")
        col2.prop(props, "mold_strength_preset", text="Strength")
        col2.prop(props, "pour_system_mode", text="Pour Mode")
        col2.prop(props, "vent_strategy_mode", text="Vent Mode")
        col2.prop(props, "silicone_key_style", text="Keys")

        if props.pour_system_mode == "OPEN_BASE_BRIDGE":
            s2.label(text="Single open base pour + 10g Snap-On Bridge (zero stopper).", icon="INFO")
        else:
            s2.label(text="Base Plinth + Top Silicone Pour Port + Flush Plug.", icon="INFO")

        # STEP 3: 1-Click Auto-Build
        s3 = layout.box()
        s3.label(text="Step 3: Build Complete Mold Assembly", icon="MESH_ICOSPHERE")
        b_row = s3.row(align=True)
        b_row.scale_y = 1.5
        b_row.operator("moldcraft.one_click_auto_build", icon="PLAY")

        if len(props.mold_parts) > 0:
            e_row = s3.row(align=True)
            e_row.scale_y = 1.15
            e_row.operator("moldcraft.toggle_exploded_view", icon="FULLSCREEN_ENTER")

            s3.template_list("MOLDCRAFT_UL_Parts", "", props, "mold_parts", props, "active_part_index", rows=4)
            tot_cost = props.estimated_silicone_cost + props.estimated_filament_cost
            s3.label(
                text=f"PLA: {props.estimated_filament_g:.0f}g | {shore_lbl}: {props.estimated_silicone_g:.0f}g | Est: ₹{tot_cost:.0f}",
                icon="FUND",
            )

        # STEP 4: Export Print-Ready STLs
        s4 = layout.box()
        s4.label(text="Step 4: Export Support-Free STLs (mm)", icon="EXPORT")
        s4.prop(props, "export_directory", text="Folder")
        ex_r = s4.row(align=True)
        ex_r.scale_y = 1.3
        ex_r.operator("moldcraft.export_batch_stl", icon="FILE_3D")

    # ------------------------------------------------------------------
    # STAGE 1: LEVEL BASE, ORIENTATION & 3D VOLUMETRIC AIR-TRAP SCANNER
    # ------------------------------------------------------------------
    def _draw_stage_analyze(self, context, layout, props):
        is_adv = (props.ui_mode == "ADVANCED")

        box = layout.box()
        box.label(text="Casting Pour Orientation (+Z = Open Base)", icon="ORIENTATION_LOCAL")
        row = box.row(align=True)
        row.scale_y = 1.2
        row.operator("moldcraft.level_flat_base", text="Level Base (+Z)", icon="ALIGN_TOP")
        row.operator("moldcraft.flip_upside_down", text="Flip 180°", icon="FILE_REFRESH")

        box.operator("moldcraft.optimize_pour_orientation", icon="AUTO")

        col = box.column(align=True)
        sub = col.row(align=True)
        sub.prop(props, "tilt_x_deg")
        sub.prop(props, "tilt_y_deg")
        col.operator("moldcraft.apply_manual_tilt", icon="CHECKMARK")

        if is_adv:
            adv = box.row(align=True)
            adv.prop(props, "auto_opt_max_tilt", text="Max Tilt")
            adv.prop(props, "auto_opt_grid_steps", text="Grid")
            box.prop(props, "proxy_decimate_faces")

        box2 = layout.box()
        box2.label(text="3D Volumetric Air-Trap Scanner", icon="VIEWZOOM")
        col2 = box2.column(align=True)
        col2.prop(props, "min_trap_volume_mm3")
        if is_adv:
            col2.prop(props, "base_rim_band_mm")
            col2.prop(props, "viscous_slope_deg")

        tog = box2.row(align=True)
        tog.prop(props, "show_viscous_warnings", text="Yellow Ceiling")
        tog.prop(props, "show_gpu_markers", text="3D Labels")

        act = box2.row(align=True)
        act.scale_y = 1.35
        act.operator("moldcraft.analyze_air_traps", icon="SHADING_RENDERED")
        act.operator("moldcraft.clear_heatmap", text="", icon="X")

        if props.modifier_mismatch_warning:
            warn_box = layout.box()
            warn_box.alert = True
            warn_box.label(text="Unapplied modifiers hid Red/Yellow heatmap.", icon="ERROR")
            warn_box.operator("moldcraft.apply_target_modifiers", icon="MODIFIER")

        if props.analysis_valid:
            res_box = layout.box()
            if props.total_trap_count == 0:
                res_box.label(text="Zero Real 3D Air Traps! Clean pour.", icon="CHECKMARK")
            else:
                res_box.label(
                    text=f"Found {props.total_trap_count} 3D Pockets ({props.total_trap_volume_mm3:.1f} mm³)",
                    icon="ERROR",
                )
            res_box.label(
                text=f"Shallow Viscous Ceilings (Yellow): {props.viscous_face_pct:.1f}%",
                icon="INFO",
            )

            if len(props.traps) > 0:
                res_box.template_list(
                    "MOLDCRAFT_UL_Traps", "", props, "traps", props, "active_trap_index", rows=4
                )
                qrow = res_box.row(align=True)
                qrow.operator("moldcraft.add_vent_for_active_trap", text="Vent Selected", icon="CURVE_PATH")
                qrow.operator("moldcraft.generate_vents_by_strategy", text="Run Vent Mode", icon="MOD_ARRAY")

    # ------------------------------------------------------------------
    # STAGE 2: MODEL-CALIBRATED 3-MODE VENTING & BASE POUR SPRUE
    # ------------------------------------------------------------------
    def _draw_stage_vents(self, context, layout, props):
        is_adv = (props.ui_mode == "ADVANCED")

        box = layout.box()
        box.label(text="3-Mode Silicone-Safe Vent Strategy", icon="CURVE_PATH")
        col = box.column(align=True)
        col.prop(props, "vent_strategy_mode", text="Mode")
        col.prop(props, "vent_mix_preset", text="Mix")

        sc_row = col.row(align=True)
        sc_row.prop(props, "vent_scale_mult", text="Size Scale")
        sc_row.operator("moldcraft.auto_calibrate_vents", text="Auto-Fit", icon="AUTO")

        if props.vent_strategy_mode in {"CUT_AFTER_DEMOLD", "HYBRID"}:
            col.prop(props, "vent_add_dimples")
            if is_adv and props.vent_add_dimples:
                col.prop(props, "vent_dimple_dia_mm")
        if props.vent_strategy_mode == "SEAM_TREE":
            col.prop(props, "vent_trunk_count", text="Trunks")

        col.separator()
        col.prop(props, "vent_add_base_sprue")
        if props.vent_add_base_sprue:
            sp_r = col.row(align=True)
            sp_r.prop(props, "vent_sprue_style", text="")
            sp_r.prop(props, "vent_sprue_height_mm", text="H")
            col.operator("moldcraft.build_base_pour_sprue", icon="MESH_CYLINDER")

        act = box.row(align=True)
        act.scale_y = 1.35
        act.operator("moldcraft.generate_vents_by_strategy", icon="PLAY")

        sub_act = box.row(align=True)
        sub_act.operator("moldcraft.interactive_vent_picker", icon="EYEDROPPER")
        sub_act.operator("moldcraft.add_vent_for_active_trap", text="Vent Active", icon="ADD")

        if is_adv:
            pbox = layout.box()
            pbox.label(text="Fine Vent Dimensions (Auto-Calibrated)", icon="MOD_CURVE")
            cp = pbox.column(align=True)
            cp.prop(props, "vent_tip_diameter_mm")
            cp.prop(props, "vent_shaft_diameter_mm")
            cp.prop(props, "vent_trunk_diameter_mm")
            cp.prop(props, "vent_exit_flare_mm")
            cp.separator()
            cp.prop(props, "vent_auto_threshold_mm3")
            cp.prop(props, "vent_min_climb_deg")
            cp.prop(props, "vent_clearance_mm")
            cp.prop(props, "vent_penetration_mm")
            cp.prop(props, "vent_bevel_resolution")
            pbox.operator("moldcraft.update_vent_dimensions", icon="FILE_REFRESH")

        vbox = layout.box()
        vbox.label(text=f"Vent Assets ({len(props.vents)})", icon="OUTLINER_OB_CURVE")
        if len(props.vents) > 0:
            vbox.template_list("MOLDCRAFT_UL_Vents", "", props, "vents", props, "active_vent_index", rows=3)
            r = vbox.row(align=True)
            r.operator("moldcraft.remove_selected_vent", text="Remove", icon="TRASH")
            r.operator("moldcraft.clear_all_vents", text="Clear All", icon="X")

        f_row = vbox.row(align=True)
        f_row.scale_y = 1.3
        f_row.operator("moldcraft.fuse_vents_to_master", icon="MOD_BOOLEAN")

    # ------------------------------------------------------------------
    # STAGE 3: FAST LOCAL-PATCH BRAND STAMP STUDIO
    # ------------------------------------------------------------------
    def _draw_stage_brand(self, context, layout, props):
        is_adv = (props.ui_mode == "ADVANCED")

        tbox = layout.box()
        tbox.label(text="Target Surface & Placement", icon="SNAP_FACE")
        tbox.prop(props, "brand_target_surface", text="Target")
        if props.brand_target_surface == "CUSTOM_OBJECT":
            tbox.prop(props, "brand_custom_target", text="Mesh")

        resolved = resolve_brand_target_object(context)
        if resolved:
            tbox.label(text=f"Active: {resolved.name}", icon="CHECKMARK")
        else:
            w = tbox.row()
            w.alert = True
            w.label(text="Target mesh not built yet.", icon="INFO")

        prow = tbox.row(align=True)
        prow.scale_y = 1.25
        prow.operator("moldcraft.pick_brand_surface", icon="EYEDROPPER")
        prow.operator("moldcraft.center_brand_on_target", icon="ORIENTATION_CURSOR")

        sbox = layout.box()
        sbox.label(text="Custom Text / Vector Logo", icon="FONT_DATA")
        mrow = sbox.row(align=True)
        mrow.prop(props, "brand_mode", expand=True)

        if props.brand_mode == "TEXT":
            col = sbox.column(align=True)
            col.prop(props, "brand_text", text="Text")
            col.prop(props, "brand_font_path", text="Font")
            col.prop(props, "brand_font_style", text="Style")
            col.prop(props, "brand_font_size_mm")
            if is_adv:
                col.prop(props, "brand_align", text="Align")
                sub = col.row(align=True)
                sub.prop(props, "brand_letter_spacing", text="Tracking")
                sub.prop(props, "brand_line_spacing", text="Line Gap")
        elif props.brand_mode == "SVG_LOGO":
            col = sbox.column(align=True)
            col.prop(props, "brand_svg_filepath", text="SVG")
            col.prop(props, "brand_logo_size_mm")
        else:
            col = sbox.column(align=True)
            col.prop(props, "brand_logo_object", text="Logo Obj")
            col.prop(props, "brand_logo_size_mm")

        rbox = layout.box()
        rbox.label(text="Relief, Circular Arc & Position", icon="MOD_SHRINKWRAP")
        colr = rbox.column(align=True)
        op_row = colr.row(align=True)
        op_row.prop(props, "brand_operation", expand=True)
        d_row = colr.row(align=True)
        d_row.prop(props, "brand_depth_mm", text="Depth")
        d_row.prop(props, "brand_bevel_draft_mm", text="Draft")

        colr.prop(props, "brand_arc_enabled")
        if props.brand_arc_enabled:
            arc_r = colr.row(align=True)
            arc_r.prop(props, "brand_arc_radius_mm", text="Radius")
            arc_r.prop(props, "brand_arc_invert", text="Flip Arc", toggle=True)

        if is_adv:
            colr.prop(props, "brand_mirror_text")
            colr.prop(props, "brand_follow_surface")

        rot_r = colr.row(align=True)
        rot_r.prop(props, "brand_rotation_deg")
        rot_r.operator("moldcraft.flip_brand_180", text="Flip 180°", icon="LOOP_FORWARDS")

        off_r = colr.row(align=True)
        off_r.prop(props, "brand_offset_x_mm", text="X")
        off_r.prop(props, "brand_offset_y_mm", text="Y")
        if is_adv:
            colr.prop(props, "brand_live_update")

        act_box = layout.box()
        row_p = act_box.row(align=True)
        row_p.operator("moldcraft.preview_brand_stamp", icon="FILE_REFRESH")
        if props.brand_preview_obj and props.brand_preview_obj.name in bpy.data.objects:
            row_p.operator("moldcraft.delete_brand_preview", text="", icon="X")

        bake_row = act_box.row(align=True)
        bake_row.scale_y = 1.4
        bake_row.operator("moldcraft.apply_brand_stamp", icon="MOD_BOOLEAN")

        if len(props.brand_items) > 0:
            act_box.label(text=f"Baked Stamps ({len(props.brand_items)})", icon="CHECKMARK")
            act_box.template_list("MOLDCRAFT_UL_BrandStamps", "", props, "brand_items", props, "active_brand_index", rows=2)

    # ------------------------------------------------------------------
    # STAGE 4: SHORE-TUNABLE SILICONE ENVELOPE & SPLIT ANALYZER
    # ------------------------------------------------------------------
    def _draw_stage_envelope(self, context, layout, props):
        is_adv = (props.ui_mode == "ADVANCED")
        shore_lbl = get_silicone_shore_label(props)

        if props.envelope_desync_warning:
            dbox = layout.box()
            dbox.alert = True
            dbox.label(text="Master Idol changed — re-generate Silicone Envelope.", icon="ERROR")

        box = layout.box()
        box.label(text=f"Matrix Silicone Liner ({shore_lbl} RTV)", icon="MATFLUID")
        col = box.column(align=True)
        col.prop(props, "silicone_shore_preset", text="Shore Grade")
        if props.silicone_shore_preset == "CUSTOM":
            col.prop(props, "silicone_custom_shore")
        col.prop(props, "silicone_thickness_mm")
        if is_adv:
            col.prop(props, "envelope_voxel_mm")
            col.prop(props, "envelope_smooth_iters")
            col.prop(props, "envelope_convex_bias")
            col.prop(props, "include_vents_in_envelope")

        row = box.row(align=True)
        row.scale_y = 1.3
        row.operator("moldcraft.generate_silicone_envelope", icon="MOD_SKIN")
        if props.silicone_envelope_obj:
            row.operator("moldcraft.toggle_envelope_visibility", text="", icon="HIDE_OFF")

        if props.estimated_silicone_ml > 0.0:
            sbox = box.box()
            sbox.label(text=f"{shore_lbl}: {props.estimated_silicone_ml:.1f} mL (~{props.estimated_silicone_g:.0f} g)", icon="CHECKMARK")
            sbox.label(text=f"₹{props.estimated_silicone_cost:.0f}  |  Saves {props.estimated_silicone_savings_pct:.0f}% vs Block", icon="FUND")

        pbox = layout.box()
        pbox.label(text="Parting Split & Seam Rotation", icon="MOD_MIRROR")
        colp = pbox.column(align=True)
        colp.prop(props, "split_count_mode")
        colp.prop(props, "protect_front_face")
        if props.protect_front_face:
            colp.prop(props, "front_axis")
        if is_adv:
            colp.prop(props, "draft_tolerance_deg")

        row_opt = pbox.row(align=True)
        row_opt.scale_y = 1.25
        row_opt.operator("moldcraft.analyze_parting_splits", icon="AUTO")

        col_m = pbox.column(align=True)
        col_m.prop(props, "split_azimuth_deg")
        sub = col_m.row(align=True)
        sub.prop(props, "show_parting_preview")
        sub.operator("moldcraft.update_parting_preview", text="Update Draft", icon="SHADING_RENDERED")

        if props.silicone_envelope_obj:
            n_eff = get_effective_split_count(props)
            uc = props.best_undercut_pct
            uc_icon = "CHECKMARK" if uc <= 2.0 else ("INFO" if uc <= 6.0 else "ERROR")
            pbox.label(text=f"Active: {n_eff}-Part @ {props.split_azimuth_deg:.0f}° | Undercut: {uc:.2f}%", icon=uc_icon)

    # ------------------------------------------------------------------
    # STAGE 5: ECO / BALANCED / HEAVY MOTHER MOLD & BATCH STL EXPORT
    # ------------------------------------------------------------------
    def _draw_stage_mother_mold(self, context, layout, props):
        is_adv = (props.ui_mode == "ADVANCED")
        shore_lbl = get_silicone_shore_label(props)
        min_cushion = get_silicone_min_key_cushion_mm(props)

        if props.envelope_desync_warning:
            dbox = layout.box()
            dbox.alert = True
            dbox.label(text="Envelope out of sync — will auto-rebuild on Generate.", icon="INFO")

        # Core Preset & Pour System Box
        box = layout.box()
        box.label(text="Mold Preset & Pour Architecture", icon="MOD_SOLIDIFY")
        col = box.column(align=True)
        col.prop(props, "mold_strength_preset", text="Preset")
        col.prop(props, "pour_system_mode", text="Pour Mode")
        col.prop(props, "fastener_type", text="Clamping")

        if is_adv:
            col.separator()
            col.prop(props, "shell_wall_mm")
            sub = col.row(align=True)
            sub.prop(props, "flange_width_mm", text="Flange W")
            sub.prop(props, "flange_thickness_mm", text="Flange T")
            if props.fastener_type != "NONE":
                col.prop(props, "fastener_spacing_mm")
            col.prop(props, "add_flange_gussets")
            col.prop(props, "add_rim_lip")
            if props.add_rim_lip:
                col.prop(props, "rim_lip_width_mm")
            col.prop(props, "add_rim_hanging_lip")
            col.prop(props, "add_flash_trough")
            col.prop(props, "add_seal_bead")
            if props.add_seal_bead:
                col.prop(props, "seal_bead_radius_mm")
                hw_r_mm = 2.7 if props.fastener_type == "BOLTS_M5" else (2.2 if props.fastener_type == "BOLTS_M4" else 0.0)
                if props.add_alignment_pins:
                    hw_r_mm = max(hw_r_mm, (props.pin_diameter_mm * 0.5) + props.pin_tolerance_mm)
                trough_mm = 2.2 if props.add_flash_trough else 0.0
                req_fw = (hw_r_mm + trough_mm + (2.0 * props.seal_bead_radius_mm) + props.pin_tolerance_mm + 1.9) / 0.56
                if props.flange_width_mm < req_fw:
                    wb = col.row()
                    wb.alert = True
                    wb.label(text=f"Widen Flange >= {req_fw:.1f}mm for Seal Bead.", icon="INFO")
            col.prop(props, "add_part_id_notches")
            col.prop(props, "add_pry_slots")

        # Silicone Locking Keys & Cut Guide Box
        hbox = layout.box()
        hbox.label(text=f"{shore_lbl} Locking Keys & Alignment", icon="TOOL_SETTINGS")
        colh = hbox.column(align=True)
        colh.prop(props, "silicone_key_style", text="Key Style")
        if props.silicone_key_style != "NONE":
            rk = colh.row(align=True)
            rk.prop(props, "key_radius_mm", text="Size")
            rk.prop(props, "key_spacing_mm", text="Spacing")
            if props.silicone_key_style == "PROTRUDING_BUMPS" and (props.silicone_thickness_mm - props.key_radius_mm) < min_cushion:
                wk = colh.row()
                wk.alert = True
                wk.label(text=f"Protruding keys thin {shore_lbl} wall — switch to Recessed Pockets!", icon="ERROR")

        colh.prop(props, "back_slit_style", text="Back Slit")
        if is_adv and props.back_slit_style != "NONE":
            colh.prop(props, "back_slit_ridge_mm")

        if is_adv:
            colh.separator()
            colh.prop(props, "add_alignment_pins")
            if props.add_alignment_pins:
                colh.prop(props, "poka_yoke_pins")
                r = colh.row(align=True)
                r.prop(props, "pin_diameter_mm", text="Dia")
                r.prop(props, "pin_height_mm", text="Ht")
                r.prop(props, "pin_tolerance_mm", text="Fit")
                safe_pin = _get_safe_pin_height_mm(props)
                if safe_pin < (props.pin_height_mm - 0.05):
                    w = colh.row()
                    w.alert = True
                    w.label(text=f"Auto-clamp: Pin Ht -> {safe_pin:.1f}mm (protects flange)", icon="INFO")
            colh.prop(props, "add_external_ribs")
            if props.add_external_ribs:
                rr = colh.row(align=True)
                rr.prop(props, "rib_height_mm", text="Depth")
                rr.prop(props, "rib_width_mm", text="Width")
            colh.prop(props, "add_casting_cradle")

        # Closed-Plinth Specific Controls (hidden in clean Open-Base Bridge mode)
        if props.pour_system_mode == "CLOSED_PLINTH":
            cbox = layout.box()
            cbox.label(text="Closed-Plinth & Top Silicone Pour Port", icon="MESH_CYLINDER")
            colc = cbox.column(align=True)
            rp = colc.row(align=True)
            rp.prop(props, "pour_port_dia_mm", text="Pour Dia")
            rp.prop(props, "bleed_hole_dia_mm", text="Bleed")
            colc.prop(props, "add_pour_counterbore")
            if props.add_pour_counterbore and not props.add_casting_cradle:
                wc = colc.row()
                wc.alert = True
                wc.label(text="Enable Casting Stand for recessed counterbore + plug.", icon="INFO")

            if is_adv:
                colc.separator()
                colc.prop(props, "plinth_thickness_mm")
                colc.prop(props, "add_plinth_dowels")
                colc.prop(props, "add_footprint_recess")
                if props.add_footprint_recess:
                    colc.prop(props, "footprint_recess_depth_mm")
                    if props.plinth_base_tilt_warning:
                        wt = colc.row()
                        wt.alert = True
                        wt.label(text="Base tilted > 2° — run 'Level Base (+Z)' in Stage 1.", icon="ERROR")

        # Main Build, Explode & Tolerance Gauge Actions
        act = layout.row(align=True)
        act.scale_y = 1.45
        act.operator("moldcraft.generate_mother_mold", icon="MESH_ICOSPHERE")

        exp = layout.row(align=True)
        exp.scale_y = 1.15
        exp.operator("moldcraft.toggle_exploded_view", icon="FULLSCREEN_ENTER")
        if is_adv:
            exp.operator("moldcraft.generate_tolerance_gauge", text="Fit Gauge", icon="PREFERENCES")

        # Parts Inventory & Cost Summary
        if len(props.mold_parts) > 0:
            pbox = layout.box()
            pbox.label(text="Generated Assembly & Economics", icon="PACKAGE")
            pbox.template_list("MOLDCRAFT_UL_Parts", "", props, "mold_parts", props, "active_part_index", rows=4)
            tot_cost = props.estimated_silicone_cost + props.estimated_filament_cost
            c_col = pbox.column(align=True)
            c_col.label(text=f"FDM Filament: {props.estimated_filament_g:.0f} g (₹{props.estimated_filament_cost:.0f})", icon="MOD_WIREFRAME")
            c_col.label(
                text=f"{shore_lbl} Silicone: {props.estimated_silicone_g:.0f} g (₹{props.estimated_silicone_cost:.0f} | -{props.estimated_silicone_savings_pct:.0f}%)",
                icon="MATFLUID",
            )
            c_col.label(text=f"Total Mold Build Cost: ₹{tot_cost:.0f}", icon="FUND")

        # Batch STL Exporter
        ebox = layout.box()
        ebox.label(text="Slicer-Ready Batch STL Export (mm)", icon="EXPORT")
        ebox.prop(props, "export_directory", text="Folder")
        if is_adv:
            ebox.prop(props, "shrinkage_scale_pct")
        ebox.prop(props, "export_orient_flat")
        ebox.prop(props, "export_master_with_vents")
        erow = ebox.row(align=True)
        erow.scale_y = 1.3
        erow.operator("moldcraft.export_batch_stl", icon="FILE_3D")


class MOLDCRAFT_PT_EconomicsSubpanel(Panel):
    """Collapsible Material Economics, Tolerance Gauge & Reset sub-panel."""
    bl_label = "Economics, Fit Gauge & Reset"
    bl_idname = "MOLDCRAFT_PT_economics_subpanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MoldCraft Pro"
    bl_parent_id = "MOLDCRAFT_PT_main_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.moldcraft_props

        col = layout.column(align=True)
        col.prop(props, "silicone_density_g_cm3")
        col.prop(props, "silicone_cost_per_kg")
        col.separator()
        col.prop(props, "filament_density_g_cm3")
        col.prop(props, "infill_factor")
        col.prop(props, "filament_cost_per_kg")
        col.separator()
        col.operator("moldcraft.generate_tolerance_gauge", icon="PREFERENCES")
        col.operator("moldcraft.reset_project", icon="TRASH")


# ==============================================================================
# SECTION 7.4: ADDON REGISTRATION & LIFECYCLE (47 VERIFIED CLASSES)
# ==============================================================================

CLASSES = (
    # Data Model PropertyGroups (5)
    MoldCraftTrapItem,
    MoldCraftVentItem,
    MoldCraftBrandItem,
    MoldCraftPartItem,
    MoldCraftSettings,
    # Stage 1: Orientation, Level Base & 3D Volumetric Air-Trap Operators (9)
    MOLDCRAFT_OT_SelectActiveObject,
    MOLDCRAFT_OT_ApplyTargetModifiers,
    MOLDCRAFT_OT_FlipUpsideDown,
    MOLDCRAFT_OT_LevelFlatBase,
    MOLDCRAFT_OT_ApplyManualTilt,
    MOLDCRAFT_OT_OptimizePourOrientation,
    MOLDCRAFT_OT_AnalyzeAirTraps,
    MOLDCRAFT_OT_FocusTrapPocket,
    MOLDCRAFT_OT_ClearHeatmap,
    # Stage 2: Model-Calibrated 3-Mode Venting & Base Sprue Operators (9)
    MOLDCRAFT_OT_AutoCalibrateVents,
    MOLDCRAFT_OT_GenerateVentsByStrategy,
    MOLDCRAFT_OT_AddVentForActiveTrap,
    MOLDCRAFT_OT_BuildBasePourSprue,
    MOLDCRAFT_OT_InteractiveVentPicker,
    MOLDCRAFT_OT_UpdateVentDimensions,
    MOLDCRAFT_OT_RemoveSelectedVent,
    MOLDCRAFT_OT_ClearAllVents,
    MOLDCRAFT_OT_FuseVentsToMaster,
    # Stage 3: Fast Local-Patch Brand Stamp Studio Operators (6)
    MOLDCRAFT_OT_PickBrandSurface,
    MOLDCRAFT_OT_CenterBrandOnTarget,
    MOLDCRAFT_OT_FlipBrand180,
    MOLDCRAFT_OT_PreviewBrandStamp,
    MOLDCRAFT_OT_DeleteBrandPreview,
    MOLDCRAFT_OT_ApplyBrandStamp,
    # Stage 4: Matrix Silicone Envelope & Multi-Part Split Analyzer (4)
    MOLDCRAFT_OT_GenerateSiliconeEnvelope,
    MOLDCRAFT_OT_AnalyzePartingSplits,
    MOLDCRAFT_OT_UpdatePartingPreview,
    MOLDCRAFT_OT_ToggleEnvelopeVisibility,
    # Stage 5: Mother Mold, Exploded View & Tolerance Gauge (3)
    MOLDCRAFT_OT_GenerateMotherMold,
    MOLDCRAFT_OT_ToggleExplodedView,
    MOLDCRAFT_OT_GenerateToleranceGauge,
    # Master Pipeline, Export & Workspace Tools (5)
    MOLDCRAFT_OT_OneClickAutoBuild,
    MOLDCRAFT_OT_ExportBatchSTL,
    MOLDCRAFT_OT_SelectListObject,
    MOLDCRAFT_OT_TogglePartHide,
    MOLDCRAFT_OT_ResetProject,
    # UI Lists & 3-Tier Sidebar Panels (6)
    MOLDCRAFT_UL_Traps,
    MOLDCRAFT_UL_Vents,
    MOLDCRAFT_UL_BrandStamps,
    MOLDCRAFT_UL_Parts,
    MOLDCRAFT_PT_MainPanel,
    MOLDCRAFT_PT_EconomicsSubpanel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.moldcraft_props = PointerProperty(type=MoldCraftSettings)
    if _on_blend_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_blend_load_pre)
    ensure_gpu_handlers_registered()


def unregister():
    if _on_blend_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_blend_load_pre)
    remove_gpu_handlers()
    clear_runtime_overlays()
    if hasattr(bpy.types.Scene, "moldcraft_props"):
        del bpy.types.Scene.moldcraft_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()