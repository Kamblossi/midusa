"""11-Operator Compositional Structural Assembly DSL & Geometry Hygiene Engine (100% SI Metric)."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, field_validator

from engine.primitives.core_types import (
    ActiveForceState,
    BoundaryInterface,
    NonlinearityFlag,
    OrthogonalProperties,
    PrimitiveProvenance,
    TopologicalDimension,
)
from engine.primitives.ifc_schema import get_analytical_counterpart, validate_ifc_entity
from engine.primitives.plan_normalizer import (
    TARGET_TYPE_ALIASES,
    normalize_assembly_plan_dict,
    normalize_enum_value,
)
from engine.primitives.port_contracts import (
    resolve_end_release,
    validate_link_port_compatibility,
    validate_member_release_for_role,
)
from engine.primitives.section_library import (
    compute_orthotropic_panel_properties,
    resolve_material_props,
    resolve_section,
)
from engine.primitives.uniclass_index import resolve_codes_for_component, validate_uniclass_code
from engine.structural_graph import (
    StructuralAnnotation,
    StructuralGraph,
    StructuralLevel,
    StructuralLink,
    StructuralLoad,
    StructuralMember,
    StructuralNode,
    StructuralSupport,
    StructuralSurface,
    SurfaceOpening,
)


# ---------------------------------------------------------------------------
# Pydantic v2 Schemas for the 11 Compositional Operators & AssemblyPlan
# ---------------------------------------------------------------------------

Vector3D = Annotated[
    list[float],
    Field(
        min_length=3,
        max_length=3,
        json_schema_extra={"vector_shape": "[x, y, z]"},
    ),
]


class DefineGridOp(BaseModel):
    op: Literal["define_grid"]
    x_axes: list[Any] | dict[str, float] = Field(default_factory=list)
    y_axes: list[Any] | dict[str, float] = Field(default_factory=list)
    levels: list[Any] | dict[str, float] = Field(default_factory=list)


class NodePlacementSpec(BaseModel):
    id: str
    coords_mm: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[0.0, 0.0, 3000.0]"},
    )
    x_mm: float | None = None
    y_mm: float | None = None
    z_mm: float | None = None
    base_ref: str | None = None
    offset_mm: Vector3D = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        json_schema_extra={"vector_example": "[1500.0, 0.0, 0.0]"},
    )
    restraint: Literal["free", "pinned", "fixed", "roller"] = "free"
    port_type: str | None = None
    label: str = ""


class PlaceNodesOp(BaseModel):
    op: Literal["place_nodes"]
    nodes: list[NodePlacementSpec] = Field(default_factory=list)


class SpanMemberOp(BaseModel):
    op: Literal["span_member"]
    id: str | None = None
    group: str = "FRAME"
    start_ref: str | list[float]
    end_ref: str | list[float]
    section_ref: str | dict[str, Any] = "SHS 100x100x5.0"
    material_id: str | None = None
    role: str = "beam"
    end_release: Literal["rigid", "pinned", "pinned_ends", "axial_only", "tension_only", "compression_only"] | dict[str, Any] = "rigid"
    beta_angle_deg: float = 0.0
    ifc_entity: str | None = None
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None
    subdivide: int = 1


class PopulateFrameGridOp(BaseModel):
    op: Literal["populate_frame_grid"]
    x_range: list[str | int] | None = None
    y_range: list[str | int] | None = None
    level_range: list[str | int] | None = None
    omit_cells: list[Any] = Field(default_factory=list)
    omit_columns: list[Any] = Field(default_factory=list)
    cantilevers: list[dict[str, Any]] = Field(default_factory=list)
    column_section_ref: str | dict[str, Any] = "RECT 300x300"
    beam_x_section_ref: str | dict[str, Any] = "RECT 250x450"
    beam_y_section_ref: str | dict[str, Any] = "RECT 250x450"
    material_id: str | None = None
    column_ifc_entity: str = "IfcColumn"
    beam_ifc_entity: str = "IfcBeam"
    include_slabs: bool = False
    slab_thickness_mm: float = 175.0
    slab_material_id: str | None = None


class RepeatLinearOp(BaseModel):
    op: Literal["repeat_linear"]
    id_prefix: str = "REP"
    count: int | None = None
    step_vec_mm: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[600.0, 0.0, 0.0]"},
    )
    total_vec_mm: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[0.0, 8000.0, 0.0]"},
    )
    max_spacing_mm: float | None = None
    include_ends: bool = True
    # Mode A: repeated 1D segment
    start_ref: str | list[float] | None = Field(
        default=None,
        description="Start of ONE template member (e.g. bottom of one vertical picket, NOT the array span)",
    )
    end_ref: str | list[float] | None = Field(
        default=None,
        description="End of ONE template member (e.g. top of one vertical picket, perpendicular to total_vec_mm)",
    )
    group: str = "REP"
    section_ref: str | dict[str, Any] = "SHS 30x30x1.5"
    material_id: str | None = None
    role: str = "picket"
    end_release: Literal["rigid", "pinned", "pinned_ends", "axial_only", "tension_only", "compression_only"] | dict[str, Any] = "rigid"
    ifc_entity: str | None = None
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None
    # Mode B: repeated node
    node_ref: str | list[float] | None = None
    restraint: Literal["free", "pinned", "fixed", "roller"] = "free"
    # Mode C: nested sub-ops
    sub_ops: list[dict[str, Any]] = Field(default_factory=list)


class GenerateTrussOp(BaseModel):
    op: Literal["generate_truss"]
    id_prefix: str = "TR"
    start_a: str | list[float]
    end_a: str | list[float]
    start_b: str | list[float]
    end_b: str | list[float]
    panel_count: int = Field(default=4, ge=1)
    topology: Literal["warren", "pratt", "howe", "scissor_x", "king_post", "queen_post", "vierendeel"] = "warren"
    chord_section_ref: str | dict[str, Any] = "SHS 100x100x5.0"
    web_section_ref: str | dict[str, Any] = "CHS 60.3x3.6"
    vertical_section_ref: str | dict[str, Any] | None = None
    material_id: str | None = None
    web_release: Literal["rigid", "pinned", "pinned_ends", "axial_only", "tension_only", "compression_only"] = "pinned"
    ifc_entity: str = "IfcMember"
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None
    add_end_verticals: bool = True


class SurfacePanelOp(BaseModel):
    op: Literal["surface_panel"]
    id: str | None = None
    boundary_refs: list[str | list[float]] = Field(min_length=3)
    thickness_mm: float = 150.0
    material_id: str | None = None
    role: str = "slab"
    behavior: Literal["shell", "membrane", "orthotropic_shell"] = "shell"
    orthotropic_profile: dict[str, Any] | str | None = None
    openings: list[dict[str, Any]] = Field(default_factory=list)
    mesh_nx: int | None = None
    mesh_ny: int | None = None
    target_mesh_mm: float | None = None
    subgrade_ks_kn_m3: float = 0.0
    ifc_entity: str | None = None
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None


class ConnectionLinkOp(BaseModel):
    op: Literal["connection_link"]
    id: str | None = None
    node_a: str
    node_b: str | None = None
    link_type: Literal[
        "pinned_hinge",
        "roller_guide",
        "elastomeric_bearing",
        "pot_bearing",
        "twist_lock",
        "expansion_joint",
        "bolted_shear_tab",
        "compression_only_contact",
        "tension_only_anchor",
        "base_plate_anchor",
    ]
    port_a: str | None = None
    port_b: str | None = None
    axis: str | None = None
    kx_kn_mm: float = 100.0
    ky_kn_mm: float = 100.0
    kz_kn_mm: float = 1000.0
    krx_knm_rad: float = 0.0
    kry_knm_rad: float = 0.0
    krz_knm_rad: float = 0.0
    nonlinearity: str = "linear"
    cap_tension_kn: float | None = None
    cap_compression_kn: float | None = None
    cap_shear_kn: float | None = None
    cap_moment_knm: float | None = None
    slave_restraint: Literal["free", "pinned", "fixed", "roller"] | None = None
    ifc_entity: str | None = None
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None


class PlaceSupportOp(BaseModel):
    op: Literal["place_support"]
    id: str | None = None
    target_refs: list[str] = Field(default_factory=list)
    target_ref: str | None = None
    support_type: Literal[
        "fixed",
        "pinned",
        "roller",
        "pad_footing",
        "strip_footing",
        "raft_foundation",
        "pile_group",
        "ballast_block",
        "winkler_bed",
        "anchor_peg",
    ] = "pad_footing"
    allowable_bearing_kpa: float = 150.0
    subgrade_ks_kn_m3: float = 0.0
    embedment_mm: float = 0.0
    dimensions_mm: list[float] | dict[str, float] | None = Field(
        default=None,
        json_schema_extra={
            "vector_example": "[800, 800, 600] for [width_x_mm, length_y_mm, thickness_depth_z_mm] (shallow footing depth_z <= 3000 mm)"
        },
    )
    pile_count: int = 0
    pile_diameter_mm: float = 0.0
    pile_length_mm: float = 0.0
    uplift_capacity_kn: float = 0.0
    sliding_friction_mu: float = 0.0
    ifc_entity: str | None = None
    ifc_predefined_type: str | None = None
    uniclass_code: str | None = None


class ApplyLoadOp(BaseModel):
    op: Literal["apply_load"]
    id: str | None = None
    load_case: str = "Gk"
    target_type: Literal["node", "member", "surface", "self_weight_auto"] = "node"
    target_refs: list[str] = Field(default_factory=list)
    target_id: str | None = None
    point_force_kn: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[0.0, 0.5, 0.0] (+Y lateral) or [0.0, 0.0, -15.0] (downward gravity)"},
    )
    point_moment_knm: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[0.0, 10.0, 0.0]"},
    )
    udl_member_kn_m: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[0.0, 0.35, 0.0] (+Y lateral) or [0.0, 0.0, -3.5] (downward gravity)"},
    )
    pressure_surface_kpa: float = 0.0
    gravity_g_kn_m3: float | None = None
    description: str = ""

    @field_validator("target_type", mode="before")
    @classmethod
    def _normalize_target_type(cls, value: Any) -> Any:
        return normalize_enum_value(value, TARGET_TYPE_ALIASES)


class AddAnnotationOp(BaseModel):
    op: Literal["add_annotation"]
    id: str | None = None
    kind: str = "note"
    label: str
    value: str | float | None = None
    unit: str = ""
    anchor_refs: list[str] = Field(default_factory=list)
    coords_mm: Vector3D | None = Field(
        default=None,
        json_schema_extra={"vector_example": "[2200.0, 2100.0, 800.0]"},
    )
    code_ref: str = ""
    notes: str = ""


AssemblyOperation = Annotated[
    Union[
        DefineGridOp,
        PlaceNodesOp,
        SpanMemberOp,
        PopulateFrameGridOp,
        RepeatLinearOp,
        GenerateTrussOp,
        SurfacePanelOp,
        ConnectionLinkOp,
        PlaceSupportOp,
        ApplyLoadOp,
        AddAnnotationOp,
    ],
    Field(discriminator="op"),
]


class AssemblyPlan(BaseModel):
    title: str = "Compositional Eurocode Structural Assembly"
    summary: str = ""
    typology: str = ""
    ifc_facility_type: str = "IfcBuilding"
    material_defs: dict[str, Any] = Field(default_factory=dict)
    annotations: list[Any] = Field(default_factory=list)
    operations: list[AssemblyOperation] = Field(default_factory=list)


def get_compact_assembly_schema_prompt() -> str:
    """Generate a compact, single-source-of-truth AssemblyPlan schema summary from Pydantic."""
    schema = AssemblyPlan.model_json_schema()
    defs = schema.get("$defs") or {}
    props = schema.get("properties") or {}
    top_req = set(schema.get("required") or [])

    def _extract_literals(prop_schema: dict[str, Any]) -> list[str]:
        vals: list[str] = []
        if "const" in prop_schema:
            vals.append(str(prop_schema["const"]))
        if isinstance(prop_schema.get("enum"), list):
            vals.extend(str(v) for v in prop_schema["enum"])
        for branch_key in ("anyOf", "oneOf"):
            for sub in prop_schema.get(branch_key) or []:
                if not isinstance(sub, dict):
                    continue
                if "const" in sub:
                    vals.append(str(sub["const"]))
                if isinstance(sub.get("enum"), list):
                    vals.extend(str(v) for v in sub["enum"])
                if "$ref" in sub:
                    ref_name = sub["$ref"].rsplit("/", 1)[-1]
                    if ref_name in defs:
                        vals.extend(_extract_literals(defs[ref_name]))
        return list(dict.fromkeys(vals))

    def _extract_vector_info(prop_schema: dict[str, Any]) -> tuple[str | None, str | None]:
        shape = prop_schema.get("vector_shape")
        example = prop_schema.get("vector_example")
        if not shape and prop_schema.get("type") == "array" and prop_schema.get("minItems") == 3 and prop_schema.get("maxItems") == 3:
            shape = "[x, y, z]"
        for branch_key in ("anyOf", "oneOf"):
            for sub in prop_schema.get(branch_key) or []:
                if not isinstance(sub, dict):
                    continue
                if not shape:
                    shape = sub.get("vector_shape") or (
                        "[x, y, z]" if sub.get("type") == "array" and sub.get("minItems") == 3 and sub.get("maxItems") == 3 else None
                    )
                if not example:
                    example = sub.get("vector_example")
        return shape, example

    def _fmt_field(name: str, prop_schema: dict[str, Any], is_req: bool) -> str:
        lits = _extract_literals(prop_schema)
        req_tag = "*" if is_req else ""
        desc = str(prop_schema.get("description") or "").strip()
        desc_note = f" [{desc}]" if desc else ""
        if lits:
            return f"{name}{req_tag}: {' | '.join(lits)}{desc_note}"
        vec_shape, vec_ex = _extract_vector_info(prop_schema)
        if vec_shape:
            ex_note = f", e.g. {vec_ex}" if vec_ex else ""
            return f"{name}{req_tag}: {vec_shape} (3 floats{ex_note}){desc_note}"
        if "default" in prop_schema and prop_schema["default"] is not None:
            return f"{name}{req_tag}={prop_schema['default']!r}{desc_note}"
        return f"{name}{req_tag}{desc_note}"

    lines: list[str] = [
        "ASSEMBLYPLAN SCHEMA (single source of truth from Pydantic; * = required):",
        "GLOBAL COORDINATE CONVENTION: +Z is vertical UP, gravity is -Z (e.g. [0.0, 0.0, -15.0]), lateral wind/push is ±X/±Y (e.g. [0.5, 0.0, 0.0] or [0.0, 0.5, 0.0]). Never pass bare scalars for 3D [x, y, z] vector fields.",
    ]
    top_fields = [
        _fmt_field(k, v, k in top_req)
        for k, v in props.items()
        if k != "operations"
    ]
    lines.append("Top-level: " + ", ".join(top_fields) + ", operations*")
    lines.append("Operators (11):")

    ops_schema = (props.get("operations") or {}).get("items") or {}
    mapping = (ops_schema.get("discriminator") or {}).get("mapping") or {}
    op_refs: list[tuple[str, str]] = []
    if mapping:
        for op_name, ref in mapping.items():
            op_refs.append((op_name, ref.rsplit("/", 1)[-1]))
    else:
        for sub in ops_schema.get("oneOf") or ops_schema.get("anyOf") or []:
            if isinstance(sub, dict) and "$ref" in sub:
                rname = sub["$ref"].rsplit("/", 1)[-1]
                rdef = defs.get(rname, {})
                op_lits = _extract_literals((rdef.get("properties") or {}).get("op", {}))
                op_refs.append((op_lits[0] if op_lits else rname, rname))

    for op_name, def_name in op_refs:
        op_def = defs.get(def_name, {})
        op_props = op_def.get("properties") or {}
        op_req = set(op_def.get("required") or [])
        req_parts: list[str] = []
        opt_parts: list[str] = []
        for fname, fschema in op_props.items():
            if fname == "op":
                continue
            formatted = _fmt_field(fname, fschema, fname in op_req)
            if fname in op_req:
                req_parts.append(formatted)
            else:
                opt_parts.append(formatted)
        line = f'- op="{op_name}": ' + ", ".join(req_parts + opt_parts)
        if def_name == "PlaceNodesOp" and "NodePlacementSpec" in defs:
            ns = defs["NodePlacementSpec"]
            ns_req = set(ns.get("required") or [])
            ns_fields = [_fmt_field(k, v, k in ns_req) for k, v in (ns.get("properties") or {}).items()]
            line += f" (node item: {', '.join(ns_fields)})"
        lines.append(line)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal Assembly Context & Geometry Helpers
# ---------------------------------------------------------------------------


_RESTRAINT_RANK = {"free": 0, "roller": 1, "pinned": 2, "fixed": 3}

_DEFAULT_MEMBER_IFC: dict[str, str] = {
    "column": "IfcColumn",
    "post": "IfcColumn",
    "pile": "IfcPile",
    "beam": "IfcBeam",
    "girder": "IfcBeam",
    "rafter": "IfcBeam",
    "joist": "IfcBeam",
    "purlin": "IfcMember",
    "bracing": "IfcMember",
    "chord": "IfcMember",
    "truss_web": "IfcMember",
    "picket": "IfcMember",
    "rail": "IfcMember",
    "cantilever": "IfcBeam",
    "abutment": "IfcWall",
    "tie_beam": "IfcBeam",
    "kerb": "IfcKerb",
    "container_frame": "IfcMember",
    "pole": "IfcColumn",
    "slab_strip": "IfcMember",
}

_DEFAULT_SURFACE_IFC: dict[str, str] = {
    "slab": "IfcSlab",
    "deck": "IfcSlab",
    "wall": "IfcWall",
    "roof": "IfcRoof",
    "footpath": "IfcPavement",
    "membrane": "IfcPlate",
    "tank_vessel": "IfcPlate",
}

_DEFAULT_SUPPORT_IFC: dict[str, str] = {
    "pad_footing": "IfcFooting",
    "strip_footing": "IfcFooting",
    "raft_foundation": "IfcFooting",
    "ballast_block": "IfcFooting",
    "pile_group": "IfcPile",
    "winkler_bed": "IfcCourse",
    "anchor_peg": "IfcMechanicalFastener",
    "fixed": "IfcFooting",
    "pinned": "IfcFooting",
    "roller": "IfcBearing",
}


class _AssemblyBuilder:
    def __init__(self, plan: AssemblyPlan) -> None:
        self.plan = plan
        self.nodes: dict[str, StructuralNode] = {}
        self.node_order: list[str] = []
        self.members: list[StructuralMember] = []
        self.surfaces: list[StructuralSurface] = []
        self.supports: list[StructuralSupport] = []
        self.loads: list[StructuralLoad] = []
        self.links: list[StructuralLink] = []
        self.levels: list[StructuralLevel] = []
        self.openings: list[SurfaceOpening] = []
        self.annotations: list[StructuralAnnotation] = []
        self.validation_errors: list[str] = []
        self.coincident_link_pairs: set[tuple[str, str]] = set()

        self.x_axes: list[tuple[str, float]] = []
        self.y_axes: list[tuple[str, float]] = []
        self.level_defs: list[StructuralLevel] = []
        self._counters: dict[str, int] = {}

    def next_id(self, prefix: str) -> str:
        c = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = c
        return f"{prefix}_{c}"

    def resolve_material(self, material_id: str | None, default: str = "S275") -> str:
        if not material_id:
            return default
        if material_id in self.plan.material_defs:
            mdef = self.plan.material_defs[material_id]
            if isinstance(mdef, dict):
                return str(mdef.get("grade") or mdef.get("name") or material_id)
            return str(mdef)
        return str(material_id)

    def ensure_node(
        self,
        nid: str,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        *,
        restraint: str = "free",
        port_type: str | None = None,
        level_id: str | None = None,
        label: str = "",
    ) -> StructuralNode:
        if nid in self.nodes:
            ex = self.nodes[nid]
            if _RESTRAINT_RANK.get(restraint, 0) > _RESTRAINT_RANK.get(ex.restraint, 0):
                ex.restraint = restraint  # type: ignore[assignment]
            if port_type and not ex.port_type:
                ex.port_type = port_type
            return ex
        node = StructuralNode(
            id=nid,
            x_mm=round(float(x_mm), 3),
            y_mm=round(float(y_mm), 3),
            z_mm=round(float(z_mm), 3),
            restraint=restraint,  # type: ignore[arg-type]
            port_type=port_type,
            level_id=level_id,
            label=label or nid,
        )
        self.nodes[nid] = node
        self.node_order.append(nid)
        return node

    def _parse_grid_ref(self, ref: str) -> tuple[float, float, float, str | None] | None:
        # Format: "X_label:Y_label:Level_id" (or "X:Y:z_mm")
        parts = [p.strip() for p in ref.split(":")]
        if len(parts) != 3:
            return None
        xl, yl, zl = parts
        x_map = {lbl: coord for lbl, coord in self.x_axes}
        y_map = {lbl: coord for lbl, coord in self.y_axes}
        z_map = {lv.id: lv.elevation_mm for lv in self.level_defs}
        if xl not in x_map or yl not in y_map:
            return None
        if zl in z_map:
            return (x_map[xl], y_map[yl], z_map[zl], zl)
        try:
            return (x_map[xl], y_map[yl], float(zl), None)
        except ValueError:
            return None

    def resolve_ref_coords(self, ref: str | list[float], *, create_if_grid: bool = True) -> tuple[str, tuple[float, float, float]]:
        if isinstance(ref, (list, tuple)):
            xyz = (float(ref[0]), float(ref[1]), float(ref[2]) if len(ref) > 2 else 0.0)
            nid = self.next_id("N")
            self.ensure_node(nid, *xyz)
            return nid, xyz

        ref_s = str(ref).strip()
        if ref_s in self.nodes:
            n = self.nodes[ref_s]
            return ref_s, (n.x_mm, n.y_mm, n.z_mm)

        grid_xyz = self._parse_grid_ref(ref_s)
        if grid_xyz is not None:
            x, y, z, lvl = grid_xyz
            if create_if_grid:
                self.ensure_node(ref_s, x, y, z, level_id=lvl, label=f"Grid {ref_s}")
            return ref_s, (x, y, z)

        raise KeyError(f"Dangling node/grid reference '{ref_s}'.")

    def _validate_ifc_and_uniclass(
        self,
        *,
        ifc_entity: str | None,
        default_ifc: str,
        predefined_type: str | None,
        uniclass_code: str | None,
        description: str,
        role: str,
        material: str,
        context_label: str,
    ) -> tuple[str, str, str, str, str]:
        ent = (ifc_entity or "").strip() or default_ifc
        ok_ifc, msg_ifc = validate_ifc_entity(ent, predefined_type)
        if not ok_ifc:
            self.validation_errors.append(f"{context_label}: {msg_ifc}")

        uc = (uniclass_code or "").strip()
        if uc:
            resolved = resolve_codes_for_component(description=description, role=role, material=material)
            if not validate_uniclass_code(uc):
                sugg = [c for c in (resolved.get("uniclass_ss"), resolved.get("uniclass_pr"), resolved.get("uniclass_ef")) if c]
                self.validation_errors.append(
                    f"{context_label}: Invalid Uniclass 2015 code '{uc}'. Valid examples for '{role}': {sugg}."
                )
            ef = uc if uc.startswith("EF_") else ""
            ss = uc if uc.startswith("Ss_") else ""
            pr = uc if uc.startswith("Pr_") else ""
            ef = ef or resolved["uniclass_ef"]
            ss = ss or resolved["uniclass_ss"]
            pr = pr or resolved["uniclass_pr"]
            return ent, uc, ef, ss, pr

        resolved = resolve_codes_for_component(description=description, role=role, material=material)
        ef = resolved["uniclass_ef"]
        ss = resolved["uniclass_ss"]
        pr = resolved["uniclass_pr"]
        return ent, (ss or pr or ef), ef, ss, pr

    def add_member(
        self,
        *,
        mid: str | None,
        group: str,
        start_ref: str | list[float],
        end_ref: str | list[float],
        section_ref: str | dict[str, Any],
        material_id: str | None,
        role: str,
        end_release: str | dict[str, Any] = "rigid",
        beta_angle_deg: float = 0.0,
        ifc_entity: str | None = None,
        ifc_predefined_type: str | None = None,
        uniclass_code: str | None = None,
        subdivide: int = 1,
    ) -> None:
        try:
            s_id, s_xyz = self.resolve_ref_coords(start_ref)
            e_id, e_xyz = self.resolve_ref_coords(end_ref)
        except KeyError as exc:
            self.validation_errors.append(f"span_member({mid or group}): {exc}")
            return

        dist = math.dist(s_xyz, e_xyz)
        if dist < 1.0:
            self.validation_errors.append(
                f"span_member({mid or group}): Zero-length member between '{s_id}' and '{e_id}' ({dist:.3f} mm < 1.0 mm)."
            )
            return

        mat_str = self.resolve_material(material_id, default="S275" if not isinstance(section_ref, str) or not section_ref.upper().startswith(("RECT", "CIRC", "TEE", "BOX")) else "C25/30")
        sec = resolve_section(section_ref, material=mat_str)

        rel_ok, rel_msg = validate_member_release_for_role(role, end_release)
        if not rel_ok:
            self.validation_errors.append(f"span_member({mid or group}): {rel_msg}")

        rel_obj = resolve_end_release(end_release)
        legacy_rel = "rigid"
        if rel_obj.tension_only:
            legacy_rel = "tension_only"
        elif rel_obj.compression_only:
            legacy_rel = "compression_only"
        elif rel_obj.preset in {"pinned", "pinned_ends", "axial_only"}:
            legacy_rel = "pinned_ends"

        default_ifc = _DEFAULT_MEMBER_IFC.get(role.lower(), "IfcBeam")
        ent, uc_main, uc_ef, uc_ss, uc_pr = self._validate_ifc_and_uniclass(
            ifc_entity=ifc_entity,
            default_ifc=default_ifc,
            predefined_type=ifc_predefined_type,
            uniclass_code=uniclass_code,
            description=f"{role} {sec.name} {sec.material}",
            role=role,
            material=sec.material,
            context_label=f"member({mid or group})",
        )

        tier1 = "fem_truss_1d" if rel_obj.preset in {"axial_only", "tension_only", "compression_only"} else "fem_beam_column_1d"
        prov = PrimitiveProvenance(
            tier3_id=f"{role}_{sec.family.lower()}",
            display_name=f"{sec.material} {sec.name} ({role})",
            uniclass_ef=uc_ef,
            uniclass_ss=uc_ss,
            uniclass_pr=uc_pr,
            ifc_physical_entity=ent,
            ifc_analytical_entity=get_analytical_counterpart(ent),
            tier1_fem_type=tier1,
            orthogonal=OrthogonalProperties(
                dimension=TopologicalDimension.D1_CURVE,
                force_states=[ActiveForceState.AXIAL_N] if tier1 == "fem_truss_1d" else [
                    ActiveForceState.AXIAL_N, ActiveForceState.SHEAR_VY_VZ, ActiveForceState.BENDING_MY_MZ
                ],
                nonlinearity=[NonlinearityFlag.TENSION_ONLY] if rel_obj.tension_only else (
                    [NonlinearityFlag.COMPRESSION_ONLY] if rel_obj.compression_only else [NonlinearityFlag.LINEAR_ELASTIC]
                ),
                boundary_interface=BoundaryInterface.PINNED if legacy_rel != "rigid" else BoundaryInterface.RIGID,
            ),
        )

        n_sub = max(1, int(subdivide or 1))
        base_id = mid or self.next_id("M")
        seg_nodes = [s_id]
        if n_sub > 1:
            for k in range(1, n_sub):
                t = k / n_sub
                ix = s_xyz[0] + t * (e_xyz[0] - s_xyz[0])
                iy = s_xyz[1] + t * (e_xyz[1] - s_xyz[1])
                iz = s_xyz[2] + t * (e_xyz[2] - s_xyz[2])
                inid = f"{base_id}_N{k}"
                self.ensure_node(inid, ix, iy, iz, label=f"{base_id} subdiv {k}")
                seg_nodes.append(inid)
        seg_nodes.append(e_id)

        for idx in range(len(seg_nodes) - 1):
            seg_id = base_id if n_sub == 1 else f"{base_id}_S{idx + 1}"
            seg_rel = legacy_rel if n_sub == 1 else ("rigid" if 0 < idx < len(seg_nodes) - 2 else legacy_rel)
            self.members.append(
                StructuralMember(
                    id=seg_id,
                    group=group,
                    start_node=seg_nodes[idx],
                    end_node=seg_nodes[idx + 1],
                    material=sec.material,
                    section_type=sec.section_type,  # type: ignore[arg-type]
                    section_ref=sec.name,
                    width_mm=sec.width_mm,
                    depth_mm=sec.depth_mm,
                    wall_thick_mm=sec.wall_thick_mm,
                    beta_angle_deg=float(beta_angle_deg),
                    release=seg_rel,  # type: ignore[arg-type]
                    end_release=rel_obj.model_dump(),
                    role=role,  # type: ignore[arg-type]
                    primitive_id=prov.tier3_id,
                    tier1_fem_type=tier1,
                    uniclass_code=uc_main,
                    uniclass_ef=uc_ef,
                    uniclass_ss=uc_ss,
                    uniclass_pr=uc_pr,
                    ifc_entity=ent,
                    ifc_predefined_type=ifc_predefined_type,
                    provenance=prov.model_dump(),
                )
            )

    # -----------------------------------------------------------------------
    # Operator Handlers
    # -----------------------------------------------------------------------

    def apply_op(self, op: AssemblyOperation, *, coord_offset: tuple[float, float, float] = (0.0, 0.0, 0.0), id_suffix: str = "") -> None:
        ox, oy, oz = coord_offset

        def _sfx(raw: str | None, prefix: str) -> str:
            if raw:
                return f"{raw}{id_suffix}" if id_suffix else raw
            return self.next_id(prefix)

        if isinstance(op, DefineGridOp):
            self._handle_define_grid(op)
        elif isinstance(op, PlaceNodesOp):
            self._handle_place_nodes(op, coord_offset=coord_offset, id_suffix=id_suffix)
        elif isinstance(op, SpanMemberOp):
            s_ref = self._maybe_suffix_ref(op.start_ref, id_suffix)
            e_ref = self._maybe_suffix_ref(op.end_ref, id_suffix)
            self.add_member(
                mid=_sfx(op.id, "M"),
                group=op.group,
                start_ref=s_ref,
                end_ref=e_ref,
                section_ref=op.section_ref,
                material_id=op.material_id,
                role=op.role,
                end_release=op.end_release,
                beta_angle_deg=op.beta_angle_deg,
                ifc_entity=op.ifc_entity,
                ifc_predefined_type=op.ifc_predefined_type,
                uniclass_code=op.uniclass_code,
                subdivide=op.subdivide,
            )
        elif isinstance(op, PopulateFrameGridOp):
            self._handle_populate_frame_grid(op)
        elif isinstance(op, RepeatLinearOp):
            self._handle_repeat_linear(op)
        elif isinstance(op, GenerateTrussOp):
            self._handle_generate_truss(op)
        elif isinstance(op, SurfacePanelOp):
            self._handle_surface_panel(op, id_suffix=id_suffix)
        elif isinstance(op, ConnectionLinkOp):
            self._handle_connection_link(op, id_suffix=id_suffix)
        elif isinstance(op, PlaceSupportOp):
            self._handle_place_support(op, id_suffix=id_suffix)
        elif isinstance(op, ApplyLoadOp):
            self._handle_apply_load(op, id_suffix=id_suffix)
        elif isinstance(op, AddAnnotationOp):
            self._handle_add_annotation(op)

    def _maybe_suffix_ref(self, ref: Any, id_suffix: str) -> Any:
        if not id_suffix or not isinstance(ref, str):
            return ref
        cand = f"{ref}{id_suffix}"
        if cand in self.nodes:
            return cand
        return ref

    def _handle_define_grid(self, op: DefineGridOp) -> None:
        def _parse_axes(raw: Any, default_prefix: str, is_alpha: bool) -> list[tuple[str, float]]:
            out: list[tuple[str, float]] = []
            if isinstance(raw, dict):
                for k, v in raw.items():
                    out.append((str(k).strip(), float(v)))
            elif isinstance(raw, list):
                for idx, item in enumerate(raw):
                    if isinstance(item, dict):
                        lbl = str(item.get("label") or item.get("id") or item.get("name") or (chr(65 + idx) if is_alpha else str(idx + 1)))
                        val = float(item.get("coord_mm") if "coord_mm" in item else (item.get("elevation_mm") if "elevation_mm" in item else item.get("coord", 0.0)))
                        out.append((lbl, val))
                    else:
                        lbl = chr(65 + idx) if is_alpha else f"{default_prefix}{idx + 1}"
                        out.append((lbl, float(item)))
            return out

        self.x_axes = _parse_axes(op.x_axes, "X", True)
        self.y_axes = _parse_axes(op.y_axes, "", False)

        levels_out: list[StructuralLevel] = []
        if isinstance(op.levels, dict):
            for k, v in op.levels.items():
                levels_out.append(StructuralLevel(id=str(k), label=str(k), elevation_mm=float(v)))
        elif isinstance(op.levels, list):
            for idx, item in enumerate(op.levels):
                if isinstance(item, dict):
                    lid = str(item.get("id") or item.get("label") or f"L{idx}")
                    elev = float(item.get("elevation_mm") if "elevation_mm" in item else item.get("elev_mm", 0.0))
                    ctype = str(item.get("ifc_container_type") or "IfcBuildingStorey")
                    ok_c, msg_c = validate_ifc_entity(ctype)
                    if not ok_c:
                        self.validation_errors.append(f"define_grid level '{lid}': {msg_c}")
                    levels_out.append(StructuralLevel(id=lid, label=str(item.get("label") or lid), elevation_mm=elev, ifc_container_type=ctype))
                else:
                    lid = f"L{idx}"
                    levels_out.append(StructuralLevel(id=lid, label=lid, elevation_mm=float(item)))
        levels_out.sort(key=lambda lv: lv.elevation_mm)
        self.level_defs = levels_out
        self.levels = list(levels_out)

    def _handle_place_nodes(
        self,
        op: PlaceNodesOp,
        *,
        coord_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        id_suffix: str = "",
    ) -> None:
        ox, oy, oz = coord_offset
        for spec in op.nodes:
            nid = f"{spec.id}{id_suffix}" if id_suffix else spec.id
            if spec.base_ref:
                bref = self._maybe_suffix_ref(spec.base_ref, id_suffix)
                try:
                    _, (bx, by, bz) = self.resolve_ref_coords(bref)
                except KeyError as exc:
                    self.validation_errors.append(f"place_nodes({nid}): {exc}")
                    continue
                off = spec.offset_mm or [0.0, 0.0, 0.0]
                x = bx + float(off[0]) + ox
                y = by + float(off[1]) + oy
                z = bz + (float(off[2]) if len(off) > 2 else 0.0) + oz
            elif spec.coords_mm is not None and len(spec.coords_mm) >= 2:
                x = float(spec.coords_mm[0]) + ox
                y = float(spec.coords_mm[1]) + oy
                z = (float(spec.coords_mm[2]) if len(spec.coords_mm) > 2 else 0.0) + oz
            else:
                x = float(spec.x_mm or 0.0) + ox
                y = float(spec.y_mm or 0.0) + oy
                z = float(spec.z_mm or 0.0) + oz
            self.ensure_node(
                nid, x, y, z,
                restraint=spec.restraint,
                port_type=spec.port_type,
                label=spec.label or nid,
            )

    def _select_axis_slice(self, items: list[Any], sel: list[str | int] | None, get_key) -> list[Any]:
        if not sel:
            return list(items)
        keys = [get_key(x) for x in items]
        if len(sel) == 2 and all(s in keys for s in sel):
            i0, i1 = keys.index(sel[0]), keys.index(sel[1])
            lo, hi = min(i0, i1), max(i0, i1)
            return list(items[lo : hi + 1])
        if len(sel) == 2 and all(isinstance(s, int) for s in sel):
            lo, hi = max(0, int(sel[0])), min(len(items) - 1, int(sel[1]))
            return list(items[lo : hi + 1])
        sel_set = set(str(s) for s in sel)
        return [x for x in items if get_key(x) in sel_set]

    def _handle_populate_frame_grid(self, op: PopulateFrameGridOp) -> None:
        xs = self._select_axis_slice(self.x_axes, op.x_range, lambda a: a[0])
        ys = self._select_axis_slice(self.y_axes, op.y_range, lambda a: a[0])
        lvs = self._select_axis_slice(self.level_defs, op.level_range, lambda l: l.id)
        if len(xs) < 1 or len(ys) < 1 or len(lvs) < 2:
            self.validation_errors.append("populate_frame_grid requires define_grid with >=1 X/Y axes and >=2 levels.")
            return

        omit_cells_set: set[tuple[str, str, str | None]] = set()
        for c in op.omit_cells:
            if isinstance(c, str) and ":" in c:
                pts = [p.strip() for p in c.split(":")]
                omit_cells_set.add((pts[0], pts[1], pts[2] if len(pts) > 2 else None))
            elif isinstance(c, (list, tuple)) and len(c) >= 2:
                omit_cells_set.add((str(c[0]), str(c[1]), str(c[2]) if len(c) > 2 else None))
            elif isinstance(c, dict):
                omit_cells_set.add((str(c.get("x") or ""), str(c.get("y") or ""), str(c["level"]) if c.get("level") else None))

        omit_cols_set: set[tuple[str, str, str | None]] = set()
        for c in op.omit_columns:
            if isinstance(c, str) and ":" in c:
                pts = [p.strip() for p in c.split(":")]
                omit_cols_set.add((pts[0], pts[1], pts[2] if len(pts) > 2 else None))
            elif isinstance(c, dict):
                omit_cols_set.add((str(c.get("x") or ""), str(c.get("y") or ""), str(c["level"]) if c.get("level") else None))

        def _cell_omitted(xi: int, yi: int, lid: str) -> bool:
            if xi < 0 or yi < 0 or xi >= len(xs) - 1 or yi >= len(ys) - 1:
                return True
            xl, yl = xs[xi][0], ys[yi][0]
            return (xl, yl, None) in omit_cells_set or (xl, yl, lid) in omit_cells_set

        def _corner_has_active_cell(xi: int, yi: int, lid: str) -> bool:
            if not omit_cells_set or (len(xs) < 2 and len(ys) < 2):
                return True
            for dx in (-1, 0):
                for dy in (-1, 0):
                    if not _cell_omitted(xi + dx, yi + dy, lid):
                        return True
            return False

        # Columns between consecutive levels
        for k in range(len(lvs) - 1):
            lv_bot, lv_top = lvs[k], lvs[k + 1]
            for xi, (xl, xv) in enumerate(xs):
                for yi, (yl, yv) in enumerate(ys):
                    if (xl, yl, None) in omit_cols_set or (xl, yl, lv_top.id) in omit_cols_set or (xl, yl, lv_bot.id) in omit_cols_set:
                        continue
                    if not _corner_has_active_cell(xi, yi, lv_top.id) and not _corner_has_active_cell(xi, yi, lv_bot.id):
                        continue
                    n_bot = f"{xl}:{yl}:{lv_bot.id}"
                    n_top = f"{xl}:{yl}:{lv_top.id}"
                    self.ensure_node(n_bot, xv, yv, lv_bot.elevation_mm, level_id=lv_bot.id, label=n_bot)
                    self.ensure_node(n_top, xv, yv, lv_top.elevation_mm, level_id=lv_top.id, label=n_top)
                    self.add_member(
                        mid=f"COL_{xl}_{yl}_{lv_bot.id}_{lv_top.id}",
                        group="COLUMN",
                        start_ref=n_bot,
                        end_ref=n_top,
                        section_ref=op.column_section_ref,
                        material_id=op.material_id,
                        role="column",
                        ifc_entity=op.column_ifc_entity,
                    )

        # Beams along X and Y at levels[1:]
        for lv in lvs[1:]:
            # X beams: between (xi, yi) and (xi+1, yi); active if either adjacent cell yi-1 or yi is active
            for xi in range(len(xs) - 1):
                xl0, xl1 = xs[xi][0], xs[xi + 1][0]
                for yi, (yl, _) in enumerate(ys):
                    if omit_cells_set and _cell_omitted(xi, yi - 1, lv.id) and _cell_omitted(xi, yi, lv.id):
                        continue
                    self.add_member(
                        mid=f"BX_{xl0}_{xl1}_{yl}_{lv.id}",
                        group="BEAM_X",
                        start_ref=f"{xl0}:{yl}:{lv.id}",
                        end_ref=f"{xl1}:{yl}:{lv.id}",
                        section_ref=op.beam_x_section_ref,
                        material_id=op.material_id,
                        role="beam",
                        ifc_entity=op.beam_ifc_entity,
                    )
            # Y beams
            for xi, (xl, _) in enumerate(xs):
                for yi in range(len(ys) - 1):
                    yl0, yl1 = ys[yi][0], ys[yi + 1][0]
                    if omit_cells_set and _cell_omitted(xi - 1, yi, lv.id) and _cell_omitted(xi, yi, lv.id):
                        continue
                    self.add_member(
                        mid=f"BY_{xl}_{yl0}_{yl1}_{lv.id}",
                        group="BEAM_Y",
                        start_ref=f"{xl}:{yl0}:{lv.id}",
                        end_ref=f"{xl}:{yl1}:{lv.id}",
                        section_ref=op.beam_y_section_ref,
                        material_id=op.material_id,
                        role="beam",
                        ifc_entity=op.beam_ifc_entity,
                    )

            if op.include_slabs:
                for xi in range(len(xs) - 1):
                    for yi in range(len(ys) - 1):
                        if _cell_omitted(xi, yi, lv.id):
                            continue
                        xl0, xl1 = xs[xi][0], xs[xi + 1][0]
                        yl0, yl1 = ys[yi][0], ys[yi + 1][0]
                        self._handle_surface_panel(
                            SurfacePanelOp(
                                op="surface_panel",
                                id=f"SLAB_{xl0}{xl1}_{yl0}{yl1}_{lv.id}",
                                boundary_refs=[
                                    f"{xl0}:{yl0}:{lv.id}",
                                    f"{xl1}:{yl0}:{lv.id}",
                                    f"{xl1}:{yl1}:{lv.id}",
                                    f"{xl0}:{yl1}:{lv.id}",
                                ],
                                thickness_mm=op.slab_thickness_mm,
                                material_id=op.slab_material_id or op.material_id,
                                role="slab",
                                ifc_entity="IfcSlab",
                            )
                        )

        # Cantilevers
        for idx, cant in enumerate(op.cantilevers, start=1):
            bref = str(cant.get("base_ref") or cant.get("grid_ref") or "")
            off = cant.get("offset_mm") or cant.get("direction_vec_mm") or [1500.0, 0.0, 0.0]
            try:
                _, (bx, by, bz) = self.resolve_ref_coords(bref)
            except KeyError as exc:
                self.validation_errors.append(f"populate_frame_grid cantilever {idx}: {exc}")
                continue
            tip_id = str(cant.get("tip_id") or f"CANT_TIP_{idx}")
            self.ensure_node(tip_id, bx + float(off[0]), by + float(off[1]), bz + (float(off[2]) if len(off) > 2 else 0.0))
            self.add_member(
                mid=str(cant.get("id") or f"CANT_{idx}"),
                group="CANTILEVER",
                start_ref=bref,
                end_ref=tip_id,
                section_ref=cant.get("section_ref") or op.beam_x_section_ref,
                material_id=cant.get("material_id") or op.material_id,
                role=str(cant.get("role") or "cantilever"),
                ifc_entity=str(cant.get("ifc_entity") or op.beam_ifc_entity),
            )

    def _handle_repeat_linear(self, op: RepeatLinearOp) -> None:
        if op.count is not None and op.step_vec_mm is not None:
            indices = list(range(max(0, int(op.count))))
            step = (float(op.step_vec_mm[0]), float(op.step_vec_mm[1]), float(op.step_vec_mm[2]) if len(op.step_vec_mm) > 2 else 0.0)
        elif op.total_vec_mm is not None and op.max_spacing_mm and op.max_spacing_mm > 0:
            tv = (float(op.total_vec_mm[0]), float(op.total_vec_mm[1]), float(op.total_vec_mm[2]) if len(op.total_vec_mm) > 2 else 0.0)
            tot_len = math.sqrt(tv[0] ** 2 + tv[1] ** 2 + tv[2] ** 2)
            n_spaces = max(1, math.ceil(tot_len / float(op.max_spacing_mm)))
            step = (tv[0] / n_spaces, tv[1] / n_spaces, tv[2] / n_spaces)
            indices = list(range(n_spaces + 1)) if op.include_ends else list(range(1, n_spaces))
        else:
            self.validation_errors.append(f"repeat_linear({op.id_prefix}): requires (count + step_vec_mm) or (total_vec_mm + max_spacing_mm).")
            return

        if op.start_ref is not None and op.end_ref is not None:
            try:
                _, p1 = self.resolve_ref_coords(op.start_ref, create_if_grid=False)
                _, p2 = self.resolve_ref_coords(op.end_ref, create_if_grid=False)
            except KeyError as exc:
                self.validation_errors.append(f"repeat_linear({op.id_prefix}): {exc}")
                return
            mem_vec = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
            mem_len = math.sqrt(mem_vec[0] ** 2 + mem_vec[1] ** 2 + mem_vec[2] ** 2)
            step_len = math.sqrt(step[0] ** 2 + step[1] ** 2 + step[2] ** 2)
            if len(indices) > 1 and mem_len > 1.0 and step_len > 1.0:
                cx = mem_vec[1] * step[2] - mem_vec[2] * step[1]
                cy = mem_vec[2] * step[0] - mem_vec[0] * step[2]
                cz = mem_vec[0] * step[1] - mem_vec[1] * step[0]
                sin_angle = math.sqrt(cx * cx + cy * cy + cz * cz) / (mem_len * step_len)
                if sin_angle < 0.05 and step_len < 0.9 * mem_len:
                    self.validation_errors.append(
                        f"repeat_linear({op.id_prefix}): template member start_ref->end_ref (length {mem_len:.0f} mm) "
                        f"is parallel to repeat step ({step_len:.0f} mm < {mem_len:.0f} mm), creating overlapping collinear "
                        f"members and dead-end tips. Set start_ref->end_ref to ONE template member perpendicular to the array "
                        f"(e.g. bottom rail to top rail for vertical pickets)."
                    )
                    return
            for k in indices:
                dx, dy, dz = k * step[0], k * step[1], k * step[2]
                n1 = f"{op.id_prefix}_S_{k}"
                n2 = f"{op.id_prefix}_E_{k}"
                self.ensure_node(n1, p1[0] + dx, p1[1] + dy, p1[2] + dz, label=n1)
                self.ensure_node(n2, p2[0] + dx, p2[1] + dy, p2[2] + dz, label=n2)
                self.add_member(
                    mid=f"{op.id_prefix}_{k}",
                    group=op.group,
                    start_ref=n1,
                    end_ref=n2,
                    section_ref=op.section_ref,
                    material_id=op.material_id,
                    role=op.role,
                    end_release=op.end_release,
                    ifc_entity=op.ifc_entity,
                    ifc_predefined_type=op.ifc_predefined_type,
                    uniclass_code=op.uniclass_code,
                )
        elif op.node_ref is not None:
            try:
                _, p0 = self.resolve_ref_coords(op.node_ref, create_if_grid=False)
            except KeyError as exc:
                self.validation_errors.append(f"repeat_linear({op.id_prefix}): {exc}")
                return
            for k in indices:
                nid = f"{op.id_prefix}_N_{k}"
                self.ensure_node(nid, p0[0] + k * step[0], p0[1] + k * step[1], p0[2] + k * step[2], restraint=op.restraint)
        elif op.sub_ops:
            for k in indices:
                offset = (k * step[0], k * step[1], k * step[2])
                sfx = f"_{op.id_prefix}_{k}"
                for raw_sub in op.sub_ops:
                    sub_op = _parse_single_op(raw_sub)
                    self.apply_op(sub_op, coord_offset=offset, id_suffix=sfx)
        else:
            self.validation_errors.append(f"repeat_linear({op.id_prefix}): requires start_ref+end_ref, node_ref, or sub_ops.")

    def _handle_generate_truss(self, op: GenerateTrussOp) -> None:
        try:
            sa_id, sa = self.resolve_ref_coords(op.start_a)
            ea_id, ea = self.resolve_ref_coords(op.end_a)
            sb_id, sb = self.resolve_ref_coords(op.start_b)
            eb_id, eb = self.resolve_ref_coords(op.end_b)
        except KeyError as exc:
            self.validation_errors.append(f"generate_truss({op.id_prefix}): {exc}")
            return

        n = int(op.panel_count)
        if op.topology == "king_post" and n < 2:
            n = 2
        if op.topology == "queen_post" and n < 3:
            n = 3

        a_nodes: list[str] = []
        b_nodes: list[str] = []
        for i in range(n + 1):
            t = i / n
            if i == 0:
                a_id = sa_id
                b_id = sb_id
            elif i == n:
                a_id = ea_id
                b_id = eb_id
            else:
                a_id = f"{op.id_prefix}_A_{i}"
                b_id = f"{op.id_prefix}_B_{i}"
                self.ensure_node(a_id, sa[0] + t * (ea[0] - sa[0]), sa[1] + t * (ea[1] - sa[1]), sa[2] + t * (ea[2] - sa[2]))
                self.ensure_node(b_id, sb[0] + t * (eb[0] - sb[0]), sb[1] + t * (eb[1] - sb[1]), sb[2] + t * (eb[2] - sb[2]))
            a_nodes.append(a_id)
            b_nodes.append(b_id)

        vert_sec = op.vertical_section_ref or op.web_section_ref
        web_rel = "rigid" if op.topology == "vierendeel" else op.web_release
        chord_rel = "rigid"

        # Chords
        for i in range(n):
            self.add_member(
                mid=f"{op.id_prefix}_CA_{i}", group=f"{op.id_prefix}_CHORD",
                start_ref=a_nodes[i], end_ref=a_nodes[i + 1],
                section_ref=op.chord_section_ref, material_id=op.material_id,
                role="chord", end_release=chord_rel, ifc_entity=op.ifc_entity,
                ifc_predefined_type=op.ifc_predefined_type, uniclass_code=op.uniclass_code,
            )
            self.add_member(
                mid=f"{op.id_prefix}_CB_{i}", group=f"{op.id_prefix}_CHORD",
                start_ref=b_nodes[i], end_ref=b_nodes[i + 1],
                section_ref=op.chord_section_ref, material_id=op.material_id,
                role="chord", end_release=chord_rel, ifc_entity=op.ifc_entity,
                ifc_predefined_type=op.ifc_predefined_type, uniclass_code=op.uniclass_code,
            )

        def _add_web(tag: str, n1: str, n2: str, sec: Any, role: str = "truss_web") -> None:
            p1 = self.nodes[n1]
            p2 = self.nodes[n2]
            if math.dist((p1.x_mm, p1.y_mm, p1.z_mm), (p2.x_mm, p2.y_mm, p2.z_mm)) < 1.0:
                return
            self.add_member(
                mid=tag, group=f"{op.id_prefix}_WEB",
                start_ref=n1, end_ref=n2,
                section_ref=sec, material_id=op.material_id,
                role=role, end_release=web_rel, ifc_entity=op.ifc_entity,
                ifc_predefined_type=op.ifc_predefined_type, uniclass_code=op.uniclass_code,
            )

        topo = op.topology
        if topo in {"pratt", "howe", "scissor_x", "vierendeel"}:
            for i in range(n + 1):
                _add_web(f"{op.id_prefix}_V_{i}", a_nodes[i], b_nodes[i], vert_sec, role="truss_web" if topo != "vierendeel" else "post")
        elif topo == "warren" and op.add_end_verticals:
            _add_web(f"{op.id_prefix}_V_0", a_nodes[0], b_nodes[0], vert_sec)
            _add_web(f"{op.id_prefix}_V_{n}", a_nodes[n], b_nodes[n], vert_sec)

        mid = n / 2.0
        for i in range(n):
            if topo == "warren":
                if i % 2 == 0:
                    _add_web(f"{op.id_prefix}_D_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
                else:
                    _add_web(f"{op.id_prefix}_D_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)
            elif topo == "pratt":
                if (i + 0.5) <= mid:
                    _add_web(f"{op.id_prefix}_D_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)
                else:
                    _add_web(f"{op.id_prefix}_D_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
            elif topo == "howe":
                if (i + 0.5) <= mid:
                    _add_web(f"{op.id_prefix}_D_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
                else:
                    _add_web(f"{op.id_prefix}_D_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)
            elif topo == "scissor_x":
                _add_web(f"{op.id_prefix}_DX1_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
                _add_web(f"{op.id_prefix}_DX2_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)
            elif topo == "king_post":
                if i == n // 2:
                    _add_web(f"{op.id_prefix}_KP_V", a_nodes[i], b_nodes[i], vert_sec)
                if i < n // 2:
                    _add_web(f"{op.id_prefix}_KP_L_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
                else:
                    _add_web(f"{op.id_prefix}_KP_R_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)
            elif topo == "queen_post":
                q1, q2 = max(1, n // 3), min(n - 1, (2 * n) // 3)
                if i in (q1, q2):
                    _add_web(f"{op.id_prefix}_QP_V_{i}", a_nodes[i], b_nodes[i], vert_sec)
                if i < q1:
                    _add_web(f"{op.id_prefix}_QP_L_{i}", a_nodes[i], b_nodes[i + 1], op.web_section_ref)
                elif i >= q2:
                    _add_web(f"{op.id_prefix}_QP_R_{i}", b_nodes[i], a_nodes[i + 1], op.web_section_ref)

    def _handle_surface_panel(self, op: SurfacePanelOp, *, id_suffix: str = "") -> None:
        sid = f"{op.id}{id_suffix}" if (op.id and id_suffix) else (op.id or self.next_id("SURF"))
        node_ids: list[str] = []
        pts: list[tuple[float, float, float]] = []
        for bref in op.boundary_refs:
            ref_resolved = self._maybe_suffix_ref(bref, id_suffix) if isinstance(bref, str) else bref
            try:
                nid, xyz = self.resolve_ref_coords(ref_resolved)
            except KeyError as exc:
                self.validation_errors.append(f"surface_panel({sid}): {exc}")
                return
            node_ids.append(nid)
            pts.append(xyz)

        # Check planarity for >=4 points
        if len(pts) >= 4:
            p0, p1, p2 = pts[0], pts[1], pts[2]
            v1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            v2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            nx_n = v1[1] * v2[2] - v1[2] * v2[1]
            ny_n = v1[2] * v2[0] - v1[0] * v2[2]
            nz_n = v1[0] * v2[1] - v1[1] * v2[0]
            mag = math.sqrt(nx_n ** 2 + ny_n ** 2 + nz_n ** 2)
            if mag > 1e-6:
                for p in pts[3:]:
                    dev = abs((p[0] - p0[0]) * nx_n + (p[1] - p0[1]) * ny_n + (p[2] - p0[2]) * nz_n) / mag
                    if dev > 50.0:
                        self.validation_errors.append(f"surface_panel({sid}): boundary points deviate from plane by {dev:.1f} mm (> 50 mm).")
                        break

        mat_str = self.resolve_material(op.material_id, default="C25/30" if op.role in {"slab", "deck", "footpath"} else "S275")
        mat_props = resolve_material_props(mat_str)
        unit_wt = round(mat_props["density_kg_m3"] * 9.81 / 1000.0, 2)

        thick_mm = float(op.thickness_mm)
        ortho_props: dict[str, float] | None = None
        if op.behavior == "orthotropic_shell" or op.orthotropic_profile is not None:
            prof = op.orthotropic_profile if isinstance(op.orthotropic_profile, dict) else {}
            ortho_props = compute_orthotropic_panel_properties(
                sheet_thick_mm=float(prof.get("sheet_thick_mm") or max(0.8, thick_mm)),
                rib_depth_mm=float(prof.get("rib_depth_mm") or 36.0),
                rib_pitch_mm=float(prof.get("rib_pitch_mm") or 278.0),
                rib_crest_mm=float(prof.get("rib_crest_mm") or 70.0),
                material=mat_str,
            )
            thick_mm = ortho_props["t_eq_mm"]

        default_ifc = _DEFAULT_SURFACE_IFC.get(op.role.lower(), "IfcSlab")
        ent, uc_main, uc_ef, uc_ss, uc_pr = self._validate_ifc_and_uniclass(
            ifc_entity=op.ifc_entity,
            default_ifc=default_ifc,
            predefined_type=op.ifc_predefined_type,
            uniclass_code=op.uniclass_code,
            description=f"{op.role} {op.behavior} {mat_str}",
            role=op.role,
            material=mat_str,
            context_label=f"surface_panel({sid})",
        )

        # Resolve mesh_nx / mesh_ny from target_mesh_mm if provided
        mesh_nx = op.mesh_nx
        mesh_ny = op.mesh_ny
        if op.target_mesh_mm and op.target_mesh_mm > 0 and len(pts) >= 4:
            lu = math.dist(pts[0], pts[1])
            lv = math.dist(pts[0], pts[3])
            mesh_nx = mesh_nx or max(2, min(16, int(math.ceil(lu / float(op.target_mesh_mm)))))
            mesh_ny = mesh_ny or max(2, min(16, int(math.ceil(lv / float(op.target_mesh_mm)))))

        for idx, op_cut in enumerate(op.openings, start=1):
            oid = str(op_cut.get("id") or f"{sid}_OPEN_{idx}")
            w = float(op_cut.get("width_mm") or op_cut.get("w_mm") or 0.0)
            h = float(op_cut.get("height_mm") or op_cut.get("h_mm") or 0.0)
            u = float(op_cut.get("u_mm") if "u_mm" in op_cut else (float(op_cut.get("center_u_mm", 0.0)) - w / 2.0))
            v = float(op_cut.get("v_mm") if "v_mm" in op_cut else (float(op_cut.get("center_v_mm", 0.0)) - h / 2.0))
            self.openings.append(SurfaceOpening(id=oid, surface_id=sid, u_mm=u, v_mm=v, width_mm=w, height_mm=h, label=str(op_cut.get("label") or oid)))

        self.surfaces.append(
            StructuralSurface(
                id=sid,
                role=op.role,  # type: ignore[arg-type]
                node_ids=node_ids,
                thickness_mm=thick_mm,
                material=mat_str,
                unit_weight_kn_m3=unit_wt,
                subgrade_ks_kn_m3=float(op.subgrade_ks_kn_m3),
                behavior=op.behavior,
                orthotropic_profile=op.orthotropic_profile,
                orthotropic_props=ortho_props,
                openings=list(op.openings),
                mesh_nx=mesh_nx,
                mesh_ny=mesh_ny,
                target_mesh_mm=op.target_mesh_mm,
                primitive_id=f"{op.role}_{op.behavior}",
                tier1_fem_type="fem_shell_2d",
                uniclass_code=uc_main,
                uniclass_ef=uc_ef,
                uniclass_ss=uc_ss,
                uniclass_pr=uc_pr,
                ifc_entity=ent,
                ifc_predefined_type=op.ifc_predefined_type,
            )
        )

    def _handle_connection_link(self, op: ConnectionLinkOp, *, id_suffix: str = "") -> None:
        lid = f"{op.id}{id_suffix}" if (op.id and id_suffix) else (op.id or self.next_id("LNK"))
        na_ref = self._maybe_suffix_ref(op.node_a, id_suffix)
        try:
            na_id, na_xyz = self.resolve_ref_coords(na_ref)
        except KeyError as exc:
            self.validation_errors.append(f"connection_link({lid}): {exc}")
            return

        if not op.node_b or op.node_b == op.node_a:
            # Auto-spawn decoupled slave node at identical coordinates
            nb_id = f"{na_id}_SLAVE_{lid}"
            slave_rst = op.slave_restraint or ("fixed" if op.link_type in {"base_plate_anchor", "compression_only_contact", "tension_only_anchor", "elastomeric_bearing", "pot_bearing", "roller_guide", "pinned_hinge"} else "free")
            self.ensure_node(nb_id, *na_xyz, restraint=slave_rst, port_type=op.port_b, label=f"{na_id} link slave")
        else:
            nb_ref = self._maybe_suffix_ref(op.node_b, id_suffix)
            try:
                nb_id, _ = self.resolve_ref_coords(nb_ref)
            except KeyError as exc:
                self.validation_errors.append(f"connection_link({lid}): {exc}")
                return

        self.coincident_link_pairs.add(tuple(sorted((na_id, nb_id))))  # type: ignore[arg-type]

        pa = op.port_a or self.nodes[na_id].port_type
        pb = op.port_b or self.nodes[nb_id].port_type
        ok_port, msg_port = validate_link_port_compatibility(op.link_type, pa, pb, axis=op.axis)
        if not ok_port:
            self.validation_errors.append(f"connection_link({lid}): {msg_port}")

        default_ifc = "IfcBearing" if "bearing" in op.link_type or "roller" in op.link_type else "IfcMechanicalFastener"
        ent, uc_main, _, _, _ = self._validate_ifc_and_uniclass(
            ifc_entity=op.ifc_entity,
            default_ifc=default_ifc,
            predefined_type=op.ifc_predefined_type,
            uniclass_code=op.uniclass_code,
            description=f"{op.link_type} connection link",
            role="bearing" if "bearing" in op.link_type else "link",
            material="S355",
            context_label=f"connection_link({lid})",
        )

        self.links.append(
            StructuralLink(
                id=lid,
                node_a=na_id,
                node_b=nb_id,
                link_type=op.link_type,
                port_a=pa,
                port_b=pb,
                axis=op.axis,
                kx_kn_mm=float(op.kx_kn_mm),
                ky_kn_mm=float(op.ky_kn_mm),
                kz_kn_mm=float(op.kz_kn_mm),
                krx_knm_rad=float(op.krx_knm_rad),
                kry_knm_rad=float(op.kry_knm_rad),
                krz_knm_rad=float(op.krz_knm_rad),
                nonlinearity=op.nonlinearity,
                cap_tension_kn=op.cap_tension_kn,
                cap_compression_kn=op.cap_compression_kn,
                cap_shear_kn=op.cap_shear_kn,
                cap_moment_knm=op.cap_moment_knm,
                ifc_entity=ent,
                ifc_predefined_type=op.ifc_predefined_type,
                uniclass_code=uc_main,
            )
        )

    def _handle_place_support(self, op: PlaceSupportOp, *, id_suffix: str = "") -> None:
        refs = list(op.target_refs)
        if op.target_ref:
            refs.append(op.target_ref)
        if not refs:
            self.validation_errors.append("place_support: requires at least one target_ref.")
            return

        dims = op.dimensions_mm
        if isinstance(dims, dict):
            w_mm = float(dims.get("width_mm") or dims.get("w_mm") or 1200.0)
            l_mm = float(dims.get("length_mm") or dims.get("l_mm") or w_mm)
            d_mm = float(dims.get("depth_mm") or dims.get("d_mm") or 400.0)
        elif isinstance(dims, (list, tuple)) and len(dims) >= 2:
            w_mm = float(dims[0])
            l_mm = float(dims[1])
            d_mm = float(dims[2]) if len(dims) > 2 else 400.0
        else:
            w_mm, l_mm, d_mm = 1200.0, 1200.0, 400.0

        stype = op.support_type
        default_ifc = _DEFAULT_SUPPORT_IFC.get(stype, "IfcFooting")
        ent, uc_main, uc_ef, uc_ss, uc_pr = self._validate_ifc_and_uniclass(
            ifc_entity=op.ifc_entity,
            default_ifc=default_ifc,
            predefined_type=op.ifc_predefined_type,
            uniclass_code=op.uniclass_code,
            description=f"{stype} foundation support",
            role="pile" if "pile" in stype else "footing",
            material="C25/30",
            context_label=f"place_support({op.id or stype})",
        )

        # Map support_type to nodal restraint
        if stype == "roller":
            restraint = "roller"
        elif stype in {"pinned", "anchor_peg"}:
            restraint = "pinned"
        elif stype == "winkler_bed":
            restraint = "pinned"
        else:
            restraint = "fixed"

        surf_lookup = {s.id: s for s in self.surfaces}
        member_lookup = {m.id: m for m in self.members}
        for idx, tref in enumerate(refs, start=1):
            tref_s = self._maybe_suffix_ref(str(tref).strip(), id_suffix)
            if tref_s in surf_lookup:
                surf = surf_lookup[tref_s]
                if stype == "winkler_bed" and op.subgrade_ks_kn_m3 > 0:
                    surf.subgrade_ks_kn_m3 = float(op.subgrade_ks_kn_m3)
                valid_snids = [nid for nid in surf.node_ids if nid in self.nodes]
                if valid_snids:
                    for snid in valid_snids:
                        if _RESTRAINT_RANK.get(restraint, 0) > _RESTRAINT_RANK.get(self.nodes[snid].restraint, 0):
                            self.nodes[snid].restraint = restraint  # type: ignore[assignment]
                    anchor_nid = valid_snids[0]
                    self.supports.append(
                        StructuralSupport(
                            id=f"{op.id or self.next_id('SUP')}_{idx}" if len(refs) > 1 else (op.id or self.next_id("SUP")),
                            node_id=anchor_nid,
                            foundation_type=stype,
                            width_mm=w_mm,
                            length_mm=l_mm,
                            depth_mm=d_mm,
                            q_allow_kpa=float(op.allowable_bearing_kpa),
                            subgrade_ks_kn_m3=float(op.subgrade_ks_kn_m3 or (20000.0 if stype == "winkler_bed" else 0.0)),
                            target_refs=list(valid_snids),
                            embedment_mm=float(op.embedment_mm),
                            pile_count=int(op.pile_count),
                            pile_diameter_mm=float(op.pile_diameter_mm),
                            pile_length_mm=float(op.pile_length_mm),
                            uplift_capacity_kn=float(op.uplift_capacity_kn),
                            sliding_friction_mu=float(op.sliding_friction_mu),
                            tier1_fem_type="fem_zerolength_link" if stype == "winkler_bed" else "fem_node_0d",
                            uniclass_code=uc_main,
                            uniclass_ef=uc_ef,
                            uniclass_ss=uc_ss,
                            uniclass_pr=uc_pr,
                            ifc_entity=ent,
                            ifc_predefined_type=op.ifc_predefined_type,
                        )
                    )
                continue

            if tref_s in member_lookup:
                mem = member_lookup[tref_s]
                for m_idx, mnid in enumerate((mem.start_node, mem.end_node), start=1):
                    if mnid not in self.nodes:
                        continue
                    nd = self.nodes[mnid]
                    if _RESTRAINT_RANK.get(restraint, 0) > _RESTRAINT_RANK.get(nd.restraint, 0):
                        nd.restraint = restraint  # type: ignore[assignment]
                    self.supports.append(
                        StructuralSupport(
                            id=f"{op.id or self.next_id('SUP')}_{idx}_{m_idx}",
                            node_id=mnid,
                            foundation_type=stype,
                            width_mm=w_mm,
                            length_mm=l_mm,
                            depth_mm=d_mm,
                            q_allow_kpa=float(op.allowable_bearing_kpa),
                            subgrade_ks_kn_m3=float(op.subgrade_ks_kn_m3),
                            target_refs=[mnid],
                            embedment_mm=float(op.embedment_mm),
                            pile_count=int(op.pile_count),
                            pile_diameter_mm=float(op.pile_diameter_mm),
                            pile_length_mm=float(op.pile_length_mm),
                            uplift_capacity_kn=float(op.uplift_capacity_kn),
                            sliding_friction_mu=float(op.sliding_friction_mu),
                            tier1_fem_type="fem_zerolength_link" if stype == "winkler_bed" else "fem_node_0d",
                            uniclass_code=uc_main,
                            uniclass_ef=uc_ef,
                            uniclass_ss=uc_ss,
                            uniclass_pr=uc_pr,
                            ifc_entity=ent,
                            ifc_predefined_type=op.ifc_predefined_type,
                        )
                    )
                continue

            try:
                nid, _ = self.resolve_ref_coords(tref_s)
            except KeyError as exc:
                self.validation_errors.append(f"place_support: {exc}")
                continue
            nd = self.nodes[nid]
            if _RESTRAINT_RANK.get(restraint, 0) > _RESTRAINT_RANK.get(nd.restraint, 0):
                nd.restraint = restraint  # type: ignore[assignment]
            self.supports.append(
                StructuralSupport(
                    id=f"{op.id}_{idx}" if (op.id and len(refs) > 1) else (op.id or self.next_id("SUP")),
                    node_id=nid,
                    foundation_type=stype,
                    width_mm=w_mm,
                    length_mm=l_mm,
                    depth_mm=d_mm,
                    q_allow_kpa=float(op.allowable_bearing_kpa),
                    subgrade_ks_kn_m3=float(op.subgrade_ks_kn_m3),
                    target_refs=[nid],
                    embedment_mm=float(op.embedment_mm),
                    pile_count=int(op.pile_count),
                    pile_diameter_mm=float(op.pile_diameter_mm),
                    pile_length_mm=float(op.pile_length_mm),
                    uplift_capacity_kn=float(op.uplift_capacity_kn),
                    sliding_friction_mu=float(op.sliding_friction_mu),
                    tier1_fem_type="fem_zerolength_link" if stype == "winkler_bed" else "fem_node_0d",
                    uniclass_code=uc_main,
                    uniclass_ef=uc_ef,
                    uniclass_ss=uc_ss,
                    uniclass_pr=uc_pr,
                    ifc_entity=ent,
                    ifc_predefined_type=op.ifc_predefined_type,
                )
            )

    def _handle_apply_load(self, op: ApplyLoadOp, *, id_suffix: str = "") -> None:
        base_lid = f"{op.id}{id_suffix}" if (op.id and id_suffix) else (op.id or self.next_id("LD"))
        if op.target_type == "self_weight_auto":
            # Compute self-weight of 1D members and 2D surfaces as G_k
            for m in self.members:
                n1, n2 = self.nodes.get(m.start_node), self.nodes.get(m.end_node)
                if not n1 or not n2:
                    continue
                L_m = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm)) / 1000.0
                sec = resolve_section(m.section_ref or {"section_type": m.section_type, "width_mm": m.width_mm, "depth_mm": m.depth_mm, "wall_thick_mm": m.wall_thick_mm}, material=m.material)
                qz = round(-sec.mass_kg_m * 9.81 / 1000.0, 4)
                self.loads.append(
                    StructuralLoad(
                        id=f"{base_lid}_{m.id}",
                        load_case="G_k",
                        load_case_tag=op.load_case,
                        target_type="member",
                        target_id=m.id,
                        qz_kn_m=qz,
                        description=op.description or f"Self-weight {m.id} ({L_m:.2f} m)",
                    )
                )
            for s in self.surfaces:
                p_sw = round((s.thickness_mm / 1000.0) * s.unit_weight_kn_m3, 3)
                if p_sw > 0:
                    self.loads.append(
                        StructuralLoad(
                            id=f"{base_lid}_{s.id}",
                            load_case="G_k",
                            load_case_tag=op.load_case,
                            target_type="surface",
                            target_id=s.id,
                            pressure_kpa=p_sw,
                            description=op.description or f"Surface self-weight {s.id}",
                        )
                    )
            return

        refs = list(op.target_refs)
        if op.target_id:
            refs.append(op.target_id)
        if not refs:
            self.validation_errors.append(f"apply_load({base_lid}): requires target_refs or target_id.")
            return

        pf = op.point_force_kn or [0.0, 0.0, 0.0]
        pm = op.point_moment_knm or [0.0, 0.0, 0.0]
        udl = op.udl_member_kn_m or [0.0, 0.0, 0.0]

        for idx, tref in enumerate(refs, start=1):
            tid = self._maybe_suffix_ref(str(tref).strip(), id_suffix)
            lid = f"{base_lid}_{idx}" if len(refs) > 1 else base_lid
            self.loads.append(
                StructuralLoad(
                    id=lid,
                    load_case=op.load_case,  # type: ignore[arg-type]
                    load_case_tag=op.load_case,
                    target_type=op.target_type,
                    target_id=tid,
                    fx_kn=float(pf[0]) if len(pf) > 0 else 0.0,
                    fy_kn=float(pf[1]) if len(pf) > 1 else 0.0,
                    fz_kn=float(pf[2]) if len(pf) > 2 else 0.0,
                    mx_knm=float(pm[0]) if len(pm) > 0 else 0.0,
                    my_knm=float(pm[1]) if len(pm) > 1 else 0.0,
                    mz_knm=float(pm[2]) if len(pm) > 2 else 0.0,
                    qx_kn_m=float(udl[0]) if len(udl) > 0 else 0.0,
                    qy_kn_m=float(udl[1]) if len(udl) > 1 else 0.0,
                    qz_kn_m=float(udl[2]) if len(udl) > 2 else 0.0,
                    pressure_kpa=float(op.pressure_surface_kpa),
                    description=op.description,
                )
            )

    def _handle_add_annotation(self, op: AddAnnotationOp) -> None:
        self.annotations.append(
            StructuralAnnotation(
                id=op.id or self.next_id("ANN"),
                kind=op.kind,
                label=op.label,
                value=op.value,
                unit=op.unit,
                anchor_refs=list(op.anchor_refs),
                coords_mm=list(op.coords_mm) if op.coords_mm else None,
                code_ref=op.code_ref,
                notes=op.notes,
            )
        )

    # -----------------------------------------------------------------------
    # Geometry Hygiene: Deduplication & Auto T-Junction Member Splitting
    # -----------------------------------------------------------------------

    def run_geometry_hygiene(self) -> None:
        self._deduplicate_coincident_nodes(tol_mm=1.0)
        self._split_t_junctions(tol_mm=5.0)

    def _deduplicate_coincident_nodes(self, tol_mm: float = 1.0) -> None:
        remap: dict[str, str] = {}
        canonical: list[StructuralNode] = []

        for nid in self.node_order:
            nd = self.nodes[nid]
            merged_into: str | None = None
            for cand in canonical:
                pair = tuple(sorted((nid, cand.id)))
                if pair in self.coincident_link_pairs:
                    continue
                if math.dist((nd.x_mm, nd.y_mm, nd.z_mm), (cand.x_mm, cand.y_mm, cand.z_mm)) <= tol_mm:
                    merged_into = cand.id
                    if _RESTRAINT_RANK.get(nd.restraint, 0) > _RESTRAINT_RANK.get(cand.restraint, 0):
                        cand.restraint = nd.restraint
                    if nd.port_type and not cand.port_type:
                        cand.port_type = nd.port_type
                    break
            if merged_into is not None:
                remap[nid] = merged_into
            else:
                remap[nid] = nid
                canonical.append(nd)

        if all(k == v for k, v in remap.items()):
            return

        self.nodes = {n.id: n for n in canonical}
        self.node_order = [n.id for n in canonical]

        clean_members: list[StructuralMember] = []
        for m in self.members:
            m.start_node = remap.get(m.start_node, m.start_node)
            m.end_node = remap.get(m.end_node, m.end_node)
            if m.start_node != m.end_node:
                clean_members.append(m)
        self.members = clean_members

        for s in self.surfaces:
            s.node_ids = [remap.get(nid, nid) for nid in s.node_ids]
        for sup in self.supports:
            sup.node_id = remap.get(sup.node_id, sup.node_id)
        for lnk in self.links:
            lnk.node_a = remap.get(lnk.node_a, lnk.node_a)
            lnk.node_b = remap.get(lnk.node_b, lnk.node_b)
        for ld in self.loads:
            if ld.target_type == "node":
                ld.target_id = remap.get(ld.target_id, ld.target_id)

    def _split_t_junctions(self, tol_mm: float = 5.0) -> None:
        """Split 1D members wherever an external node lands strictly inside their span (< tol_mm)."""
        # Only non-slave nodes connected to at least one member/link/support act as T-junction splitters
        slave_nodes = {lnk.node_b for lnk in self.links if "_SLAVE_" in lnk.node_b}
        active_nids: set[str] = set()
        for m in self.members:
            active_nids.add(m.start_node)
            active_nids.add(m.end_node)
        for lnk in self.links:
            active_nids.add(lnk.node_a)
            if lnk.node_b not in slave_nodes:
                active_nids.add(lnk.node_b)
        for sup in self.supports:
            if sup.node_id not in slave_nodes:
                active_nids.add(sup.node_id)

        new_members: list[StructuralMember] = []
        member_load_remaps: dict[str, list[str]] = {}

        for m in self.members:
            n1 = self.nodes.get(m.start_node)
            n2 = self.nodes.get(m.end_node)
            if not n1 or not n2:
                new_members.append(m)
                continue
            p1 = (n1.x_mm, n1.y_mm, n1.z_mm)
            p2 = (n2.x_mm, n2.y_mm, n2.z_mm)
            vx, vy, vz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
            l2 = vx * vx + vy * vy + vz * vz
            if l2 < 1.0:
                continue

            interior: list[tuple[float, str, tuple[float, float, float]]] = []
            for nid in active_nids:
                if nid == m.start_node or nid == m.end_node:
                    continue
                cand = self.nodes.get(nid)
                if not cand:
                    continue
                p = (cand.x_mm, cand.y_mm, cand.z_mm)
                if math.dist(p, p1) < 1.0 or math.dist(p, p2) < 1.0:
                    continue
                t = ((p[0] - p1[0]) * vx + (p[1] - p1[1]) * vy + (p[2] - p1[2]) * vz) / l2
                if not (0.001 < t < 0.999):
                    continue
                proj = (p1[0] + t * vx, p1[1] + t * vy, p1[2] + t * vz)
                if math.dist(p, proj) <= tol_mm:
                    interior.append((t, nid, p))

            if not interior:
                new_members.append(m)
                continue

            interior.sort(key=lambda item: item[0])
            # Deduplicate split points that are physically coincident (< 1.0 mm) along the member
            dedup_chain: list[str] = [m.start_node]
            last_pt = p1
            for _, nid, pt in interior:
                if math.dist(pt, last_pt) >= 1.0 and math.dist(pt, p2) >= 1.0:
                    dedup_chain.append(nid)
                    last_pt = pt
            dedup_chain.append(m.end_node)

            if len(dedup_chain) <= 2:
                new_members.append(m)
                continue

            sub_ids: list[str] = []
            for idx in range(len(dedup_chain) - 1):
                if dedup_chain[idx] == dedup_chain[idx + 1]:
                    continue
                sub_id = f"{m.id}_TJ{idx + 1}"
                sub = m.model_copy(
                    update={
                        "id": sub_id,
                        "start_node": dedup_chain[idx],
                        "end_node": dedup_chain[idx + 1],
                        "release": "rigid" if 0 < idx < len(dedup_chain) - 2 else m.release,
                    }
                )
                new_members.append(sub)
                sub_ids.append(sub_id)
            if sub_ids:
                member_load_remaps[m.id] = sub_ids

        self.members = new_members
        if member_load_remaps:
            updated_loads: list[StructuralLoad] = []
            for ld in self.loads:
                if ld.target_type == "member" and ld.target_id in member_load_remaps:
                    for sub_id in member_load_remaps[ld.target_id]:
                        updated_loads.append(ld.model_copy(update={"id": f"{ld.id}_{sub_id}", "target_id": sub_id}))
                else:
                    updated_loads.append(ld)
            self.loads = updated_loads


def _parse_single_op(raw: dict[str, Any]) -> AssemblyOperation:
    from pydantic import TypeAdapter

    adapter = TypeAdapter(AssemblyOperation)
    return adapter.validate_python(raw)


def _slugify_typology(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "custom_structure").lower()).strip("_")
    return s[:48] or "custom_structure"


def assemble_plan_to_graph(
    plan: AssemblyPlan | dict[str, Any],
    si_parameters: dict[str, Any] | None = None,
    fidelity_contract: dict[str, Any] | None = None,
) -> StructuralGraph:
    """Execute an 11-operator AssemblyPlan into a validated, geometry-clean StructuralGraph."""
    norm_log: list[str] = []
    if isinstance(plan, AssemblyPlan):
        plan_model = plan
    else:
        normalized_plan, norm_log = normalize_assembly_plan_dict(plan)
        plan_model = AssemblyPlan.model_validate(normalized_plan)
    builder = _AssemblyBuilder(plan_model)

    ok_fac, msg_fac = validate_ifc_entity(plan_model.ifc_facility_type)
    if not ok_fac:
        builder.validation_errors.append(f"ifc_facility_type: {msg_fac}")

    for op in plan_model.operations:
        builder.apply_op(op)

    for idx, ann in enumerate(plan_model.annotations, start=1):
        if isinstance(ann, dict):
            builder.annotations.append(
                StructuralAnnotation(
                    id=str(ann.get("id") or f"PLAN_ANN_{idx}"),
                    kind=str(ann.get("kind") or "note"),
                    label=str(ann.get("label") or ann.get("text") or f"Note {idx}"),
                    value=ann.get("value"),
                    unit=str(ann.get("unit") or ""),
                    anchor_refs=list(ann.get("anchor_refs") or []),
                    coords_mm=ann.get("coords_mm"),
                    code_ref=str(ann.get("code_ref") or ""),
                    notes=str(ann.get("notes") or ""),
                )
            )
        else:
            builder.annotations.append(
                StructuralAnnotation(id=f"PLAN_ANN_{idx}", kind="note", label=str(ann))
            )

    builder.run_geometry_hygiene()

    typology = plan_model.typology.strip() or _slugify_typology(plan_model.title)
    meta: dict[str, Any] = {
        "assembled_by": "compositional_assembler",
        "ifc_entity": plan_model.ifc_facility_type,
        "summary": plan_model.summary,
        "material_defs": plan_model.material_defs,
        "validation_errors": builder.validation_errors,
        "normalization_log": norm_log,
    }
    if si_parameters:
        meta["si_parameters"] = si_parameters
    if fidelity_contract:
        meta["fidelity_contract"] = fidelity_contract

    return StructuralGraph(
        title=plan_model.title,
        typology=typology,
        ifc_facility_type=plan_model.ifc_facility_type,
        nodes=[builder.nodes[nid] for nid in builder.node_order if nid in builder.nodes],
        members=builder.members,
        surfaces=builder.surfaces,
        supports=builder.supports,
        loads=builder.loads,
        links=builder.links,
        levels=builder.levels,
        openings=builder.openings,
        annotations=builder.annotations,
        metadata=meta,
        assembly_plan=plan_model.model_dump(),
    )
