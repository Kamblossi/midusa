"""Centralized pre-parse normalizer for 11-operator AssemblyPlan dictionaries.

Safely normalizes harmless LLM formatting drift (whitespace/case/hyphen variations,
known enum/literal aliases across all 11 operators, safe key-name aliases, and
unit-suffixed numeric strings like ``"5200 mm"``) BEFORE Pydantic validation, while
recording every rewrite in ``normalization_log`` for full auditability.
Never invents missing engineering geometry, boundary conditions, or loads.
"""

from __future__ import annotations

import copy
import re
from typing import Any


_NUMERIC_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+))\s*"
    r"(mm|kn/m3|kn/mm|knm/rad|kn/m|kn_m|knm|kn|kpa|mpa|deg|°)?\s*$",
    re.IGNORECASE,
)


def canonical_token(value: str) -> str:
    """Lowercase and collapse whitespace/hyphens into underscores."""
    return re.sub(r"[\s\-]+", "_", value.strip().lower()).strip("_")


TARGET_TYPE_ALIASES: dict[str, str] = {
    "point": "node",
    "nodal": "node",
    "joint": "node",
    "point_load": "node",
    "line": "member",
    "beam": "member",
    "column": "member",
    "bar": "member",
    "udl": "member",
    "area": "surface",
    "panel": "surface",
    "slab": "surface",
    "shell": "surface",
    "pressure": "surface",
    "distributed": "surface",
    "self_weight": "self_weight_auto",
    "gravity_auto": "self_weight_auto",
    "dead_auto": "self_weight_auto",
}

SUPPORT_TYPE_ALIASES: dict[str, str] = {
    "pin": "pinned",
    "hinged": "pinned",
    "pinned_support": "pinned",
    "fixed_base": "fixed",
    "encastre": "fixed",
    "fixed_support": "fixed",
    "roller_support": "roller",
    "pad": "pad_footing",
    "isolated_footing": "pad_footing",
    "strip": "strip_footing",
    "raft": "raft_foundation",
    "mat": "raft_foundation",
    "piles": "pile_group",
    "piled": "pile_group",
    "ballast": "ballast_block",
    "winkler": "winkler_bed",
    "peg": "anchor_peg",
}

END_RELEASE_ALIASES: dict[str, str] = {
    "pin": "pinned",
    "hinged": "pinned",
    "pinned_ends": "pinned",
    "moment": "rigid",
    "fixed": "rigid",
    "continuous": "rigid",
    "truss": "axial_only",
    "axial": "axial_only",
    "cable": "tension_only",
    "tie": "tension_only",
    "strut": "compression_only",
}

LINK_TYPE_ALIASES: dict[str, str] = {
    "hinge": "pinned_hinge",
    "pin": "pinned_hinge",
    "roller": "roller_guide",
    "guide": "roller_guide",
    "sliding_guide": "roller_guide",
    "bearing": "elastomeric_bearing",
    "rubber_bearing": "elastomeric_bearing",
    "twistlock": "twist_lock",
    "anchor": "tension_only_anchor",
    "peg": "tension_only_anchor",
}

TRUSS_TOPOLOGY_ALIASES: dict[str, str] = {
    "x_brace": "scissor_x",
    "scissor": "scissor_x",
}

SURFACE_BEHAVIOR_ALIASES: dict[str, str] = {
    "plate": "shell",
    "orthotropic": "orthotropic_shell",
}

RESTRAINT_ALIASES: dict[str, str] = {
    "pin": "pinned",
    "hinged": "pinned",
    "pinned_support": "pinned",
    "fixed_base": "fixed",
    "encastre": "fixed",
    "fixed_support": "fixed",
    "roller_support": "roller",
    "unrestrained": "free",
    "none": "free",
}


def normalize_enum_value(
    value: Any,
    aliases: dict[str, str],
    path: str = "",
    log: list[str] | None = None,
) -> Any:
    """Normalize string formatting + alias mapping; record rewrite only if changed."""
    if not isinstance(value, str):
        return value
    token = canonical_token(value)
    mapped = aliases.get(token, token)
    if mapped != value and log is not None:
        log.append(f"{path}: {value!r} -> {mapped!r}")
    return mapped


def _parse_numeric_scalar(
    value: Any,
    path: str,
    log: list[str],
    *,
    as_int: bool = False,
) -> Any:
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    m = _NUMERIC_UNIT_RE.match(value)
    if not m:
        return value
    num_str = m.group(1).replace(",", "")
    try:
        parsed_f = float(num_str)
    except ValueError:
        return value
    parsed: int | float = int(round(parsed_f)) if as_int else parsed_f
    log.append(f"{path}: {value!r} -> {parsed!r}")
    return parsed


def _parse_numeric_list(
    value: Any,
    path: str,
    log: list[str],
) -> Any:
    if not isinstance(value, list):
        return value
    return [
        _parse_numeric_scalar(item, f"{path}[{idx}]", log)
        for idx, item in enumerate(value)
    ]


_VECTOR_KEY_TRIPLETS: tuple[tuple[str, str, str], ...] = (
    ("x", "y", "z"),
    ("fx", "fy", "fz"),
    ("mx", "my", "mz"),
    ("wx", "wy", "wz"),
    ("qx", "qy", "qz"),
    ("dx", "dy", "dz"),
)


def _normalize_vector3d(
    value: Any,
    path: str,
    log: list[str],
) -> Any:
    """Normalize a 3D vector list or axis-named dict into [x, y, z] floats.

    Bare scalars (e.g. ``0.5`` or ``"0.5 kN"``) are intentionally left untouched so
    Pydantic rejects them with an explicit ``[x, y, z]`` repair hint rather than
    silently guessing an engineering load axis.
    """
    if isinstance(value, list):
        return _parse_numeric_list(value, path, log)
    if not isinstance(value, dict) or not value:
        return value

    low_map = {str(k).strip().lower(): v for k, v in value.items()}
    matched_triplet: tuple[str, str, str] | None = None
    for triplet in _VECTOR_KEY_TRIPLETS:
        if set(low_map.keys()).issubset(triplet):
            matched_triplet = triplet
            break
    if matched_triplet is None:
        return value

    vec: list[float] = []
    tmp_log: list[str] = []
    for axis_k in matched_triplet:
        raw_comp = low_map.get(axis_k, 0.0)
        parsed_comp = _parse_numeric_scalar(raw_comp, f"{path}.{axis_k}", tmp_log)
        if isinstance(parsed_comp, bool) or not isinstance(parsed_comp, (int, float)):
            return value
        vec.append(float(parsed_comp))

    log.append(f"{path}: {value!r} -> {vec!r}")
    return vec


def _rename_key_if_missing(
    d: dict[str, Any],
    old_key: str,
    new_key: str,
    path: str,
    log: list[str],
) -> None:
    if old_key in d and (new_key not in d or d[new_key] is None):
        d[new_key] = d.pop(old_key)
        log.append(f"{path}.{old_key} -> {path}.{new_key}")


def _normalize_ref_coords_if_list(
    value: Any,
    path: str,
    log: list[str],
) -> Any:
    if isinstance(value, list):
        return _parse_numeric_list(value, path, log)
    return value


def _normalize_operation(op_raw: Any, path: str, log: list[str]) -> Any:
    if not isinstance(op_raw, dict):
        return op_raw
    op = dict(op_raw)

    # Normalize op discriminator formatting (e.g. "Apply-Load" / "apply load" -> "apply_load")
    if isinstance(op.get("op"), str):
        op_token = canonical_token(op["op"])
        if op_token != op["op"]:
            log.append(f"{path}.op: {op['op']!r} -> {op_token!r}")
            op["op"] = op_token

    op_name = op.get("op")

    if op_name == "define_grid":
        for axis_key in ("x_axes", "y_axes"):
            axis_val = op.get(axis_key)
            if isinstance(axis_val, dict):
                op[axis_key] = {
                    k: _parse_numeric_scalar(v, f"{path}.{axis_key}.{k}", log)
                    for k, v in axis_val.items()
                }
            elif isinstance(axis_val, list):
                new_list = []
                for idx, item in enumerate(axis_val):
                    if isinstance(item, dict):
                        item_copy = dict(item)
                        for ck in ("coord_mm", "elevation_mm", "coord"):
                            if ck in item_copy:
                                item_copy[ck] = _parse_numeric_scalar(
                                    item_copy[ck], f"{path}.{axis_key}[{idx}].{ck}", log
                                )
                        new_list.append(item_copy)
                    else:
                        new_list.append(_parse_numeric_scalar(item, f"{path}.{axis_key}[{idx}]", log))
                op[axis_key] = new_list

        levels_val = op.get("levels")
        if isinstance(levels_val, dict):
            op["levels"] = {
                k: _parse_numeric_scalar(v, f"{path}.levels.{k}", log)
                for k, v in levels_val.items()
            }
        elif isinstance(levels_val, list):
            new_lv = []
            for idx, item in enumerate(levels_val):
                if isinstance(item, dict):
                    item_copy = dict(item)
                    for ek in ("elevation_mm", "elev_mm"):
                        if ek in item_copy:
                            item_copy[ek] = _parse_numeric_scalar(
                                item_copy[ek], f"{path}.levels[{idx}].{ek}", log
                            )
                    new_lv.append(item_copy)
                else:
                    new_lv.append(_parse_numeric_scalar(item, f"{path}.levels[{idx}]", log))
            op["levels"] = new_lv

    elif op_name == "place_nodes":
        nodes_val = op.get("nodes")
        if isinstance(nodes_val, list):
            new_nodes = []
            for idx, node_raw in enumerate(nodes_val):
                if not isinstance(node_raw, dict):
                    new_nodes.append(node_raw)
                    continue
                nd = dict(node_raw)
                npath = f"{path}.nodes[{idx}]"
                _rename_key_if_missing(nd, "node_id", "id", npath, log)
                _rename_key_if_missing(nd, "coords", "coords_mm", npath, log)
                _rename_key_if_missing(nd, "offset", "offset_mm", npath, log)
                for nk in ("x_mm", "y_mm", "z_mm"):
                    if nk in nd:
                        nd[nk] = _parse_numeric_scalar(nd[nk], f"{npath}.{nk}", log)
                for lk in ("coords_mm", "offset_mm"):
                    if lk in nd:
                        nd[lk] = _normalize_vector3d(nd[lk], f"{npath}.{lk}", log)
                if "restraint" in nd:
                    nd["restraint"] = normalize_enum_value(
                        nd["restraint"], RESTRAINT_ALIASES, f"{npath}.restraint", log
                    )
                new_nodes.append(nd)
            op["nodes"] = new_nodes

    elif op_name == "span_member":
        _rename_key_if_missing(op, "start", "start_ref", path, log)
        _rename_key_if_missing(op, "start_node", "start_ref", path, log)
        _rename_key_if_missing(op, "end", "end_ref", path, log)
        _rename_key_if_missing(op, "end_node", "end_ref", path, log)
        if "start_ref" in op:
            op["start_ref"] = _normalize_ref_coords_if_list(op["start_ref"], f"{path}.start_ref", log)
        if "end_ref" in op:
            op["end_ref"] = _normalize_ref_coords_if_list(op["end_ref"], f"{path}.end_ref", log)
        if "end_release" in op and isinstance(op["end_release"], str):
            op["end_release"] = normalize_enum_value(
                op["end_release"], END_RELEASE_ALIASES, f"{path}.end_release", log
            )
        if "beta_angle_deg" in op:
            op["beta_angle_deg"] = _parse_numeric_scalar(op["beta_angle_deg"], f"{path}.beta_angle_deg", log)
        if "subdivide" in op:
            op["subdivide"] = _parse_numeric_scalar(op["subdivide"], f"{path}.subdivide", log, as_int=True)

    elif op_name == "populate_frame_grid":
        if "slab_thickness_mm" in op:
            op["slab_thickness_mm"] = _parse_numeric_scalar(
                op["slab_thickness_mm"], f"{path}.slab_thickness_mm", log
            )
        if isinstance(op.get("cantilevers"), list):
            new_cants = []
            for idx, c_raw in enumerate(op["cantilevers"]):
                if not isinstance(c_raw, dict):
                    new_cants.append(c_raw)
                    continue
                c = dict(c_raw)
                for lk in ("offset_mm", "direction_vec_mm"):
                    if lk in c:
                        c[lk] = _normalize_vector3d(c[lk], f"{path}.cantilevers[{idx}].{lk}", log)
                new_cants.append(c)
            op["cantilevers"] = new_cants

    elif op_name == "repeat_linear":
        _rename_key_if_missing(op, "start", "start_ref", path, log)
        _rename_key_if_missing(op, "end", "end_ref", path, log)
        if "start_ref" in op:
            op["start_ref"] = _normalize_ref_coords_if_list(op["start_ref"], f"{path}.start_ref", log)
        if "end_ref" in op:
            op["end_ref"] = _normalize_ref_coords_if_list(op["end_ref"], f"{path}.end_ref", log)
        if "node_ref" in op:
            op["node_ref"] = _normalize_ref_coords_if_list(op["node_ref"], f"{path}.node_ref", log)
        if "count" in op:
            op["count"] = _parse_numeric_scalar(op["count"], f"{path}.count", log, as_int=True)
        if "max_spacing_mm" in op:
            op["max_spacing_mm"] = _parse_numeric_scalar(op["max_spacing_mm"], f"{path}.max_spacing_mm", log)
        for lk in ("step_vec_mm", "total_vec_mm"):
            if lk in op:
                op[lk] = _normalize_vector3d(op[lk], f"{path}.{lk}", log)
        if "end_release" in op and isinstance(op["end_release"], str):
            op["end_release"] = normalize_enum_value(
                op["end_release"], END_RELEASE_ALIASES, f"{path}.end_release", log
            )
        if "restraint" in op:
            op["restraint"] = normalize_enum_value(
                op["restraint"], RESTRAINT_ALIASES, f"{path}.restraint", log
            )
        if isinstance(op.get("sub_ops"), list):
            op["sub_ops"] = [
                _normalize_operation(sub, f"{path}.sub_ops[{idx}]", log)
                for idx, sub in enumerate(op["sub_ops"])
            ]

    elif op_name == "generate_truss":
        for rk in ("start_a", "end_a", "start_b", "end_b"):
            if rk in op:
                op[rk] = _normalize_ref_coords_if_list(op[rk], f"{path}.{rk}", log)
        if "panel_count" in op:
            op["panel_count"] = _parse_numeric_scalar(op["panel_count"], f"{path}.panel_count", log, as_int=True)
        if "topology" in op:
            op["topology"] = normalize_enum_value(
                op["topology"], TRUSS_TOPOLOGY_ALIASES, f"{path}.topology", log
            )
        if "web_release" in op and isinstance(op["web_release"], str):
            op["web_release"] = normalize_enum_value(
                op["web_release"], END_RELEASE_ALIASES, f"{path}.web_release", log
            )

    elif op_name == "surface_panel":
        if isinstance(op.get("boundary_refs"), list):
            op["boundary_refs"] = [
                _normalize_ref_coords_if_list(ref, f"{path}.boundary_refs[{idx}]", log)
                for idx, ref in enumerate(op["boundary_refs"])
            ]
        if "behavior" in op:
            op["behavior"] = normalize_enum_value(
                op["behavior"], SURFACE_BEHAVIOR_ALIASES, f"{path}.behavior", log
            )
        for nk in ("thickness_mm", "target_mesh_mm", "subgrade_ks_kn_m3"):
            if nk in op:
                op[nk] = _parse_numeric_scalar(op[nk], f"{path}.{nk}", log)
        for ik in ("mesh_nx", "mesh_ny"):
            if ik in op:
                op[ik] = _parse_numeric_scalar(op[ik], f"{path}.{ik}", log, as_int=True)
        if isinstance(op.get("orthotropic_profile"), dict):
            prof = dict(op["orthotropic_profile"])
            for pk in ("sheet_thick_mm", "rib_depth_mm", "rib_pitch_mm", "rib_crest_mm"):
                if pk in prof:
                    prof[pk] = _parse_numeric_scalar(prof[pk], f"{path}.orthotropic_profile.{pk}", log)
            op["orthotropic_profile"] = prof
        if isinstance(op.get("openings"), list):
            new_ops = []
            for idx, cut_raw in enumerate(op["openings"]):
                if not isinstance(cut_raw, dict):
                    new_ops.append(cut_raw)
                    continue
                cut = dict(cut_raw)
                for ck in ("u_mm", "v_mm", "width_mm", "height_mm", "w_mm", "h_mm", "center_u_mm", "center_v_mm"):
                    if ck in cut:
                        cut[ck] = _parse_numeric_scalar(cut[ck], f"{path}.openings[{idx}].{ck}", log)
                new_ops.append(cut)
            op["openings"] = new_ops

    elif op_name == "connection_link":
        if "link_type" in op:
            op["link_type"] = normalize_enum_value(
                op["link_type"], LINK_TYPE_ALIASES, f"{path}.link_type", log
            )
        if "slave_restraint" in op:
            op["slave_restraint"] = normalize_enum_value(
                op["slave_restraint"], RESTRAINT_ALIASES, f"{path}.slave_restraint", log
            )
        for nk in (
            "kx_kn_mm",
            "ky_kn_mm",
            "kz_kn_mm",
            "krx_knm_rad",
            "kry_knm_rad",
            "krz_knm_rad",
            "cap_tension_kn",
            "cap_compression_kn",
            "cap_shear_kn",
            "cap_moment_knm",
        ):
            if nk in op:
                op[nk] = _parse_numeric_scalar(op[nk], f"{path}.{nk}", log)

    elif op_name == "place_support":
        if "target" in op:
            if isinstance(op["target"], list) and not op.get("target_refs"):
                op["target_refs"] = op.pop("target")
                log.append(f"{path}.target -> {path}.target_refs")
            elif isinstance(op["target"], str) and not op.get("target_ref"):
                op["target_ref"] = op.pop("target")
                log.append(f"{path}.target -> {path}.target_ref")
        _rename_key_if_missing(op, "targets", "target_refs", path, log)
        if not op.get("target_ref") and not op.get("target_refs"):
            _rename_key_if_missing(op, "node_id", "target_ref", path, log)
            _rename_key_if_missing(op, "node_ref", "target_ref", path, log)
        if "support_type" in op:
            op["support_type"] = normalize_enum_value(
                op["support_type"], SUPPORT_TYPE_ALIASES, f"{path}.support_type", log
            )
        for nk in (
            "allowable_bearing_kpa",
            "subgrade_ks_kn_m3",
            "embedment_mm",
            "pile_diameter_mm",
            "pile_length_mm",
            "uplift_capacity_kn",
            "sliding_friction_mu",
        ):
            if nk in op:
                op[nk] = _parse_numeric_scalar(op[nk], f"{path}.{nk}", log)
        if "pile_count" in op:
            op["pile_count"] = _parse_numeric_scalar(op["pile_count"], f"{path}.pile_count", log, as_int=True)
        dims = op.get("dimensions_mm")
        if isinstance(dims, list):
            op["dimensions_mm"] = _parse_numeric_list(dims, f"{path}.dimensions_mm", log)
        elif isinstance(dims, dict):
            op["dimensions_mm"] = {
                k: _parse_numeric_scalar(v, f"{path}.dimensions_mm.{k}", log)
                for k, v in dims.items()
            }

    elif op_name == "apply_load":
        if "target" in op:
            if isinstance(op["target"], list) and not op.get("target_refs"):
                op["target_refs"] = op.pop("target")
                log.append(f"{path}.target -> {path}.target_refs")
            elif isinstance(op["target"], str) and not op.get("target_id"):
                op["target_id"] = op.pop("target")
                log.append(f"{path}.target -> {path}.target_id")
        _rename_key_if_missing(op, "targets", "target_refs", path, log)
        if "target_type" in op:
            op["target_type"] = normalize_enum_value(
                op["target_type"], TARGET_TYPE_ALIASES, f"{path}.target_type", log
            )
        for lk in ("point_force_kn", "point_moment_knm", "udl_member_kn_m"):
            if lk in op:
                op[lk] = _normalize_vector3d(op[lk], f"{path}.{lk}", log)
        for nk in ("pressure_surface_kpa", "gravity_g_kn_m3"):
            if nk in op:
                op[nk] = _parse_numeric_scalar(op[nk], f"{path}.{nk}", log)

    elif op_name == "add_annotation":
        if "coords_mm" in op:
            op["coords_mm"] = _normalize_vector3d(op["coords_mm"], f"{path}.coords_mm", log)

    return op


def normalize_assembly_plan_dict(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Normalize harmless LLM formatting drift in an AssemblyPlan dict before Pydantic validation.

    Returns ``(normalized_dict, normalization_log)`` without mutating ``raw``.
    """
    if not isinstance(raw, dict):
        return raw, []

    out = copy.deepcopy(raw)
    log: list[str] = []

    ops = out.get("operations")
    if isinstance(ops, list):
        out["operations"] = [
            _normalize_operation(op, f"operations[{idx}]", log)
            for idx, op in enumerate(ops)
        ]

    return out, log
