"""Generic Graph-Driven 2D (ezdxf) & 3D Scene CAD Generator for any StructuralGraph."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from engine.drafting_2d import Drafting2D
from engine.primitives.section_library import resolve_material_props, resolve_section
from engine.rebar_detailing import build_bbs_table
from engine.structural_graph import StructuralGraph


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    if mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (a[0] / mag, a[1] / mag, a[2] / mag)


def _orthonormal_basis(
    axis: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    w = _vec_norm(axis)
    ref = (1.0, 0.0, 0.0) if abs(w[2]) > 0.9 else (0.0, 0.0, 1.0)
    u = _vec_norm(_vec_cross(ref, w))
    v = _vec_norm(_vec_cross(w, u))
    return u, v, w


def _mesh_from_quads(verts: list[tuple[float, float, float]], quads: list[tuple[int, int, int, int]]) -> tuple[list[float], list[float], list[int]]:
    flat_verts: list[float] = []
    flat_norms: list[float] = []
    indices: list[int] = []
    v_cursor = 0
    for i0, i1, i2, i3 in quads:
        p0, p1, p2, p3 = verts[i0], verts[i1], verts[i2], verts[i3]
        n = _vec_norm(_vec_cross(_vec_sub(p1, p0), _vec_sub(p2, p0)))
        for p in (p0, p1, p2, p3):
            flat_verts.extend([round(p[0], 2), round(p[1], 2), round(p[2], 2)])
            flat_norms.extend([round(n[0], 4), round(n[1], 4), round(n[2], 4)])
        indices.extend([v_cursor, v_cursor + 1, v_cursor + 2, v_cursor, v_cursor + 2, v_cursor + 3])
        v_cursor += 4
    return flat_verts, flat_norms, indices


def _box_mesh(
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    w_mm: float,
    d_mm: float,
) -> tuple[list[float], list[float], list[int], list[tuple[float, float, float]]]:
    u, v, _ = _orthonormal_basis(_vec_sub(p2, p1))
    hw, hd = max(5.0, w_mm / 2.0), max(5.0, d_mm / 2.0)
    offsets = [
        _vec_add(_vec_scale(u, -hw), _vec_scale(v, -hd)),
        _vec_add(_vec_scale(u, hw), _vec_scale(v, -hd)),
        _vec_add(_vec_scale(u, hw), _vec_scale(v, hd)),
        _vec_add(_vec_scale(u, -hw), _vec_scale(v, hd)),
    ]
    verts = [_vec_add(p1, o) for o in offsets] + [_vec_add(p2, o) for o in offsets]
    quads = [
        (0, 3, 2, 1),  # start cap
        (4, 5, 6, 7),  # end cap
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    fv, fn, idx = _mesh_from_quads(verts, quads)
    return fv, fn, idx, verts


def _cylinder_mesh(
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    diam_mm: float,
    sides: int = 16,
) -> tuple[list[float], list[float], list[int], list[tuple[float, float, float]]]:
    u, v, _ = _orthonormal_basis(_vec_sub(p2, p1))
    r = max(4.0, diam_mm / 2.0)
    ring1: list[tuple[float, float, float]] = []
    ring2: list[tuple[float, float, float]] = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        off = _vec_add(_vec_scale(u, r * math.cos(ang)), _vec_scale(v, r * math.sin(ang)))
        ring1.append(_vec_add(p1, off))
        ring2.append(_vec_add(p2, off))

    verts = ring1 + ring2
    quads: list[tuple[int, int, int, int]] = []
    for k in range(sides):
        nxt = (k + 1) % sides
        quads.append((k, nxt, sides + nxt, sides + k))
    fv, fn, idx = _mesh_from_quads(verts, quads)

    for is_top in (False, True):
        center = p2 if is_top else p1
        n = _vec_norm(_vec_sub(p2, p1)) if is_top else _vec_norm(_vec_sub(p1, p2))
        ring = ring2 if is_top else ring1
        base_idx = len(fv) // 3
        fv.extend([round(center[0], 2), round(center[1], 2), round(center[2], 2)])
        fn.extend([round(n[0], 4), round(n[1], 4), round(n[2], 4)])
        for pt in ring:
            fv.extend([round(pt[0], 2), round(pt[1], 2), round(pt[2], 2)])
            fn.extend([round(n[0], 4), round(n[1], 4), round(n[2], 4)])
        for k in range(sides):
            nxt = (k + 1) % sides
            if is_top:
                idx.extend([base_idx, base_idx + 1 + k, base_idx + 1 + nxt])
            else:
                idx.extend([base_idx, base_idx + 1 + nxt, base_idx + 1 + k])
    return fv, fn, idx, verts


def _surface_prism_mesh(
    pts: list[tuple[float, float, float]],
    thickness_mm: float,
) -> tuple[list[float], list[float], list[int], list[tuple[float, float, float]]]:
    """Extrude an oriented polygon panel along its normal for 3D scene visualization."""
    if len(pts) < 3:
        return [], [], [], []
    p0, p1, p2 = pts[0], pts[1], pts[2]
    n = _vec_norm(_vec_cross(_vec_sub(p1, p0), _vec_sub(p2, p0)))
    t_half = max(5.0, thickness_mm) / 2.0
    bot = [_vec_add(p, _vec_scale(n, -t_half)) for p in pts]
    top = [_vec_add(p, _vec_scale(n, t_half)) for p in pts]
    verts = bot + top
    m = len(pts)
    quads: list[tuple[int, int, int, int]] = []
    if m == 4:
        quads.append((0, 3, 2, 1))
        quads.append((4, 5, 6, 7))
    elif m == 3:
        quads.append((0, 2, 1, 1))
        quads.append((3, 4, 5, 5))
    else:
        for i in range(1, m - 1):
            quads.append((0, i + 1, i, i))
            quads.append((m, m + i, m + i + 1, m + i + 1))
    for i in range(m):
        nxt = (i + 1) % m
        quads.append((i, nxt, m + nxt, m + i))
    fv, fn, idx = _mesh_from_quads(verts, quads)
    return fv, fn, idx, verts


def _bounds_of_verts(verts: list[tuple[float, float, float]]) -> dict[str, list[float]]:
    if not verts:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "size": [0.0, 0.0, 0.0]}
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    zs = [p[2] for p in verts]
    mn = [round(min(xs), 2), round(min(ys), 2), round(min(zs), 2)]
    mx = [round(max(xs), 2), round(max(ys), 2), round(max(zs), 2)]
    sz = [round(mx[i] - mn[i], 2) for i in range(3)]
    return {"min": mn, "max": mx, "size": sz}


def _resolve_member_dims(m: Any) -> tuple[float, float, float, str]:
    """Resolve section width, depth, unit mass (kg/m), and material kind using section_library."""
    spec = getattr(m, "section_ref", None) or f"{m.section_type} {int(round(m.width_mm))}x{int(round(m.depth_mm))}"
    try:
        sec = resolve_section(spec, material=m.material)
        mat_info = resolve_material_props(m.material)
        w = max(15.0, float(m.width_mm or sec.width_mm))
        d = max(15.0, float(m.depth_mm or sec.depth_mm))
        if getattr(m, "section_ref", None):
            w = float(sec.width_mm)
            d = float(sec.depth_mm)
        return w, d, float(sec.mass_kg_m), str(mat_info.get("kind", "steel"))
    except Exception:
        mat_info = resolve_material_props(m.material)
        area_mm2 = max(100.0, float(m.width_mm) * float(m.depth_mm))
        mass_kg_m = area_mm2 * 1e-6 * float(mat_info.get("density_kg_m3", 2500.0))
        return float(m.width_mm), float(m.depth_mm), round(mass_kg_m, 3), str(mat_info.get("kind", "concrete"))


def _opening_world_corners(
    pts: list[tuple[float, float, float]],
    u_mm: float,
    v_mm: float,
    w_mm: float,
    h_mm: float,
) -> list[tuple[float, float, float]]:
    """Map surface-local (u_mm, v_mm, width_mm, height_mm) opening onto 3D polygon frame."""
    if len(pts) < 3:
        return []
    p0 = pts[0]
    u_vec = _vec_sub(pts[1], p0)
    v_vec = _vec_sub(pts[-1], p0)
    lu = math.sqrt(u_vec[0] * u_vec[0] + u_vec[1] * u_vec[1] + u_vec[2] * u_vec[2])
    if lu < 50.0:
        return []
    u_dir = _vec_norm(u_vec)
    # Gram-Schmidt orthogonalize v_dir
    n_vec = _vec_norm(_vec_cross(u_dir, v_vec))
    v_dir = _vec_norm(_vec_cross(n_vec, u_dir))
    lv = abs(v_vec[0] * v_dir[0] + v_vec[1] * v_dir[1] + v_vec[2] * v_dir[2])
    if lv < 50.0 or u_mm >= lu - 20.0 or v_mm >= lv - 20.0:
        return []
    u0 = max(0.0, float(u_mm))
    v0 = max(0.0, float(v_mm))
    u1 = min(lu, u0 + float(w_mm))
    v1 = min(lv, v0 + float(h_mm))
    if (u1 - u0) < 40.0 or (v1 - v0) < 40.0:
        return []
    c0 = _vec_add(p0, _vec_add(_vec_scale(u_dir, u0), _vec_scale(v_dir, v0)))
    c1 = _vec_add(c0, _vec_scale(u_dir, u1 - u0))
    c2 = _vec_add(c1, _vec_scale(v_dir, v1 - v0))
    c3 = _vec_add(c0, _vec_scale(v_dir, v1 - v0))
    return [c0, c1, c2, c3]


def _surface_openings_map(graph: StructuralGraph) -> dict[str, list[dict[str, Any]]]:
    """Collect openings keyed by surface_id from both graph.openings and s.openings."""
    by_surf: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[tuple[str, str]] = set()
    for op in graph.openings:
        key = (op.surface_id, op.id)
        if key not in seen_ids:
            seen_ids.add(key)
            by_surf[op.surface_id].append(
                {
                    "id": op.id,
                    "u_mm": float(op.u_mm),
                    "v_mm": float(op.v_mm),
                    "width_mm": float(op.width_mm),
                    "height_mm": float(op.height_mm),
                    "label": op.label or op.id,
                }
            )
    for s in graph.surfaces:
        for idx, raw in enumerate(s.openings, start=1):
            oid = str(raw.get("id") or f"{s.id}_OP_{idx}")
            key = (s.id, oid)
            if key not in seen_ids:
                seen_ids.add(key)
                w = float(raw.get("width_mm") or raw.get("w_mm") or 0.0)
                h = float(raw.get("height_mm") or raw.get("h_mm") or 0.0)
                u = float(raw.get("u_mm") if "u_mm" in raw else float(raw.get("center_u_mm", 0.0)) - w / 2.0)
                v = float(raw.get("v_mm") if "v_mm" in raw else float(raw.get("center_v_mm", 0.0)) - h / 2.0)
                by_surf[s.id].append(
                    {"id": oid, "u_mm": u, "v_mm": v, "width_mm": w, "height_mm": h, "label": str(raw.get("label") or oid)}
                )
    return by_surf


def _compute_schedules(graph: StructuralGraph) -> dict[str, Any]:
    """Compute integrated BS 8666:2020 BBS (for RC) and Steel/Timber Cut & Mass Schedule (kg)."""
    node_map = {n.id: n for n in graph.nodes}
    bbs_inputs: list[dict[str, Any]] = []
    rc_idx = 1

    grouped_profiles: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}

    for m in graph.members:
        n1 = node_map.get(m.start_node)
        n2 = node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        length_mm = round(math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm)), 1)
        w, d, mass_kg_m, mat_kind = _resolve_member_dims(m)
        sec_label = m.section_ref or f"{m.section_type.upper()} {int(round(w))}x{int(round(d))}"

        if mat_kind == "concrete":
            bar_dia = 20 if max(w, d) >= 350 else 16
            link_dia = 8 if max(w, d) <= 350 else 10
            bars_n = 4 if max(w, d) <= 350 else 6
            cover = 35.0
            bbs_inputs.append(
                {
                    "bar_mark": f"B{rc_idx:02d}",
                    "member_mark": m.id,
                    "grade_prefix": "H",
                    "dia_mm": bar_dia,
                    "num_members": 1,
                    "bars_per_member": bars_n,
                    "shape_code": "00",
                    "bend_dims_mm": {"A": max(300.0, length_mm - 2.0 * cover)},
                    "is_link": False,
                }
            )
            num_links = max(3, int(math.ceil(length_mm / 200.0)) + 1)
            bbs_inputs.append(
                {
                    "bar_mark": f"L{rc_idx:02d}",
                    "member_mark": m.id,
                    "grade_prefix": "H",
                    "dia_mm": link_dia,
                    "spacing_mm": 200.0,
                    "num_members": 1,
                    "bars_per_member": num_links,
                    "shape_code": "51",
                    "bend_dims_mm": {"A": max(80.0, w - 2.0 * cover), "B": max(80.0, d - 2.0 * cover)},
                    "is_link": True,
                }
            )
            rc_idx += 1
        else:
            l_bucket = int(round(length_mm / 10.0) * 10)
            k = (mat_kind, m.material, sec_label, m.role, l_bucket)
            if k not in grouped_profiles:
                grouped_profiles[k] = {
                    "material_kind": mat_kind,
                    "material": m.material,
                    "section": sec_label,
                    "role": m.role,
                    "length_mm": length_mm,
                    "qty": 0,
                    "unit_mass_kg_m": round(mass_kg_m, 3),
                    "total_mass_kg": 0.0,
                }
            grouped_profiles[k]["qty"] += 1
            grouped_profiles[k]["total_mass_kg"] = round(
                grouped_profiles[k]["total_mass_kg"] + mass_kg_m * (length_mm / 1000.0),
                2,
            )

    for s in graph.surfaces:
        pts = [(node_map[nid].x_mm, node_map[nid].y_mm, node_map[nid].z_mm) for nid in s.node_ids if nid in node_map]
        if len(pts) < 3:
            continue
        # Approximate surface area via polygon cross product fan
        area_mm2 = 0.0
        for i in range(1, len(pts) - 1):
            c = _vec_cross(_vec_sub(pts[i], pts[0]), _vec_sub(pts[i + 1], pts[0]))
            area_mm2 += 0.5 * math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
        area_m2 = area_mm2 * 1e-6
        mat_info = resolve_material_props(s.material)
        mat_kind = str(mat_info.get("kind", "concrete"))
        if mat_kind == "concrete" and area_m2 > 0.1:
            span_u = max(600.0, math.dist(pts[0], pts[1]))
            span_v = max(600.0, math.dist(pts[0], pts[-1]))
            n_bars = max(3, int(math.ceil(span_v / 200.0)) + 1)
            bbs_inputs.append(
                {
                    "bar_mark": f"S{rc_idx:02d}",
                    "member_mark": s.id,
                    "grade_prefix": "H",
                    "dia_mm": 12,
                    "spacing_mm": 200.0,
                    "num_members": 1,
                    "bars_per_member": n_bars,
                    "shape_code": "00",
                    "bend_dims_mm": {"A": max(400.0, span_u - 70.0)},
                    "is_link": False,
                }
            )
            rc_idx += 1
        elif area_m2 > 0.05:
            mass_kg_m2 = (s.thickness_mm / 1000.0) * float(mat_info.get("density_kg_m3", 7850.0))
            k = (mat_kind, s.material, f"PANEL {s.thickness_mm:.1f}mm ({s.behavior})", s.role, int(round(area_m2 * 1000)))
            grouped_profiles[k] = {
                "material_kind": mat_kind,
                "material": s.material,
                "section": f"PANEL t={s.thickness_mm:.1f} mm",
                "role": s.role,
                "length_mm": round(area_m2, 2),
                "qty": 1,
                "unit_mass_kg_m": round(mass_kg_m2, 2),
                "total_mass_kg": round(area_m2 * mass_kg_m2, 2),
                "is_area_m2": True,
            }

    bbs_res = build_bbs_table(bbs_inputs) if bbs_inputs else {"rows": [], "total_steel_kg": 0.0}
    member_rows = sorted(grouped_profiles.values(), key=lambda r: (r["material_kind"], r["role"], r["section"]))
    total_structural_mass_kg = round(sum(float(r["total_mass_kg"]) for r in member_rows), 2)
    return {
        "bbs_rows": bbs_res["rows"],
        "bbs_total_steel_kg": float(bbs_res["total_steel_kg"]),
        "member_schedule_rows": member_rows,
        "member_total_mass_kg": total_structural_mass_kg,
    }


def _build_3d_scene(graph: StructuralGraph, calc_report: dict[str, Any]) -> dict[str, Any]:
    node_map = {n.id: n for n in graph.nodes}
    openings_by_surf = _surface_openings_map(graph)
    prims: list[dict[str, Any]] = []
    all_pts: list[tuple[float, float, float]] = []

    # 1. Structural Members (using resolved section_library dimensions)
    for m in graph.members:
        n1 = node_map.get(m.start_node)
        n2 = node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        p1 = (n1.x_mm, n1.y_mm, n1.z_mm)
        p2 = (n2.x_mm, n2.y_mm, n2.z_mm)
        length_mm = round(math.dist(p1, p2), 1)
        if length_mm < 1.0:
            continue
        w_mm, d_mm, _, mat_kind = _resolve_member_dims(m)
        if m.section_type in {"circ", "chs"}:
            fv, fn, idx, verts = _cylinder_mesh(p1, p2, w_mm, sides=12)
        else:
            fv, fn, idx, verts = _box_mesh(p1, p2, w_mm, d_mm)
        all_pts.extend(verts)
        if mat_kind in {"steel", "aluminium"}:
            cat = "roof" if m.role not in {"bracing", "truss_web"} else "rebar_links"
        elif mat_kind == "timber":
            cat = "timber"
        else:
            cat = "concrete"
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Members/{m.id}_{m.role}",
                "category": cat,
                "section_ref": m.section_ref or "",
                "ifc_entity": m.ifc_entity or "",
                "uniclass_code": m.uniclass_code or "",
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": length_mm,
                "measure_unit": "mm",
            }
        )

    # 2. Surfaces (slabs, walls, roofs, decks, orthotropic panels, cylindrical tanks)
    for s in graph.surfaces:
        pts = [(node_map[nid].x_mm, node_map[nid].y_mm, node_map[nid].z_mm) for nid in s.node_ids if nid in node_map]
        if not pts:
            continue
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        cz = sum(p[2] for p in pts) / len(pts)
        if s.role == "tank_vessel" and s.diameter_mm > 0 and s.height_mm > 0:
            p1 = (cx, cy, cz + 150.0)
            p2 = (cx, cy, cz + 150.0 + s.height_mm)
            fv, fn, idx, verts = _cylinder_mesh(p1, p2, s.diameter_mm, sides=24)
            cat = "rebar_dowels"
        else:
            fv, fn, idx, verts = _surface_prism_mesh(pts, max(12.0, s.thickness_mm))
            mat_kind = resolve_material_props(s.material).get("kind", "concrete")
            cat = "roof" if mat_kind in {"steel", "aluminium"} else ("timber" if mat_kind == "timber" else "concrete")
        all_pts.extend(verts)
        surf_ops = openings_by_surf.get(s.id, [])
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Surfaces/{s.id}_{s.role}",
                "category": cat,
                "ifc_entity": s.ifc_entity or "",
                "uniclass_code": s.uniclass_code or "",
                "openings": surf_ops,
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": round(s.thickness_mm, 1),
                "measure_unit": "mm",
            }
        )

    # 3. Connection Links (bearings, twist-locks, roller guides, hinges)
    for lnk in graph.links:
        na = node_map.get(lnk.node_a)
        nb = node_map.get(lnk.node_b)
        if not na or not nb:
            continue
        mx = (na.x_mm + nb.x_mm) / 2.0
        my = (na.y_mm + nb.y_mm) / 2.0
        mz = (na.z_mm + nb.z_mm) / 2.0
        dim = 160.0 if lnk.link_type in {"twist_lock", "roller_guide", "pinned_hinge"} else 320.0
        h = 90.0
        fv, fn, idx, verts = _box_mesh((mx, my, mz - h / 2.0), (mx, my, mz + h / 2.0), dim, dim)
        all_pts.extend(verts)
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Links/{lnk.id}_{lnk.link_type}",
                "category": "rebar_links",
                "ifc_entity": lnk.ifc_entity or "IfcMechanicalFastener",
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": 1.0,
                "measure_unit": "ea",
            }
        )

    # 4. Supports / Foundations (pads, strips, rafts, pile_groups, ballast_blocks, anchor_pegs)
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if not n:
            continue
        ftype = (sup.foundation_type or "pad_footing").lower()
        p1 = (n.x_mm, n.y_mm, n.z_mm - max(150.0, sup.depth_mm))
        p2 = (n.x_mm, n.y_mm, n.z_mm)
        fv, fn, idx, verts = _box_mesh(p1, p2, sup.width_mm, sup.length_mm)
        all_pts.extend(verts)
        vol_m3 = round((sup.width_mm * sup.length_mm * max(150.0, sup.depth_mm)) * 1e-9, 4)
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Supports/{sup.id}_{ftype}",
                "category": "concrete",
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": vol_m3,
                "measure_unit": "m3",
            }
        )
        # Pile cylinders for pile_group
        if ftype == "pile_group" and sup.pile_count > 0:
            p_cnt = sup.pile_count
            p_dia = max(300.0, sup.pile_diameter_mm or 450.0)
            p_len = max(3000.0, sup.pile_length_mm or 6000.0)
            nx_p = max(1, int(math.ceil(math.sqrt(p_cnt))))
            ny_p = max(1, int(math.ceil(p_cnt / nx_p)))
            sx = max(p_dia * 2.2, (sup.width_mm - p_dia * 1.5) / max(1, nx_p - 1)) if nx_p > 1 else 0.0
            sy = max(p_dia * 2.2, (sup.length_mm - p_dia * 1.5) / max(1, ny_p - 1)) if ny_p > 1 else 0.0
            placed = 0
            for ix in range(nx_p):
                for iy in range(ny_p):
                    if placed >= p_cnt:
                        break
                    px = n.x_mm + (ix - (nx_p - 1) / 2.0) * sx
                    py = n.y_mm + (iy - (ny_p - 1) / 2.0) * sy
                    pfv, pfn, pidx, pverts = _cylinder_mesh(
                        (px, py, n.z_mm - sup.depth_mm - p_len),
                        (px, py, n.z_mm - sup.depth_mm),
                        p_dia,
                        sides=12,
                    )
                    all_pts.extend(pverts)
                    prims.append(
                        {
                            "prim_path": f"/World/{graph.typology}/Supports/{sup.id}_pile_{placed + 1}",
                            "category": "concrete",
                            "vertices": pfv,
                            "normals": pfn,
                            "indices": pidx,
                            "bounds_mm": _bounds_of_verts(pverts),
                            "volume_m3_or_length_mm": round(p_len, 1),
                            "measure_unit": "mm",
                        }
                    )
                    placed += 1
        elif ftype not in {"ballast_block", "anchor_peg", "pinned", "fixed", "roller"}:
            b1 = (n.x_mm, n.y_mm, n.z_mm - sup.depth_mm - 50.0)
            b2 = (n.x_mm, n.y_mm, n.z_mm - sup.depth_mm)
            bfv, bfn, bidx, bverts = _box_mesh(b1, b2, sup.width_mm + 100.0, sup.length_mm + 100.0)
            all_pts.extend(bverts)
            prims.append(
                {
                    "prim_path": f"/World/{graph.typology}/Supports/{sup.id}_blinding",
                    "category": "blinding",
                    "vertices": bfv,
                    "normals": bfn,
                    "indices": bidx,
                    "bounds_mm": _bounds_of_verts(bverts),
                    "volume_m3_or_length_mm": round(((sup.width_mm + 100.0) * (sup.length_mm + 100.0) * 50.0) * 1e-9, 4),
                    "measure_unit": "m3",
                }
            )

    if not all_pts:
        all_pts = [(0.0, 0.0, 0.0), (1000.0, 1000.0, 1000.0)]
    b_all = _bounds_of_verts(all_pts)
    center = [round((b_all["min"][i] + b_all["max"][i]) / 2.0, 2) for i in range(3)]
    return {
        "usd_file": f"{graph.typology}_graph.json",
        "prim_count": len(prims),
        "bounds_mm": {
            "min": b_all["min"],
            "max": b_all["max"],
            "center": center,
            "size": b_all["size"],
        },
        "prims": prims,
    }


def _draw_link_symbol_2d(d2: Drafting2D, x: float, y: float, size: float, link_type: str, label: str) -> None:
    hs = size / 2.0
    lt = (link_type or "").lower()
    if "roller" in lt:
        d2.add_circle(x, y, hs * 0.6, layer="CALLOUTS")
        d2.add_line((x - hs, y - hs * 0.75), (x + hs, y - hs * 0.75), layer="CALLOUTS")
    elif "bearing" in lt or "elastomeric" in lt:
        d2.add_rectangle(x - hs, y - hs * 0.45, size, size * 0.45, layer="CALLOUTS")
        d2.add_line((x - hs, y), (x + hs, y), layer="CENTERLINES")
    elif "twist" in lt:
        pts = [(x, y + hs), (x + hs * 0.7, y), (x, y - hs), (x - hs * 0.7, y), (x, y + hs)]
        for i in range(4):
            d2.add_line(pts[i], pts[i + 1], layer="CALLOUTS")
    else:
        d2.add_circle(x, y, hs * 0.45, layer="CALLOUTS")
    d2.add_text_note(label, (x + hs * 0.9, y + hs * 0.3), height=max(45.0, size * 0.4), layer="TEXT_NOTES")


def _draw_opening_void_2d(d2: Drafting2D, corners_2d: list[tuple[float, float]], label: str, text_h: float) -> None:
    if len(corners_2d) < 4:
        return
    xs = [c[0] for c in corners_2d]
    ys = [c[1] for c in corners_2d]
    # Skip if projected nearly edge-on (< 50 mm in either direction)
    if max(xs) - min(xs) < 40.0 or max(ys) - min(ys) < 40.0:
        return
    for i in range(4):
        d2.add_line(corners_2d[i], corners_2d[(i + 1) % 4], layer="CONCRETE_HIDDEN")
    # Diagonal X void marker
    d2.add_line(corners_2d[0], corners_2d[2], layer="CONCRETE_HIDDEN")
    d2.add_line(corners_2d[1], corners_2d[3], layer="CONCRETE_HIDDEN")
    cx = sum(xs) / 4.0
    cy = sum(ys) / 4.0
    d2.add_text_note(f"VOID: {label}", (cx - text_h * 2.0, cy), height=text_h * 0.85, layer="TEXT_NOTES")


def _build_multi_view_2d(graph: StructuralGraph, calc_report: dict[str, Any], schedules: dict[str, Any]) -> Drafting2D:
    d2 = Drafting2D()
    node_map = {n.id: n for n in graph.nodes}
    openings_by_surf = _surface_openings_map(graph)

    xs = [n.x_mm for n in graph.nodes] or [0.0, 1000.0]
    ys = [n.y_mm for n in graph.nodes] or [0.0, 1000.0]
    zs = [n.z_mm for n in graph.nodes] or [0.0, 1000.0]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    span_x = max(1500.0, max_x - min_x)
    span_y = max(1500.0, max_y - min_y)
    span_z = max(2000.0, max_z - min_z)
    max_dim = max(span_x, span_y, span_z)
    txt_h = max(65.0, min(180.0, max_dim * 0.016))
    sym_sz = max(140.0, min(360.0, max_dim * 0.03))
    row_h = max(140.0, txt_h * 1.6)
    sch_txt_h = max(48.0, txt_h * 0.62)
    sch_scale = max(1.0, sch_txt_h / 32.0)
    mem_scale = max(1.0, sch_txt_h / 50.0)
    col_gap = max(2400.0, 0.30 * max_dim, txt_h * 18.0)
    band_gap = max(2200.0, 0.25 * max_dim, txt_h * 14.0)

    def _title_w(label: str) -> float:
        return len(label) * txt_h * 1.4 * 0.65

    # Account for perimeter support overhangs in X/Y so Plan/Side/Section never collide across margins
    max_sup_half_x = max([0.0] + [float(s.width_mm or 0.0) / 2.0 for s in graph.supports])
    max_sup_half_y = max([0.0] + [float(s.length_mm or 0.0) / 2.0 for s in graph.supports])

    # Compute exact Row 2 (Plan + Schedules + Title Block) dimensions first to guarantee zero overlaps
    north_pad = max(1100.0, txt_h * 8.0) + max_sup_half_x
    sched_x = max(span_x + north_pad + col_gap * 0.6, span_x + max_sup_half_x + col_gap)

    bbs_rows = schedules["bbs_rows"][:12]
    bbs_h = ((len(bbs_rows) + 2) * row_h + sch_txt_h * 3.5) if bbs_rows else 0.0
    bbs_w = (2020.0 * sch_scale) if bbs_rows else 0.0

    mem_cols = [
        ("Section / Profile", 950.0 * mem_scale),
        ("Material", 520.0 * mem_scale),
        ("Role", 520.0 * mem_scale),
        ("Qty", 260.0 * mem_scale),
        ("Length/Area", 520.0 * mem_scale),
        ("Mass (kg)", 480.0 * mem_scale),
    ]
    mem_rows = schedules["member_schedule_rows"][:12]
    tot_mem_w = sum(w for _, w in mem_cols)
    mem_h = ((len(mem_rows) + 2) * row_h + sch_txt_h * 3.5) if mem_rows else 0.0

    tb_w = max(3600.0, tot_mem_w if mem_rows else 0.0, bbs_w, txt_h * 56.0)
    tb_h = max(1700.0, txt_h * 16.0)
    sched_gap = row_h * 2.2
    right_stack_h = (
        (bbs_h + (sched_gap if (bbs_h and mem_h) else 0.0))
        + mem_h
        + (sched_gap if (bbs_h or mem_h) else 0.0)
        + tb_h
    )
    row2_top_y = max(span_y + max_sup_half_y + txt_h * 7.0, right_stack_h + sch_txt_h * 2.5)

    # Compute max downward foundation extent so Row 1 never collides into Row 2
    max_fnd_drop = 180.0
    for sup in graph.supports:
        ftype = (sup.foundation_type or "pad_footing").lower()
        d_cap = max(180.0, sup.depth_mm)
        p_drop = 0.0
        if ftype == "pile_group" and sup.pile_count > 0:
            p_drop = min(max(1200.0, sup.pile_length_mm or 3000.0), max(2500.0, span_z * 0.5))
        max_fnd_drop = max(max_fnd_drop, d_cap + p_drop)

    unanchored_notes_preview = [
        ann for ann in graph.annotations
        if not (ann.coords_mm and len(ann.coords_mm) >= 3)
        and not any(ref in node_map for ref in (ann.anchor_refs or []))
    ]
    notes_drop = max(0.0, min(12, len(unanchored_notes_preview)) * txt_h * 1.5 - span_z)
    ground_y = row2_top_y + band_gap + max(max_fnd_drop, notes_drop)

    # 1. PLAN VIEW (XY) at origin
    plan_ox = -min_x
    plan_oy = -min_y
    d2.add_text_note("PLAN VIEW (XY - mm)", (0.0, span_y + max_sup_half_y + txt_h * 4.0), height=txt_h * 1.4)
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if not n:
            continue
        cx, cy = n.x_mm + plan_ox, n.y_mm + plan_oy
        ftype = (sup.foundation_type or "pad_footing").lower()
        d2.add_rectangle(cx - sup.width_mm / 2.0, cy - sup.length_mm / 2.0, sup.width_mm, sup.length_mm, layer="CONCRETE_OUTLINE")
        if ftype == "pile_group" and sup.pile_count > 0:
            nx_p = max(1, int(math.ceil(math.sqrt(sup.pile_count))))
            ny_p = max(1, int(math.ceil(sup.pile_count / nx_p)))
            p_r = max(150.0, (sup.pile_diameter_mm or 450.0) / 2.0)
            sx = max(p_r * 4.4, (sup.width_mm - p_r * 3.0) / max(1, nx_p - 1)) if nx_p > 1 else 0.0
            sy = max(p_r * 4.4, (sup.length_mm - p_r * 3.0) / max(1, ny_p - 1)) if ny_p > 1 else 0.0
            placed = 0
            for ix in range(nx_p):
                for iy in range(ny_p):
                    if placed >= sup.pile_count:
                        break
                    px = cx + (ix - (nx_p - 1) / 2.0) * sx
                    py = cy + (iy - (ny_p - 1) / 2.0) * sy
                    d2.add_circle(px, py, p_r, layer="CONCRETE_HIDDEN")
                    placed += 1
        elif ftype == "ballast_block":
            d2.add_line((cx - sup.width_mm / 2.0, cy - sup.length_mm / 2.0), (cx + sup.width_mm / 2.0, cy + sup.length_mm / 2.0), layer="CONCRETE_HIDDEN")
            d2.add_line((cx - sup.width_mm / 2.0, cy + sup.length_mm / 2.0), (cx + sup.width_mm / 2.0, cy - sup.length_mm / 2.0), layer="CONCRETE_HIDDEN")

    for s in graph.surfaces:
        pts3 = [(node_map[nid].x_mm, node_map[nid].y_mm, node_map[nid].z_mm) for nid in s.node_ids if nid in node_map]
        if len(pts3) < 3:
            continue
        if s.role == "tank_vessel" and s.diameter_mm > 0:
            cx = sum(p[0] for p in pts3) / len(pts3) + plan_ox
            cy = sum(p[1] for p in pts3) / len(pts3) + plan_oy
            d2.add_circle(cx, cy, s.diameter_mm / 2.0, layer="CONCRETE_OUTLINE")
        else:
            for i in range(len(pts3)):
                p_a = pts3[i]
                p_b = pts3[(i + 1) % len(pts3)]
                d2.add_line((p_a[0] + plan_ox, p_a[1] + plan_oy), (p_b[0] + plan_ox, p_b[1] + plan_oy), layer="GRIDLINES")
            for op in openings_by_surf.get(s.id, []):
                oc3 = _opening_world_corners(pts3, op["u_mm"], op["v_mm"], op["width_mm"], op["height_mm"])
                _draw_opening_void_2d(d2, [(c[0] + plan_ox, c[1] + plan_oy) for c in oc3], op["label"], txt_h)

    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.x_mm + plan_ox, n1.y_mm + plan_oy), (n2.x_mm + plan_ox, n2.y_mm + plan_oy), layer="OUTLINE")

    for lnk in graph.links:
        na, nb = node_map.get(lnk.node_a), node_map.get(lnk.node_b)
        if na and nb:
            _draw_link_symbol_2d(d2, (na.x_mm + nb.x_mm) / 2.0 + plan_ox, (na.y_mm + nb.y_mm) / 2.0 + plan_oy, sym_sz, lnk.link_type, lnk.link_type.upper())

    d2.add_section_callout((-300.0, span_y / 2.0), (span_x + 300.0, span_y / 2.0), label="A", text_height=txt_h * 1.1)
    d2.add_linear_dim((0.0, -max(450.0, span_y * 0.14)), (0.0, 0.0), (span_x, 0.0), text_height=txt_h)
    d2.add_linear_dim((-max(450.0, span_x * 0.14), 0.0), (0.0, 0.0), (0.0, span_y), angle=90.0, text_height=txt_h)
    d2.add_north_arrow((span_x + max(650.0, txt_h * 4.5), span_y - txt_h * 3.0), size=max(260.0, txt_h * 2.5))

    # 2. FRONT ELEVATION (XZ) above Plan View
    elev_ox = -min_x
    elev_oy = ground_y - min_z
    d2.add_text_note("FRONT ELEVATION (XZ - mm)", (0.0, elev_oy + max_z + txt_h * 4.0), height=txt_h * 1.4)
    d2.add_line((-500.0, ground_y), (span_x + 500.0, ground_y), layer="SOIL_GROUND")

    # Generic level datum lines from graph.levels
    for lvl in graph.levels:
        ly = elev_oy + float(lvl.elevation_mm)
        d2.add_line((-350.0, ly), (span_x + 350.0, ly), layer="CENTERLINES")
        lbl = f"{lvl.label or lvl.id} ({lvl.elevation_mm / 1000.0:+.2f}m)"
        d2.add_text_note(lbl, (-340.0, ly + txt_h * 0.35), height=txt_h * 0.8)

    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if not n:
            continue
        cx = n.x_mm + elev_ox
        cz = elev_oy + n.z_mm
        ftype = (sup.foundation_type or "pad_footing").lower()
        d_cap = max(180.0, sup.depth_mm)
        d2.add_rectangle(cx - sup.width_mm / 2.0, cz - d_cap, sup.width_mm, d_cap, layer="CONCRETE_OUTLINE")
        if ftype == "pile_group" and sup.pile_count > 0:
            p_len = min(max(1200.0, sup.pile_length_mm or 3000.0), max(2500.0, span_z * 0.5))
            p_dia = max(250.0, sup.pile_diameter_mm or 400.0)
            for px in (cx - sup.width_mm * 0.3, cx + sup.width_mm * 0.3):
                d2.add_rectangle(px - p_dia / 2.0, cz - d_cap - p_len, p_dia, p_len, layer="CONCRETE_HIDDEN")

    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.x_mm + elev_ox, elev_oy + n1.z_mm), (n2.x_mm + elev_ox, elev_oy + n2.z_mm), layer="OUTLINE")

    for s in graph.surfaces:
        pts3 = [(node_map[nid].x_mm, node_map[nid].y_mm, node_map[nid].z_mm) for nid in s.node_ids if nid in node_map]
        if not pts3:
            continue
        if s.role == "tank_vessel" and s.diameter_mm > 0 and s.height_mm > 0:
            cx = sum(p[0] for p in pts3) / len(pts3) + elev_ox
            cz = sum(p[2] for p in pts3) / len(pts3) + elev_oy + 150.0
            d2.add_rectangle(cx - s.diameter_mm / 2.0, cz, s.diameter_mm, s.height_mm, layer="CONCRETE_OUTLINE")
        else:
            sxs = [p[0] + elev_ox for p in pts3]
            szs = [p[2] + elev_oy for p in pts3]
            if max(szs) - min(szs) < 60.0 and max(sxs) - min(sxs) > 100.0:
                d2.add_rectangle(min(sxs), min(szs), max(sxs) - min(sxs), max(40.0, s.thickness_mm), layer="CONCRETE_OUTLINE")
            elif len(pts3) >= 3:
                for i in range(len(pts3)):
                    pa, pb = pts3[i], pts3[(i + 1) % len(pts3)]
                    d2.add_line((pa[0] + elev_ox, pa[2] + elev_oy), (pb[0] + elev_ox, pb[2] + elev_oy), layer="GRIDLINES")
            for op in openings_by_surf.get(s.id, []):
                oc3 = _opening_world_corners(pts3, op["u_mm"], op["v_mm"], op["width_mm"], op["height_mm"])
                _draw_opening_void_2d(d2, [(c[0] + elev_ox, c[2] + elev_oy) for c in oc3], op["label"], txt_h)

    for lnk in graph.links:
        na, nb = node_map.get(lnk.node_a), node_map.get(lnk.node_b)
        if na and nb:
            _draw_link_symbol_2d(d2, (na.x_mm + nb.x_mm) / 2.0 + elev_ox, (na.z_mm + nb.z_mm) / 2.0 + elev_oy, sym_sz, lnk.link_type, lnk.id)

    # Generic structural/site annotations from graph.annotations (scour, flood, porosity, fire, strata, etc.)
    unanchored_notes: list[str] = []
    for idx_ann, ann in enumerate(graph.annotations):
        val_txt = f": {ann.value} {ann.unit}".strip() if ann.value is not None else ""
        ref_txt = f" [{ann.code_ref}]" if ann.code_ref else ""
        full_txt = f"{ann.label}{val_txt}{ref_txt}".strip()
        placed_xy: tuple[float, float] | None = None
        if ann.coords_mm and len(ann.coords_mm) >= 3:
            placed_xy = (float(ann.coords_mm[0]) + elev_ox, float(ann.coords_mm[2]) + elev_oy)
        elif ann.anchor_refs:
            for ref in ann.anchor_refs:
                if ref in node_map:
                    nd = node_map[ref]
                    placed_xy = (nd.x_mm + elev_ox, nd.z_mm + elev_oy)
                    break
        if placed_xy is not None:
            px, py = placed_xy
            d2.add_line((px - 220.0, py), (px + 220.0, py), layer="CALLOUTS")
            d2.add_text_note(full_txt[:80], (px + 240.0, py + txt_h * 0.25), height=txt_h * 0.85, layer="TEXT_NOTES")
        else:
            unanchored_notes.append(f"{idx_ann + 1}. {full_txt}")

    d2.add_linear_dim((-max(500.0, span_x * 0.14), ground_y), (0.0, ground_y), (0.0, elev_oy + max_z), angle=90.0, text_height=txt_h)

    # 3. SIDE ELEVATION (YZ) cleanly to the right of Front Elevation
    front_right = max(span_x + max(900.0, txt_h * 8.0, max_sup_half_x), _title_w("FRONT ELEVATION (XZ - mm)"))
    side_base_x = front_right + col_gap + max_sup_half_y
    side_ox = side_base_x - min_y
    side_oy = elev_oy
    d2.add_text_note("SIDE ELEVATION (YZ - mm)", (side_base_x, elev_oy + max_z + txt_h * 4.0), height=txt_h * 1.4)
    d2.add_line((side_base_x - 400.0, ground_y), (side_base_x + span_y + 400.0, ground_y), layer="SOIL_GROUND")
    for lvl in graph.levels:
        ly = side_oy + float(lvl.elevation_mm)
        d2.add_line((side_base_x - 250.0, ly), (side_base_x + span_y + 250.0, ly), layer="CENTERLINES")
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if n:
            cy = n.y_mm + side_ox
            cz = side_oy + n.z_mm
            d_cap = max(180.0, sup.depth_mm)
            d2.add_rectangle(cy - sup.length_mm / 2.0, cz - d_cap, sup.length_mm, d_cap, layer="CONCRETE_OUTLINE")
    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.y_mm + side_ox, side_oy + n1.z_mm), (n2.y_mm + side_ox, side_oy + n2.z_mm), layer="OUTLINE")
    for s in graph.surfaces:
        pts3 = [(node_map[nid].x_mm, node_map[nid].y_mm, node_map[nid].z_mm) for nid in s.node_ids if nid in node_map]
        if len(pts3) >= 3:
            sys_y = [p[1] + side_ox for p in pts3]
            szs_y = [p[2] + side_oy for p in pts3]
            if max(szs_y) - min(szs_y) < 60.0 and max(sys_y) - min(sys_y) > 100.0:
                d2.add_rectangle(min(sys_y), min(szs_y), max(sys_y) - min(sys_y), max(40.0, s.thickness_mm), layer="CONCRETE_OUTLINE")
            else:
                for i in range(len(pts3)):
                    pa, pb = pts3[i], pts3[(i + 1) % len(pts3)]
                    d2.add_line((pa[1] + side_ox, pa[2] + side_oy), (pb[1] + side_ox, pb[2] + side_oy), layer="GRIDLINES")
        for op in openings_by_surf.get(s.id, []):
            oc3 = _opening_world_corners(pts3, op["u_mm"], op["v_mm"], op["width_mm"], op["height_mm"])
            _draw_opening_void_2d(d2, [(c[1] + side_ox, c[2] + side_oy) for c in oc3], op["label"], txt_h)

    # 4. SECTION CUT A-A cleanly to the right of Side Elevation
    side_right = side_base_x + max(span_y + max_sup_half_y + max(600.0, txt_h * 5.0), _title_w("SIDE ELEVATION (YZ - mm)"))
    sec_base_x = side_right + col_gap + max_sup_half_x
    sec_ox = sec_base_x - min_x
    sec_oy = elev_oy
    mid_y = (min_y + max_y) / 2.0
    tol_y = max(750.0, span_y * 0.25)
    d2.add_text_note("SECTION A-A (mm)", (sec_base_x, elev_oy + max_z + txt_h * 4.0), height=txt_h * 1.4)
    d2.add_line((sec_base_x - 300.0, ground_y), (sec_base_x + span_x + 300.0, ground_y), layer="SOIL_GROUND")
    for lvl in graph.levels:
        d2.add_line((sec_base_x - 200.0, sec_oy + float(lvl.elevation_mm)), (sec_base_x + span_x + 200.0, sec_oy + float(lvl.elevation_mm)), layer="CENTERLINES")
    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        if abs((n1.y_mm + n2.y_mm) / 2.0 - mid_y) <= tol_y:
            d2.add_line((n1.x_mm + sec_ox, sec_oy + n1.z_mm), (n2.x_mm + sec_ox, sec_oy + n2.z_mm), layer="OUTLINE")
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if n and abs(n.y_mm - mid_y) <= tol_y:
            d2.add_rectangle(n.x_mm + sec_ox - sup.width_mm / 2.0, sec_oy + n.z_mm - max(180.0, sup.depth_mm), sup.width_mm, max(180.0, sup.depth_mm), layer="CONCRETE_OUTLINE")

    # 4b. GENERAL / DESIGN NOTES cleanly to the right of Section A-A
    if unanchored_notes:
        sec_right = sec_base_x + max(span_x + max_sup_half_x + max(600.0, txt_h * 5.0), _title_w("SECTION A-A (mm)"))
        notes_x = sec_right + col_gap
        d2.add_text_note("DESIGN & SITE NOTES", (notes_x, elev_oy + max_z + txt_h * 4.0), height=txt_h * 1.4)
        ny_cursor = elev_oy + max_z + txt_h * 1.5
        for note in unanchored_notes[:12]:
            d2.add_text_note(note[:90], (notes_x, ny_cursor), height=txt_h * 0.85, layer="TEXT_NOTES")
            ny_cursor -= txt_h * 1.5

    # 5. SCHEDULES (BS 8666:2020 BBS & Steel/Timber Mass Schedule) + TITLE BLOCK stacked cleanly in Row 2 right column
    sched_y_cursor = right_stack_h

    if bbs_rows:
        d2.add_bbs_table(
            (sched_x, sched_y_cursor),
            bbs_rows,
            title="BS 8666:2020 BAR BENDING SCHEDULE (mm / kg)",
            row_height=row_h,
            text_height=sch_txt_h,
        )
        sched_y_cursor -= (len(bbs_rows) + 2) * row_h + sched_gap

    if mem_rows:
        n_rows = len(mem_rows) + 2
        d2.add_text_note("STRUCTURAL MEMBER & PANEL MASS SCHEDULE (SI)", (sched_x, sched_y_cursor + sch_txt_h * 1.3), height=sch_txt_h * 1.2)
        for r_i in range(n_rows + 1):
            yr = sched_y_cursor - r_i * row_h
            d2.add_line((sched_x, yr), (sched_x + tot_mem_w, yr), layer="SCHEDULE_GRID")
        cx = sched_x
        for hdr, cw in mem_cols:
            d2.add_line((cx, sched_y_cursor), (cx, sched_y_cursor - n_rows * row_h), layer="SCHEDULE_GRID")
            d2.add_text_note(hdr, (cx + 25.0 * mem_scale, sched_y_cursor - row_h * 0.68), height=sch_txt_h)
            cx += cw
        d2.add_line((sched_x + tot_mem_w, sched_y_cursor), (sched_x + tot_mem_w, sched_y_cursor - n_rows * row_h), layer="SCHEDULE_GRID")
        for r_idx, row in enumerate(mem_rows, start=1):
            yr = sched_y_cursor - r_idx * row_h - row_h * 0.68
            dim_txt = f"{row['length_mm']:.2f} m2" if row.get("is_area_m2") else f"{int(round(row['length_mm']))} mm"
            vals = [str(row["section"])[:24], str(row["material"])[:12], str(row["role"])[:14], str(row["qty"]), dim_txt, f"{row['total_mass_kg']:.2f}"]
            cx = sched_x
            for val, (_, cw) in zip(vals, mem_cols):
                d2.add_text_note(val, (cx + 25.0 * mem_scale, yr), height=sch_txt_h)
                cx += cw
        yr_tot = sched_y_cursor - (len(mem_rows) + 1) * row_h - row_h * 0.68
        d2.add_text_note("TOTAL SCHEDULED MASS", (sched_x + 25.0 * mem_scale, yr_tot), height=sch_txt_h)
        d2.add_text_note(f"{schedules['member_total_mass_kg']:.2f} kg", (sched_x + tot_mem_w - 455.0 * mem_scale, yr_tot), height=sch_txt_h)
        sched_y_cursor -= n_rows * row_h + sched_gap

    # Generic SI Title Block sits cleanly at bottom of Schedules stack
    tx = sched_x
    tb_top = max(tb_h, sched_y_cursor)
    d2.add_rectangle(tx, tb_top - tb_h, tb_w, tb_h, layer="TITLE_BLOCK")
    step_y = tb_h / 7.5
    d2.add_text_note("MIDUSA - EUROCODE / KENYA SI STRUCTURAL DRAWING", (tx + 120.0, tb_top - step_y * 1.0), height=max(90.0, txt_h * 1.05))
    d2.add_text_note(f"PROJECT: {graph.title[:58]}", (tx + 120.0, tb_top - step_y * 2.1), height=max(80.0, txt_h * 0.9))
    d2.add_text_note("CODES: EN 1990-1998 | KS EN 1992-1-1:2004/NA:2025 | KE CODE 2024 | BS 8666:2020", (tx + 120.0, tb_top - step_y * 3.1), height=max(68.0, txt_h * 0.72))
    d2.add_text_note(
        f"STATUS: {calc_report.get('status', 'PASS')} | MAX UTIL: {calc_report.get('max_utilization', 0.0)} | UNITS: mm / kN / kPa",
        (tx + 120.0, tb_top - step_y * 4.1),
        height=max(75.0, txt_h * 0.8),
    )
    d2.add_text_note(
        f"ELEMENTS: {len(graph.nodes)} nodes, {len(graph.members)} members, {len(graph.surfaces)} surfaces, {len(graph.links)} links, {len(graph.supports)} supports",
        (tx + 120.0, tb_top - step_y * 5.1),
        height=max(68.0, txt_h * 0.75),
    )
    ifc_fac = graph.ifc_facility_type or graph.metadata.get("ifc_facility_type") or "IfcBuilding"
    uc_ent = graph.metadata.get("uniclass_entity") or "EF_20"
    d2.add_text_note(f"IFC4X3_ADD2: {ifc_fac} | Uniclass 2015: {uc_ent}", (tx + 120.0, tb_top - step_y * 6.1), height=max(68.0, txt_h * 0.75))
    return d2


def generate_cad_from_graph(
    graph: StructuralGraph | dict[str, Any],
    calc_report: dict[str, Any],
    output_dir: Path | str,
) -> dict[str, Any]:
    """Generate 3D scene JSON and multi-view 2D DXF/PNG (plus DWG if ODA available) from any StructuralGraph."""
    g_model = graph if isinstance(graph, StructuralGraph) else StructuralGraph.model_validate(graph)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schedules = _compute_schedules(g_model)
    scene_3d = _build_3d_scene(g_model, calc_report)
    scene_path = out_dir / "scene_3d.json"
    scene_path.write_text(json.dumps(scene_3d), encoding="utf-8")

    d2 = _build_multi_view_2d(g_model, calc_report, schedules)
    dxf_path = out_dir / f"{g_model.typology}.dxf"
    png_path = out_dir / f"{g_model.typology}_2d.png"
    d2.export_dxf_and_png(dxf_path, png_path, dpi=180)

    dwg_path: Path | None = None
    try:
        dwg_res = d2.export_dwg(out_dir / f"{g_model.typology}.dwg")
        if dwg_res.get("dwg_path"):
            dwg_path = Path(dwg_res["dwg_path"])
    except Exception:
        dwg_path = None

    return {
        "scene_3d": scene_3d,
        "scene_3d_path": str(scene_path),
        "dxf_path": str(dxf_path),
        "png_2d_path": str(png_path),
        "dwg_path": str(dwg_path) if dwg_path else None,
        "bbs_summary": {"rows": schedules["bbs_rows"], "total_steel_kg": schedules["bbs_total_steel_kg"]},
        "material_schedule": {
            "rows": schedules["member_schedule_rows"],
            "total_mass_kg": schedules["member_total_mass_kg"],
        },
    }
