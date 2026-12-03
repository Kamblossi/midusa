"""Generic Graph-Driven 2D (ezdxf) & 3D Scene CAD Generator for any StructuralGraph."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from engine.drafting_2d import Drafting2D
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


def _orthonormal_basis(axis: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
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
    hw, hd = w_mm / 2.0, d_mm / 2.0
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
    r = diam_mm / 2.0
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

    # Top and bottom caps via fan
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


def _bounds_of_verts(verts: list[tuple[float, float, float]]) -> dict[str, list[float]]:
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    zs = [p[2] for p in verts]
    mn = [round(min(xs), 2), round(min(ys), 2), round(min(zs), 2)]
    mx = [round(max(xs), 2), round(max(ys), 2), round(max(zs), 2)]
    sz = [round(mx[i] - mn[i], 2) for i in range(3)]
    return {"min": mn, "max": mx, "size": sz}


def _build_3d_scene(graph: StructuralGraph, calc_report: dict[str, Any]) -> dict[str, Any]:
    node_map = {n.id: n for n in graph.nodes}
    prims: list[dict[str, Any]] = []
    all_pts: list[tuple[float, float, float]] = []

    # 1. Structural Members
    for m in graph.members:
        n1 = node_map.get(m.start_node)
        n2 = node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        p1 = (n1.x_mm, n1.y_mm, n1.z_mm)
        p2 = (n2.x_mm, n2.y_mm, n2.z_mm)
        length_mm = round(math.dist(p1, p2), 1)
        if m.section_type in {"circ", "chs"}:
            fv, fn, idx, verts = _cylinder_mesh(p1, p2, m.width_mm, sides=12)
        else:
            fv, fn, idx, verts = _box_mesh(p1, p2, m.width_mm, m.depth_mm)
        all_pts.extend(verts)
        is_steel = "S275" in m.material.upper() or "S355" in m.material.upper() or "STEEL" in m.material.upper()
        cat = "roof" if is_steel else "concrete"
        if m.role == "bracing":
            cat = "rebar_links"
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Members/{m.id}_{m.role}",
                "category": cat,
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": length_mm,
                "measure_unit": "mm",
            }
        )

    # 2. Surfaces (slabs, decks, cylindrical tank vessels)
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
            min_x, max_x = min(p[0] for p in pts), max(p[0] for p in pts)
            min_y, max_y = min(p[1] for p in pts), max(p[1] for p in pts)
            w = max(300.0, max_x - min_x + 200.0)
            d = max(300.0, max_y - min_y + 200.0)
            fv, fn, idx, verts = _box_mesh((cx, cy, cz), (cx, cy, cz + max(20.0, s.thickness_mm)), w, d)
            cat = "concrete"
        all_pts.extend(verts)
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Surfaces/{s.id}_{s.role}",
                "category": cat,
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": round(s.thickness_mm, 1),
                "measure_unit": "mm",
            }
        )

    # 3. Supports / Foundations
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if not n:
            continue
        p1 = (n.x_mm, n.y_mm, n.z_mm - sup.depth_mm)
        p2 = (n.x_mm, n.y_mm, n.z_mm)
        fv, fn, idx, verts = _box_mesh(p1, p2, sup.width_mm, sup.length_mm)
        all_pts.extend(verts)
        vol_m3 = round((sup.width_mm * sup.length_mm * sup.depth_mm) * 1e-9, 4)
        prims.append(
            {
                "prim_path": f"/World/{graph.typology}/Supports/{sup.id}_{sup.foundation_type}",
                "category": "concrete",
                "vertices": fv,
                "normals": fn,
                "indices": idx,
                "bounds_mm": _bounds_of_verts(verts),
                "volume_m3_or_length_mm": vol_m3,
                "measure_unit": "m3",
            }
        )
        # 50 mm blinding layer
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


def _build_multi_view_2d(graph: StructuralGraph, calc_report: dict[str, Any]) -> Drafting2D:
    d2 = Drafting2D()
    node_map = {n.id: n for n in graph.nodes}
    xs = [n.x_mm for n in graph.nodes] or [0.0, 1000.0]
    ys = [n.y_mm for n in graph.nodes] or [0.0, 1000.0]
    zs = [n.z_mm for n in graph.nodes] or [0.0, 1000.0]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    span_x = max(1500.0, max_x - min_x)
    span_y = max(1500.0, max_y - min_y)
    span_z = max(2000.0, max_z - min_z)
    gap = max(2200.0, 0.4 * max(span_x, span_y, span_z))

    # 1. PLAN VIEW (XY) at origin
    plan_ox = -min_x
    plan_oy = -min_y
    d2.add_text_note("PLAN VIEW (XY - mm)", (0.0, span_y + 700.0), height=160.0)
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if n:
            cx, cy = n.x_mm + plan_ox, n.y_mm + plan_oy
            d2.add_rectangle(cx - sup.width_mm / 2.0, cy - sup.length_mm / 2.0, sup.width_mm, sup.length_mm, layer="CONCRETE_OUTLINE")
    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.x_mm + plan_ox, n1.y_mm + plan_oy), (n2.x_mm + plan_ox, n2.y_mm + plan_oy), layer="OUTLINE")
    for s in graph.surfaces:
        pts = [(node_map[nid].x_mm + plan_ox, node_map[nid].y_mm + plan_oy) for nid in s.node_ids if nid in node_map]
        if s.role == "tank_vessel" and pts and s.diameter_mm > 0:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            d2.add_circle(cx, cy, s.diameter_mm / 2.0, layer="HOLES")
    d2.add_linear_dim((0.0, -500.0), (0.0, 0.0), (span_x, 0.0), text_height=110.0)
    d2.add_north_arrow((span_x + 700.0, span_y - 300.0), size=320.0)

    # 2. FRONT ELEVATION (XZ) above Plan View
    elev_ox = -min_x
    elev_oy = span_y + gap
    d2.add_text_note("FRONT ELEVATION (XZ - mm)", (0.0, elev_oy + span_z + 700.0), height=160.0)
    d2.add_line((-400.0, elev_oy), (span_x + 400.0, elev_oy), layer="SOIL_GROUND")
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if n:
            cx = n.x_mm + elev_ox
            d2.add_rectangle(cx - sup.width_mm / 2.0, elev_oy - sup.depth_mm, sup.width_mm, sup.depth_mm, layer="CONCRETE_OUTLINE")
    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.x_mm + elev_ox, elev_oy + n1.z_mm), (n2.x_mm + elev_ox, elev_oy + n2.z_mm), layer="OUTLINE")
    for s in graph.surfaces:
        pts = [node_map[nid] for nid in s.node_ids if nid in node_map]
        if s.role == "tank_vessel" and pts and s.diameter_mm > 0 and s.height_mm > 0:
            cx = sum(p.x_mm for p in pts) / len(pts) + elev_ox
            cz = sum(p.z_mm for p in pts) / len(pts) + elev_oy + 150.0
            d2.add_rectangle(cx - s.diameter_mm / 2.0, cz, s.diameter_mm, s.height_mm, layer="HOLES")
        elif s.role in {"deck", "slab", "footpath"} and pts:
            sxs = [p.x_mm + elev_ox for p in pts]
            szs = [p.z_mm + elev_oy for p in pts]
            d2.add_rectangle(min(sxs), min(szs), max(500.0, max(sxs) - min(sxs)), max(50.0, s.thickness_mm), layer="CONCRETE_OUTLINE")

    # Domain-specific elevation annotations (Stream Bridge scour/freeboard, Footpath subgrade)
    topo_low = (graph.typology or "").lower()
    if "bridge" in topo_low:
        scour_mm = float(graph.metadata.get("scour_depth_mm", 1200.0) or 1200.0)
        freeboard_mm = float(graph.metadata.get("freeboard_mm", 1200.0) or 1200.0)
        bed_z = elev_oy + min(scour_mm, span_z * 0.45)
        flood_z = elev_oy + max(bed_z - elev_oy + 300.0, span_z - freeboard_mm)
        d2.add_line((-300.0, bed_z), (span_x + 300.0, bed_z), layer="SOIL_GROUND")
        d2.add_text_note(f"STREAM BED / SCOUR DEPTH {int(scour_mm)} mm", (150.0, bed_z + 70.0), height=80.0)
        d2.add_line((-200.0, flood_z), (span_x + 200.0, flood_z), layer="CENTERLINES")
        d2.add_text_note(f"HIGH FLOOD LEVEL (FREEBOARD {int(freeboard_mm)} mm)", (150.0, flood_z + 70.0), height=80.0)
    elif "footpath" in topo_low:
        ks_val = float(graph.metadata.get("subgrade_ks_kn_m3", 20000.0) or 20000.0)
        d2.add_line((-300.0, elev_oy - 150.0), (span_x + 300.0, elev_oy - 150.0), layer="SOIL_GROUND")
        d2.add_text_note(f"COMPACTED SUB-BASE 150 mm ON WINKLER SUBGRADE (ks={int(ks_val)} kN/m3)", (120.0, elev_oy - 290.0), height=80.0)

    d2.add_linear_dim((-500.0, elev_oy), (0.0, elev_oy), (0.0, elev_oy + span_z), angle=90.0, text_height=110.0)

    # 3. SIDE ELEVATION (YZ) to the right of Front Elevation
    side_ox = span_x + gap - min_y
    side_oy = elev_oy
    d2.add_text_note("SIDE ELEVATION (YZ - mm)", (span_x + gap, side_oy + span_z + 700.0), height=160.0)
    d2.add_line((span_x + gap - 400.0, side_oy), (span_x + gap + span_y + 400.0, side_oy), layer="SOIL_GROUND")
    for sup in graph.supports:
        n = node_map.get(sup.node_id)
        if n:
            cy = n.y_mm + side_ox
            d2.add_rectangle(cy - sup.length_mm / 2.0, side_oy - sup.depth_mm, sup.length_mm, sup.depth_mm, layer="CONCRETE_OUTLINE")
    for m in graph.members:
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if n1 and n2:
            d2.add_line((n1.y_mm + side_ox, side_oy + n1.z_mm), (n2.y_mm + side_ox, side_oy + n2.z_mm), layer="OUTLINE")

    # 4. SCHEDULE & KENYAN SI TITLE BLOCK (bottom-right)
    tx = span_x + gap
    ty = span_y
    d2.add_rectangle(tx, 0.0, max(3200.0, span_y), max(1600.0, span_y), layer="TITLE_BLOCK")
    d2.add_text_note("MIDUSA — EUROCODE / KENYA SI STRUCTURAL DRAWING", (tx + 120.0, max(1400.0, span_y) - 220.0), height=130.0)
    d2.add_text_note(f"PROJECT: {graph.title}", (tx + 120.0, max(1400.0, span_y) - 420.0), height=105.0)
    d2.add_text_note(f"CODES: EN 1990/1991/1992/1993/1997 · KS EN 1992-1-1:NA:2025 · KE CODE 2024", (tx + 120.0, max(1400.0, span_y) - 600.0), height=85.0)
    d2.add_text_note(
        f"STATUS: {calc_report.get('status', 'PASS')} | MAX UTIL: {calc_report.get('max_utilization', 0.0)} | UNITS: mm / kN / kPa",
        (tx + 120.0, max(1400.0, span_y) - 780.0),
        height=95.0,
    )
    d2.add_text_note(
        f"GRAPH: {len(graph.nodes)} nodes, {len(graph.members)} members, {len(graph.supports)} supports, {len(graph.surfaces)} surfaces",
        (tx + 120.0, max(1400.0, span_y) - 960.0),
        height=90.0,
    )
    d2.add_text_note(
        f"BS 8666:2020 / IFC4X3_ADD2: {graph.metadata.get('ifc_entity', 'IfcBuilding')} | Uniclass: {graph.metadata.get('uniclass_entity', 'EF_20')}",
        (tx + 120.0, max(1400.0, span_y) - 1140.0),
        height=85.0,
    )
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

    scene_3d = _build_3d_scene(g_model, calc_report)
    scene_path = out_dir / "scene_3d.json"
    scene_path.write_text(json.dumps(scene_3d), encoding="utf-8")

    d2 = _build_multi_view_2d(g_model, calc_report)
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
    }
