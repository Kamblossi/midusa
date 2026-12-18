"""Translation Layer: Tier 2 Analytical Surfaces & Winkler Beds -> Tier 1 ShellMITC4 & zeroLength Meshes."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field


class ShellQuadElement(BaseModel):
    tag: int
    surface_id: str
    node_ids: list[str]  # 4 counter-clockwise nodes
    thickness_mm: float
    material: str


class WinklerSpringElement(BaseModel):
    tag: int
    surface_id: str
    top_node_id: str
    ground_node_id: str
    tributary_area_mm2: float
    kz_n_mm: float


class MeshedSurfaceBundle(BaseModel):
    extra_nodes: list[dict[str, Any]] = Field(default_factory=list)
    shell_elements: list[ShellQuadElement] = Field(default_factory=list)
    winkler_springs: list[WinklerSpringElement] = Field(default_factory=list)
    nodal_loads_n: dict[str, list[float]] = Field(default_factory=dict)
    omitted_opening_quads: int = 0


def _vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vcross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vnorm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(_vdot(a, a))
    if mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (a[0] / mag, a[1] / mag, a[2] / mag)


def _quad_area_3d(pts: list[tuple[float, float, float]]) -> float:
    if len(pts) != 4:
        return 0.0
    c1 = _vcross(_vsub(pts[1], pts[0]), _vsub(pts[2], pts[0]))
    c2 = _vcross(_vsub(pts[2], pts[0]), _vsub(pts[3], pts[0]))
    return 0.5 * (math.sqrt(_vdot(c1, c1)) + math.sqrt(_vdot(c2, c2)))


def _ensure_ccw_quad(
    pts_mm: list[tuple[float, float, float]],
    nids: list[str],
    panel_normal: tuple[float, float, float] | None = None,
) -> list[str]:
    """Verify consistent quad winding relative to panel_normal (or +Z for horizontal)."""
    if len(pts_mm) != 4:
        return nids
    cross = _vcross(_vsub(pts_mm[1], pts_mm[0]), _vsub(pts_mm[2], pts_mm[0]))
    ref = panel_normal or (0.0, 0.0, 1.0)
    if _vdot(cross, ref) < 0:
        return [nids[0], nids[3], nids[2], nids[1]]
    return nids


def _order_planar_corners(norm_corners: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Order 4 planar corners into (p00, p10, p11, p01) in any 3D plane (XY, XZ, YZ, sloped)."""
    pts = [(float(c["x_mm"]), float(c["y_mm"]), float(c["z_mm"])) for c in norm_corners]
    dz = max(p[2] for p in pts) - min(p[2] for p in pts)
    dy = max(p[1] for p in pts) - min(p[1] for p in pts)
    dx = max(p[0] for p in pts) - min(p[0] for p in pts)

    # Nearly horizontal XY slab: preserve deterministic (y, x) ordering
    if dz < 10.0 and dx > 10.0 and dy > 10.0:
        ordered = sorted(norm_corners, key=lambda n: (float(n["y_mm"]), float(n["x_mm"])))
        bot = sorted(ordered[:2], key=lambda n: float(n["x_mm"]))
        top = sorted(ordered[2:4], key=lambda n: float(n["x_mm"]))
        return bot[0], bot[1], top[1], top[0]

    # General 3D planar quad (vertical wall, sloped roof): sort around centroid in local plane
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    cz = sum(p[2] for p in pts) / 4.0
    center = (cx, cy, cz)

    # Compute robust normal from edges
    e1 = _vsub(pts[1], pts[0])
    e2 = _vsub(pts[2], pts[0])
    normal = _vnorm(_vcross(e1, e2))
    if math.sqrt(_vdot(normal, normal)) < 1e-6:
        return norm_corners[0], norm_corners[1], norm_corners[2], norm_corners[3]

    # Local basis (u_ax, v_ax) in the panel plane (prefer horizontal u_ax when wall/sloped)
    up = (0.0, 0.0, 1.0)
    if abs(_vdot(normal, up)) > 0.95:
        u_ax = (1.0, 0.0, 0.0)
    else:
        u_ax = _vnorm(_vcross(up, normal))
    v_ax = _vnorm(_vcross(normal, u_ax))

    def _uv(pt: tuple[float, float, float]) -> tuple[float, float]:
        d = _vsub(pt, center)
        return (_vdot(d, u_ax), _vdot(d, v_ax))

    uvs = [_uv(p) for p in pts]
    paired = list(zip(norm_corners, uvs))
    # Sort by angle around centroid so cyclic order is non-self-intersecting
    paired.sort(key=lambda item: math.atan2(item[1][1], item[1][0]))
    # Rotate so minimum (v, u) is p00 (bottom-left in local plane)
    min_idx = min(range(4), key=lambda i: (round(paired[i][1][1], 3), round(paired[i][1][0], 3)))
    cyc = [paired[(min_idx + k) % 4][0] for k in range(4)]
    return cyc[0], cyc[1], cyc[2], cyc[3]


def _normalize_openings(openings: list[dict[str, Any]] | None) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for op in openings or []:
        if not isinstance(op, dict):
            continue
        w = float(op.get("width_mm") or op.get("w_mm") or 0.0)
        h = float(op.get("height_mm") or op.get("h_mm") or 0.0)
        if w <= 0.0 or h <= 0.0:
            continue
        if "center_u_mm" in op and "u_mm" not in op:
            u0 = float(op["center_u_mm"]) - w / 2.0
        else:
            u0 = float(op.get("u_mm") or 0.0)
        if "center_v_mm" in op and "v_mm" not in op:
            v0 = float(op["center_v_mm"]) - h / 2.0
        else:
            v0 = float(op.get("v_mm") or 0.0)
        out.append((u0, v0, u0 + w, v0 + h))
    return out


def mesh_surface_to_quads(
    surface_id: str,
    corner_nodes: list[dict[str, Any] | tuple[float, float, float]],
    thickness_mm: float,
    material: str,
    nx: int = 4,
    ny: int = 4,
    *,
    pressure_kpa: float = 0.0,
    subgrade_ks_kn_m3: float = 0.0,
    start_ele_tag: int = 1,
    openings: list[dict[str, Any]] | None = None,
) -> MeshedSurfaceBundle:
    """Mesh a 4-corner planar surface (any 3D plane) into ShellMITC4 quads + optional Winkler springs, omitting opening cutouts."""
    if len(corner_nodes) < 4:
        return MeshedSurfaceBundle()

    norm_corners: list[dict[str, Any]] = []
    for idx, c in enumerate(corner_nodes[:4]):
        if isinstance(c, dict):
            norm_corners.append(c)
        else:
            norm_corners.append({"id": f"{surface_id}_C{idx}", "x_mm": float(c[0]), "y_mm": float(c[1]), "z_mm": float(c[2])})

    p00, p10, p11, p01 = _order_planar_corners(norm_corners)
    p00_xyz = (float(p00["x_mm"]), float(p00["y_mm"]), float(p00["z_mm"]))
    p10_xyz = (float(p10["x_mm"]), float(p10["y_mm"]), float(p10["z_mm"]))
    p01_xyz = (float(p01["x_mm"]), float(p01["y_mm"]), float(p01["z_mm"]))
    lu_mm = max(1.0, math.dist(p00_xyz, p10_xyz))
    lv_mm = max(1.0, math.dist(p00_xyz, p01_xyz))
    panel_normal = _vnorm(_vcross(_vsub(p10_xyz, p00_xyz), _vsub(p01_xyz, p00_xyz)))
    opening_boxes = _normalize_openings(openings)

    grid_ids: list[list[str]] = []
    grid_pts: list[list[tuple[float, float, float]]] = []
    extra_nodes: list[dict[str, Any]] = []

    for j in range(ny + 1):
        v = j / ny
        row_ids: list[str] = []
        row_pts: list[tuple[float, float, float]] = []
        for i in range(nx + 1):
            u = i / nx
            x = (1 - u) * (1 - v) * p00["x_mm"] + u * (1 - v) * p10["x_mm"] + u * v * p11["x_mm"] + (1 - u) * v * p01["x_mm"]
            y = (1 - u) * (1 - v) * p00["y_mm"] + u * (1 - v) * p10["y_mm"] + u * v * p11["y_mm"] + (1 - u) * v * p01["y_mm"]
            z = (1 - u) * (1 - v) * p00["z_mm"] + u * (1 - v) * p10["z_mm"] + u * v * p11["z_mm"] + (1 - u) * v * p01["z_mm"]

            if i == 0 and j == 0:
                nid = str(p00["id"])
            elif i == nx and j == 0:
                nid = str(p10["id"])
            elif i == nx and j == ny:
                nid = str(p11["id"])
            elif i == 0 and j == ny:
                nid = str(p01["id"])
            else:
                nid = f"MSH_{surface_id}_{i}_{j}"
                extra_nodes.append({
                    "id": nid,
                    "x_mm": round(x, 2),
                    "y_mm": round(y, 2),
                    "z_mm": round(z, 2),
                    "restraint": "free",
                    "label": f"{surface_id} mesh ({i},{j})",
                })
            row_ids.append(nid)
            row_pts.append((x, y, z))
        grid_ids.append(row_ids)
        grid_pts.append(row_pts)

    shells: list[ShellQuadElement] = []
    nodal_loads_n: dict[str, list[float]] = {}
    node_trib_area_mm2: dict[str, float] = {}
    active_nodes: set[str] = set()
    omitted_count = 0
    ele_tag = start_ele_tag

    for j in range(ny):
        v_center_mm = ((j + 0.5) / ny) * lv_mm
        for i in range(nx):
            u_center_mm = ((i + 0.5) / nx) * lu_mm
            if any(ou0 <= u_center_mm <= ou1 and ov0 <= v_center_mm <= ov1 for ou0, ov0, ou1, ov1 in opening_boxes):
                omitted_count += 1
                continue

            q_ids = [grid_ids[j][i], grid_ids[j][i + 1], grid_ids[j + 1][i + 1], grid_ids[j + 1][i]]
            q_pts = [grid_pts[j][i], grid_pts[j][i + 1], grid_pts[j + 1][i + 1], grid_pts[j + 1][i]]
            q_ids = _ensure_ccw_quad(q_pts, q_ids, panel_normal=panel_normal)

            shells.append(
                ShellQuadElement(
                    tag=ele_tag,
                    surface_id=surface_id,
                    node_ids=q_ids,
                    thickness_mm=thickness_mm,
                    material=material,
                )
            )
            ele_tag += 1
            active_nodes.update(q_ids)

            area_mm2 = max(1.0, _quad_area_3d(q_pts))
            for nid in q_ids:
                node_trib_area_mm2[nid] = node_trib_area_mm2.get(nid, 0.0) + area_mm2 / 4.0
                if abs(pressure_kpa) > 1e-6:
                    fz_n = -abs(pressure_kpa) * 0.001 * (area_mm2 / 4.0)
                    cur = nodal_loads_n.setdefault(nid, [0.0, 0.0, 0.0])
                    cur[2] += fz_n

    # Prune extra interior nodes that were completely isolated by cutouts
    if opening_boxes:
        extra_nodes = [nd for nd in extra_nodes if nd["id"] in active_nodes]

    springs: list[WinklerSpringElement] = []
    if subgrade_ks_kn_m3 > 0.0:
        ks_n_mm3 = subgrade_ks_kn_m3 * 1.0e-6
        for j in range(ny + 1):
            for i in range(nx + 1):
                nid = grid_ids[j][i]
                if nid not in active_nodes:
                    continue
                x, y, z = grid_pts[j][i]
                g_id = f"GND_{nid}"
                extra_nodes.append({
                    "id": g_id,
                    "x_mm": round(x, 2),
                    "y_mm": round(y, 2),
                    "z_mm": round(z, 2),
                    "restraint": "fixed",
                    "label": f"Subgrade base {nid}",
                })
                a_trib = node_trib_area_mm2.get(nid, 1.0)
                springs.append(
                    WinklerSpringElement(
                        tag=ele_tag,
                        surface_id=surface_id,
                        top_node_id=nid,
                        ground_node_id=g_id,
                        tributary_area_mm2=round(a_trib, 2),
                        kz_n_mm=round(ks_n_mm3 * a_trib, 2),
                    )
                )
                ele_tag += 1

    return MeshedSurfaceBundle(
        extra_nodes=extra_nodes,
        shell_elements=shells,
        winkler_springs=springs,
        nodal_loads_n=nodal_loads_n,
        omitted_opening_quads=omitted_count,
    )
