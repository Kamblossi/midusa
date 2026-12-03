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


def _ensure_ccw_quad(
    pts_mm: list[tuple[float, float, float]],
    nids: list[str],
) -> list[str]:
    """Verify counter-clockwise quad winding (+Z normal) via shoelace signed area."""
    if len(pts_mm) != 4:
        return nids
    area2 = 0.0
    for i in range(4):
        x1, y1, _ = pts_mm[i]
        x2, y2, _ = pts_mm[(i + 1) % 4]
        area2 += (x1 * y2 - x2 * y1)
    if area2 < 0:
        return [nids[0], nids[3], nids[2], nids[1]]
    return nids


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
) -> MeshedSurfaceBundle:
    """Mesh a 4-corner planar surface into nx*ny ShellMITC4 quads + optional Winkler zeroLength springs."""
    if len(corner_nodes) < 4:
        return MeshedSurfaceBundle()

    norm_corners: list[dict[str, Any]] = []
    for idx, c in enumerate(corner_nodes[:4]):
        if isinstance(c, dict):
            norm_corners.append(c)
        else:
            norm_corners.append({"id": f"{surface_id}_C{idx}", "x_mm": float(c[0]), "y_mm": float(c[1]), "z_mm": float(c[2])})

    # Order corners consistently: bottom-left (p00), bottom-right (p10), top-right (p11), top-left (p01)
    ordered = sorted(norm_corners, key=lambda n: (float(n["y_mm"]), float(n["x_mm"])))
    bot = sorted(ordered[:2], key=lambda n: float(n["x_mm"]))
    top = sorted(ordered[2:4], key=lambda n: float(n["x_mm"]))
    p00, p10 = bot[0], bot[1]
    p01, p11 = top[0], top[1]

    grid_ids: list[list[str]] = []
    grid_pts: list[list[tuple[float, float, float]]] = []
    extra_nodes: list[dict[str, Any]] = []

    for j in range(ny + 1):
        v = j / ny
        row_ids: list[str] = []
        row_pts: list[tuple[float, float, float]] = []
        for i in range(nx + 1):
            u = i / nx
            # Bilinear interpolation in mm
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
    ele_tag = start_ele_tag

    for j in range(ny):
        for i in range(nx):
            q_ids = [grid_ids[j][i], grid_ids[j][i + 1], grid_ids[j + 1][i + 1], grid_ids[j + 1][i]]
            q_pts = [grid_pts[j][i], grid_pts[j][i + 1], grid_pts[j + 1][i + 1], grid_pts[j + 1][i]]
            q_ids = _ensure_ccw_quad(q_pts, q_ids)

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

            # Quad area in mm^2
            w_mm = math.dist(q_pts[0], q_pts[1])
            h_mm = math.dist(q_pts[0], q_pts[3])
            area_mm2 = max(1.0, w_mm * h_mm)
            for nid in q_ids:
                node_trib_area_mm2[nid] = node_trib_area_mm2.get(nid, 0.0) + area_mm2 / 4.0
                if abs(pressure_kpa) > 1e-6:
                    # 1 kPa = 0.001 N/mm^2 -> Fz (N) = -pressure_kpa * 0.001 * (area_mm2 / 4)
                    fz_n = -abs(pressure_kpa) * 0.001 * (area_mm2 / 4.0)
                    cur = nodal_loads_n.setdefault(nid, [0.0, 0.0, 0.0])
                    cur[2] += fz_n

    springs: list[WinklerSpringElement] = []
    if subgrade_ks_kn_m3 > 0.0:
        ks_n_mm3 = subgrade_ks_kn_m3 * 1.0e-6
        for j in range(ny + 1):
            for i in range(nx + 1):
                nid = grid_ids[j][i]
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
    )
