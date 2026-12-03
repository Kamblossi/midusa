"""Universal Structural & Spatial Graph Schema and Synthesizer (100% SI Metric, Eurocode-aligned)."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, BeforeValidator, Field

from engine.llm_provider import call_llm_json


def _coerce_str(v: Any) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _coerce_str_list(v: Any) -> list[str]:
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if x is not None and str(x).strip()]


def _norm_restraint(v: Any) -> str:
    s = str(v or "free").strip().lower()
    return s if s in {"fixed", "pinned", "roller", "free"} else "free"


def _norm_section(v: Any) -> str:
    s = str(v or "rhs").strip().lower().replace("-", "_").replace(" ", "_")
    if s in {"i", "i_beam", "h_section", "ub", "uc", "ipe", "hea"}:
        return "i_section"
    if s in {"hss", "box", "shs"}:
        return "rhs"
    if s in {"pipe", "tube"}:
        return "chs"
    if s in {"rectangular", "square"}:
        return "rect"
    if s in {"circular", "round"}:
        return "circ"
    return s if s in {"rect", "circ", "chs", "rhs", "i_section"} else "rhs"


def _norm_role(v: Any) -> str:
    s = str(v or "beam").strip().lower().replace("-", "_").replace(" ", "_")
    return s if s in {"column", "beam", "bracing", "girder", "chord", "slab_strip", "container_frame", "pole"} else "beam"


def _norm_surface_role(v: Any) -> str:
    s = str(v or "slab").strip().lower().replace("-", "_").replace(" ", "_")
    if s in {"bridge_deck", "roof_deck"}:
        return "deck"
    return s if s in {"slab", "deck", "tank_vessel", "footpath", "wall", "membrane"} else "slab"


StrId = Annotated[str, BeforeValidator(_coerce_str)]
StrIdList = Annotated[list[str], BeforeValidator(_coerce_str_list)]


class StructuralNode(BaseModel):
    id: StrId
    x_mm: float
    y_mm: float
    z_mm: float
    restraint: Annotated[Literal["fixed", "pinned", "roller", "free"], BeforeValidator(_norm_restraint)] = "free"
    label: str = ""


class StructuralMember(BaseModel):
    id: StrId
    group: str = "G1"
    start_node: StrId
    end_node: StrId
    material: str = "S275"
    section_type: Annotated[Literal["rect", "circ", "chs", "rhs", "i_section"], BeforeValidator(_norm_section)] = "rhs"
    width_mm: float = 150.0
    depth_mm: float = 150.0
    wall_thick_mm: float = 6.0
    release: Literal["rigid", "pinned_ends", "tension_only"] = "rigid"
    role: Annotated[
        Literal["column", "beam", "bracing", "girder", "chord", "slab_strip", "container_frame", "pole"],
        BeforeValidator(_norm_role),
    ] = "beam"
    primitive_id: str | None = None
    tier1_fem_type: str | None = None
    uniclass_code: str | None = None
    ifc_entity: str | None = None


class StructuralSurface(BaseModel):
    id: StrId
    role: Annotated[Literal["slab", "deck", "tank_vessel", "footpath", "wall", "membrane"], BeforeValidator(_norm_surface_role)] = "slab"
    node_ids: StrIdList = Field(default_factory=list)
    thickness_mm: float = 150.0
    height_mm: float = 0.0
    diameter_mm: float = 0.0
    material: str = "C25/30"
    unit_weight_kn_m3: float = 25.0
    subgrade_ks_kn_m3: float = 0.0
    primitive_id: str | None = None
    tier1_fem_type: str | None = None
    uniclass_code: str | None = None
    ifc_entity: str | None = None


class StructuralSupport(BaseModel):
    id: StrId
    node_id: StrId
    foundation_type: Literal["pad_footing", "strip_footing", "raft", "anchor"] = "pad_footing"
    width_mm: float = 1200.0
    length_mm: float = 1200.0
    depth_mm: float = 400.0
    q_allow_kpa: float = 150.0
    subgrade_ks_kn_m3: float = 0.0
    primitive_id: str | None = None
    tier1_fem_type: str | None = None
    uniclass_code: str | None = None
    ifc_entity: str | None = None


class StructuralLoad(BaseModel):
    id: StrId
    load_case: Literal["G_k", "Q_k", "W_k", "E_k"] = "G_k"
    target_type: Literal["node", "member", "surface"] = "node"
    target_id: StrId
    fx_kn: float = 0.0
    fy_kn: float = 0.0
    fz_kn: float = 0.0
    qx_kn_m: float = 0.0
    qy_kn_m: float = 0.0
    qz_kn_m: float = 0.0
    pressure_kpa: float = 0.0
    description: str = ""


class StructuralGraph(BaseModel):
    title: str = "Eurocode Structural Model"
    typology: str = "general_frame"
    nodes: list[StructuralNode] = Field(default_factory=list)
    members: list[StructuralMember] = Field(default_factory=list)
    surfaces: list[StructuralSurface] = Field(default_factory=list)
    supports: list[StructuralSupport] = Field(default_factory=list)
    loads: list[StructuralLoad] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


GRAPH_SYSTEM_PROMPT = """You are Midusa's Structural Graph Architect operating strictly in 100% SI metric units (mm, kN, kPa, MPa, m/s, deg) under Eurocodes (EN 1990–1998) and Kenya National Building Code 2024. NEVER use imperial units or ACI references.

You are given the user's brief, Design Basis, answered engineering questions, SI parameters, and Midusa's 3-Tier Primitives Registry (Tier 1 OpenSeesPy FEM: fem_node_0d, fem_truss_1d, fem_beam_column_1d, fem_shell_2d, fem_zerolength_link, fem_solid_3d_equiv; Tier 2 Analytical: CurveMember, SurfaceMember, PointSupport, CurveSupport, SurfaceSupport, LinkConnection; Tier 3 Domain Catalog).

Return ONLY a valid JSON object representing EITHER:
(A) A complete connected 3D StructuralGraph:
{
  "archetype": "steel_canopy | stream_road_bridge | water_tank_tower | pedestrian_footbridge | footpath_civil | multistorey_rc | container_house",
  "title": "...",
  "typology": "...",
  "nodes": [{"id": "N1", "x_mm": 0, "y_mm": 0, "z_mm": 0, "restraint": "fixed", "label": "Base 1"}],
  "members": [{"id": "M1", "group": "COL", "start_node": "N1", "end_node": "N5", "material": "S355", "section_type": "rhs", "width_mm": 250, "depth_mm": 250, "wall_thick_mm": 10, "release": "rigid", "role": "column", "tier1_fem_type": "fem_beam_column_1d"}],
  "surfaces": [{"id": "S1", "role": "deck", "node_ids": ["N5", "N6", "N7", "N8"], "thickness_mm": 150, "material": "C30/37", "unit_weight_kn_m3": 25.0, "tier1_fem_type": "fem_shell_2d"}],
  "supports": [{"id": "F1", "node_id": "N1", "foundation_type": "pad_footing", "width_mm": 1500, "length_mm": 1500, "depth_mm": 450, "q_allow_kpa": 300}],
  "loads": [{"id": "L1", "load_case": "W_k", "target_type": "node", "target_id": "N5", "fx_kn": 0, "fy_kn": 0, "fz_kn": 12.0, "pressure_kpa": 0, "description": "Wind uplift"}],
  "annotations": ["R60 intumescent fire protection", "30 m/s wind zone"]
}
OR (B) A structured parametric specification JSON:
{
  "archetype": "steel_canopy | stream_road_bridge | water_tank_tower | pedestrian_footbridge | footpath_civil | multistorey_rc | container_house",
  "bays_x": 2,
  "bays_y": 1,
  "bay_lengths_mm": [12000, 12000],
  "bay_widths_mm": [8000],
  "column_heights_mm": 5500,
  "cantilever_mm": 3000,
  "roof_slope_deg": 3.0,
  "steel_grade": "S355",
  "concrete_grade": "C30/37",
  "q_allow_kpa": 300,
  "vb0_m_s": 30,
  "fire_rating": "R60",
  "annotations": ["..."]
}
CRITICAL: Match the exact structure requested by the user (e.g. steel canopy for petrol station canopy, stream road bridge for river crossing, elevated water tower for tank tower). NEVER substitute a water tank tower for a canopy or building."""


def _extract_param_map(design_basis: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(design_basis, dict):
        return out
    raw = design_basis.get("si_parameters")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("key"):
                out[str(item["key"])] = item.get("value")
    elif isinstance(raw, dict):
        out.update(raw)
    return out


def _num(val: Any, default: float) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _build_water_tank_tower_graph(brief: str, params: dict[str, Any]) -> StructuralGraph:
    vol_m3 = max(1.0, _num(params.get("tank_volume_m3"), 5.0 if "10" in brief else 3.0))
    height_mm = max(3000.0, _num(params.get("tower_height_mm"), 6000.0))
    q_allow = max(60.0, _num(params.get("q_allow_kpa"), 150.0))
    vb0 = max(18.0, _num(params.get("vb0_m_s"), 24.0))
    frame_mat_str = str(params.get("tower_frame_material") or "S275")
    is_rc = "concrete" in frame_mat_str.lower() or "c25" in frame_mat_str.lower() or "c30" in frame_mat_str.lower()
    mat = "C25/30" if is_rc else "S275"
    sec_type = "rect" if is_rc else "rhs"
    col_dim = 250.0 if is_rc else 120.0
    col_wall = 0.0 if is_rc else 6.0

    tank_diam_mm = max(1400.0, round(((4.0 * vol_m3 * 1e9) / (math.pi * 1600.0)) ** 0.5, -1))
    tank_h_mm = max(1400.0, round((vol_m3 * 1e9) / (math.pi * (tank_diam_mm / 2.0) ** 2), -1))
    bay_mm = max(1800.0, round(tank_diam_mm + 400.0, -2))
    half = bay_mm / 2.0
    tiers = 2 if height_mm <= 7000 else 3

    nodes: list[StructuralNode] = []
    members: list[StructuralMember] = []
    supports: list[StructuralSupport] = []
    loads: list[StructuralLoad] = []

    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    for t in range(tiers + 1):
        z = round(height_mm * (t / tiers), 1)
        restraint = "fixed" if t == 0 else "free"
        for c_idx, (x, y) in enumerate(corners, start=1):
            nid = f"N_T{t}_{c_idx}"
            nodes.append(
                StructuralNode(
                    id=nid,
                    x_mm=x,
                    y_mm=y,
                    z_mm=z,
                    restraint=restraint,
                    label=f"Tier {t} Corner {c_idx}",
                )
            )
            if t == 0:
                supports.append(
                    StructuralSupport(
                        id=f"F{c_idx}",
                        node_id=nid,
                        foundation_type="pad_footing",
                        width_mm=1200.0,
                        length_mm=1200.0,
                        depth_mm=400.0,
                        q_allow_kpa=q_allow,
                    )
                )

    m_idx = 1
    for t in range(tiers):
        for c_idx in range(1, 5):
            # Vertical leg
            members.append(
                StructuralMember(
                    id=f"M{m_idx}",
                    group="LEG",
                    start_node=f"N_T{t}_{c_idx}",
                    end_node=f"N_T{t+1}_{c_idx}",
                    material=mat,
                    section_type=sec_type,
                    width_mm=col_dim,
                    depth_mm=col_dim,
                    wall_thick_mm=col_wall,
                    release="rigid",
                    role="column",
                )
            )
            m_idx += 1

        # Horizontal ring beams at tier t+1
        for c_idx in range(1, 5):
            nxt = (c_idx % 4) + 1
            members.append(
                StructuralMember(
                    id=f"M{m_idx}",
                    group="TIE",
                    start_node=f"N_T{t+1}_{c_idx}",
                    end_node=f"N_T{t+1}_{nxt}",
                    material=mat,
                    section_type=sec_type,
                    width_mm=100.0 if not is_rc else 200.0,
                    depth_mm=150.0 if not is_rc else 250.0,
                    wall_thick_mm=5.0 if not is_rc else 0.0,
                    release="rigid",
                    role="beam",
                )
            )
            m_idx += 1

        # Diagonal X/single bracing on all 4 faces
        if not is_rc:
            for c_idx in range(1, 5):
                nxt = (c_idx % 4) + 1
                members.append(
                    StructuralMember(
                        id=f"M{m_idx}",
                        group="BRACE",
                        start_node=f"N_T{t}_{c_idx}",
                        end_node=f"N_T{t+1}_{nxt}",
                        material="S275",
                        section_type="chs",
                        width_mm=60.3,
                        depth_mm=60.3,
                        wall_thick_mm=3.6,
                        release="pinned_ends",
                        role="bracing",
                    )
                )
                m_idx += 1

    top_ids = [f"N_T{tiers}_{c}" for c in range(1, 5)]
    surfaces = [
        StructuralSurface(
            id="DECK_1",
            role="deck",
            node_ids=top_ids,
            thickness_mm=150.0 if is_rc else 12.0,
            material=mat,
            unit_weight_kn_m3=25.0 if is_rc else 78.5,
        ),
        StructuralSurface(
            id="TANK_1",
            role="tank_vessel",
            node_ids=top_ids,
            thickness_mm=8.0,
            height_mm=tank_h_mm,
            diameter_mm=tank_diam_mm,
            material="HDPE/Steel",
            unit_weight_kn_m3=9.81,
        ),
    ]

    water_kn = round(vol_m3 * 9.81, 2)
    tank_dead_kn = round(2.5 + 0.8 * vol_m3, 2)
    qb_kpa = 0.5 * 1.25 * (vb0 ** 2) / 1000.0
    wind_total_kn = round(1.65 * qb_kpa * ((tank_diam_mm / 1000.0) * (tank_h_mm / 1000.0) + 0.35 * (height_mm / 1000.0)) * 1.2, 2)

    for c_idx, nid in enumerate(top_ids, start=1):
        loads.append(
            StructuralLoad(
                id=f"LG_{c_idx}",
                load_case="G_k",
                target_type="node",
                target_id=nid,
                fz_kn=round(-tank_dead_kn / 4.0, 2),
                description="Tank shell & deck permanent weight",
            )
        )
        loads.append(
            StructuralLoad(
                id=f"LQ_{c_idx}",
                load_case="Q_k",
                target_type="node",
                target_id=nid,
                fz_kn=round(-water_kn / 4.0, 2),
                description=f"Stored water weight ({vol_m3} m³)",
            )
        )
        loads.append(
            StructuralLoad(
                id=f"LW_{c_idx}",
                load_case="W_k",
                target_type="node",
                target_id=nid,
                fx_kn=round(wind_total_kn / 4.0, 2),
                description=f"Wind action at tank soffit (vb0={vb0} m/s)",
            )
        )

    return StructuralGraph(
        title=f"Elevated Water Tank Tower ({vol_m3} m³, H={int(height_mm)} mm)",
        typology="water_tank_tower",
        nodes=nodes,
        members=members,
        surfaces=surfaces,
        supports=supports,
        loads=loads,
        metadata={"tank_volume_m3": vol_m3, "tower_height_mm": height_mm, "q_allow_kpa": q_allow},
    )


def _build_pedestrian_footbridge_graph(brief: str, params: dict[str, Any]) -> StructuralGraph:
    span_mm = max(3000.0, _num(params.get("clear_span_mm"), 12000.0))
    width_mm = max(1800.0, _num(params.get("carriageway_width_mm"), 2200.0))
    truss_h_mm = 1600.0
    q_allow = max(80.0, _num(params.get("q_allow_kpa"), 150.0))
    panels = 4
    dx = span_mm / panels

    nodes: list[StructuralNode] = []
    members: list[StructuralMember] = []
    supports: list[StructuralSupport] = []
    loads: list[StructuralLoad] = []

    for i in range(panels + 1):
        x = round(i * dx, 1)
        for side_idx, y in enumerate((-width_mm / 2.0, width_mm / 2.0), start=1):
            rest = "pinned" if i == 0 else ("roller" if i == panels else "free")
            bid = f"NB_{i}_{side_idx}"
            tid = f"NT_{i}_{side_idx}"
            nodes.append(StructuralNode(id=bid, x_mm=x, y_mm=y, z_mm=0.0, restraint=rest, label=f"Deck Node {i}-{side_idx}"))
            nodes.append(StructuralNode(id=tid, x_mm=x, y_mm=y, z_mm=truss_h_mm, restraint="free", label=f"Top Chord {i}-{side_idx}"))
            if i in (0, panels):
                supports.append(
                    StructuralSupport(
                        id=f"ABUT_{i}_{side_idx}",
                        node_id=bid,
                        foundation_type="pad_footing",
                        width_mm=1400.0,
                        length_mm=1400.0,
                        depth_mm=500.0,
                        q_allow_kpa=q_allow,
                    )
                )

    m_idx = 1
    for i in range(panels):
        for side_idx in (1, 2):
            # Bottom chord
            members.append(StructuralMember(id=f"M{m_idx}", group="CHORD", start_node=f"NB_{i}_{side_idx}", end_node=f"NB_{i+1}_{side_idx}", material="S275", section_type="rhs", width_mm=150.0, depth_mm=200.0, wall_thick_mm=8.0, role="chord"))
            m_idx += 1
            # Top chord
            members.append(StructuralMember(id=f"M{m_idx}", group="CHORD", start_node=f"NT_{i}_{side_idx}", end_node=f"NT_{i+1}_{side_idx}", material="S275", section_type="rhs", width_mm=150.0, depth_mm=200.0, wall_thick_mm=8.0, role="chord"))
            m_idx += 1
            # Diagonal web
            members.append(StructuralMember(id=f"M{m_idx}", group="WEB", start_node=f"NB_{i}_{side_idx}", end_node=f"NT_{i+1}_{side_idx}", material="S275", section_type="chs", width_mm=88.9, depth_mm=88.9, wall_thick_mm=5.0, release="pinned_ends", role="bracing"))
            m_idx += 1

    for i in range(panels + 1):
        for side_idx in (1, 2):
            # Vertical post
            members.append(StructuralMember(id=f"M{m_idx}", group="POST", start_node=f"NB_{i}_{side_idx}", end_node=f"NT_{i}_{side_idx}", material="S275", section_type="rhs", width_mm=100.0, depth_mm=100.0, wall_thick_mm=5.0, role="column"))
            m_idx += 1
        # Cross deck transom
        members.append(StructuralMember(id=f"M{m_idx}", group="TRANSOM", start_node=f"NB_{i}_1", end_node=f"NB_{i}_2", material="S275", section_type="i_section", width_mm=120.0, depth_mm=200.0, wall_thick_mm=8.0, role="beam"))
        m_idx += 1

    deck_nodes = [f"NB_0_1", f"NB_{panels}_1", f"NB_{panels}_2", f"NB_0_2"]
    surfaces = [StructuralSurface(id="BRIDGE_DECK", role="deck", node_ids=deck_nodes, thickness_mm=120.0, material="C30/37", unit_weight_kn_m3=25.0)]

    # 5.0 kPa pedestrian load (EN 1991-2) + dead load distributed to interior deck nodes
    area_m2 = (span_mm / 1000.0) * (width_mm / 1000.0)
    total_gk = area_m2 * 3.5
    total_qk = area_m2 * 5.0
    n_deck = (panels + 1) * 2
    for i in range(panels + 1):
        for side_idx in (1, 2):
            nid = f"NB_{i}_{side_idx}"
            loads.append(StructuralLoad(id=f"LG_{nid}", load_case="G_k", target_type="node", target_id=nid, fz_kn=round(-total_gk / n_deck, 2), description="Deck & truss permanent load"))
            loads.append(StructuralLoad(id=f"LQ_{nid}", load_case="Q_k", target_type="node", target_id=nid, fz_kn=round(-total_qk / n_deck, 2), description="EN 1991-2 5.0 kPa pedestrian crowd load"))
            loads.append(StructuralLoad(id=f"LW_{nid}", load_case="W_k", target_type="node", target_id=nid, fy_kn=round(1.2 / n_deck * span_mm / 1000.0, 2), description="Lateral wind on bridge"))

    return StructuralGraph(
        title=f"Pedestrian Truss Footbridge (Span {int(span_mm)} mm)",
        typology="pedestrian_footbridge",
        nodes=nodes,
        members=members,
        surfaces=surfaces,
        supports=supports,
        loads=loads,
        metadata={"clear_span_mm": span_mm, "width_mm": width_mm, "q_allow_kpa": q_allow},
    )


def _build_container_or_frame_graph(brief: str, params: dict[str, Any], is_container: bool) -> StructuralGraph:
    q_allow = max(80.0, _num(params.get("q_allow_kpa"), 150.0))
    if is_container:
        two_units = "two" in brief.lower() or "2" in brief.lower() or "double" in brief.lower()
        lx = 6058.0
        ly = 4876.0 if two_units else 2438.0
        hz = 2591.0
        mat = "S275"
        sec_type = "rhs"
        col_w = 150.0
        title = f"{'Two-Module ' if two_units else ''}Steel Container House ({int(lx)} x {int(ly)} mm)"
        topo = "container_house"
    else:
        lx = max(3000.0, _num(params.get("clear_span_mm"), 5000.0))
        ly = 4500.0
        hz = max(2800.0, _num(params.get("clear_height_mm"), 3200.0))
        mat = "C25/30"
        sec_type = "rect"
        col_w = 300.0
        title = f"Structural Frame ({int(lx)} x {int(ly)} x {int(hz)} mm)"
        topo = "multistorey_rc"

    corners = [(0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly)]
    nodes: list[StructuralNode] = []
    members: list[StructuralMember] = []
    supports: list[StructuralSupport] = []
    loads: list[StructuralLoad] = []

    for idx, (x, y) in enumerate(corners, start=1):
        b_id = f"NB_{idx}"
        t_id = f"NT_{idx}"
        nodes.append(StructuralNode(id=b_id, x_mm=x, y_mm=y, z_mm=0.0, restraint="fixed", label=f"Base {idx}"))
        nodes.append(StructuralNode(id=t_id, x_mm=x, y_mm=y, z_mm=hz, restraint="free", label=f"Roof {idx}"))
        supports.append(StructuralSupport(id=f"F{idx}", node_id=b_id, foundation_type="pad_footing", width_mm=1200.0, length_mm=1200.0, depth_mm=400.0, q_allow_kpa=q_allow))
        members.append(StructuralMember(id=f"MC_{idx}", group="COL", start_node=b_id, end_node=t_id, material=mat, section_type=sec_type, width_mm=col_w, depth_mm=col_w, wall_thick_mm=6.0 if is_container else 0.0, role="column"))

    for idx in range(1, 5):
        nxt = (idx % 4) + 1
        members.append(StructuralMember(id=f"MB_{idx}", group="BEAM", start_node=f"NT_{idx}", end_node=f"NT_{nxt}", material=mat, section_type=sec_type, width_mm=col_w, depth_mm=200.0 if is_container else 400.0, wall_thick_mm=6.0 if is_container else 0.0, role="container_frame" if is_container else "beam"))

    top_ids = [f"NT_{i}" for i in range(1, 5)]
    surfaces = [
        StructuralSurface(id="SLAB_ROOF", role="slab", node_ids=top_ids, thickness_mm=150.0, material=mat, unit_weight_kn_m3=25.0 if not is_container else 78.5),
    ]
    area_m2 = (lx / 1000.0) * (ly / 1000.0)
    gk_node = round(area_m2 * 4.5 / 4.0, 2)
    qk_node = round(area_m2 * _num(params.get("live_load_kpa"), 2.0) / 4.0, 2)
    for idx, nid in enumerate(top_ids, start=1):
        loads.append(StructuralLoad(id=f"LG_{idx}", load_case="G_k", target_type="node", target_id=nid, fz_kn=-gk_node, description="Roof/floor permanent load"))
        loads.append(StructuralLoad(id=f"LQ_{idx}", load_case="Q_k", target_type="node", target_id=nid, fz_kn=-qk_node, description="EN 1991-1-1 imposed load"))
        loads.append(StructuralLoad(id=f"LW_{idx}", load_case="W_k", target_type="node", target_id=nid, fx_kn=2.5, description="Lateral wind load"))

    return StructuralGraph(title=title, typology=topo, nodes=nodes, members=members, surfaces=surfaces, supports=supports, loads=loads, metadata={"q_allow_kpa": q_allow})


def _build_stream_road_bridge_graph(brief: str, params: dict[str, Any]) -> StructuralGraph:
    """Build a single-span stream road bridge with RC abutments, scour-depth footings, and ShellMITC4 deck."""
    span_mm = max(2000.0, _num(params.get("clear_span_mm"), 6000.0))
    width_mm = max(3000.0, _num(params.get("carriageway_width_mm"), 4200.0))
    freeboard_mm = max(600.0, _num(params.get("freeboard_mm"), 1200.0))
    scour_mm = max(500.0, _num(params.get("scour_depth_mm"), 1200.0))
    deck_t_mm = max(250.0, _num(params.get("deck_thickness_mm"), 350.0))
    q_allow = max(80.0, _num(params.get("q_allow_kpa"), 150.0))
    abut_h_mm = max(2200.0, freeboard_mm + scour_mm + 600.0)
    conc_mat = str(params.get("concrete_grade") or "C30/37")
    axle_kn = max(40.0, _num(params.get("design_axle_kn"), 115.0))
    udl_kpa = max(2.5, _num(params.get("live_load_kpa"), 9.0))

    nodes = [
        StructuralNode(id="N_B1", x_mm=0.0, y_mm=0.0, z_mm=0.0, restraint="fixed", label="West Abutment Base S"),
        StructuralNode(id="N_B2", x_mm=0.0, y_mm=width_mm, z_mm=0.0, restraint="fixed", label="West Abutment Base N"),
        StructuralNode(id="N_B3", x_mm=span_mm, y_mm=0.0, z_mm=0.0, restraint="fixed", label="East Abutment Base S"),
        StructuralNode(id="N_B4", x_mm=span_mm, y_mm=width_mm, z_mm=0.0, restraint="fixed", label="East Abutment Base N"),
        StructuralNode(id="N_D1", x_mm=0.0, y_mm=0.0, z_mm=abut_h_mm, restraint="free", label="West Deck Corner S"),
        StructuralNode(id="N_D2", x_mm=0.0, y_mm=width_mm, z_mm=abut_h_mm, restraint="free", label="West Deck Corner N"),
        StructuralNode(id="N_D3", x_mm=span_mm, y_mm=0.0, z_mm=abut_h_mm, restraint="free", label="East Deck Corner S"),
        StructuralNode(id="N_D4", x_mm=span_mm, y_mm=width_mm, z_mm=abut_h_mm, restraint="free", label="East Deck Corner N"),
    ]
    members = [
        StructuralMember(
            id="M_ABUT_W1", group="ABUTMENT", start_node="N_B1", end_node="N_D1",
            material=conc_mat, section_type="rect", width_mm=450.0, depth_mm=width_mm * 0.45,
            role="column", primitive_id="abutment_wall", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_10_30", ifc_entity="IfcWall",
        ),
        StructuralMember(
            id="M_ABUT_W2", group="ABUTMENT", start_node="N_B2", end_node="N_D2",
            material=conc_mat, section_type="rect", width_mm=450.0, depth_mm=width_mm * 0.45,
            role="column", primitive_id="abutment_wall", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_10_30", ifc_entity="IfcWall",
        ),
        StructuralMember(
            id="M_ABUT_E1", group="ABUTMENT", start_node="N_B3", end_node="N_D3",
            material=conc_mat, section_type="rect", width_mm=450.0, depth_mm=width_mm * 0.45,
            role="column", primitive_id="abutment_wall", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_10_30", ifc_entity="IfcWall",
        ),
        StructuralMember(
            id="M_ABUT_E2", group="ABUTMENT", start_node="N_B4", end_node="N_D4",
            material=conc_mat, section_type="rect", width_mm=450.0, depth_mm=width_mm * 0.45,
            role="column", primitive_id="abutment_wall", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_10_30", ifc_entity="IfcWall",
        ),
        StructuralMember(
            id="M_CAP_W", group="CAP_BEAM", start_node="N_D1", end_node="N_D2",
            material=conc_mat, section_type="rect", width_mm=500.0, depth_mm=550.0,
            role="beam", primitive_id="rc_beam_girder", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
        ),
        StructuralMember(
            id="M_CAP_E", group="CAP_BEAM", start_node="N_D3", end_node="N_D4",
            material=conc_mat, section_type="rect", width_mm=500.0, depth_mm=550.0,
            role="beam", primitive_id="rc_beam_girder", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
        ),
        StructuralMember(
            id="M_GIRDER_S", group="DECK_EDGE", start_node="N_D1", end_node="N_D3",
            material=conc_mat, section_type="rect", width_mm=350.0, depth_mm=max(450.0, deck_t_mm + 150.0),
            role="girder", primitive_id="rc_beam_girder", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
        ),
        StructuralMember(
            id="M_GIRDER_N", group="DECK_EDGE", start_node="N_D2", end_node="N_D4",
            material=conc_mat, section_type="rect", width_mm=350.0, depth_mm=max(450.0, deck_t_mm + 150.0),
            role="girder", primitive_id="rc_beam_girder", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
        ),
    ]
    surfaces = [
        StructuralSurface(
            id="DECK_SLAB",
            role="deck",
            node_ids=["N_D1", "N_D3", "N_D4", "N_D2"],
            thickness_mm=deck_t_mm,
            material=conc_mat,
            unit_weight_kn_m3=25.0,
            primitive_id="rc_deck_slab",
            tier1_fem_type="fem_shell_2d",
            uniclass_code="Ss_20_50_10_70",
            ifc_entity="IfcSlab",
        )
    ]
    supports = [
        StructuralSupport(
            id=f"F{idx}",
            node_id=nid,
            foundation_type="strip_footing",
            width_mm=1600.0,
            length_mm=max(1800.0, width_mm * 0.55),
            depth_mm=550.0,
            q_allow_kpa=q_allow,
            primitive_id="abutment_footing",
            tier1_fem_type="fem_node_0d",
            uniclass_code="Pr_20_85_10_27",
            ifc_entity="IfcFooting",
        )
        for idx, nid in enumerate(("N_B1", "N_B2", "N_B3", "N_B4"), start=1)
    ]
    area_m2 = (span_mm / 1000.0) * (width_mm / 1000.0)
    self_weight_kn = round(area_m2 * (deck_t_mm / 1000.0) * 25.0, 2)
    live_total_kn = round(area_m2 * udl_kpa + axle_kn, 2)
    loads = [
        StructuralLoad(
            id="LG_DECK", load_case="G_k", target_type="surface", target_id="DECK_SLAB",
            pressure_kpa=round((deck_t_mm / 1000.0) * 25.0 + 1.8, 2),
            description="RC deck self-weight + asphalt wearing course (EN 1991-1-1)",
        ),
        StructuralLoad(
            id="LQ_TRAFFIC", load_case="Q_k", target_type="surface", target_id="DECK_SLAB",
            pressure_kpa=round(udl_kpa + axle_kn / max(area_m2, 1.0), 2),
            description=f"EN 1991-2 LM1 traffic UDL ({udl_kpa} kPa) + {axle_kn} kN axle equivalent",
        ),
        *[
            StructuralLoad(
                id=f"LG_N{i}", load_case="G_k", target_type="node", target_id=nid,
                fz_kn=round(-self_weight_kn / 4.0, 2),
                description="Deck dead reaction at abutment cap",
            )
            for i, nid in enumerate(("N_D1", "N_D2", "N_D3", "N_D4"), start=1)
        ],
        *[
            StructuralLoad(
                id=f"LQ_N{i}", load_case="Q_k", target_type="node", target_id=nid,
                fz_kn=round(-live_total_kn / 4.0, 2),
                description="Traffic live reaction at abutment cap",
            )
            for i, nid in enumerate(("N_D1", "N_D2", "N_D3", "N_D4"), start=1)
        ],
    ]
    return StructuralGraph(
        title=f"Single-Span Stream Road Bridge ({int(span_mm)} x {int(width_mm)} mm)",
        typology="stream_road_bridge",
        nodes=nodes,
        members=members,
        surfaces=surfaces,
        supports=supports,
        loads=loads,
        metadata={
            "domain": "bridge",
            "clear_span_mm": span_mm,
            "width_mm": width_mm,
            "carriageway_width_mm": width_mm,
            "freeboard_mm": freeboard_mm,
            "scour_depth_mm": scour_mm,
            "deck_thickness_mm": deck_t_mm,
            "q_allow_kpa": q_allow,
            "uniclass_entity": "EF_20_50_10",
            "ifc_entity": "IfcBridge",
        },
    )


def _build_footpath_civil_graph(brief: str, params: dict[str, Any]) -> StructuralGraph:
    """Build a concrete pedestrian footpath slab-on-grade on a Winkler clay/subgrade bed."""
    length_mm = max(3000.0, _num(params.get("footpath_length_mm") or params.get("clear_span_mm"), 12000.0))
    width_mm = max(1200.0, _num(params.get("footpath_width_mm") or params.get("carriageway_width_mm"), 2000.0))
    slab_t_mm = max(100.0, _num(params.get("slab_thickness_mm") or params.get("deck_thickness_mm"), 150.0))
    ks_kn_m3 = max(5000.0, _num(params.get("subgrade_ks_kn_m3"), 20000.0))
    q_allow = max(50.0, _num(params.get("q_allow_kpa"), 100.0))
    ped_kpa = max(2.5, _num(params.get("live_load_kpa"), 5.0))
    conc_mat = str(params.get("concrete_grade") or "C25/30")

    nodes = [
        StructuralNode(id="N1", x_mm=0.0, y_mm=0.0, z_mm=0.0, restraint="pinned", label="Slab Corner SW"),
        StructuralNode(id="N2", x_mm=length_mm, y_mm=0.0, z_mm=0.0, restraint="pinned", label="Slab Corner SE"),
        StructuralNode(id="N3", x_mm=length_mm, y_mm=width_mm, z_mm=0.0, restraint="pinned", label="Slab Corner NE"),
        StructuralNode(id="N4", x_mm=0.0, y_mm=width_mm, z_mm=0.0, restraint="pinned", label="Slab Corner NW"),
    ]
    members = [
        StructuralMember(
            id="M_KERB_S", group="KERB", start_node="N1", end_node="N2",
            material=conc_mat, section_type="rect", width_mm=150.0, depth_mm=250.0,
            role="slab_strip", primitive_id="precast_kerb", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Pr_20_85_18_14", ifc_entity="IfcKerb",
        ),
        StructuralMember(
            id="M_KERB_N", group="KERB", start_node="N4", end_node="N3",
            material=conc_mat, section_type="rect", width_mm=150.0, depth_mm=250.0,
            role="slab_strip", primitive_id="precast_kerb", tier1_fem_type="fem_beam_column_1d",
            uniclass_code="Pr_20_85_18_14", ifc_entity="IfcKerb",
        ),
    ]
    surfaces = [
        StructuralSurface(
            id="FOOTPATH_SLAB",
            role="footpath",
            node_ids=["N1", "N2", "N3", "N4"],
            thickness_mm=slab_t_mm,
            material=conc_mat,
            unit_weight_kn_m3=25.0,
            subgrade_ks_kn_m3=ks_kn_m3,
            primitive_id="footpath_slab_on_grade",
            tier1_fem_type="fem_shell_2d",
            uniclass_code="Pr_20_85_18_85",
            ifc_entity="IfcPavement",
        )
    ]
    supports = [
        StructuralSupport(
            id="SUBGRADE_1",
            node_id="N1",
            foundation_type="raft",
            width_mm=width_mm,
            length_mm=length_mm,
            depth_mm=slab_t_mm,
            q_allow_kpa=q_allow,
            subgrade_ks_kn_m3=ks_kn_m3,
            primitive_id="winkler_subgrade",
            tier1_fem_type="fem_zerolength_link",
            uniclass_code="Ss_15_10_30_31",
            ifc_entity="IfcGeotechnicalStratum",
        )
    ]
    loads = [
        StructuralLoad(
            id="LG_SLAB", load_case="G_k", target_type="surface", target_id="FOOTPATH_SLAB",
            pressure_kpa=round((slab_t_mm / 1000.0) * 25.0, 2),
            description="Concrete footpath slab self-weight (EN 1991-1-1)",
        ),
        StructuralLoad(
            id="LQ_PED", load_case="Q_k", target_type="surface", target_id="FOOTPATH_SLAB",
            pressure_kpa=ped_kpa,
            description=f"Pedestrian + light maintenance wheel load ({ped_kpa} kPa, EN 1991-2)",
        ),
    ]
    return StructuralGraph(
        title=f"Concrete Footpath on Winkler Subgrade ({int(length_mm)} x {int(width_mm)} mm)",
        typology="footpath_civil",
        nodes=nodes,
        members=members,
        surfaces=surfaces,
        supports=supports,
        loads=loads,
        metadata={
            "domain": "footpath_civil",
            "footpath_length_mm": length_mm,
            "footpath_width_mm": width_mm,
            "slab_thickness_mm": slab_t_mm,
            "subgrade_ks_kn_m3": ks_kn_m3,
            "q_allow_kpa": q_allow,
            "uniclass_entity": "EF_30",
            "ifc_entity": "IfcRoad",
        },
    )


def _build_primitives_prompt_summary() -> str:
    """Return a concise summary of Midusa's 3-Tier Primitives Registry for LLM graph synthesis."""
    tier1 = "fem_node_0d, fem_truss_1d, fem_beam_column_1d, fem_shell_2d (ShellMITC4), fem_zerolength_link (Winkler), fem_solid_3d_equiv"
    tier2 = "CurveMember, SurfaceMember, PointSupport, CurveSupport, SurfaceSupport, LinkConnection"
    try:
        from engine.primitives.domain_catalog import load_domain_catalog
        cat = load_domain_catalog()
        cat_keys = ", ".join(sorted(cat.keys())[:16])
    except Exception:
        cat_keys = "rc_deck_slab, abutment_wall, abutment_footing, tower_leg_column, tank_deck_beam, footpath_slab_on_grade, winkler_subgrade"
    return (
        f"Tier 1 OpenSeesPy FEM: {tier1}\n"
        f"Tier 2 Analytical Roles: {tier2}\n"
        f"Tier 3 Domain Catalog Components: {cat_keys}"
    )


def _build_steel_canopy_graph(
    brief: str,
    params: dict[str, Any],
    spec: dict[str, Any] | None = None,
) -> StructuralGraph:
    """Build a multi-bay steel canopy (e.g. petrol station forecourt canopy) with columns, cantilevered rafters, purlins, roof bracing, and pad footings."""
    s = spec or {}
    bay_len_raw = s.get("bay_lengths_mm")
    if isinstance(bay_len_raw, list) and bay_len_raw:
        bay_lengths = [max(4000.0, _num(x, 12000.0)) for x in bay_len_raw]
    else:
        col_spacing = max(4000.0, _num(params.get("column_spacing_mm") or params.get("clear_span_mm"), 12000.0))
        bays_x = max(1, min(6, int(_num(s.get("bays_x") or params.get("bays_x"), 2))))
        bay_lengths = [col_spacing] * bays_x

    bays_y = max(1, min(3, int(_num(s.get("bays_y") or params.get("bays_y"), 1))))
    bay_w_raw = s.get("bay_widths_mm")
    if isinstance(bay_w_raw, list) and bay_w_raw:
        bay_widths = [max(3000.0, _num(x, 8000.0)) for x in bay_w_raw]
    else:
        w_tot = max(4000.0, _num(params.get("canopy_width_mm") or params.get("carriageway_width_mm"), 8000.0))
        bay_widths = [w_tot / bays_y] * bays_y

    col_h = max(3500.0, _num(s.get("column_heights_mm") or params.get("clear_height_mm") or params.get("eaves_height_mm"), 5500.0))
    cantilever_mm = max(0.0, _num(s.get("cantilever_mm") or params.get("cantilever_mm"), 2500.0))
    slope_deg = max(0.0, min(15.0, _num(s.get("roof_slope_deg") or params.get("roof_slope_deg"), 3.0)))
    rise_mm = round((sum(bay_widths) * 0.5) * math.tan(math.radians(slope_deg)), 1)

    fy_val = _num(params.get("fy_mpa"), 355.0)
    steel_mat = str(s.get("steel_grade") or params.get("steel_grade") or ("S355" if fy_val >= 340 else "S275"))
    q_allow = max(80.0, _num(s.get("q_allow_kpa") or params.get("q_allow_kpa"), 300.0))
    vb0 = max(18.0, _num(s.get("vb0_m_s") or params.get("vb0_m_s"), 30.0))
    fire_rating = str(s.get("fire_rating") or params.get("fire_rating") or "R60")

    # Build X and Y column grid coordinates
    xs = [0.0]
    for bl in bay_lengths:
        xs.append(xs[-1] + bl)
    ys = [0.0]
    for bw in bay_widths:
        ys.append(ys[-1] + bw)

    nodes: list[StructuralNode] = []
    members: list[StructuralMember] = []
    supports: list[StructuralSupport] = []
    loads: list[StructuralLoad] = []

    base_grid: dict[tuple[int, int], str] = {}
    top_grid: dict[tuple[int, int], str] = {}
    eave_s_grid: dict[int, str] = {}
    eave_n_grid: dict[int, str] = {}

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            bid = f"N_B_{ix}_{iy}"
            tid = f"N_T_{ix}_{iy}"
            base_grid[(ix, iy)] = bid
            top_grid[(ix, iy)] = tid
            z_top = col_h + (rise_mm if (len(ys) > 2 and iy == 1) else 0.0)
            nodes.append(StructuralNode(id=bid, x_mm=x, y_mm=y, z_mm=0.0, restraint="fixed", label=f"Canopy Base ({ix},{iy})"))
            nodes.append(StructuralNode(id=tid, x_mm=x, y_mm=y, z_mm=z_top, restraint="free", label=f"Canopy Top ({ix},{iy})"))
            supports.append(
                StructuralSupport(
                    id=f"F_{ix}_{iy}",
                    node_id=bid,
                    foundation_type="pad_footing",
                    width_mm=1600.0,
                    length_mm=1600.0,
                    depth_mm=500.0,
                    q_allow_kpa=q_allow,
                    primitive_id="canopy_pad_footing",
                    tier1_fem_type="fem_node_0d",
                    uniclass_code="Pr_20_85_10_27",
                    ifc_entity="IfcFooting",
                )
            )
            members.append(
                StructuralMember(
                    id=f"M_COL_{ix}_{iy}",
                    group="COLUMN",
                    start_node=bid,
                    end_node=tid,
                    material=steel_mat,
                    section_type="rhs",
                    width_mm=280.0,
                    depth_mm=280.0,
                    wall_thick_mm=10.0,
                    release="rigid",
                    role="column",
                    primitive_id="steel_canopy_column",
                    tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Pr_20_85_84_68",
                    ifc_entity="IfcColumn",
                )
            )

        # Cantilever eaves overhangs on South (y = -cantilever_mm) and North (y = ys[-1] + cantilever_mm)
        if cantilever_mm > 100.0:
            es_id = f"N_ES_{ix}"
            en_id = f"N_EN_{ix}"
            eave_s_grid[ix] = es_id
            eave_n_grid[ix] = en_id
            nodes.append(StructuralNode(id=es_id, x_mm=x, y_mm=-cantilever_mm, z_mm=col_h, restraint="free", label=f"South Eave {ix}"))
            nodes.append(StructuralNode(id=en_id, x_mm=x, y_mm=ys[-1] + cantilever_mm, z_mm=col_h, restraint="free", label=f"North Eave {ix}"))
            members.append(
                StructuralMember(
                    id=f"M_CANT_S_{ix}", group="RAFTER", start_node=top_grid[(ix, 0)], end_node=es_id,
                    material=steel_mat, section_type="i_section", width_mm=180.0, depth_mm=360.0, wall_thick_mm=10.0,
                    role="beam", primitive_id="steel_cantilever_rafter", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )
            members.append(
                StructuralMember(
                    id=f"M_CANT_N_{ix}", group="RAFTER", start_node=top_grid[(ix, len(ys) - 1)], end_node=en_id,
                    material=steel_mat, section_type="i_section", width_mm=180.0, depth_mm=360.0, wall_thick_mm=10.0,
                    role="beam", primitive_id="steel_cantilever_rafter", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )

    # Transverse rafters across Y bays + longitudinal spine beams/purlins across X bays
    for ix in range(len(xs)):
        for iy in range(len(ys) - 1):
            members.append(
                StructuralMember(
                    id=f"M_RAF_{ix}_{iy}", group="RAFTER", start_node=top_grid[(ix, iy)], end_node=top_grid[(ix, iy + 1)],
                    material=steel_mat, section_type="i_section", width_mm=200.0, depth_mm=400.0, wall_thick_mm=12.0,
                    role="beam", primitive_id="steel_canopy_rafter", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )
    for ix in range(len(xs) - 1):
        for iy in range(len(ys)):
            members.append(
                StructuralMember(
                    id=f"M_LONG_{ix}_{iy}", group="PURLIN_BEAM", start_node=top_grid[(ix, iy)], end_node=top_grid[(ix + 1, iy)],
                    material=steel_mat, section_type="i_section", width_mm=160.0, depth_mm=320.0, wall_thick_mm=9.0,
                    role="girder", primitive_id="steel_longitudinal_beam", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )
        if cantilever_mm > 100.0:
            members.append(
                StructuralMember(
                    id=f"M_FASCIA_S_{ix}", group="PURLIN_BEAM", start_node=eave_s_grid[ix], end_node=eave_s_grid[ix + 1],
                    material=steel_mat, section_type="rhs", width_mm=120.0, depth_mm=200.0, wall_thick_mm=6.0,
                    role="beam", primitive_id="steel_fascia_purlin", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )
            members.append(
                StructuralMember(
                    id=f"M_FASCIA_N_{ix}", group="PURLIN_BEAM", start_node=eave_n_grid[ix], end_node=eave_n_grid[ix + 1],
                    material=steel_mat, section_type="rhs", width_mm=120.0, depth_mm=200.0, wall_thick_mm=6.0,
                    role="beam", primitive_id="steel_fascia_purlin", tier1_fem_type="fem_beam_column_1d",
                    uniclass_code="Ss_20_05_15_70", ifc_entity="IfcBeam",
                )
            )
        # Roof plan diagonal bracing in bay
        members.append(
            StructuralMember(
                id=f"M_BRACE_{ix}", group="BRACE", start_node=top_grid[(ix, 0)], end_node=top_grid[(ix + 1, len(ys) - 1)],
                material=steel_mat, section_type="chs", width_mm=76.1, depth_mm=76.1, wall_thick_mm=4.0,
                release="pinned_ends", role="bracing", primitive_id="steel_roof_bracing", tier1_fem_type="fem_truss_1d",
                uniclass_code="Pr_20_85_84_68", ifc_entity="IfcMember",
            )
        )

    # Canopy roof cladding surface
    roof_corners = [
        eave_s_grid[0] if cantilever_mm > 100.0 else top_grid[(0, 0)],
        eave_s_grid[len(xs) - 1] if cantilever_mm > 100.0 else top_grid[(len(xs) - 1, 0)],
        eave_n_grid[len(xs) - 1] if cantilever_mm > 100.0 else top_grid[(len(xs) - 1, len(ys) - 1)],
        eave_n_grid[0] if cantilever_mm > 100.0 else top_grid[(0, len(ys) - 1)],
    ]
    surfaces = [
        StructuralSurface(
            id="CANOPY_ROOF",
            role="membrane",
            node_ids=roof_corners,
            thickness_mm=8.0,
            material=steel_mat,
            unit_weight_kn_m3=78.5,
            primitive_id="steel_canopy_deck",
            tier1_fem_type="fem_shell_2d",
            uniclass_code="Ss_30_10_30",
            ifc_entity="IfcRoof",
        )
    ]

    total_len_m = sum(bay_lengths) / 1000.0
    total_wid_m = (sum(bay_widths) + 2.0 * cantilever_mm) / 1000.0
    area_m2 = total_len_m * total_wid_m
    dead_kn = round(area_m2 * 0.65, 2)  # roofing + purlins + fascia
    live_kn = round(area_m2 * 0.60, 2)  # EN 1991-1-1 Category H roof imposed load
    qb_kpa = 0.5 * 1.25 * (vb0 ** 2) / 1000.0
    wind_uplift_kn = round(area_m2 * qb_kpa * 1.15, 2)
    wind_horiz_kn = round((total_len_m * 1.1) * qb_kpa * 1.2, 2)

    top_nodes = list(top_grid.values())
    n_top = max(1, len(top_nodes))
    for idx, tid in enumerate(top_nodes, start=1):
        loads.append(StructuralLoad(id=f"LG_{idx}", load_case="G_k", target_type="node", target_id=tid, fz_kn=round(-dead_kn / n_top, 2), description="Canopy roof & steelwork dead load"))
        loads.append(StructuralLoad(id=f"LQ_{idx}", load_case="Q_k", target_type="node", target_id=tid, fz_kn=round(-live_kn / n_top, 2), description="EN 1991-1-1 roof maintenance load (0.60 kPa)"))
        loads.append(StructuralLoad(id=f"LW_{idx}", load_case="W_k", target_type="node", target_id=tid, fy_kn=round(wind_horiz_kn / n_top, 2), fz_kn=round(wind_uplift_kn / n_top, 2), description=f"EN 1991-1-4 canopy wind uplift & fascia drag (vb0={vb0} m/s)"))

    return StructuralGraph(
        title=f"Steel Forecourt Canopy ({int(total_len_m*1000)} x {int(total_wid_m*1000)} mm, H={int(col_h)} mm, {steel_mat})",
        typology="steel_canopy",
        nodes=nodes,
        members=members,
        surfaces=surfaces,
        supports=supports,
        loads=loads,
        metadata={
            "domain": "building",
            "archetype": "steel_canopy",
            "column_spacing_mm": bay_lengths[0],
            "bays_x": len(bay_lengths),
            "bays_y": len(bay_widths),
            "clear_height_mm": col_h,
            "cantilever_mm": cantilever_mm,
            "roof_slope_deg": slope_deg,
            "steel_grade": steel_mat,
            "q_allow_kpa": q_allow,
            "vb0_m_s": vb0,
            "fire_rating": fire_rating,
            "annotations": list(s.get("annotations") or [f"Fire protection: {fire_rating} intumescent", f"Wind vb,0 = {vb0} m/s"]),
            "uniclass_entity": "EF_20_10",
            "ifc_entity": "IfcBuilding",
        },
    )


def _build_parametric_graph_from_spec(
    spec: dict[str, Any],
    brief: str,
    params: dict[str, Any],
) -> StructuralGraph:
    """Build a StructuralGraph from a structured LLM parametric specification."""
    merged = dict(params)
    for k in (
        "clear_span_mm", "carriageway_width_mm", "freeboard_mm", "scour_depth_mm",
        "deck_thickness_mm", "q_allow_kpa", "vb0_m_s", "tank_volume_m3", "tower_height_mm",
        "footpath_length_mm", "footpath_width_mm", "slab_thickness_mm", "subgrade_ks_kn_m3",
        "column_spacing_mm", "clear_height_mm", "cantilever_mm", "roof_slope_deg",
        "steel_grade", "concrete_grade", "fire_rating",
    ):
        if spec.get(k) not in (None, ""):
            merged[k] = spec[k]

    arch = str(spec.get("archetype") or spec.get("typology") or "").lower()
    if "canopy" in arch:
        return _build_steel_canopy_graph(brief, merged, spec=spec)
    if "footpath" in arch or "pavement" in arch:
        return _build_footpath_civil_graph(brief, merged)
    if "footbridge" in arch:
        return _build_pedestrian_footbridge_graph(brief, merged)
    if "bridge" in arch or "culvert" in arch:
        return _build_stream_road_bridge_graph(brief, merged)
    if "tank" in arch or "tower" in arch:
        return _build_water_tank_tower_graph(brief, merged)
    if "container" in arch:
        return _build_container_or_frame_graph(brief, merged, is_container=True)
    return _build_container_or_frame_graph(brief, merged, is_container=False)


def _synthesize_fallback_graph(brief: str, design_basis: dict[str, Any] | None) -> StructuralGraph:
    low = f"{brief} {(design_basis or {}).get('project_summary', '')}".lower()
    params = _extract_param_map(design_basis)
    if any(w in low for w in ("canopy", "petrol", "fuel", "forecourt", "filling station", "service station", "awning", "carport")):
        return _build_steel_canopy_graph(brief, params)
    if any(w in low for w in ("footpath", "sidewalk", "pavement", "walkway", "slab on grade", "winkler")):
        return _build_footpath_civil_graph(brief, params)
    if any(w in low for w in ("footbridge", "pedestrian")):
        return _build_pedestrian_footbridge_graph(brief, params)
    if any(w in low for w in ("stream", "culvert", "road bridge", "vehicular", "single-lane", "rural bridge", "river", "bridge")):
        return _build_stream_road_bridge_graph(brief, params)
    if any(w in low for w in ("tank", "water", "tower", "cistern", "reservoir")):
        return _build_water_tank_tower_graph(brief, params)
    if "container" in low:
        return _build_container_or_frame_graph(brief, params, is_container=True)
    return _build_container_or_frame_graph(brief, params, is_container=False)


def normalize_and_validate_graph(graph: StructuralGraph) -> StructuralGraph:
    """Validate geometry, filter zero-length members, transfer surface loads, and ensure 3D stability."""
    node_map = {n.id: n for n in graph.nodes}

    # 1. Filter invalid / zero-length members
    valid_members: list[StructuralMember] = []
    for m in graph.members:
        if m.start_node == m.end_node:
            continue
        n1, n2 = node_map.get(m.start_node), node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        length = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm))
        if length < 1.0:
            continue
        m.width_mm = max(50.0, float(m.width_mm))
        m.depth_mm = max(50.0, float(m.depth_mm))
        valid_members.append(m)
    graph.members = valid_members

    # 2. Ensure at least one restrained support exists and prevent all-roller rigid-body slide
    restrained = [n for n in graph.nodes if n.restraint != "free"]
    if not restrained and graph.nodes:
        min_z = min(n.z_mm for n in graph.nodes)
        for n in graph.nodes:
            if abs(n.z_mm - min_z) < 10.0:
                n.restraint = "fixed"
        restrained = [n for n in graph.nodes if n.restraint != "free"]
    if restrained and all(n.restraint == "roller" for n in restrained):
        restrained[0].restraint = "pinned"
    sup_nodes = {s.node_id for s in graph.supports}
    for n in graph.nodes:
        if n.restraint != "free" and n.id not in sup_nodes:
            graph.supports.append(
                StructuralSupport(id=f"SUP_{n.id}", node_id=n.id, foundation_type="pad_footing")
            )
    for s in graph.supports:
        s.width_mm = max(600.0, float(s.width_mm))
        s.length_mm = max(600.0, float(s.length_mm))
        s.depth_mm = max(250.0, float(s.depth_mm))
        s.q_allow_kpa = max(50.0, float(s.q_allow_kpa))

    # 3. Transfer surface pressure loads to supporting nodes in SI units (kN)
    surf_map = {s.id: s for s in graph.surfaces}
    expanded_loads: list[StructuralLoad] = []
    for ld in graph.loads:
        if ld.target_type == "surface" and ld.target_id in surf_map and abs(ld.pressure_kpa) > 1e-6:
            surf = surf_map[ld.target_id]
            pts = [node_map[nid] for nid in surf.node_ids if nid in node_map]
            if pts:
                xs = [p.x_mm / 1000.0 for p in pts]
                ys = [p.y_mm / 1000.0 for p in pts]
                area_m2 = max(0.5, (max(xs) - min(xs)) * (max(ys) - min(ys)))
                if surf.role == "tank_vessel" and surf.diameter_mm > 0:
                    area_m2 = math.pi * ((surf.diameter_mm / 2000.0) ** 2)
                total_fz_kn = -abs(ld.pressure_kpa) * area_m2
                per_node_fz = round(total_fz_kn / len(pts), 3)
                for idx, p in enumerate(pts, start=1):
                    expanded_loads.append(
                        StructuralLoad(
                            id=f"{ld.id}_N{idx}",
                            load_case=ld.load_case,
                            target_type="node",
                            target_id=p.id,
                            fz_kn=per_node_fz,
                            description=ld.description or f"Transferred from surface {surf.id} ({ld.pressure_kpa} kPa)",
                        )
                    )
                continue
        expanded_loads.append(ld)
    graph.loads = expanded_loads
    return graph


def synthesize_structural_graph(
    brief: str,
    design_basis: dict[str, Any] | None = None,
    *,
    answers: dict[str, Any] | None = None,
    answered_questions: list[dict[str, Any]] | None = None,
    si_parameters: dict[str, Any] | list[dict[str, Any]] | None = None,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Synthesize a universal SI-metric StructuralGraph from any brief + Design Basis / answers / SI params."""
    clean_brief = (brief or "").strip()
    merged_basis = dict(design_basis or {})
    existing = _extract_param_map(merged_basis)
    if isinstance(si_parameters, dict):
        existing.update(si_parameters)
    elif isinstance(si_parameters, list):
        for p in si_parameters:
            if isinstance(p, dict) and p.get("key"):
                existing[str(p["key"])] = p.get("value")
    if isinstance(answered_questions, list):
        for aq in answered_questions:
            if isinstance(aq, dict) and aq.get("id") and aq.get("answer") not in (None, ""):
                existing[str(aq["id"])] = aq["answer"]
    if isinstance(answers, dict):
        for k, v in answers.items():
            if v not in (None, ""):
                existing[k] = v
    if existing:
        merged_basis["si_parameters"] = [{"key": k, "value": v} for k, v in existing.items()]
    if answered_questions:
        merged_basis["answered_questions"] = answered_questions

    prims_summary = _build_primitives_prompt_summary()
    user_prompt = (
        f"USER BRIEF:\n{clean_brief or 'Structural design'}\n\n"
        f"AVAILABLE 3-TIER PRIMITIVES:\n{prims_summary}\n\n"
        f"CONFIRMED DESIGN BASIS & ANSWERED QUESTIONS (SI METRIC):\n{json.dumps(merged_basis, ensure_ascii=False, indent=2)[:3200]}\n"
    )
    llm_res = call_llm_json(
        GRAPH_SYSTEM_PROMPT,
        user_prompt,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        http_post=http_post,
    )

    if llm_res["ok"] and isinstance(llm_res.get("data"), dict):
        raw_data = llm_res["data"]
        try:
            if raw_data.get("nodes") and raw_data.get("members"):
                graph = normalize_and_validate_graph(StructuralGraph.model_validate(raw_data))
            elif raw_data.get("archetype") or raw_data.get("typology"):
                graph = normalize_and_validate_graph(_build_parametric_graph_from_spec(raw_data, clean_brief, existing))
            else:
                raise ValueError("LLM response missing nodes/members or archetype specification")
            if graph.nodes and graph.members and graph.supports:
                graph.metadata.setdefault("archetype", graph.typology)
                graph.metadata["graph_source"] = "llm"
                return {
                    "graph": graph.model_dump(),
                    "mode": "llm",
                    "graph_source": "llm",
                    "archetype": graph.metadata.get("archetype", graph.typology),
                    "provider": llm_res["provider"],
                    "model": llm_res["model"],
                    "fallback_reason": None,
                }
        except Exception as exc:
            llm_res["error"] = f"LLM StructuralGraph validation failed ({exc}); using deterministic graph synthesizer."

    fallback_graph = normalize_and_validate_graph(_synthesize_fallback_graph(clean_brief, merged_basis))
    fallback_graph.metadata.setdefault("archetype", fallback_graph.typology)
    fallback_graph.metadata["graph_source"] = "deterministic_fallback"
    return {
        "graph": fallback_graph.model_dump(),
        "mode": "deterministic_fallback",
        "graph_source": "deterministic_fallback",
        "archetype": fallback_graph.metadata.get("archetype", fallback_graph.typology),
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "fallback_reason": llm_res.get("error"),
    }
