"""Universal Structural & Spatial Graph Schema and Synthesizer (100% SI Metric, Eurocode-aligned)."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from engine.llm_provider import call_llm_json


class StructuralNode(BaseModel):
    id: str
    x_mm: float
    y_mm: float
    z_mm: float
    restraint: Literal["fixed", "pinned", "roller", "free"] = "free"
    label: str = ""


class StructuralMember(BaseModel):
    id: str
    group: str = "G1"
    start_node: str
    end_node: str
    material: str = "S275"
    section_type: Literal["rect", "circ", "chs", "rhs", "i_section"] = "rhs"
    width_mm: float = 150.0
    depth_mm: float = 150.0
    wall_thick_mm: float = 6.0
    release: Literal["rigid", "pinned_ends", "tension_only"] = "rigid"
    role: Literal[
        "column",
        "beam",
        "bracing",
        "girder",
        "chord",
        "slab_strip",
        "container_frame",
        "pole",
    ] = "beam"


class StructuralSurface(BaseModel):
    id: str
    role: Literal["slab", "deck", "tank_vessel", "footpath", "wall", "membrane"] = "slab"
    node_ids: list[str] = Field(default_factory=list)
    thickness_mm: float = 150.0
    height_mm: float = 0.0
    diameter_mm: float = 0.0
    material: str = "C25/30"
    unit_weight_kn_m3: float = 25.0


class StructuralSupport(BaseModel):
    id: str
    node_id: str
    foundation_type: Literal["pad_footing", "strip_footing", "raft", "anchor"] = "pad_footing"
    width_mm: float = 1200.0
    length_mm: float = 1200.0
    depth_mm: float = 400.0
    q_allow_kpa: float = 150.0


class StructuralLoad(BaseModel):
    id: str
    load_case: Literal["G_k", "Q_k", "W_k", "E_k"] = "G_k"
    target_type: Literal["node", "member", "surface"] = "node"
    target_id: str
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


GRAPH_SYSTEM_PROMPT = """You are Midusa's Structural Graph Architect operating strictly in 100% SI metric units (mm, kN, kPa) under Eurocodes (EN 1990–1998) and Kenya National Building Code 2024. NEVER use imperial units or ACI references.

Generate a complete, physically connected 3D StructuralGraph JSON for the user's structure:
- Coordinates (x_mm, y_mm, z_mm) in mm, Z-up (ground z_mm = 0).
- Support nodes at z_mm = 0 must have restraint "fixed" or "pinned" (or "roller" for bridge expansion ends) and corresponding entries in `supports`.
- Every `start_node` and `end_node` in `members` must reference a valid node id.
- Include realistic `loads` for `G_k` (permanent), `Q_k` (imposed/liquid/pedestrian), and `W_k` (wind) in kN / kPa.
- Never collapse a multi-part structure (tower, bridge, container house, frame) into a single isolated footing.

Return ONLY a valid JSON object matching:
{
  "title": "...",
  "typology": "...",
  "nodes": [{"id": "N1", "x_mm": 0, "y_mm": 0, "z_mm": 0, "restraint": "fixed", "label": "Base 1"}],
  "members": [{"id": "M1", "group": "LEG", "start_node": "N1", "end_node": "N5", "material": "S275", "section_type": "rhs", "width_mm": 120, "depth_mm": 120, "wall_thick_mm": 6, "release": "rigid", "role": "column"}],
  "surfaces": [{"id": "S1", "role": "deck", "node_ids": ["N5", "N6", "N7", "N8"], "thickness_mm": 150, "height_mm": 0, "diameter_mm": 0, "material": "S275", "unit_weight_kn_m3": 78.5}],
  "supports": [{"id": "F1", "node_id": "N1", "foundation_type": "pad_footing", "width_mm": 1200, "length_mm": 1200, "depth_mm": 400, "q_allow_kpa": 150}],
  "loads": [{"id": "L1", "load_case": "Q_k", "target_type": "node", "target_id": "N5", "fx_kn": 0, "fy_kn": 0, "fz_kn": -12.5, "qx_kn_m": 0, "qy_kn_m": 0, "qz_kn_m": 0, "pressure_kpa": 0, "description": "Water load"}]
}"""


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


def _synthesize_fallback_graph(brief: str, design_basis: dict[str, Any] | None) -> StructuralGraph:
    low = f"{brief} {(design_basis or {}).get('project_summary', '')}".lower()
    params = _extract_param_map(design_basis)
    if any(w in low for w in ("tank", "water", "tower", "cistern", "reservoir")):
        return _build_water_tank_tower_graph(brief, params)
    if any(w in low for w in ("footbridge", "bridge", "pedestrian")):
        return _build_pedestrian_footbridge_graph(brief, params)
    if "container" in low:
        return _build_container_or_frame_graph(brief, params, is_container=True)
    return _build_container_or_frame_graph(brief, params, is_container=False)


def synthesize_structural_graph(
    brief: str,
    design_basis: dict[str, Any] | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Synthesize a universal SI-metric StructuralGraph from any brief + Design Basis."""
    clean_brief = (brief or "").strip()
    user_prompt = (
        f"USER BRIEF:\n{clean_brief or 'Structural design'}\n\n"
        f"CONFIRMED DESIGN BASIS (SI METRIC):\n{json.dumps(design_basis or {}, ensure_ascii=False, indent=2)[:2800]}\n"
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
        try:
            graph = StructuralGraph.model_validate(llm_res["data"])
            if graph.nodes and graph.members and graph.supports:
                return {
                    "graph": graph.model_dump(),
                    "mode": "llm",
                    "provider": llm_res["provider"],
                    "model": llm_res["model"],
                    "fallback_reason": None,
                }
        except Exception as exc:
            llm_res["error"] = f"LLM StructuralGraph validation failed ({exc}); using deterministic graph synthesizer."

    fallback_graph = _synthesize_fallback_graph(clean_brief, design_basis)
    return {
        "graph": fallback_graph.model_dump(),
        "mode": "deterministic_fallback",
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "fallback_reason": llm_res.get("error"),
    }
