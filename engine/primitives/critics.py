"""3-Gate Critic Suite for Compositional Structural Graphs (Topology/Ports, Fidelity, OpenSeesPy 3D N-mm-MPa Smoke)."""

from __future__ import annotations

from collections import deque
import math
import re
from typing import Any

from engine.primitives.fem_core import kn_to_n, knm_to_nmm
from engine.primitives.ifc_schema import validate_ifc_entity
from engine.primitives.mesher import mesh_surface_to_quads
from engine.primitives.port_contracts import (
    resolve_end_release,
    validate_link_port_compatibility,
    validate_member_release_for_role,
)
from engine.primitives.section_library import resolve_material_props, resolve_section
from engine.primitives.uniclass_index import validate_uniclass_code
from engine.structural_graph import StructuralGraph


# ---------------------------------------------------------------------------
# Gate 1: Schema, Topology, Port Compatibility & Connected-Component Critic
# ---------------------------------------------------------------------------


def critic_gate1_topology_ports(graph: StructuralGraph) -> tuple[bool, list[str]]:
    """Validate schema invariants, IFC4X3/Uniclass tags, port contracts, and full connectivity to supports."""
    errors: list[str] = list(graph.metadata.get("validation_errors") or [])

    if not graph.nodes:
        errors.append("Gate 1: StructuralGraph has zero nodes.")
    if not graph.members and not graph.surfaces:
        errors.append("Gate 1: StructuralGraph has neither 1D members nor 2D surfaces.")

    ok_fac, msg_fac = validate_ifc_entity(graph.ifc_facility_type)
    if not ok_fac:
        errors.append(f"Gate 1: Invalid ifc_facility_type '{graph.ifc_facility_type}': {msg_fac}")

    node_map = {n.id: n for n in graph.nodes}

    # Member checks
    for m in graph.members:
        if m.start_node not in node_map:
            errors.append(f"Gate 1: Member '{m.id}' references missing start_node '{m.start_node}'.")
            continue
        if m.end_node not in node_map:
            errors.append(f"Gate 1: Member '{m.id}' references missing end_node '{m.end_node}'.")
            continue
        if m.start_node == m.end_node:
            errors.append(f"Gate 1: Member '{m.id}' has identical start and end node '{m.start_node}'.")
            continue
        n1, n2 = node_map[m.start_node], node_map[m.end_node]
        length = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm))
        if length < 1.0:
            errors.append(f"Gate 1: Member '{m.id}' is zero-length ({length:.3f} mm < 1.0 mm).")

        if m.ifc_entity:
            ok_i, msg_i = validate_ifc_entity(m.ifc_entity, m.ifc_predefined_type)
            if not ok_i:
                errors.append(f"Gate 1: Member '{m.id}' invalid IFC entity: {msg_i}")
        if m.uniclass_code and not validate_uniclass_code(m.uniclass_code):
            errors.append(f"Gate 1: Member '{m.id}' invalid Uniclass code '{m.uniclass_code}'.")

        rel_ok, rel_msg = validate_member_release_for_role(m.role, m.end_release or m.release)
        if not rel_ok:
            errors.append(f"Gate 1: Member '{m.id}' release mismatch: {rel_msg}")

    # Surface checks
    for s in graph.surfaces:
        if len(s.node_ids) < 3:
            errors.append(f"Gate 1: Surface '{s.id}' has fewer than 3 boundary nodes.")
        for nid in s.node_ids:
            if nid not in node_map:
                errors.append(f"Gate 1: Surface '{s.id}' references missing node '{nid}'.")
        if s.ifc_entity:
            ok_i, msg_i = validate_ifc_entity(s.ifc_entity, s.ifc_predefined_type)
            if not ok_i:
                errors.append(f"Gate 1: Surface '{s.id}' invalid IFC entity: {msg_i}")
        if s.uniclass_code and not validate_uniclass_code(s.uniclass_code):
            errors.append(f"Gate 1: Surface '{s.id}' invalid Uniclass code '{s.uniclass_code}'.")

    # Link checks
    for lnk in graph.links:
        if lnk.node_a not in node_map:
            errors.append(f"Gate 1: Link '{lnk.id}' references missing node_a '{lnk.node_a}'.")
        if lnk.node_b not in node_map:
            errors.append(f"Gate 1: Link '{lnk.id}' references missing node_b '{lnk.node_b}'.")
        ok_p, msg_p = validate_link_port_compatibility(lnk.link_type, lnk.port_a, lnk.port_b, lnk.axis)
        if not ok_p:
            errors.append(f"Gate 1: Link '{lnk.id}' port contract error: {msg_p}")

    # Support checks
    for sup in graph.supports:
        if sup.node_id not in node_map:
            errors.append(f"Gate 1: Support '{sup.id}' references missing node '{sup.node_id}'.")
        if sup.ifc_entity:
            ok_i, msg_i = validate_ifc_entity(sup.ifc_entity, sup.ifc_predefined_type)
            if not ok_i:
                errors.append(f"Gate 1: Support '{sup.id}' invalid IFC entity: {msg_i}")

    # Load target checks (catch dangling surface/member/node targets silently dropped by solvers)
    surf_id_set = {s.id for s in graph.surfaces}
    member_id_set = {m.id for m in graph.members}
    for ld in graph.loads:
        if ld.target_type == "node" and ld.target_id not in node_map:
            errors.append(f"Gate 1: Load '{ld.id}' targets missing node '{ld.target_id}'.")
        elif ld.target_type == "member" and ld.target_id not in member_id_set:
            errors.append(f"Gate 1: Load '{ld.id}' targets missing member '{ld.target_id}'.")
        elif ld.target_type == "surface" and ld.target_id not in surf_id_set:
            errors.append(
                f"Gate 1: Load '{ld.id}' targets surface '{ld.target_id}', which is not in surfaces {sorted(surf_id_set)}. "
                f"If targeting a member or node, set target_type='member' or 'node' with udl_member_kn_m / point_force_kn."
            )

    # BFS/DFS connected-component check from supported nodes
    adj: dict[str, set[str]] = {nid: set() for nid in node_map}
    active_nodes: set[str] = set()
    for m in graph.members:
        if m.start_node in node_map and m.end_node in node_map:
            adj[m.start_node].add(m.end_node)
            adj[m.end_node].add(m.start_node)
            active_nodes.add(m.start_node)
            active_nodes.add(m.end_node)
    for lnk in graph.links:
        if lnk.node_a in node_map and lnk.node_b in node_map:
            adj[lnk.node_a].add(lnk.node_b)
            adj[lnk.node_b].add(lnk.node_a)
            active_nodes.add(lnk.node_a)
            active_nodes.add(lnk.node_b)
    for s in graph.surfaces:
        valid_s = [nid for nid in s.node_ids if nid in node_map]
        for i, nid in enumerate(valid_s):
            active_nodes.add(nid)
            nxt = valid_s[(i + 1) % len(valid_s)]
            adj[nid].add(nxt)
            adj[nxt].add(nid)

    surf_node_map = {s.id: [nid for nid in s.node_ids if nid in node_map] for s in graph.surfaces}
    # Validate surface opening bounds against host panel dimensions
    for s in graph.surfaces:
        ops = getattr(s, "openings", None) or []
        if not ops or len(s.node_ids) < 3:
            continue
        pts = [node_map[nid] for nid in s.node_ids if nid in node_map]
        if len(pts) < 3:
            continue
        p0, p1, p_last = pts[0], pts[1], pts[-1]
        ux, uy, uz = p1.x_mm - p0.x_mm, p1.y_mm - p0.y_mm, p1.z_mm - p0.z_mm
        vx, vy, vz = p_last.x_mm - p0.x_mm, p_last.y_mm - p0.y_mm, p_last.z_mm - p0.z_mm
        lu_mm = math.sqrt(ux * ux + uy * uy + uz * uz)
        if lu_mm < 1e-3:
            continue
        ud = (ux / lu_mm, uy / lu_mm, uz / lu_mm)
        v_par = vx * ud[0] + vy * ud[1] + vz * ud[2]
        ox, oy, oz = vx - v_par * ud[0], vy - v_par * ud[1], vz - v_par * ud[2]
        lv_mm = math.sqrt(ox * ox + oy * oy + oz * oz)
        for op in ops:
            if isinstance(op, dict):
                op_id = op.get("id", "opening")
                u0 = float(op.get("u_mm", 0.0) or 0.0)
                v0 = float(op.get("v_mm", 0.0) or 0.0)
                ow = float(op.get("width_mm", 0.0) or 0.0)
                oh = float(op.get("height_mm", 0.0) or 0.0)
            else:
                op_id = getattr(op, "id", "opening")
                u0 = float(getattr(op, "u_mm", 0.0) or 0.0)
                v0 = float(getattr(op, "v_mm", 0.0) or 0.0)
                ow = float(getattr(op, "width_mm", 0.0) or 0.0)
                oh = float(getattr(op, "height_mm", 0.0) or 0.0)
            if u0 < -1.0 or v0 < -1.0 or ow <= 0.0 or oh <= 0.0 or (u0 + ow) > lu_mm + 2.0 or (v0 + oh) > lv_mm + 2.0:
                errors.append(
                    f"Gate 1: Surface '{s.id}' opening '{op_id}' bounds "
                    f"[u={u0:.0f}..{u0 + ow:.0f}, v={v0:.0f}..{v0 + oh:.0f}] mm exceed host surface "
                    f"dimensions ({lu_mm:.0f} x {lv_mm:.0f} mm). Ensure host panel corner nodes span the "
                    f"full width/height and opening fits inside."
                )

    # Validate shallow foundation depth sanity (avoid swapped length/depth dimensions)
    for sup in graph.supports:
        ftype = (sup.foundation_type or "pad_footing").lower()
        if ftype != "pile_group" and float(sup.depth_mm or 0.0) > 3000.0:
            errors.append(
                f"Gate 1: Shallow support '{sup.id}' ({ftype}) has unrealistic vertical thickness "
                f"depth_mm={sup.depth_mm:.0f} mm (> 3000 mm). Remember dimensions_mm is "
                f"[width_x_mm, length_y_mm, thickness_depth_z_mm]."
            )

    mem_node_map = {
        m.id: [nid for nid in (m.start_node, m.end_node) if nid in node_map]
        for m in graph.members
    }
    supported_seeds: set[str] = {n.id for n in graph.nodes if n.restraint != "free"}
    for sup in graph.supports:
        if sup.node_id in node_map:
            supported_seeds.add(sup.node_id)
        for tref in getattr(sup, "target_refs", None) or []:
            if tref in node_map:
                supported_seeds.add(tref)
            elif tref in surf_node_map:
                supported_seeds.update(surf_node_map[tref])
            elif tref in mem_node_map:
                supported_seeds.update(mem_node_map[tref])

    if not supported_seeds:
        errors.append("Gate 1: Graph has zero supported/restrained nodes (no load path to ground).")
    else:
        visited: set[str] = set(supported_seeds)
        q: deque[str] = deque(supported_seeds)
        while q:
            cur = q.popleft()
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        disconnected = sorted(active_nodes - visited)
        if disconnected:
            # Group disconnected nodes into sub-assemblies for clear remediation diagnostics
            remaining = set(disconnected)
            components: list[list[str]] = []
            while remaining:
                seed = min(remaining)
                comp: list[str] = []
                cq: deque[str] = deque([seed])
                remaining.remove(seed)
                while cq:
                    cur = cq.popleft()
                    comp.append(cur)
                    for nb in adj.get(cur, ()):
                        if nb in remaining:
                            remaining.remove(nb)
                            cq.append(nb)
                components.append(sorted(comp))

            comp_summaries: list[str] = []
            for cidx, comp in enumerate(components[:4], start=1):
                cset = set(comp)
                roles = sorted(
                    {m.role for m in graph.members if m.start_node in cset or m.end_node in cset}
                    | {s.role for s in graph.surfaces if any(nid in cset for nid in s.node_ids)}
                )
                xs = [node_map[nid].x_mm for nid in comp if nid in node_map]
                ys = [node_map[nid].y_mm for nid in comp if nid in node_map]
                zs = [node_map[nid].z_mm for nid in comp if nid in node_map]
                bbox = (
                    f"X=[{min(xs):.0f}..{max(xs):.0f}], Y=[{min(ys):.0f}..{max(ys):.0f}], Z=[{min(zs):.0f}..{max(zs):.0f}] mm"
                    if xs else ""
                )
                comp_summaries.append(
                    f"sub-assembly #{cidx} ({len(comp)} nodes {comp[:6]}, roles={roles or ['node']}, {bbox})"
                )
            nearest_hint = ""
            supported_active = active_nodes & visited
            if supported_active and disconnected:
                best_pair: tuple[float, str, str] | None = None
                for dn in disconnected:
                    nd_d = node_map.get(dn)
                    if nd_d is None:
                        continue
                    for sn in supported_active:
                        nd_s = node_map.get(sn)
                        if nd_s is None:
                            continue
                        dist = math.dist((nd_d.x_mm, nd_d.y_mm, nd_d.z_mm), (nd_s.x_mm, nd_s.y_mm, nd_s.z_mm))
                        if best_pair is None or dist < best_pair[0]:
                            best_pair = (dist, dn, sn)
                if best_pair is not None:
                    d_mm, dn, sn = best_pair
                    nd_d, nd_s = node_map[dn], node_map[sn]
                    nearest_hint = (
                        f" Nearest supported pair: floating '{dn}'@[{nd_d.x_mm:.0f},{nd_d.y_mm:.0f},{nd_d.z_mm:.0f}] "
                        f"<-> supported '{sn}'@[{nd_s.x_mm:.0f},{nd_s.y_mm:.0f},{nd_s.z_mm:.0f}] (dist={d_mm:.0f} mm)."
                    )
            errors.append(
                f"Gate 1: Found {len(disconnected)} floating/disconnected structural node(s) with no path to any support "
                f"({'; '.join(comp_summaries)}). Every independent sub-assembly must have its own load path to ground "
                f"via `place_support` on its base nodes or `connection_link` joining it to a supported assembly "
                f"(for edge beams/kerbs/upstands on a slab or deck, either share the host slab edge nodes or connect them "
                f"downward with vertical members/links).{nearest_hint}"
            )

        # Check for dead-end connection_link endpoints (orphan nodes with no member/surface/support/other-link)
        non_link_deg: dict[str, int] = {n.id: 0 for n in graph.nodes}
        for m in graph.members:
            if m.start_node in non_link_deg:
                non_link_deg[m.start_node] += 1
            if m.end_node in non_link_deg:
                non_link_deg[m.end_node] += 1
        for sf in graph.surfaces:
            for nid in sf.node_ids:
                if nid in non_link_deg:
                    non_link_deg[nid] += 1
        link_count_per_node: dict[str, int] = {}
        for lnk in graph.links:
            link_count_per_node[lnk.node_a] = link_count_per_node.get(lnk.node_a, 0) + 1
            link_count_per_node[lnk.node_b] = link_count_per_node.get(lnk.node_b, 0) + 1
        for lnk in graph.links:
            for ep in (lnk.node_a, lnk.node_b):
                if "_SLAVE_" in ep:
                    continue
                if ep not in supported_seeds and non_link_deg.get(ep, 0) == 0 and link_count_per_node.get(ep, 0) <= 1:
                    nd_ep = node_map.get(ep)
                    cstr = f"@[{nd_ep.x_mm:.0f},{nd_ep.y_mm:.0f},{nd_ep.z_mm:.0f}]" if nd_ep else ""
                    errors.append(
                        f"Gate 1: Connection link '{lnk.id}' ({lnk.link_type}) endpoint '{ep}'{cstr} is a dead-end orphan "
                        f"(zero attached members, surfaces, or supports). Connect '{lnk.id}' directly between active structural "
                        f"nodes on each sub-assembly (rather than an unused `place_nodes` point)."
                    )

        # Check for isolated/unused support nodes (degree 0 in members/links/surfaces)
        unused_sups = sorted(nid for nid in supported_seeds if not adj.get(nid))
        if unused_sups:
            u_desc = [
                f"{nid}@{[round(node_map[nid].x_mm), round(node_map[nid].y_mm), round(node_map[nid].z_mm)]}"
                if nid in node_map else nid
                for nid in unused_sups[:6]
            ]
            errors.append(
                f"Gate 1: Found {len(unused_sups)} supported/foundation node(s) with zero connected members, links, or surfaces "
                f"({', '.join(u_desc)}). Every support node must connect to the structure above (e.g. via columns, walls, "
                f"abutment stems, pedestals, or links) so all corners/ends share load."
            )

    # Deduplicate errors preserving order
    deduped = list(dict.fromkeys(errors))
    return len(deduped) == 0, deduped


# ---------------------------------------------------------------------------
# Gate 2: Fidelity Critic
# ---------------------------------------------------------------------------


def _match_material_token(req: str, present_materials: set[str]) -> bool:
    rl = req.strip().lower()
    req_conc = re.match(r"^c(\d{2})/\d{2}$", rl)
    req_steel = re.match(r"^s(\d{3})", rl)
    for pm in present_materials:
        pml = pm.lower()
        if rl in pml or pml in rl:
            return True
        if req_conc:
            pm_conc = re.match(r"^c(\d{2})/\d{2}", pml)
            if pm_conc and int(pm_conc.group(1)) >= int(req_conc.group(1)):
                return True
        if req_steel:
            pm_steel = re.match(r"^s(\d{3})", pml)
            if pm_steel and int(pm_steel.group(1)) >= int(req_steel.group(1)):
                return True
        if rl == "concrete" and any(k in pml for k in ("c20", "c25", "c30", "c35", "c40", "rc", "conc")):
            return True
        if rl == "steel" and any(k in pml for k in ("s235", "s275", "s355", "s460", "steel", "corten")):
            return True
        if rl == "timber" and any(k in pml for k in ("c16", "c24", "gl24", "gl28", "timber", "wood")):
            return True
        if rl in {"aluminium", "aluminum"} and any(k in pml for k in ("6082", "6061", "alu", "en aw")):
            return True
    return False


def _bounds_pair(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return float(val[0]), float(val[1])
    if isinstance(val, dict) and ("min" in val or "max" in val):
        return float(val.get("min", 0.0)), float(val.get("max", 1e9))
    return None


_SURFACE_ROLE_SYNONYMS: dict[str, set[str]] = {
    "shear_wall": {"shear_wall", "core_wall", "shear_core", "wall"},
    "retaining_wall": {"retaining_wall", "wall", "abutment", "abutment_wall"},
    "abutment_wall": {"abutment_wall", "abutment", "wall", "retaining_wall"},
    "wall": {"wall", "wall_panel", "shear_wall", "core_wall", "cladding", "retaining_wall"},
    "slab": {"slab", "floor_slab", "deck", "roof_slab", "roof"},
    "roof": {"roof", "roof_slab", "roof_panel", "slab", "deck"},
    "deck": {"deck", "bridge_deck", "slab"},
    "tank_wall": {"tank_wall", "tank_vessel", "wall"},
    "tank_base": {"tank_base", "slab", "raft", "base"},
}


def critic_gate2_fidelity(
    graph: StructuralGraph,
    fidelity_contract: dict[str, Any] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify assembled graph matches requested bounds, storeys, materials, foundations, roles, and answers."""
    if not fidelity_contract:
        return True, [], {"checked": False}

    errors: list[str] = []
    xs = [n.x_mm for n in graph.nodes] or [0.0]
    ys = [n.y_mm for n in graph.nodes] or [0.0]
    zs = [n.z_mm for n in graph.nodes] or [0.0]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    span_z = max(zs) - min(zs)

    for key, actual, axis_name in (
        ("x_bounds_mm", span_x, "X span"),
        ("x_span_mm", span_x, "X span"),
        ("y_bounds_mm", span_y, "Y span"),
        ("y_span_mm", span_y, "Y span"),
        ("z_bounds_mm", span_z, "Z height"),
        ("z_height_mm", span_z, "Z height"),
    ):
        if key in fidelity_contract:
            rng = _bounds_pair(fidelity_contract[key])
            if rng is not None and not (rng[0] - 1e-3 <= actual <= rng[1] + 1e-3):
                errors.append(
                    f"Gate 2: Expected {axis_name} in [{rng[0]:g}, {rng[1]:g}] mm, got {actual:g} mm."
                )

    # Levels / storeys check
    distinct_z = sorted({round(n.z_mm, 1) for n in graph.nodes})
    level_count = len(graph.levels) if graph.levels else len(distinct_z)
    storey_count = max(0, level_count - 1) if level_count > 1 else 0

    if fidelity_contract.get("min_levels") is not None:
        ml = int(fidelity_contract["min_levels"])
        if level_count < ml:
            errors.append(f"Gate 2: Expected at least {ml} levels, got {level_count}.")
    if fidelity_contract.get("expected_levels") is not None:
        el = int(fidelity_contract["expected_levels"])
        if level_count != el:
            errors.append(f"Gate 2: Expected {el} levels, got {level_count}.")
    if fidelity_contract.get("min_storeys") is not None:
        ms = int(fidelity_contract["min_storeys"])
        if storey_count < ms:
            errors.append(f"Gate 2: Expected at least {ms} storeys, got {storey_count} (Z height {span_z:g} mm).")
    if fidelity_contract.get("expected_storeys") is not None:
        es = int(fidelity_contract["expected_storeys"])
        if storey_count != es:
            errors.append(f"Gate 2: Expected {es} storeys, got {storey_count} (Z height {span_z:g} mm).")

    # Materials check
    present_mats = {m.material for m in graph.members} | {s.material for s in graph.surfaces}
    if graph.supports:
        mdefs = (graph.metadata or {}).get("material_defs") or {}
        if isinstance(mdefs, dict):
            for mv in mdefs.values():
                if isinstance(mv, dict) and mv.get("grade"):
                    present_mats.add(str(mv["grade"]))
                elif isinstance(mv, str) and mv.strip():
                    present_mats.add(mv.strip())
    for req_mat in fidelity_contract.get("required_materials") or []:
        if not _match_material_token(str(req_mat), present_mats):
            errors.append(f"Gate 2: Required material '{req_mat}' not found (present: {sorted(present_mats)}).")

    # Foundation types check
    present_fnds = {s.foundation_type.lower() for s in graph.supports}
    for req_fnd in fidelity_contract.get("required_foundation_types") or []:
        if str(req_fnd).strip().lower() not in present_fnds:
            errors.append(f"Gate 2: Required foundation type '{req_fnd}' not found (present: {sorted(present_fnds)}).")

    # Roles check
    present_roles = {m.role.lower() for m in graph.members} | {sf.role.lower() for sf in graph.surfaces}
    for req_role in fidelity_contract.get("required_roles") or []:
        if str(req_role).strip().lower() not in present_roles:
            errors.append(f"Gate 2: Required structural role '{req_role}' not found (present: {sorted(present_roles)}).")

    # Link types check
    present_links = {lnk.link_type.lower() for lnk in graph.links}
    for req_lnk in fidelity_contract.get("required_link_types") or []:
        if str(req_lnk).strip().lower() not in present_links:
            errors.append(f"Gate 2: Required connection_link type '{req_lnk}' not found (present: {sorted(present_links)}).")

    # IFC facility check
    req_fac = fidelity_contract.get("required_ifc_facility")
    if req_fac and str(req_fac).strip() != graph.ifc_facility_type:
        errors.append(f"Gate 2: Expected ifc_facility_type '{req_fac}', got '{graph.ifc_facility_type}'.")

    # Counts & required surface roles / openings
    if fidelity_contract.get("min_members") is not None and len(graph.members) < int(fidelity_contract["min_members"]):
        errors.append(f"Gate 2: Expected >= {fidelity_contract['min_members']} members, got {len(graph.members)}.")
    if fidelity_contract.get("min_surfaces") is not None and len(graph.surfaces) < int(fidelity_contract["min_surfaces"]):
        errors.append(f"Gate 2: Expected >= {fidelity_contract['min_surfaces']} surfaces, got {len(graph.surfaces)}.")

    present_surface_roles = {sf.role.strip().lower() for sf in graph.surfaces}
    for req_sr in fidelity_contract.get("required_surface_roles") or []:
        sr_key = str(req_sr).strip().lower()
        syns = _SURFACE_ROLE_SYNONYMS.get(sr_key, {sr_key})
        matched = bool(present_surface_roles & syns)
        if not matched and sr_key == "shear_wall":
            matched = any(
                (sf.ifc_entity or "").lower() == "ifcwall" or "core" in sf.id.lower() or "shear" in sf.id.lower()
                for sf in graph.surfaces
            )
        if not matched:
            errors.append(
                f"Gate 2: Missing required 2D surface_panel for role '{sr_key}' (allowed surface roles: {sorted(syns)}; "
                f"present surfaces: {sorted(present_surface_roles) or 'none'}). Model {sr_key} with `surface_panel`, not bare 1D members."
            )

    actual_openings = max(len(graph.openings), sum(len(sf.openings) for sf in graph.surfaces))
    if fidelity_contract.get("min_openings") is not None and actual_openings < int(fidelity_contract["min_openings"]):
        errors.append(f"Gate 2: Expected >= {fidelity_contract['min_openings']} surface opening cutout(s), got {actual_openings}.")

    # Planar-collapse guard
    if fidelity_contract.get("require_3d_extents") and min(span_x, span_y) < 1.0:
        errors.append(
            f"Gate 2: Planar-collapse detected — 3D extents were requested, but node bounding box is flat "
            f"(span_x={span_x:g} mm, span_y={span_y:g} mm)."
        )

    # Required actions & load-axis plausibility
    node_lookup_g2 = {n.id: n for n in graph.nodes}
    surf_lookup_g2 = {s.id: s for s in graph.surfaces}
    min_z_all = min(zs)
    horiz_surf_ids: set[str] = set()
    vert_surf_ids: set[str] = set()
    ground_slab_ids: set[str] = set()
    for sf in graph.surfaces:
        pts = [node_lookup_g2[nid] for nid in sf.node_ids if nid in node_lookup_g2]
        if pts:
            dx_s = max(p.x_mm for p in pts) - min(p.x_mm for p in pts)
            dy_s = max(p.y_mm for p in pts) - min(p.y_mm for p in pts)
            dz_s = max(p.z_mm for p in pts) - min(p.z_mm for p in pts)
            max_z_s = max(p.z_mm for p in pts)
            if dz_s > 0.5 * max(dx_s, dy_s, 1.0):
                vert_surf_ids.add(sf.id)
            else:
                horiz_surf_ids.add(sf.id)
                if abs(max_z_s - min_z_all) < 100.0 and dz_s < 50.0 and sf.role.lower() in {"slab", "foundation", "footing", "raft"}:
                    ground_slab_ids.add(sf.id)

    def _is_horiz_load(ld) -> bool:
        if abs(ld.fx_kn) + abs(ld.fy_kn) + abs(ld.qx_kn_m) + abs(ld.qy_kn_m) > 1e-6:
            return True
        if ld.target_type == "surface" and ld.target_id in vert_surf_ids and abs(ld.pressure_kpa) > 1e-6:
            return True
        return False

    actions_present: list[str] = []
    wind_loads = [
        ld for ld in graph.loads
        if ld.load_case.upper().startswith("W")
        or "wind" in f"{ld.id} {ld.load_case_tag} {ld.description}".lower()
    ]
    if wind_loads:
        actions_present.append("wind")
    seis_loads = [
        ld for ld in graph.loads
        if ld.load_case.upper().startswith("E")
        or any(tok in f"{ld.id} {ld.load_case_tag} {ld.description}".lower() for tok in ("seismic", "eq_", "earthquake"))
    ]
    if seis_loads:
        actions_present.append("seismic")
    horiz_loads = [ld for ld in graph.loads if _is_horiz_load(ld)]
    if horiz_loads:
        actions_present.append("horizontal_action")
    traffic_loads = [
        ld for ld in graph.loads
        if ld.load_case.upper().startswith("Q")
        and (
            any(tok in f"{ld.id} {ld.description}".lower() for tok in ("lm1", "lm2", "traffic", "tandem", "axle", "kerb"))
            or (ld.target_type == "surface" and surf_lookup_g2.get(ld.target_id) and surf_lookup_g2[ld.target_id].role.lower() == "deck")
        )
    ]
    if traffic_loads:
        actions_present.append("traffic")

    for req_act in fidelity_contract.get("required_actions") or []:
        act = str(req_act).strip().lower()
        if act == "wind":
            if not wind_loads:
                errors.append("Gate 2: Required wind action ('W_k') not found in loads.")
            else:
                valid_wind = [
                    ld for ld in wind_loads
                    if _is_horiz_load(ld)
                    or (
                        ld.target_type == "surface"
                        and ld.target_id in horiz_surf_ids
                        and ld.target_id not in ground_slab_ids
                        and abs(ld.pressure_kpa) > 1e-6
                    )
                ]
                if not valid_wind:
                    errors.append(
                        "Gate 2: Wind load(s) found, but none act horizontally (X/Y) or on an elevated wall/roof surface "
                        "(do not apply wind pressure vertically downward onto a ground slab/track)."
                    )
        elif act == "seismic":
            if not seis_loads:
                errors.append("Gate 2: Required seismic action ('E_k') not found in loads.")
            elif not any(_is_horiz_load(ld) for ld in seis_loads):
                errors.append(
                    "Gate 2: Seismic load(s) 'E_k' found, but none have a non-zero horizontal (X or Y) force component."
                )
        elif act == "traffic":
            if not traffic_loads:
                errors.append("Gate 2: Required traffic/bridge live load (LM1/LM2 or deck Q_k) not found in loads.")
        elif act == "lateral_push":
            if not any(_is_horiz_load(ld) for ld in graph.loads if ld.load_case.upper().startswith("Q")):
                errors.append(
                    "Gate 2: Required horizontal push/collision load ('Q_k' with non-zero X or Y force) not found in loads."
                )
        elif act == "hydrostatic":
            has_hydro = any(
                any(tok in f"{ld.id} {ld.description}".lower() for tok in ("hydro", "water", "liquid", "fluid"))
                or (ld.target_type == "surface" and surf_lookup_g2.get(ld.target_id) and "tank" in surf_lookup_g2[ld.target_id].role.lower())
                for ld in graph.loads
            )
            if not has_hydro:
                errors.append("Gate 2: Required hydrostatic/liquid pressure load not found in loads.")

    # must_honor_answers
    mha = fidelity_contract.get("must_honor_answers")
    if isinstance(mha, dict):
        for k, v in mha.items():
            kl = k.lower()
            if kl in {"storeys", "num_storeys", "storey_count"} and v is not None:
                m_dig = re.search(r"(\d+)", str(v))
                if m_dig and storey_count < int(m_dig.group(1)):
                    errors.append(f"Gate 2: Answered {k}={v}, but graph has only {storey_count} storeys.")
            elif kl in {"foundation_type"} and v:
                vl = str(v).strip().lower()
                fnd_canon = vl
                if "pile" in vl:
                    fnd_canon = "pile_group"
                elif "ballast" in vl:
                    fnd_canon = "ballast_block"
                elif "winkler" in vl:
                    fnd_canon = "winkler_bed"
                elif "raft" in vl or "mat" in vl:
                    fnd_canon = "raft_foundation"
                elif "pad" in vl or "pedestal" in vl:
                    fnd_canon = "pad_footing"
                elif "strip" in vl:
                    fnd_canon = "strip_footing"
                elif "peg" in vl or "anchor" in vl:
                    fnd_canon = "anchor_peg"
                if fnd_canon not in present_fnds and vl not in present_fnds:
                    errors.append(f"Gate 2: Answered {k}='{v}', but graph supports are {sorted(present_fnds)}.")
            elif kl in {"q_allow_kpa"} and v is not None and graph.supports:
                m_fl = re.search(r"(-?\d+(?:\.\d+)?)", str(v))
                if m_fl:
                    target_q = float(m_fl.group(1))
                    if not any(abs(s.q_allow_kpa - target_q) <= max(5.0, 0.1 * target_q) for s in graph.supports):
                        errors.append(f"Gate 2: Answered q_allow_kpa={target_q}, not reflected in support q_allow_kpa.")

    report = {
        "checked": True,
        "passed": len(errors) == 0,
        "span_x_mm": round(span_x, 1),
        "span_y_mm": round(span_y, 1),
        "span_z_mm": round(span_z, 1),
        "level_count": level_count,
        "storey_count": storey_count,
        "materials_present": sorted(present_mats),
        "foundation_types_present": sorted(present_fnds),
        "link_types_present": sorted(present_links),
        "surface_roles_present": sorted(present_surface_roles),
        "openings_count": actual_openings,
        "actions_present": sorted(set(actions_present)),
        "errors": errors,
    }
    return len(errors) == 0, errors, report


# ---------------------------------------------------------------------------
# Gate 3: OpenSeesPy 3D (-ndm 3 -ndf 6, N / mm / MPa) Stability & Equilibrium Smoke Critic
# ---------------------------------------------------------------------------


def _select_transf_tag(dx: float, dy: float, dz: float) -> int:
    """Select an OpenSeesPy geomTransf tag whose reference vector is never parallel to the element axis."""
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9:
        return 2
    horiz = math.sqrt(dx * dx + dy * dy)
    # Tag 1 uses v=(1,0,0) for vertical/near-vertical elements; tag 2 uses v=(0,0,1) otherwise.
    return 1 if (horiz / length) < 0.05 else 2


def critic_gate3_opensees_smoke(graph: StructuralGraph) -> tuple[bool, list[str], dict[str, Any]]:
    """Build 3D OpenSeesPy model in canonical N/mm/MPa units and verify stability & vertical equilibrium."""
    import openseespy.opensees as ops

    node_map = {n.id: n for n in graph.nodes}
    if not node_map:
        return False, ["Gate 3: Empty graph has no nodes to solve."], {}

    errors: list[str] = []
    max_disp_mm = 0.0
    max_disp_node = ""
    sum_fz_applied_n = 0.0
    sum_rz_reaction_n = 0.0
    analyze_rc = -1

    try:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)

        nid_to_tag: dict[str, int] = {}
        next_node_tag = 1

        def _get_or_add_node(nid: str, x: float, y: float, z: float, restraint: str = "free") -> int:
            nonlocal next_node_tag
            if nid in nid_to_tag:
                return nid_to_tag[nid]
            tag = next_node_tag
            next_node_tag += 1
            nid_to_tag[nid] = tag
            ops.node(tag, float(x), float(y), float(z))
            if restraint == "fixed":
                ops.fix(tag, 1, 1, 1, 1, 1, 1)
            elif restraint == "pinned":
                ops.fix(tag, 1, 1, 1, 0, 0, 0)
            elif restraint == "roller":
                ops.fix(tag, 0, 1, 1, 0, 0, 0)
            return tag

        active_ele_nodes: set[str] = set()
        for m in graph.members:
            active_ele_nodes.add(m.start_node)
            active_ele_nodes.add(m.end_node)
        for lnk in graph.links:
            active_ele_nodes.add(lnk.node_a)
            active_ele_nodes.add(lnk.node_b)
        for sf in graph.surfaces:
            if len(sf.node_ids) == 4 and sf.thickness_mm > 0:
                active_ele_nodes.update(sf.node_ids)

        restrained_tags: set[int] = set()
        for n in graph.nodes:
            eff_restraint = n.restraint if n.id in active_ele_nodes else "fixed"
            t = _get_or_add_node(n.id, n.x_mm, n.y_mm, n.z_mm, eff_restraint)
            if n.restraint != "free":
                restrained_tags.add(t)

        # Track rotational participation (nodes connected to elasticBeamColumn or ShellMITC4)
        rotational_nodes: set[str] = set()
        for m in graph.members:
            rel = resolve_end_release(m.end_release or m.release)
            if rel.preset not in {"axial_only", "tension_only", "compression_only", "pinned", "pinned_ends"}:
                rotational_nodes.add(m.start_node)
                rotational_nodes.add(m.end_node)

        # Geometric transformations (N, mm, MPa)
        ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)  # Vertical columns
        ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)  # Beams / inclined members

        ele_tag = 1
        mat_tag = 1
        sec_tag = 1

        member_udl_map: dict[str, tuple[float, float, float]] = {}
        for ld in graph.loads:
            if ld.target_type == "member" and ld.load_case in {"G_k", "Q_k"}:
                cur = member_udl_map.get(ld.target_id, (0.0, 0.0, 0.0))
                member_udl_map[ld.target_id] = (cur[0] + ld.qx_kn_m, cur[1] + ld.qy_kn_m, cur[2] + ld.qz_kn_m)

        for m in graph.members:
            if m.start_node not in node_map or m.end_node not in node_map:
                continue
            n1, n2 = node_map[m.start_node], node_map[m.end_node]
            dx = n2.x_mm - n1.x_mm
            dy = n2.y_mm - n1.y_mm
            dz = n2.z_mm - n1.z_mm
            length_mm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if length_mm < 1.0:
                continue

            sec = resolve_section(
                m.section_ref or {
                    "section_type": m.section_type,
                    "width_mm": m.width_mm,
                    "depth_mm": m.depth_mm,
                    "wall_thick_mm": m.wall_thick_mm,
                },
                material=m.material,
            )
            rel = resolve_end_release(m.end_release or m.release)
            is_truss_like = rel.preset in {"axial_only", "tension_only", "compression_only"} or (
                rel.preset in {"pinned", "pinned_ends"} and m.id not in member_udl_map
            )

            if is_truss_like:
                ops.uniaxialMaterial("Elastic", mat_tag, sec.e_mpa)
                ops.element("truss", ele_tag, nid_to_tag[m.start_node], nid_to_tag[m.end_node], sec.area_mm2, mat_tag)
                mat_tag += 1
                ele_tag += 1
            elif rel.preset in {"pinned", "pinned_ends"}:
                # Pinned beam with UDL: decouple bending rotations at ends via equalDOF(1,2,3)
                # Couple torsion (4 or 6) at start only to avoid rigid-body axial spin of the beam itself
                rel_s = _get_or_add_node(f"__REL_S_{m.id}", n1.x_mm, n1.y_mm, n1.z_mm, "free")
                rel_e = _get_or_add_node(f"__REL_E_{m.id}", n2.x_mm, n2.y_mm, n2.z_mm, "free")
                # Couple translations (1,2,3) at both ends + dominant axial-torsion DOF at start to prevent spin
                adx, ady, adz = abs(dx), abs(dy), abs(dz)
                torsion_dof = 4 if adx >= ady and adx >= adz else (5 if ady >= adx and ady >= adz else 6)
                ops.equalDOF(nid_to_tag[m.start_node], rel_s, 1, 2, 3, torsion_dof)
                ops.equalDOF(nid_to_tag[m.end_node], rel_e, 1, 2, 3)
                if nid_to_tag[m.start_node] in restrained_tags:
                    restrained_tags.add(rel_s)
                if nid_to_tag[m.end_node] in restrained_tags:
                    restrained_tags.add(rel_e)
                transf_tag = _select_transf_tag(dx, dy, dz)
                ops.element(
                    "elasticBeamColumn", ele_tag, rel_s, rel_e,
                    sec.area_mm2, sec.e_mpa, sec.g_mpa, sec.j_mm4, sec.iy_mm4, sec.iz_mm4, transf_tag
                )
                ele_tag += 1
            else:
                transf_tag = _select_transf_tag(dx, dy, dz)
                ops.element(
                    "elasticBeamColumn", ele_tag, nid_to_tag[m.start_node], nid_to_tag[m.end_node],
                    sec.area_mm2, sec.e_mpa, sec.g_mpa, sec.j_mm4, sec.iy_mm4, sec.iz_mm4, transf_tag
                )
                ele_tag += 1
                rotational_nodes.add(m.start_node)
                rotational_nodes.add(m.end_node)

        # 2D ShellMITC4 Surfaces & optional Winkler springs
        surface_nodal_loads_n: dict[str, list[float]] = {}
        for surf in graph.surfaces:
            if len(surf.node_ids) != 4 or any(nid not in node_map for nid in surf.node_ids):
                continue
            corner_dicts = [
                {"id": nid, "x_mm": node_map[nid].x_mm, "y_mm": node_map[nid].y_mm, "z_mm": node_map[nid].z_mm}
                for nid in surf.node_ids
            ]
            surf_p_kpa = 0.0
            for ld in graph.loads:
                if ld.target_type == "surface" and ld.target_id == surf.id and ld.load_case in {"G_k", "Q_k"}:
                    surf_p_kpa += ld.pressure_kpa

            bundle = mesh_surface_to_quads(
                surface_id=surf.id,
                corner_nodes=corner_dicts,
                thickness_mm=surf.thickness_mm,
                material=surf.material,
                nx=surf.mesh_nx or 4,
                ny=surf.mesh_ny or 4,
                pressure_kpa=surf_p_kpa,
                subgrade_ks_kn_m3=surf.subgrade_ks_kn_m3,
                start_ele_tag=ele_tag,
                openings=surf.openings,
            )
            for nd in bundle.extra_nodes:
                t_extra = _get_or_add_node(nd["id"], nd["x_mm"], nd["y_mm"], nd["z_mm"], nd.get("restraint", "free"))
                if nd.get("restraint") == "fixed":
                    restrained_tags.add(t_extra)

            mat_p = resolve_material_props(surf.material)
            e_shell = float((surf.orthotropic_props or {}).get("e_iso_equiv_mpa") or mat_p["e_mpa"])
            ops.section("ElasticMembranePlateSection", sec_tag, e_shell, mat_p["nu"], surf.thickness_mm, 2.5e-9)
            for q in bundle.shell_elements:
                for qnid in q.node_ids:
                    rotational_nodes.add(qnid)
                ops.element(
                    "ShellMITC4",
                    ele_tag,
                    nid_to_tag[q.node_ids[0]],
                    nid_to_tag[q.node_ids[1]],
                    nid_to_tag[q.node_ids[2]],
                    nid_to_tag[q.node_ids[3]],
                    sec_tag,
                )
                ele_tag += 1
            sec_tag += 1

            for sp in bundle.winkler_springs:
                ops.uniaxialMaterial("Elastic", mat_tag, max(1.0, sp.kz_n_mm))
                ops.element("zeroLength", ele_tag, nid_to_tag[sp.ground_node_id], nid_to_tag[sp.top_node_id], "-mat", mat_tag, "-dir", 3)
                mat_tag += 1
                ele_tag += 1

            for nid, fvec in bundle.nodal_loads_n.items():
                cur = surface_nodal_loads_n.setdefault(nid, [0.0, 0.0, 0.0])
                cur[0] += fvec[0]
                cur[1] += fvec[1]
                cur[2] += fvec[2]

        # Connection links (zeroLength in N/mm)
        for lnk in graph.links:
            if lnk.node_a not in node_map or lnk.node_b not in node_map:
                continue
            na, nb = node_map[lnk.node_a], node_map[lnk.node_b]
            dist = math.dist((na.x_mm, na.y_mm, na.z_mm), (nb.x_mm, nb.y_mm, nb.z_mm))
            kx = max(1.0, lnk.kx_kn_mm * 1000.0)
            ky = max(1.0, lnk.ky_kn_mm * 1000.0)
            kz = max(1.0, lnk.kz_kn_mm * 1000.0)
            if lnk.link_type in {"roller_guide", "expansion_joint"}:
                ax = (lnk.axis or "x").strip().lower().lstrip("+-")
                if ax == "x":
                    kx = 1e-4
                elif ax == "y":
                    ky = 1e-4
                elif ax == "z":
                    kz = 1e-4

            if dist <= 5.0:
                mats_l: list[int] = []
                dirs_l: list[int] = []
                for d_idx, k_val in ((1, kx), (2, ky), (3, kz)):
                    if k_val > 1e-3:
                        ops.uniaxialMaterial("Elastic", mat_tag, k_val)
                        mats_l.append(mat_tag)
                        dirs_l.append(d_idx)
                        mat_tag += 1
                for d_idx, kr_val in ((4, lnk.krx_knm_rad), (5, lnk.kry_knm_rad), (6, lnk.krz_knm_rad)):
                    if kr_val > 0.0:
                        ops.uniaxialMaterial("Elastic", mat_tag, kr_val * 1.0e6)
                        mats_l.append(mat_tag)
                        dirs_l.append(d_idx)
                        mat_tag += 1
                        rotational_nodes.add(lnk.node_a)
                        rotational_nodes.add(lnk.node_b)
                if mats_l:
                    ops.element("zeroLength", ele_tag, nid_to_tag[lnk.node_a], nid_to_tag[lnk.node_b], "-mat", *mats_l, "-dir", *dirs_l)
                    ele_tag += 1
            else:
                link_transf = _select_transf_tag(
                    nb.x_mm - na.x_mm, nb.y_mm - na.y_mm, nb.z_mm - na.z_mm
                )
                ops.element(
                    "elasticBeamColumn", ele_tag, nid_to_tag[lnk.node_a], nid_to_tag[lnk.node_b],
                    1e4, 210000.0, 80769.0, 1e7, 1e7, 1e7, link_transf
                )
                rotational_nodes.add(lnk.node_a)
                rotational_nodes.add(lnk.node_b)
                ele_tag += 1

        # Fix ONLY rotational DOFs (4,5,6) on pure-truss nodes that have zero rotational element stiffness
        for n in graph.nodes:
            if n.restraint == "free" and n.id in active_ele_nodes and n.id not in rotational_nodes and n.id in nid_to_tag:
                ops.fix(nid_to_tag[n.id], 0, 0, 0, 1, 1, 1)

        # Apply G_k + Q_k loads + small lateral perturbation (N, N*mm)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        nodal_f: dict[int, list[float]] = {t: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for t in nid_to_tag.values()}

        for ld in graph.loads:
            if ld.load_case not in {"G_k", "Q_k"}:
                continue
            if ld.target_type == "node" and ld.target_id in nid_to_tag:
                t = nid_to_tag[ld.target_id]
                nodal_f[t][0] += kn_to_n(ld.fx_kn)
                nodal_f[t][1] += kn_to_n(ld.fy_kn)
                nodal_f[t][2] += kn_to_n(ld.fz_kn)
                nodal_f[t][3] += knm_to_nmm(ld.mx_knm)
                nodal_f[t][4] += knm_to_nmm(ld.my_knm)
                nodal_f[t][5] += knm_to_nmm(ld.mz_knm)
            elif ld.target_type == "member":
                m_match = next((m for m in graph.members if m.id == ld.target_id), None)
                if m_match and m_match.start_node in nid_to_tag and m_match.end_node in nid_to_tag:
                    n1, n2 = node_map[m_match.start_node], node_map[m_match.end_node]
                    l_m = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm)) / 1000.0
                    for nid in (m_match.start_node, m_match.end_node):
                        t = nid_to_tag[nid]
                        nodal_f[t][0] += kn_to_n(ld.qx_kn_m * l_m * 0.5)
                        nodal_f[t][1] += kn_to_n(ld.qy_kn_m * l_m * 0.5)
                        nodal_f[t][2] += kn_to_n(ld.qz_kn_m * l_m * 0.5)

        for nid, fvec in surface_nodal_loads_n.items():
            if nid in nid_to_tag:
                t = nid_to_tag[nid]
                nodal_f[t][0] += fvec[0]
                nodal_f[t][1] += fvec[1]
                nodal_f[t][2] += fvec[2]

        # Ensure non-zero gravity smoke load + small lateral perturbation on top free nodes
        total_fz = sum(v[2] for v in nodal_f.values())
        free_top = sorted(
            [n for n in graph.nodes if n.restraint == "free"],
            key=lambda n: -n.z_mm,
        )
        if abs(total_fz) < 1.0 and free_top:
            per_n = -1000.0 / min(4, len(free_top))
            for n in free_top[:4]:
                nodal_f[nid_to_tag[n.id]][2] += per_n

        # Small lateral perturbation (+100 N X, +50 N Y) to expose unbraced sway mechanisms
        if free_top:
            t_top = nid_to_tag[free_top[0].id]
            nodal_f[t_top][0] += 100.0
            nodal_f[t_top][1] += 50.0

        for t, fvec in nodal_f.items():
            if any(abs(v) > 1e-9 for v in fvec):
                ops.load(t, *fvec)
                sum_fz_applied_n += fvec[2]

        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        analyze_rc = int(ops.analyze(1))

        if analyze_rc != 0:
            errors.append(
                f"Gate 3: OpenSeesPy static smoke solve failed (rc={analyze_rc}) — singular stiffness matrix / unbraced mechanism or insufficient supports."
            )
            return False, errors, {"analyze_rc": analyze_rc, "sum_fz_applied_n": round(sum_fz_applied_n, 2)}

        node_disps: list[tuple[float, str]] = []
        for n in graph.nodes:
            t = nid_to_tag[n.id]
            ux, uy, uz = float(ops.nodeDisp(t, 1)), float(ops.nodeDisp(t, 2)), float(ops.nodeDisp(t, 3))
            if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
                errors.append(f"Gate 3: Non-finite displacement at node '{n.id}' (singular/unstable DOF).")
                return False, errors, {"analyze_rc": analyze_rc, "unstable_node": n.id}
            mag = math.sqrt(ux * ux + uy * uy + uz * uz)
            node_disps.append((mag, n.id))
            if mag > max_disp_mm:
                max_disp_mm = mag
                max_disp_node = n.id

        xs_all = [n.x_mm for n in graph.nodes]
        ys_all = [n.y_mm for n in graph.nodes]
        zs_all = [n.z_mm for n in graph.nodes]
        bbox_diag_mm = math.sqrt(
            (max(xs_all) - min(xs_all)) ** 2 + (max(ys_all) - min(ys_all)) ** 2 + (max(zs_all) - min(zs_all)) ** 2
        ) if xs_all else 0.0
        disp_limit_mm = max(450.0, min(1500.0, 0.03 * bbox_diag_mm))
        if max_disp_mm >= disp_limit_mm:
            nd_bad = node_map.get(max_disp_node)
            coord_str = (
                f"[{nd_bad.x_mm:.0f}, {nd_bad.y_mm:.0f}, {nd_bad.z_mm:.0f}] mm"
                if nd_bad else "unknown"
            )
            attached: list[str] = []
            for m in graph.members:
                if m.start_node == max_disp_node or m.end_node == max_disp_node:
                    other_id = m.end_node if m.start_node == max_disp_node else m.start_node
                    on = node_map.get(other_id)
                    ocoord = f"[{on.x_mm:.0f},{on.y_mm:.0f},{on.z_mm:.0f}]" if on else ""
                    attached.append(f"{m.id}({m.role},{m.release},to={other_id}{ocoord})")
            for lnk in graph.links:
                if lnk.node_a == max_disp_node or lnk.node_b == max_disp_node:
                    other_id = lnk.node_b if lnk.node_a == max_disp_node else lnk.node_a
                    attached.append(f"link:{lnk.id}({lnk.link_type},to={other_id})")
            top_disp = ", ".join(
                f"{nid}@[{round(node_map[nid].x_mm)},{round(node_map[nid].y_mm)},{round(node_map[nid].z_mm)}]={d:.0f}mm"
                for d, nid in sorted(node_disps, reverse=True)[:4]
                if nid in node_map and d >= disp_limit_mm * 0.5
            )
            disp_map = {nid: d for d, nid in node_disps}
            corner_notes: list[str] = []
            supported_or_linked = {s.node_id for s in graph.supports} | {l.node_a for l in graph.links} | {l.node_b for l in graph.links}
            for s in graph.supports:
                supported_or_linked.update(getattr(s, "target_refs", None) or [])
            for sf in graph.surfaces:
                bad_corners = [
                    cid for cid in sf.node_ids
                    if disp_map.get(cid, 0.0) >= disp_limit_mm * 0.5 and cid not in supported_or_linked
                ]
                if bad_corners:
                    corner_notes.append(f"surface '{sf.id}' corners {bad_corners} deflect wildly with no direct support/bearing/link")
            long_links = []
            for lnk in graph.links:
                na_l, nb_l = node_map.get(lnk.node_a), node_map.get(lnk.node_b)
                if na_l and nb_l:
                    ldist = math.dist((na_l.x_mm, na_l.y_mm, na_l.z_mm), (nb_l.x_mm, nb_l.y_mm, nb_l.z_mm))
                    if ldist > 1500.0:
                        long_links.append(f"{lnk.id}({lnk.node_a}<->{lnk.node_b}, {ldist:.0f}mm)")
            extra_diag = ""
            if top_disp:
                extra_diag += f" Top displaced nodes: [{top_disp}]."
            if corner_notes:
                extra_diag += f" Unsupported plate corners: {'; '.join(corner_notes)} — add supports/stems/bearings under ALL corners!"
            if long_links:
                extra_diag += f" Over-stretched links (>1.5m): {long_links[:4]} — link each node to its closest adjacent node instead!"
            errors.append(
                f"Gate 3: Excessive nodal displacement {max_disp_mm:.1f} mm >= {disp_limit_mm:.0f} mm at node '{max_disp_node}' "
                f"(coords={coord_str}; attached={attached[:6]}).{extra_diag} Check for an unsupported deck/beam corner, missing abutment/column "
                f"support path, dead-end pinned/truss member, missing bracing, or unrestrained DOF."
            )

        ops.reactions()
        for t in restrained_tags:
            sum_rz_reaction_n += float(ops.nodeReaction(t, 3))

        if abs(sum_fz_applied_n) > 1.0:
            # Equilibrium: sum_rz_reaction + sum_fz_applied == 0
            # Note: loads applied directly on fixed nodes are carried directly into reactions in OpenSeesPy
            imbalance = abs(sum_rz_reaction_n + sum_fz_applied_n) / abs(sum_fz_applied_n)
            if imbalance > 0.05:
                errors.append(
                    f"Gate 3: Global vertical equilibrium imbalance {imbalance * 100:.2f}% > 5% "
                    f"(sum_Rz={sum_rz_reaction_n:.1f} N vs -sum_Fz={-sum_fz_applied_n:.1f} N)."
                )
    except Exception as exc:
        errors.append(f"Gate 3: OpenSeesPy smoke exception ({type(exc).__name__}): {exc}")
    finally:
        try:
            ops.wipe()
        except Exception:
            pass

    diag = {
        "analyze_rc": analyze_rc,
        "max_disp_mm": round(max_disp_mm, 4),
        "max_disp_node": max_disp_node,
        "sum_fz_applied_n": round(sum_fz_applied_n, 2),
        "sum_rz_reaction_n": round(sum_rz_reaction_n, 2),
    }
    return len(errors) == 0, errors, diag
