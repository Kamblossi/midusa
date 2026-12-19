"""ISO 16739-1:2024 (IFC4X3_ADD2) Exporter with Uniclass 2015 Classification & Structural Analysis Model."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from engine.primitives.ifc_schema import get_analytical_counterpart, validate_ifc_entity
from engine.primitives.uniclass_index import resolve_codes_for_component, validate_uniclass_code
from engine.structural_graph import StructuralGraph


def _guid() -> str:
    import ifcopenshell.guid

    return ifcopenshell.guid.new()


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit_vec(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (dx / mag, dy / mag, dz / mag)


def _ortho_ref(z_dir: tuple[float, float, float]) -> tuple[float, float, float]:
    zx, zy, zz = z_dir
    if abs(zz) < 0.9:
        rx, ry, rz = -zy, zx, 0.0
    else:
        rx, ry, rz = 1.0, 0.0, 0.0
    return _unit_vec(rx, ry, rz)


def _concrete_spatial_container_type(requested: str | None, facility_entity: str) -> str:
    defaults = {
        "IfcBridge": "IfcBridgePart",
        "IfcRoad": "IfcRoadPart",
        "IfcBuilding": "IfcBuildingStorey",
        "IfcFacility": "IfcFacilityPartCommon",
    }
    fallback = defaults.get(facility_entity, "IfcBuildingStorey")
    cand = (requested or "").strip()
    if cand and cand not in {"IfcFacilityPart", "IfcSpatialElement", "IfcSpatialStructureElement"}:
        ok, _ = validate_ifc_entity(cand)
        if ok:
            return cand
    ok_fb, _ = validate_ifc_entity(fallback)
    return fallback if ok_fb else "IfcBuildingStorey"


_IFC4X3_SCHEMA = None


def _ifc4x3_decl(entity_name: str):
    global _IFC4X3_SCHEMA
    try:
        import ifcopenshell
        if _IFC4X3_SCHEMA is None:
            _IFC4X3_SCHEMA = ifcopenshell.schema_by_name("IFC4X3_ADD2")
        return _IFC4X3_SCHEMA.declaration_by_name(entity_name)
    except Exception:
        return None


def _is_physical_ifc_element(entity_name: str) -> bool:
    decl = _ifc4x3_decl(entity_name)
    if decl is None:
        return False
    try:
        attr_names = {a.name() for a in decl.all_attributes()}
        if not {"GlobalId", "ObjectPlacement", "Representation"}.issubset(attr_names):
            return False
        cur = decl
        while cur is not None:
            if cur.name() == "IfcElement":
                return True
            cur = cur.supertype() if hasattr(cur, "supertype") else None
        return False
    except Exception:
        return False


def _has_predefined_type_attr(entity_name: str) -> bool:
    decl = _ifc4x3_decl(entity_name)
    if decl is None:
        return False
    try:
        return any(a.name() == "PredefinedType" for a in decl.all_attributes())
    except Exception:
        return False


def _validated_entity_and_type(
    requested_entity: str | None,
    requested_predef: str | None,
    default_entity: str,
    default_predef: str | None = None,
    *,
    require_element: bool = True,
) -> tuple[str, str | None]:
    ent = (requested_entity or "").strip()
    if not ent or ent == "IfcBuildingElement":
        ent = default_entity
    ok, _ = validate_ifc_entity(ent)
    if not ok or (require_element and not _is_physical_ifc_element(ent)):
        ent = default_entity
        ok_def, _ = validate_ifc_entity(ent)
        if not ok_def or (require_element and not _is_physical_ifc_element(ent)):
            ent = "IfcMember"
    predef = (requested_predef or default_predef or "").strip().upper() or None
    if predef and _has_predefined_type_attr(ent):
        ok_p, _ = validate_ifc_entity(ent, predef)
        if not ok_p:
            if default_predef and validate_ifc_entity(ent, default_predef.upper())[0]:
                predef = default_predef.upper()
            else:
                predef = None
    else:
        predef = None
    return ent, predef


def _member_default_ifc(role: str) -> tuple[str, str | None]:
    r = (role or "beam").lower()
    if r in {"column", "post", "pole"}:
        return ("IfcColumn", "COLUMN")
    if r in {"beam", "girder", "chord", "purlin", "rafter", "joist", "tie_beam", "cantilever"}:
        return ("IfcBeam", "BEAM")
    if r in {"kerb"}:
        return ("IfcKerb", None)
    if r in {"pile"}:
        return ("IfcPile", None)
    if r in {"bracing"}:
        return ("IfcMember", "BRACE")
    return ("IfcMember", "MEMBER")


def _surface_default_ifc(role: str) -> tuple[str, str | None]:
    r = (role or "slab").lower()
    if r in {"wall", "abutment", "tank_vessel"}:
        return ("IfcWall", "SHEAR" if r == "wall" else "SOLIDWALL")
    if r in {"roof"}:
        return ("IfcRoof", None)
    if r in {"footpath"}:
        return ("IfcPavement", None)
    if r in {"membrane"}:
        return ("IfcPlate", None)
    if r in {"deck"}:
        return ("IfcSlab", "BASESLAB")
    return ("IfcSlab", "FLOOR")


def _support_default_ifc(ftype: str) -> tuple[str, str | None]:
    ft = (ftype or "pad_footing").lower()
    if ft == "pile_group":
        return ("IfcPile", None)
    if ft == "strip_footing":
        return ("IfcFooting", "STRIP_FOOTING")
    if ft == "raft_foundation":
        return ("IfcFooting", "MAT_FOUNDATION")
    return ("IfcFooting", "PAD_FOOTING")


def _link_default_ifc(ltype: str) -> tuple[str, str | None]:
    lt = (ltype or "").lower()
    if "bearing" in lt:
        return ("IfcBearing", None)
    return ("IfcMechanicalFastener", None)


def export_graph_to_ifc4x3(
    graph: StructuralGraph | dict[str, Any],
    design_basis: dict[str, Any] | None = None,
    calc_report: dict[str, Any] | None = None,
    output_path: str | Path = "model.ifc",
) -> dict[str, Any]:
    """Export a Midusa StructuralGraph to a schema-validated ISO 16739-1:2024 (IFC4X3_ADD2) STEP file."""
    import ifcopenshell

    if not isinstance(graph, StructuralGraph):
        graph = StructuralGraph.model_validate(graph)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ifc = ifcopenshell.file(schema="IFC4X3_ADD2")

    # Units (SI: Metre, Newton, Square Metre, Cubic Metre)
    metre = ifc.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE")
    area_u = ifc.create_entity("IfcSIUnit", UnitType="AREAUNIT", Name="SQUARE_METRE")
    vol_u = ifc.create_entity("IfcSIUnit", UnitType="VOLUMEUNIT", Name="CUBIC_METRE")
    force_u = ifc.create_entity("IfcSIUnit", UnitType="FORCEUNIT", Name="NEWTON")
    unit_assignment = ifc.create_entity("IfcUnitAssignment", Units=[metre, area_u, vol_u, force_u])

    origin = ifc.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0))
    dir_z = ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0))
    dir_x = ifc.create_entity("IfcDirection", DirectionRatios=(1.0, 0.0, 0.0))
    wcs = ifc.create_entity("IfcAxis2Placement3D", Location=origin, Axis=dir_z, RefDirection=dir_x)

    context = ifc.create_entity(
        "IfcGeometricRepresentationContext",
        ContextIdentifier="Model",
        ContextType="Model",
        CoordinateSpaceDimension=3,
        Precision=1e-5,
        WorldCoordinateSystem=wcs,
    )
    body_subctx = ifc.create_entity(
        "IfcGeometricRepresentationSubContext",
        ContextIdentifier="Body",
        ContextType="Model",
        ParentContext=context,
        TargetView="MODEL_VIEW",
    )

    project = ifc.create_entity(
        "IfcProject",
        GlobalId=_guid(),
        Name=graph.title or "Midusa Eurocode Project",
        Description=f"Typology: {graph.typology} | Kenya Building Code 2024 / Eurocode",
        RepresentationContexts=[context],
        UnitsInContext=unit_assignment,
    )

    site_place = ifc.create_entity("IfcLocalPlacement", RelativePlacement=wcs)
    site = ifc.create_entity("IfcSite", GlobalId=_guid(), Name="Project Site", ObjectPlacement=site_place)
    ifc.create_entity("IfcRelAggregates", GlobalId=_guid(), RelatingObject=project, RelatedObjects=[site])

    # Concrete facility entity derived from graph.ifc_facility_type / metadata / typology
    meta_fac = graph.metadata.get("ifc_facility_type") or graph.metadata.get("ifc_entity")
    req_fac = graph.ifc_facility_type
    if req_fac == "IfcBuilding" and meta_fac in {"IfcBridge", "IfcRoad", "IfcFacility"}:
        req_fac = str(meta_fac)
    elif req_fac == "IfcBuilding":
        topo_l = (graph.typology or "").lower()
        if "bridge" in topo_l:
            req_fac = "IfcBridge"
        elif "footpath" in topo_l or "road" in topo_l:
            req_fac = "IfcRoad"
    facility_entity, _ = _validated_entity_and_type(req_fac, None, "IfcBuilding", None, require_element=False)
    if facility_entity not in {"IfcBuilding", "IfcBridge", "IfcRoad", "IfcFacility"}:
        facility_entity = "IfcBuilding"

    fac_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=site_place, RelativePlacement=wcs)
    facility = ifc.create_entity(
        facility_entity,
        GlobalId=_guid(),
        Name=graph.title or "Primary Facility",
        ObjectPlacement=fac_place,
    )
    ifc.create_entity("IfcRelAggregates", GlobalId=_guid(), RelatingObject=site, RelatedObjects=[facility])

    # Spatial sub-containers from graph.levels (never abstract IfcFacilityPart)
    level_containers: list[tuple[float, Any, Any]] = []
    sorted_levels = sorted(graph.levels, key=lambda lv: lv.elevation_mm)
    for lv in sorted_levels:
        c_cls = _concrete_spatial_container_type(lv.ifc_container_type, facility_entity)
        elev_m = float(lv.elevation_mm) / 1000.0
        lv_place = ifc.create_entity(
            "IfcLocalPlacement",
            PlacementRelTo=fac_place,
            RelativePlacement=ifc.create_entity(
                "IfcAxis2Placement3D",
                Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, elev_m)),
            ),
        )
        kwargs: dict[str, Any] = {
            "GlobalId": _guid(),
            "Name": lv.label or lv.id,
            "ObjectPlacement": lv_place,
        }
        if c_cls == "IfcBuildingStorey":
            kwargs["Elevation"] = elev_m
        cont = ifc.create_entity(c_cls, **kwargs)
        level_containers.append((float(lv.elevation_mm), cont, lv_place))

    if level_containers:
        ifc.create_entity(
            "IfcRelAggregates",
            GlobalId=_guid(),
            RelatingObject=facility,
            RelatedObjects=[c for _, c, _ in level_containers],
        )

    def _pick_container(z_mm: float) -> Any:
        if not level_containers:
            return facility
        best = min(level_containers, key=lambda item: abs(item[0] - z_mm))
        return best[1]

    # Uniclass 2015 Classification System
    uniclass_cls = ifc.create_entity(
        "IfcClassification",
        Source="NBS Uniclass 2015",
        Edition="2026-10",
        Name="Uniclass 2015",
    )
    cls_refs: dict[str, tuple[Any, list[Any]]] = {}

    def _attach_uniclass(elem: Any, code: str | None, title: str = "") -> None:
        if not code:
            return
        if not validate_uniclass_code(code):
            return
        if code not in cls_refs:
            ref = ifc.create_entity(
                "IfcClassificationReference",
                Identification=code,
                Name=title or code,
                ReferencedSource=uniclass_cls,
            )
            cls_refs[code] = (ref, [])
        cls_refs[code][1].append(elem)

    def _attach_item_uniclass(
        elem: Any,
        *,
        description: str,
        role: str,
        material: str | None,
        explicit: list[str | None],
    ) -> None:
        attached = False
        for c in explicit:
            if c and validate_uniclass_code(c):
                _attach_uniclass(elem, c, role)
                attached = True
        if not attached:
            resolved = resolve_codes_for_component(description=description, role=role, material=material)
            for key in ("uniclass_ef", "uniclass_ss", "uniclass_pr"):
                cand = resolved.get(key)
                if cand and validate_uniclass_code(cand):
                    _attach_uniclass(elem, cand, role)
                    break

    fac_uc = graph.metadata.get("uniclass_entity")
    _attach_item_uniclass(
        facility,
        description=f"{graph.title} {graph.typology}",
        role=facility_entity.replace("Ifc", "").lower(),
        material=None,
        explicit=[fac_uc],
    )

    node_map = {n.id: n for n in graph.nodes}
    container_elements: dict[Any, list[Any]] = defaultdict(list)
    physical_elements: list[Any] = []
    analytical_items: list[Any] = []
    opening_elements_count = 0

    # Analytical Structural Analysis Model
    analysis_model = ifc.create_entity(
        "IfcStructuralAnalysisModel",
        GlobalId=_guid(),
        Name=f"Midusa OpenSeesPy Model ({graph.typology})",
        PredefinedType="LOADING_3D",
        OrientationOf2DPlane=wcs,
    )
    ifc.create_entity("IfcRelDeclares", GlobalId=_guid(), RelatingContext=project, RelatedDefinitions=[analysis_model])

    # 1. Physical members + analytical curve members
    for m in graph.members:
        n1 = node_map.get(m.start_node)
        n2 = node_map.get(m.end_node)
        if not n1 or not n2:
            continue
        p1 = (n1.x_mm / 1000.0, n1.y_mm / 1000.0, n1.z_mm / 1000.0)
        p2 = (n2.x_mm / 1000.0, n2.y_mm / 1000.0, n2.z_mm / 1000.0)
        dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
        length_m = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length_m < 1e-4:
            continue

        z_dir = _unit_vec(dx, dy, dz)
        x_dir = _ortho_ref(z_dir)
        pt_start = ifc.create_entity("IfcCartesianPoint", Coordinates=p1)
        ax_place = ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=pt_start,
            Axis=ifc.create_entity("IfcDirection", DirectionRatios=z_dir),
            RefDirection=ifc.create_entity("IfcDirection", DirectionRatios=x_dir),
        )
        local_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=fac_place, RelativePlacement=ax_place)

        w_m = max(0.015, m.width_mm / 1000.0)
        d_m = max(0.015, m.depth_mm / 1000.0)
        if m.section_type in {"circ", "chs"}:
            profile = ifc.create_entity("IfcCircleProfileDef", ProfileType="AREA", Radius=w_m / 2.0)
        else:
            profile = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=w_m, YDim=d_m)

        prof_origin = ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0)),
        )
        solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=profile,
            Position=prof_origin,
            ExtrudedDirection=dir_z,
            Depth=length_m,
        )
        shape_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_subctx,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[solid],
        )
        prod_shape = ifc.create_entity("IfcProductDefinitionShape", Representations=[shape_rep])

        def_cls, def_pre = _member_default_ifc(m.role)
        ifc_cls, predef = _validated_entity_and_type(m.ifc_entity, m.ifc_predefined_type, def_cls, def_pre)
        kw: dict[str, Any] = {
            "GlobalId": _guid(),
            "Name": f"{m.id} ({m.group})",
            "ObjectType": f"{m.material} {m.section_ref or m.section_type.upper()} {int(round(m.width_mm))}x{int(round(m.depth_mm))} mm",
            "ObjectPlacement": local_place,
            "Representation": prod_shape,
        }
        if predef:
            kw["PredefinedType"] = predef
        elem = ifc.create_entity(ifc_cls, **kw)
        physical_elements.append(elem)
        container_elements[_pick_container(min(n1.z_mm, n2.z_mm))].append(elem)
        _attach_item_uniclass(
            elem,
            description=f"{m.role} {m.material} {m.section_ref or m.section_type}",
            role=m.role,
            material=m.material,
            explicit=[m.uniclass_code, m.uniclass_ef, m.uniclass_ss, m.uniclass_pr],
        )

        an_cls = get_analytical_counterpart(ifc_cls)
        if an_cls != "IfcStructuralCurveMember":
            an_cls = "IfcStructuralCurveMember"
        an_curve = ifc.create_entity(
            an_cls,
            GlobalId=_guid(),
            Name=f"AN_{m.id}",
            PredefinedType="RIGID_JOINED_MEMBER" if m.release == "rigid" else "PIN_JOINED_MEMBER",
            Axis=ifc.create_entity("IfcDirection", DirectionRatios=x_dir),
        )
        analytical_items.append(an_curve)

    # Collect openings by surface
    openings_by_surf: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_op: set[tuple[str, str]] = set()
    for op in graph.openings:
        seen_op.add((op.surface_id, op.id))
        openings_by_surf[op.surface_id].append(
            {"id": op.id, "u_mm": op.u_mm, "v_mm": op.v_mm, "width_mm": op.width_mm, "height_mm": op.height_mm, "label": op.label or op.id}
        )
    for s in graph.surfaces:
        for idx_o, raw in enumerate(s.openings, start=1):
            oid = str(raw.get("id") or f"{s.id}_OP_{idx_o}")
            if (s.id, oid) not in seen_op:
                w = float(raw.get("width_mm") or raw.get("w_mm") or 0.0)
                h = float(raw.get("height_mm") or raw.get("h_mm") or 0.0)
                u = float(raw.get("u_mm") if "u_mm" in raw else float(raw.get("center_u_mm", 0.0)) - w / 2.0)
                v = float(raw.get("v_mm") if "v_mm" in raw else float(raw.get("center_v_mm", 0.0)) - h / 2.0)
                openings_by_surf[s.id].append({"id": oid, "u_mm": u, "v_mm": v, "width_mm": w, "height_mm": h, "label": str(raw.get("label") or oid)})

    # 2. Physical surfaces + voids (IfcOpeningElement + IfcRelVoidsElement) + analytical surface members
    for s in graph.surfaces:
        pts_m = [(node_map[nid].x_mm / 1000.0, node_map[nid].y_mm / 1000.0, node_map[nid].z_mm / 1000.0) for nid in s.node_ids if nid in node_map]
        if len(pts_m) < 3:
            continue
        p0 = pts_m[0]
        u_vec = _vec_sub(pts_m[1], p0)
        v_vec = _vec_sub(pts_m[-1], p0)
        u_dir = _unit_vec(*u_vec)
        n_raw = _vec_cross(u_dir, v_vec)
        n_dir = _unit_vec(*n_raw)
        v_dir = _unit_vec(*_vec_cross(n_dir, u_dir))

        # Project polygon into local (u, v) coordinates
        u_coords = [sum((p[k] - p0[k]) * u_dir[k] for k in range(3)) for p in pts_m]
        v_coords = [sum((p[k] - p0[k]) * v_dir[k] for k in range(3)) for p in pts_m]
        min_u, max_u = min(u_coords), max(u_coords)
        min_v, max_v = min(v_coords), max(v_coords)
        lu_m = max(0.15, max_u - min_u)
        lv_m = max(0.15, max_v - min_v)
        t_m = max(0.005, s.thickness_mm / 1000.0)

        surf_ax = ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=ifc.create_entity("IfcCartesianPoint", Coordinates=p0),
            Axis=ifc.create_entity("IfcDirection", DirectionRatios=n_dir),
            RefDirection=ifc.create_entity("IfcDirection", DirectionRatios=u_dir),
        )
        surf_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=fac_place, RelativePlacement=surf_ax)

        poly_pts = [ifc.create_entity("IfcCartesianPoint", Coordinates=(float(u), float(v))) for u, v in zip(u_coords, v_coords)]
        poly_pts.append(poly_pts[0])
        surf_prof = ifc.create_entity(
            "IfcArbitraryClosedProfileDef",
            ProfileType="AREA",
            OuterCurve=ifc.create_entity("IfcPolyline", Points=poly_pts),
        )
        surf_solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=surf_prof,
            Position=ifc.create_entity("IfcAxis2Placement3D", Location=origin),
            ExtrudedDirection=dir_z,
            Depth=t_m,
        )
        surf_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_subctx,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[surf_solid],
        )

        def_cls, def_pre = _surface_default_ifc(s.role)
        ifc_cls, predef = _validated_entity_and_type(s.ifc_entity, s.ifc_predefined_type, def_cls, def_pre)
        kw_s: dict[str, Any] = {
            "GlobalId": _guid(),
            "Name": f"{s.id} ({s.role})",
            "ObjectType": f"{s.material} t={s.thickness_mm:.1f} mm ({s.behavior})",
            "ObjectPlacement": surf_place,
            "Representation": ifc.create_entity("IfcProductDefinitionShape", Representations=[surf_rep]),
        }
        if predef:
            kw_s["PredefinedType"] = predef
        surf_elem = ifc.create_entity(ifc_cls, **kw_s)
        physical_elements.append(surf_elem)
        avg_z_mm = sum(p[2] for p in pts_m) / len(pts_m) * 1000.0
        container_elements[_pick_container(avg_z_mm)].append(surf_elem)
        _attach_item_uniclass(
            surf_elem,
            description=f"{s.role} {s.behavior} {s.material}",
            role=s.role,
            material=s.material,
            explicit=[s.uniclass_code, s.uniclass_ef, s.uniclass_ss, s.uniclass_pr],
        )

        # Voids via IfcOpeningElement + IfcRelVoidsElement
        for op_dict in openings_by_surf.get(s.id, []):
            ow_m = float(op_dict["width_mm"]) / 1000.0
            oh_m = float(op_dict["height_mm"]) / 1000.0
            if ow_m <= 0.05 or oh_m <= 0.05:
                continue
            ou_m = float(op_dict["u_mm"]) / 1000.0 + ow_m / 2.0
            ov_m = float(op_dict["v_mm"]) / 1000.0 + oh_m / 2.0
            op_place = ifc.create_entity(
                "IfcLocalPlacement",
                PlacementRelTo=surf_place,
                RelativePlacement=ifc.create_entity(
                    "IfcAxis2Placement3D",
                    Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(ou_m, ov_m, -0.05)),
                ),
            )
            op_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=ow_m, YDim=oh_m)
            op_solid = ifc.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=op_prof,
                Position=ifc.create_entity("IfcAxis2Placement3D", Location=origin),
                ExtrudedDirection=dir_z,
                Depth=t_m + 0.1,
            )
            op_rep = ifc.create_entity(
                "IfcShapeRepresentation",
                ContextOfItems=body_subctx,
                RepresentationIdentifier="Body",
                RepresentationType="SweptSolid",
                Items=[op_solid],
            )
            op_elem = ifc.create_entity(
                "IfcOpeningElement",
                GlobalId=_guid(),
                Name=op_dict["label"],
                PredefinedType="OPENING",
                ObjectPlacement=op_place,
                Representation=ifc.create_entity("IfcProductDefinitionShape", Representations=[op_rep]),
            )
            ifc.create_entity(
                "IfcRelVoidsElement",
                GlobalId=_guid(),
                RelatingBuildingElement=surf_elem,
                RelatedOpeningElement=op_elem,
            )
            opening_elements_count += 1

        an_surf = ifc.create_entity(
            "IfcStructuralSurfaceMember",
            GlobalId=_guid(),
            Name=f"AN_{s.id}",
            PredefinedType="MEMBRANE_ELEMENT" if s.behavior == "membrane" else "SHELL",
            Thickness=t_m,
        )
        analytical_items.append(an_surf)

    # 3. Connection Links (IfcBearing / IfcMechanicalFastener + IfcStructuralPointConnection)
    for lnk in graph.links:
        na = node_map.get(lnk.node_a)
        nb = node_map.get(lnk.node_b)
        if not na or not nb:
            continue
        mx_m = (na.x_mm + nb.x_mm) / 2000.0
        my_m = (na.y_mm + nb.y_mm) / 2000.0
        mz_m = (na.z_mm + nb.z_mm) / 2000.0
        dim_m = 0.15 if lnk.link_type in {"twist_lock", "roller_guide", "pinned_hinge"} else 0.30
        h_m = 0.08
        lk_place = ifc.create_entity(
            "IfcLocalPlacement",
            PlacementRelTo=fac_place,
            RelativePlacement=ifc.create_entity(
                "IfcAxis2Placement3D",
                Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(mx_m, my_m, mz_m - h_m / 2.0)),
            ),
        )
        lk_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=dim_m, YDim=dim_m)
        lk_solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=lk_prof,
            Position=ifc.create_entity("IfcAxis2Placement3D", Location=origin),
            ExtrudedDirection=dir_z,
            Depth=h_m,
        )
        lk_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_subctx,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[lk_solid],
        )
        def_cls, def_pre = _link_default_ifc(lnk.link_type)
        ifc_cls, predef = _validated_entity_and_type(lnk.ifc_entity, lnk.ifc_predefined_type, def_cls, def_pre)
        kw_l: dict[str, Any] = {
            "GlobalId": _guid(),
            "Name": f"{lnk.id} ({lnk.link_type})",
            "ObjectType": f"{lnk.link_type} {lnk.nonlinearity}",
            "ObjectPlacement": lk_place,
            "Representation": ifc.create_entity("IfcProductDefinitionShape", Representations=[lk_rep]),
        }
        if predef:
            kw_l["PredefinedType"] = predef
        lk_elem = ifc.create_entity(ifc_cls, **kw_l)
        physical_elements.append(lk_elem)
        container_elements[_pick_container((na.z_mm + nb.z_mm) / 2.0)].append(lk_elem)
        _attach_item_uniclass(
            lk_elem,
            description=f"{lnk.link_type} structural connection",
            role=lnk.link_type,
            material=None,
            explicit=[lnk.uniclass_code],
        )

        an_conn = ifc.create_entity(
            "IfcStructuralPointConnection",
            GlobalId=_guid(),
            Name=f"AN_LNK_{lnk.id}",
        )
        analytical_items.append(an_conn)

    # 4. Physical foundations / supports + analytical point connections
    for sup in graph.supports:
        nd = node_map.get(sup.node_id)
        if not nd:
            continue
        bx_m = max(0.25, sup.width_mm / 1000.0)
        by_m = max(0.25, sup.length_mm / 1000.0)
        bz_m = max(0.15, sup.depth_mm / 1000.0)
        ft_place = ifc.create_entity(
            "IfcLocalPlacement",
            PlacementRelTo=fac_place,
            RelativePlacement=ifc.create_entity(
                "IfcAxis2Placement3D",
                Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(nd.x_mm / 1000.0, nd.y_mm / 1000.0, (nd.z_mm / 1000.0) - bz_m)),
            ),
        )
        ft_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=bx_m, YDim=by_m)
        ft_solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=ft_prof,
            Position=ifc.create_entity("IfcAxis2Placement3D", Location=origin),
            ExtrudedDirection=dir_z,
            Depth=bz_m,
        )
        ft_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_subctx,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[ft_solid],
        )
        def_cls, def_pre = _support_default_ifc(sup.foundation_type)
        ifc_cls, predef = _validated_entity_and_type(sup.ifc_entity, sup.ifc_predefined_type, def_cls, def_pre)
        kw_f: dict[str, Any] = {
            "GlobalId": _guid(),
            "Name": f"{sup.id} ({sup.foundation_type})",
            "ObjectType": f"{int(sup.width_mm)}x{int(sup.length_mm)}x{int(sup.depth_mm)} mm",
            "ObjectPlacement": ft_place,
            "Representation": ifc.create_entity("IfcProductDefinitionShape", Representations=[ft_rep]),
        }
        if predef:
            kw_f["PredefinedType"] = predef
        ft_elem = ifc.create_entity(ifc_cls, **kw_f)
        physical_elements.append(ft_elem)
        container_elements[_pick_container(nd.z_mm)].append(ft_elem)
        _attach_item_uniclass(
            ft_elem,
            description=f"{sup.foundation_type} foundation support",
            role=sup.foundation_type,
            material="C25/30",
            explicit=[sup.uniclass_code, sup.uniclass_ef, sup.uniclass_ss, sup.uniclass_pr],
        )

        # Analytical point connection + boundary condition
        bc = ifc.create_entity(
            "IfcBoundaryNodeCondition",
            Name=f"BC_{sup.id}",
        )
        an_sup = ifc.create_entity(
            "IfcStructuralPointConnection",
            GlobalId=_guid(),
            Name=f"AN_SUP_{sup.id}",
            AppliedCondition=bc,
        )
        analytical_items.append(an_sup)

    for cont, elems in container_elements.items():
        if elems:
            ifc.create_entity(
                "IfcRelContainedInSpatialStructure",
                GlobalId=_guid(),
                RelatingStructure=cont,
                RelatedElements=elems,
            )

    if analytical_items:
        ifc.create_entity(
            "IfcRelAssignsToGroup",
            GlobalId=_guid(),
            RelatedObjects=analytical_items,
            RelatingGroup=analysis_model,
        )
    for code, (ref, objs) in cls_refs.items():
        if objs:
            ifc.create_entity(
                "IfcRelAssociatesClassification",
                GlobalId=_guid(),
                RelatedObjects=objs,
                RelatingClassification=ref,
            )

    ifc.write(str(out))

    # Post-export self-check with ifcopenshell.open
    reloaded = ifcopenshell.open(str(out))
    legacy_building_elem_count = sum(1 for e in reloaded if e.is_a() == "IfcBuildingElement")
    entity_breakdown: dict[str, int] = defaultdict(int)
    for el in reloaded.by_type("IfcProduct"):
        entity_breakdown[el.is_a()] += 1
    validation_summary = {
        "reloaded_ok": True,
        "schema": reloaded.schema,
        "product_count": len(reloaded.by_type("IfcProduct")),
        "opening_elements_count": len(reloaded.by_type("IfcOpeningElement")),
        "void_rels_count": len(reloaded.by_type("IfcRelVoidsElement")),
        "structural_items_count": len(reloaded.by_type("IfcStructuralItem")),
        "classification_refs_count": len(reloaded.by_type("IfcClassificationReference")),
        "legacy_IfcBuildingElement_count": legacy_building_elem_count,
        "entity_breakdown": dict(sorted(entity_breakdown.items())),
    }

    return {
        "status": "ok",
        "schema": "IFC4X3_ADD2",
        "ifc_path": str(out),
        "facility_entity": facility_entity,
        "spatial_containers_count": len(level_containers),
        "physical_elements_count": len(physical_elements),
        "opening_elements_count": opening_elements_count,
        "analytical_items_count": len(analytical_items),
        "uniclass_codes": sorted(cls_refs.keys()),
        "validation": validation_summary,
    }
