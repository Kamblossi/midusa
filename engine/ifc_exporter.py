"""ISO 16739-1:2024 (IFC4X3_ADD2) Exporter with Uniclass 2015 Classification & Structural Analysis Model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from engine.structural_graph import StructuralGraph


def _guid() -> str:
    import ifcopenshell.guid

    return ifcopenshell.guid.new()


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


def export_graph_to_ifc4x3(
    graph: StructuralGraph | dict[str, Any],
    design_basis: dict[str, Any] | None = None,
    calc_report: dict[str, Any] | None = None,
    output_path: str | Path = "model.ifc",
) -> dict[str, Any]:
    """Export a Midusa StructuralGraph to an ISO 16739-1:2024 (IFC4X3_ADD2) STEP file.

    Includes:
    - Spatial hierarchy: IfcProject -> IfcSite -> Facility (IfcBridge / IfcRoad / IfcBuilding)
    - Physical elements with IfcExtrudedAreaSolid geometry (meters) and Uniclass 2015 IfcClassificationReference
    - Analytical model: IfcStructuralAnalysisModel + IfcStructuralCurveMember / IfcStructuralSurfaceMember
    """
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

    topo_low = (graph.typology or "").lower()
    if "bridge" in topo_low:
        facility_entity = "IfcBridge"
        facility_uniclass = "EF_20_50_10"
    elif "footpath" in topo_low or "road" in topo_low:
        facility_entity = "IfcRoad"
        facility_uniclass = "EF_30"
    else:
        facility_entity = "IfcBuilding"
        facility_uniclass = "EF_20_10"

    fac_place = ifc.create_entity("IfcLocalPlacement", PlacementRelTo=site_place, RelativePlacement=wcs)
    facility = ifc.create_entity(
        facility_entity,
        GlobalId=_guid(),
        Name=graph.title or "Primary Facility",
        ObjectPlacement=fac_place,
    )
    ifc.create_entity("IfcRelAggregates", GlobalId=_guid(), RelatingObject=site, RelatedObjects=[facility])

    # Uniclass 2015 Classification System
    uniclass_cls = ifc.create_entity(
        "IfcClassification",
        Source="NBS Uniclass 2015",
        Edition="2026-10",
        Name="Uniclass 2015",
    )
    cls_refs: dict[str, Any] = {}

    def _attach_uniclass(elem: Any, code: str, title: str = "") -> None:
        if not code:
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

    _attach_uniclass(facility, graph.metadata.get("uniclass_entity") or facility_uniclass, graph.typology)

    node_map = {n.id: n for n in graph.nodes}
    physical_elements: list[Any] = []
    analytical_items: list[Any] = []

    # Analytical Structural Analysis Model
    analysis_model = ifc.create_entity(
        "IfcStructuralAnalysisModel",
        GlobalId=_guid(),
        Name=f"Midusa OpenSeesPy Model ({graph.typology})",
        PredefinedType="LOADING_3D",
        OrientationOf2DPlane=wcs,
    )
    ifc.create_entity("IfcRelDeclares", GlobalId=_guid(), RelatingContext=project, RelatedDefinitions=[analysis_model])

    # Create physical members + analytical curve members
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

        w_m = max(0.03, m.width_mm / 1000.0)
        d_m = max(0.03, m.depth_mm / 1000.0)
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

        if m.ifc_entity and m.ifc_entity in {"IfcColumn", "IfcBeam", "IfcMember", "IfcWall", "IfcKerb"}:
            ifc_cls = m.ifc_entity
        elif m.role == "column":
            ifc_cls = "IfcColumn"
        elif m.role in {"beam", "girder", "chord"}:
            ifc_cls = "IfcBeam"
        else:
            ifc_cls = "IfcMember"

        elem = ifc.create_entity(
            ifc_cls,
            GlobalId=_guid(),
            Name=f"{m.id} ({m.group})",
            ObjectType=f"{m.material} {m.section_type.upper()} {int(m.width_mm)}x{int(m.depth_mm)} mm",
            ObjectPlacement=local_place,
            Representation=prod_shape,
        )
        physical_elements.append(elem)
        _attach_uniclass(elem, m.uniclass_code or ("Ss_20_05_15_70" if ifc_cls == "IfcBeam" else "Pr_20_85_84_68"), m.role)

        # Analytical curve member
        an_curve = ifc.create_entity(
            "IfcStructuralCurveMember",
            GlobalId=_guid(),
            Name=f"AN_{m.id}",
            PredefinedType="RIGID_JOINED_MEMBER" if m.release == "rigid" else "PIN_JOINED_MEMBER",
            Axis=ifc.create_entity("IfcDirection", DirectionRatios=x_dir),
        )
        analytical_items.append(an_curve)

    # Create physical surfaces (slabs/decks/footpaths) + analytical surface members
    for s in graph.surfaces:
        pts = [node_map[nid] for nid in s.node_ids if nid in node_map]
        if len(pts) < 3:
            continue
        xs = [p.x_mm / 1000.0 for p in pts]
        ys = [p.y_mm / 1000.0 for p in pts]
        zs = [p.z_mm / 1000.0 for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        z0 = sum(zs) / len(zs)
        lx_m = max(0.2, max_x - min_x)
        ly_m = max(0.2, max_y - min_y)
        t_m = max(0.01, s.thickness_mm / 1000.0)

        slab_place = ifc.create_entity(
            "IfcLocalPlacement",
            PlacementRelTo=fac_place,
            RelativePlacement=ifc.create_entity(
                "IfcAxis2Placement3D",
                Location=ifc.create_entity("IfcCartesianPoint", Coordinates=((min_x + max_x) / 2.0, (min_y + max_y) / 2.0, z0)),
            ),
        )
        slab_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=lx_m, YDim=ly_m)
        slab_solid = ifc.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=slab_prof,
            Position=ifc.create_entity("IfcAxis2Placement3D", Location=origin),
            ExtrudedDirection=dir_z,
            Depth=t_m,
        )
        slab_rep = ifc.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=body_subctx,
            RepresentationIdentifier="Body",
            RepresentationType="SweptSolid",
            Items=[slab_solid],
        )
        ifc_cls = s.ifc_entity if s.ifc_entity in {"IfcSlab", "IfcPavement", "IfcPlate"} else "IfcSlab"
        slab_elem = ifc.create_entity(
            ifc_cls,
            GlobalId=_guid(),
            Name=f"{s.id} ({s.role})",
            ObjectType=f"{s.material} t={int(s.thickness_mm)} mm",
            ObjectPlacement=slab_place,
            Representation=ifc.create_entity("IfcProductDefinitionShape", Representations=[slab_rep]),
        )
        physical_elements.append(slab_elem)
        _attach_uniclass(slab_elem, s.uniclass_code or "Ss_20_50_10_70", s.role)

        an_surf = ifc.create_entity(
            "IfcStructuralSurfaceMember",
            GlobalId=_guid(),
            Name=f"AN_{s.id}",
            PredefinedType="SHELL",
            Thickness=t_m,
        )
        analytical_items.append(an_surf)

    # Create physical footings
    for sup in graph.supports:
        nd = node_map.get(sup.node_id)
        if not nd:
            continue
        bx_m = max(0.3, sup.width_mm / 1000.0)
        by_m = max(0.3, sup.length_mm / 1000.0)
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
        ft_elem = ifc.create_entity(
            "IfcFooting",
            GlobalId=_guid(),
            Name=f"{sup.id} ({sup.foundation_type})",
            ObjectType=f"{int(sup.width_mm)}x{int(sup.length_mm)}x{int(sup.depth_mm)} mm",
            ObjectPlacement=ft_place,
            Representation=ifc.create_entity("IfcProductDefinitionShape", Representations=[ft_rep]),
        )
        physical_elements.append(ft_elem)
        _attach_uniclass(ft_elem, sup.uniclass_code or "Pr_20_85_10_27", sup.foundation_type)

    if physical_elements:
        ifc.create_entity(
            "IfcRelContainedInSpatialStructure",
            GlobalId=_guid(),
            RelatingStructure=facility,
            RelatedElements=physical_elements,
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
    return {
        "status": "ok",
        "schema": "IFC4X3_ADD2",
        "ifc_path": str(out),
        "facility_entity": facility_entity,
        "physical_elements_count": len(physical_elements),
        "analytical_items_count": len(analytical_items),
        "uniclass_codes": sorted(cls_refs.keys()),
    }
