"""IFC 4.3 ADD2 (ISO 16739-1:2024) Schema Authority via IfcOpenShell + EXPRESS Fallback."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_PATH = REPO_ROOT / "docs" / "IFC4X3_ADD2.exp"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "workspaces" / ".primitives_index" / "ifc4x3_manifest.json"
DEFAULT_CACHE_PATH = DEFAULT_MANIFEST_PATH  # Legacy alias

SPATIAL_ENTITIES = (
    "IfcSite",
    "IfcBuilding",
    "IfcBuildingStorey",
    "IfcBridge",
    "IfcBridgePart",
    "IfcRoad",
    "IfcRoadPart",
    "IfcFacility",
    "IfcFacilityPart",
)

PHYSICAL_ENTITIES = (
    "IfcBeam",
    "IfcColumn",
    "IfcMember",
    "IfcPlate",
    "IfcSlab",
    "IfcWall",
    "IfcRoof",
    "IfcFooting",
    "IfcPile",
    "IfcDeepFoundation",
    "IfcBearing",
    "IfcPavement",
    "IfcKerb",
    "IfcOpeningElement",
    "IfcFastener",
    "IfcMechanicalFastener",
    "IfcReinforcingBar",
    "IfcReinforcingMesh",
    "IfcCourse",
    "IfcEarthworksCut",
    "IfcEarthworksFill",
    "IfcBuiltElement",
    "IfcElement",
)

ANALYTICAL_ENTITIES = (
    "IfcStructuralCurveMember",
    "IfcStructuralSurfaceMember",
    "IfcStructuralPointConnection",
    "IfcStructuralCurveConnection",
    "IfcStructuralSurfaceConnection",
    "IfcBoundaryNodeCondition",
    "IfcBoundaryEdgeCondition",
    "IfcBoundaryFaceCondition",
    "IfcStructuralPointAction",
    "IfcStructuralLinearAction",
    "IfcStructuralPlanarAction",
    "IfcStructuralCurveAction",
    "IfcStructuralSurfaceAction",
    "IfcStructuralLoadCase",
    "IfcStructuralLoadGroup",
)

ALL_TARGET_ENTITIES = SPATIAL_ENTITIES + PHYSICAL_ENTITIES + ANALYTICAL_ENTITIES

ANALYTICAL_COUNTERPARTS: dict[str, str] = {
    "IfcBeam": "IfcStructuralCurveMember",
    "IfcColumn": "IfcStructuralCurveMember",
    "IfcMember": "IfcStructuralCurveMember",
    "IfcKerb": "IfcStructuralCurveMember",
    "IfcPile": "IfcStructuralCurveMember",
    "IfcPlate": "IfcStructuralSurfaceMember",
    "IfcSlab": "IfcStructuralSurfaceMember",
    "IfcWall": "IfcStructuralSurfaceMember",
    "IfcRoof": "IfcStructuralSurfaceMember",
    "IfcPavement": "IfcStructuralSurfaceMember",
    "IfcCourse": "IfcStructuralSurfaceMember",
    "IfcBridgePart": "IfcStructuralCurveConnection",
    "IfcRoadPart": "IfcStructuralSurfaceMember",
    "IfcFooting": "IfcStructuralPointConnection",
    "IfcDeepFoundation": "IfcStructuralPointConnection",
    "IfcBearing": "IfcBoundaryNodeCondition",
    "IfcFastener": "IfcStructuralPointConnection",
    "IfcMechanicalFastener": "IfcStructuralPointConnection",
    "IfcReinforcingBar": "IfcStructuralCurveMember",
    "IfcReinforcingMesh": "IfcStructuralSurfaceMember",
    "IfcOpeningElement": "IfcOpeningElement",
    "IfcEarthworksCut": "IfcStructuralSurfaceConnection",
    "IfcEarthworksFill": "IfcStructuralSurfaceConnection",
}

VALID_SPATIAL_CONTAINERS: dict[str, list[str]] = {
    "IfcBuilding": ["IfcSite"],
    "IfcBuildingStorey": ["IfcBuilding"],
    "IfcBridge": ["IfcSite"],
    "IfcBridgePart": ["IfcBridge"],
    "IfcRoad": ["IfcSite"],
    "IfcRoadPart": ["IfcRoad"],
    "IfcFacility": ["IfcSite"],
    "IfcFacilityPart": ["IfcFacility"],
    "IfcBeam": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcFacility"],
    "IfcColumn": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcFacility"],
    "IfcMember": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcFacility"],
    "IfcPlate": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcFacility"],
    "IfcSlab": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcRoadPart", "IfcFacility"],
    "IfcWall": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcFacility"],
    "IfcRoof": ["IfcBuildingStorey", "IfcBuilding", "IfcFacility"],
    "IfcFooting": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcSite"],
    "IfcPile": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcSite"],
    "IfcDeepFoundation": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcBridge", "IfcSite"],
    "IfcBearing": ["IfcBridgePart", "IfcBridge", "IfcBuildingStorey", "IfcBuilding"],
    "IfcPavement": ["IfcRoadPart", "IfcRoad", "IfcBridgePart", "IfcSite"],
    "IfcKerb": ["IfcRoadPart", "IfcRoad", "IfcBridgePart", "IfcBridge"],
    "IfcCourse": ["IfcRoadPart", "IfcRoad", "IfcSite"],
    "IfcOpeningElement": ["IfcWall", "IfcSlab", "IfcRoof", "IfcPlate", "IfcBeam"],
    "IfcFastener": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcFacility"],
    "IfcMechanicalFastener": ["IfcBuildingStorey", "IfcBuilding", "IfcBridgePart", "IfcFacility"],
    "IfcReinforcingBar": ["IfcBeam", "IfcColumn", "IfcSlab", "IfcWall", "IfcFooting", "IfcPile"],
    "IfcReinforcingMesh": ["IfcSlab", "IfcWall", "IfcFooting", "IfcPavement"],
}

_MANIFEST_CACHE: dict[str, Any] | None = None


def _entity_category(name: str) -> str:
    if name in SPATIAL_ENTITIES:
        return "spatial"
    if name in ANALYTICAL_ENTITIES:
        return "analytical"
    return "physical"


def _extract_via_ifcopenshell() -> dict[str, Any] | None:
    try:
        import ifcopenshell
        schema = ifcopenshell.ifcopenshell_wrapper.schema_by_name("IFC4X3_ADD2")
    except Exception:
        return None

    pset_qto = None
    try:
        import ifcopenshell.util.pset
        # ifcopenshell.util.pset.PsetQto expects 'IFC4X3' key in templates_path
        for key in ("IFC4X3_ADD2", "IFC4X3"):
            try:
                pset_qto = ifcopenshell.util.pset.PsetQto(key)
                break
            except Exception:
                continue
    except Exception:
        pset_qto = None

    def _inspect_entity(name: str) -> dict[str, Any]:
        try:
            decl = schema.declaration_by_name(name)
        except Exception:
            return {"name": name, "found": False}

        super_name = decl.supertype().name() if hasattr(decl, "supertype") and decl.supertype() else None
        is_abs = bool(decl.is_abstract()) if hasattr(decl, "is_abstract") else False
        enum_vals: list[str] = []
        if hasattr(decl, "all_attributes"):
            for attr in decl.all_attributes():
                if attr.name() == "PredefinedType":
                    try:
                        ptype = attr.type_of_attribute().declared_type()
                        if hasattr(ptype, "enumeration_items"):
                            enum_vals = list(ptype.enumeration_items())
                    except Exception:
                        pass

        psets: list[str] = []
        if pset_qto is not None:
            try:
                psets = sorted(list(pset_qto.get_applicable_names(name)))[:16]
            except Exception:
                psets = []

        return {
            "name": name,
            "found": True,
            "category": _entity_category(name),
            "supertype": super_name,
            "is_abstract": is_abs,
            "predefined_type_enum_values": enum_vals,
            "valid_spatial_containers": VALID_SPATIAL_CONTAINERS.get(name, ["IfcFacility", "IfcSite"]),
            "analytical_counterpart": ANALYTICAL_COUNTERPARTS.get(name, ""),
            "pset_names": psets,
            "applicable_psets_qtos": psets,
        }

    entities = {n: _inspect_entity(n) for n in ALL_TARGET_ENTITIES}
    return {
        "schema": "IFC4X3_ADD2",
        "source": "ifcopenshell",
        "entities": entities,
        "spatial": {n: entities[n] for n in SPATIAL_ENTITIES},
        "physical": {n: entities[n] for n in PHYSICAL_ENTITIES},
        "analytical": {n: entities[n] for n in ANALYTICAL_ENTITIES},
    }


def _extract_via_exp_fallback(exp_path: Path) -> dict[str, Any]:
    text = exp_path.read_text(encoding="utf-8", errors="replace") if exp_path.is_file() else ""

    # Parse TYPE ... = ENUMERATION OF (...)
    enums: dict[str, list[str]] = {}
    for m in re.finditer(
        r"TYPE\s+(Ifc[A-Za-z0-9_]+)\s*=\s*ENUMERATION\s+OF\s*\((.*?)\)\s*;\s*END_TYPE\s*;",
        text,
        flags=re.DOTALL,
    ):
        ename = m.group(1)
        items = [x.strip() for x in re.split(r"[\s,]+", m.group(2)) if x.strip()]
        enums[ename] = items

    # Parse ENTITY blocks
    entity_meta: dict[str, dict[str, Any]] = {}
    for m in re.finditer(
        r"ENTITY\s+(Ifc[A-Za-z0-9_]+)(.*?)\bEND_ENTITY\s*;",
        text,
        flags=re.DOTALL,
    ):
        ename = m.group(1)
        body = m.group(2)
        header = body.split(";", 1)[0]
        is_abs = bool(re.search(r"\bABSTRACT\s+SUPERTYPE\b", header))
        sub_m = re.search(r"\bSUBTYPE\s+OF\s*\(\s*(Ifc[A-Za-z0-9_]+)\s*\)", header)
        super_name = sub_m.group(1) if sub_m else None
        pre_m = re.search(r"\bPredefinedType\s*:\s*(?:OPTIONAL\s+)?(Ifc[A-Za-z0-9_]+)\s*;", body)
        enum_type = pre_m.group(1) if pre_m else None
        entity_meta[ename] = {
            "supertype": super_name,
            "is_abstract": is_abs,
            "enum_type": enum_type,
        }

    def _build_entry(name: str) -> dict[str, Any]:
        meta = entity_meta.get(name)
        if meta is None:
            return {"name": name, "found": False}
        enum_vals = enums.get(meta["enum_type"] or "", [])
        return {
            "name": name,
            "found": True,
            "category": _entity_category(name),
            "supertype": meta["supertype"],
            "is_abstract": meta["is_abstract"],
            "predefined_type_enum_values": enum_vals,
            "valid_spatial_containers": VALID_SPATIAL_CONTAINERS.get(name, ["IfcFacility", "IfcSite"]),
            "analytical_counterpart": ANALYTICAL_COUNTERPARTS.get(name, ""),
            "pset_names": [],
            "applicable_psets_qtos": [],
        }

    entities = {n: _build_entry(n) for n in ALL_TARGET_ENTITIES}
    return {
        "schema": "IFC4X3_ADD2",
        "source": "express_fallback",
        "entities": entities,
        "spatial": {n: entities[n] for n in SPATIAL_ENTITIES},
        "physical": {n: entities[n] for n in PHYSICAL_ENTITIES},
        "analytical": {n: entities[n] for n in ANALYTICAL_ENTITIES},
    }


def load_ifc_manifest(
    *,
    force: bool = False,
    cache_path: Path | None = None,
    exp_path: Path | None = None,
) -> dict[str, Any]:
    """Load or extract and cache the canonical IFC4X3_ADD2 entity manifest."""
    global _MANIFEST_CACHE
    cpath = cache_path or DEFAULT_MANIFEST_PATH
    if not force and cache_path is None and _MANIFEST_CACHE is not None:
        return _MANIFEST_CACHE

    if not force and cpath.is_file():
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema") == "IFC4X3_ADD2" and isinstance(data.get("entities"), dict):
                if cache_path is None:
                    _MANIFEST_CACHE = data
                return data
        except Exception:
            pass

    payload = _extract_via_ifcopenshell()
    if payload is None:
        payload = _extract_via_exp_fallback(exp_path or DEFAULT_EXP_PATH)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if cache_path is None:
        _MANIFEST_CACHE = payload
    return payload


def get_ifc4x3_structural_map(
    *,
    force: bool = False,
    cache_path: Path | None = None,
    exp_path: Path | None = None,
) -> dict[str, Any]:
    """Return canonical IFC4X3_ADD2 analytical, physical & spatial entity definitions."""
    return load_ifc_manifest(force=force, cache_path=cache_path, exp_path=exp_path)


def validate_ifc_entity(
    entity_name: str,
    predefined_type: str | None = None,
    *,
    allow_abstract: bool = False,
) -> tuple[bool, str]:
    """Validate an IFC4X3_ADD2 entity name and optional PredefinedType enum value."""
    name = (entity_name or "").strip()
    if not name:
        return False, "Empty IFC entity name."
    if name == "IfcBuildingElement":
        return (
            False,
            "IfcBuildingElement is removed in IFC4X3_ADD2 (and abstract in legacy IFC); use a concrete subclass such as IfcBeam, IfcColumn, IfcMember, IfcPlate, IfcSlab, IfcWall, IfcRoof, or IfcFooting.",
        )

    manifest = load_ifc_manifest()
    entities = manifest.get("entities", {})
    entry = entities.get(name)

    if entry is None:
        # Dynamically check IfcOpenShell if not in curated target list
        try:
            import ifcopenshell
            schema = ifcopenshell.ifcopenshell_wrapper.schema_by_name("IFC4X3_ADD2")
            decl = schema.declaration_by_name(name)
            is_abs = bool(decl.is_abstract()) if hasattr(decl, "is_abstract") else False
            enums: list[str] = []
            if hasattr(decl, "all_attributes"):
                for attr in decl.all_attributes():
                    if attr.name() == "PredefinedType":
                        try:
                            ptype = attr.type_of_attribute().declared_type()
                            if hasattr(ptype, "enumeration_items"):
                                enums = list(ptype.enumeration_items())
                        except Exception:
                            pass
            entry = {
                "name": name,
                "found": True,
                "is_abstract": is_abs,
                "predefined_type_enum_values": enums,
            }
        except Exception:
            return False, f"Unknown IFC4X3_ADD2 entity '{name}'."

    if not entry.get("found", False):
        return False, f"IFC4X3_ADD2 entity '{name}' not found in schema."

    if entry.get("is_abstract", False) and not allow_abstract:
        return False, f"IFC entity '{name}' is ABSTRACT and cannot be instantiated directly."

    if name in {"IfcElement", "IfcBuiltElement"} and not allow_abstract:
        return False, f"IFC entity '{name}' is a generic base element; specify a concrete entity (e.g. IfcBeam, IfcColumn, IfcSlab, IfcMember)."

    if predefined_type is not None and str(predefined_type).strip():
        ptype_val = str(predefined_type).strip().upper()
        allowed_enums = entry.get("predefined_type_enum_values") or []
        if allowed_enums and ptype_val not in allowed_enums:
            return (
                False,
                f"Invalid PredefinedType '{predefined_type}' for {name}. Allowed: {', '.join(allowed_enums)}.",
            )

    return True, "ok"


def get_analytical_counterpart(physical_entity: str) -> str:
    """Return the canonical IFC4X3_ADD2 analytical entity for a physical entity."""
    name = (physical_entity or "").strip()
    if name in ANALYTICAL_COUNTERPARTS:
        return ANALYTICAL_COUNTERPARTS[name]
    manifest = load_ifc_manifest()
    entry = manifest.get("entities", {}).get(name, {})
    if entry.get("analytical_counterpart"):
        return str(entry["analytical_counterpart"])
    if name in ANALYTICAL_ENTITIES:
        return name
    return "IfcStructuralCurveMember"


def get_prompt_ifc_manifest(keywords: list[str] | None = None, max_chars: int = 3500) -> str:
    """Format a compact IFC4X3_ADD2 schema summary for LLM assembly prompts."""
    manifest = load_ifc_manifest()
    entities = manifest.get("entities", {})
    kw_low = [k.strip().lower() for k in (keywords or []) if k and k.strip()]

    def _fmt_entry(e: dict[str, Any]) -> str:
        enums = e.get("predefined_type_enum_values") or []
        enum_str = f" PredefinedType=[{', '.join(enums[:8])}{'...' if len(enums) > 8 else ''}]" if enums else ""
        ana = e.get("analytical_counterpart") or ""
        ana_str = f" -> {ana}" if ana else ""
        return f"- {e['name']}{ana_str}{enum_str}"

    concrete_entities = [
        e for e in entities.values()
        if e.get("found") and not e.get("is_abstract") and e["name"] not in {"IfcElement", "IfcBuiltElement"}
    ]

    if kw_low:
        scored: list[tuple[int, dict[str, Any]]] = []
        for e in concrete_entities:
            hay = f"{e['name']} {' '.join(e.get('predefined_type_enum_values') or [])} {' '.join(e.get('pset_names') or [])}".lower()
            hits = sum(1 for k in kw_low if k in hay)
            # Always keep core spatial & primary structural entities high priority
            if e["name"] in {"IfcBuilding", "IfcBuildingStorey", "IfcBridge", "IfcBridgePart", "IfcRoad", "IfcRoadPart", "IfcBeam", "IfcColumn", "IfcMember", "IfcSlab", "IfcWall", "IfcRoof", "IfcFooting", "IfcBearing"}:
                hits += 1
            scored.append((hits, e))
        scored.sort(key=lambda x: (-x[0], x[1]["name"]))
        ordered = [e for _, e in scored]
    else:
        ordered = concrete_entities

    lines = ["IFC4X3_ADD2 (ISO 16739-1:2024) Concrete Entities & PredefinedType Enums:"]
    total = len(lines[0])
    for e in ordered:
        line = _fmt_entry(e)
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)
