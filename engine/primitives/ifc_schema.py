"""IFC 4.3 ADD2 (ISO 16739-1:2024) Schema Introspector via IfcOpenShell + EXPRESS Fallback."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_PATH = REPO_ROOT / "docs" / "IFC4X3_ADD2.exp"
DEFAULT_CACHE_PATH = REPO_ROOT / "workspaces" / ".primitives_index" / "ifc4x3_structural_map.json"

ANALYTICAL_ENTITIES = (
    "IfcStructuralCurveMember",
    "IfcStructuralSurfaceMember",
    "IfcStructuralPointConnection",
    "IfcStructuralCurveConnection",
    "IfcStructuralSurfaceConnection",
    "IfcStructuralLoadCase",
    "IfcStructuralLoadGroup",
    "IfcBoundaryNodeCondition",
    "IfcBoundaryEdgeCondition",
    "IfcBoundaryFaceCondition",
    "IfcStructuralPointAction",
    "IfcStructuralLinearAction",
    "IfcStructuralPlanarAction",
)

PHYSICAL_ENTITIES = (
    "IfcBeam",
    "IfcColumn",
    "IfcMember",
    "IfcPlate",
    "IfcSlab",
    "IfcWall",
    "IfcFooting",
    "IfcPile",
    "IfcDeepFoundation",
    "IfcReinforcingBar",
    "IfcReinforcingMesh",
    "IfcBridge",
    "IfcBridgePart",
    "IfcBearing",
    "IfcPavement",
    "IfcKerb",
    "IfcRoadPart",
    "IfcEarthworksCut",
    "IfcEarthworksFill",
    "IfcCourse",
)


def _extract_via_ifcopenshell() -> dict[str, Any] | None:
    try:
        import ifcopenshell
        schema = ifcopenshell.ifcopenshell_wrapper.schema_by_name("IFC4X3_ADD2")
    except Exception:
        return None

    pset_qto = None
    try:
        import ifcopenshell.util.pset
        pset_qto = ifcopenshell.util.pset.PsetQto("IFC4X3_ADD2")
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
                psets = sorted(list(pset_qto.get_applicable_names(name)))[:12]
            except Exception:
                psets = []
        return {
            "name": name,
            "found": True,
            "supertype": super_name,
            "is_abstract": is_abs,
            "predefined_type_enum_values": enum_vals,
            "applicable_psets_qtos": psets,
        }

    return {
        "schema": "IFC4X3_ADD2",
        "source": "ifcopenshell",
        "analytical": {n: _inspect_entity(n) for n in ANALYTICAL_ENTITIES},
        "physical": {n: _inspect_entity(n) for n in PHYSICAL_ENTITIES},
    }


def _extract_via_exp_fallback(exp_path: Path) -> dict[str, Any]:
    text = exp_path.read_text(encoding="utf-8", errors="replace") if exp_path.is_file() else ""
    entities_found = set(re.findall(r"ENTITY\s+(Ifc[A-Za-z0-9_]+)", text))

    def _stub(name: str) -> dict[str, Any]:
        return {
            "name": name,
            "found": name in entities_found,
            "supertype": None,
            "is_abstract": False,
            "predefined_type_enum_values": [],
            "applicable_psets_qtos": [],
        }

    return {
        "schema": "IFC4X3_ADD2",
        "source": "express_fallback",
        "analytical": {n: _stub(n) for n in ANALYTICAL_ENTITIES},
        "physical": {n: _stub(n) for n in PHYSICAL_ENTITIES},
    }


def get_ifc4x3_structural_map(
    *,
    force: bool = False,
    cache_path: Path | None = None,
    exp_path: Path | None = None,
) -> dict[str, Any]:
    """Return canonical IFC4X3_ADD2 analytical & physical entity definitions, cached to JSON."""
    cpath = cache_path or DEFAULT_CACHE_PATH
    if not force and cpath.is_file():
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema") == "IFC4X3_ADD2":
                return data
        except Exception:
            pass

    payload = _extract_via_ifcopenshell()
    if payload is None:
        payload = _extract_via_exp_fallback(exp_path or DEFAULT_EXP_PATH)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
