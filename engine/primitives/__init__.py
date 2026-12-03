"""Midusa 3-Tier Structural Primitives Package (Tier 1 FEM, Tier 2 Analytical/IFC, Tier 3 Domain Catalog)."""

from engine.primitives.core_types import (
    ActiveForceState,
    BoundaryInterface,
    NonlinearityFlag,
    OrthogonalProperties,
    PrimitiveProvenance,
    TopologicalDimension,
)
from engine.primitives.domain_catalog import list_domain_components, load_domain_catalog
from engine.primitives.fem_core import (
    TIER1_FEM_REGISTRY,
    kn_to_n,
    knm3_to_nmm3,
    knm_to_nmm,
    kpa_to_mpa,
    mpa_to_kpa,
    n_to_kn,
    nmm_to_knm,
    section_properties_n_mm,
)
from engine.primitives.ifc_schema import get_ifc4x3_structural_map
from engine.primitives.mesher import mesh_surface_to_quads
from engine.primitives.uniclass_index import build_uniclass_index, get_uniclass_code, search_uniclass

__all__ = [
    "ActiveForceState",
    "BoundaryInterface",
    "NonlinearityFlag",
    "OrthogonalProperties",
    "PrimitiveProvenance",
    "TIER1_FEM_REGISTRY",
    "TopologicalDimension",
    "build_uniclass_index",
    "get_ifc4x3_structural_map",
    "get_uniclass_code",
    "kn_to_n",
    "knm3_to_nmm3",
    "knm_to_nmm",
    "kpa_to_mpa",
    "list_domain_components",
    "load_domain_catalog",
    "mesh_surface_to_quads",
    "mpa_to_kpa",
    "n_to_kn",
    "nmm_to_knm",
    "search_uniclass",
    "section_properties_n_mm",
]
