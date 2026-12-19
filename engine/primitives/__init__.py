"""Midusa 3-Tier Structural Primitives Package (Tier 1 FEM, Tier 2 Analytical/IFC, Tier 3 Domain Catalog)."""

from engine.primitives.assembler import (
    AssemblyPlan,
    assemble_plan_to_graph,
    get_compact_assembly_schema_prompt,
)
from engine.primitives.plan_normalizer import normalize_assembly_plan_dict
from engine.primitives.core_types import (
    ActiveForceState,
    BoundaryInterface,
    NonlinearityFlag,
    OrthogonalProperties,
    PrimitiveProvenance,
    TopologicalDimension,
)
from engine.primitives.critics import (
    critic_gate1_topology_ports,
    critic_gate2_fidelity,
    critic_gate3_opensees_smoke,
)
from engine.primitives.domain_catalog import (
    get_prompt_catalog_context,
    list_domain_components,
    load_domain_catalog,
    resolve_domain_component,
)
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
from engine.primitives.ifc_schema import (
    get_analytical_counterpart,
    get_ifc4x3_structural_map,
    get_prompt_ifc_manifest,
    load_ifc_manifest,
    validate_ifc_entity,
)
from engine.primitives.mesher import mesh_surface_to_quads
from engine.primitives.port_contracts import (
    EndRelease,
    LinkContract,
    PortSpec,
    PortType,
    get_prompt_port_contracts,
    resolve_end_release,
    validate_link_port_compatibility,
    validate_member_release_for_role,
)
from engine.primitives.section_library import (
    ISO668_CONTAINER_SPECS,
    SectionProps,
    compute_orthotropic_panel_properties,
    list_section_families_summary,
    next_larger_section,
    resolve_section,
)
from engine.primitives.uniclass_index import (
    build_uniclass_index,
    get_uniclass_code,
    resolve_codes_for_component,
    search_uniclass,
    validate_uniclass_code,
)

__all__ = [
    "ActiveForceState",
    "AssemblyPlan",
    "BoundaryInterface",
    "EndRelease",
    "ISO668_CONTAINER_SPECS",
    "LinkContract",
    "NonlinearityFlag",
    "OrthogonalProperties",
    "PortSpec",
    "PortType",
    "PrimitiveProvenance",
    "SectionProps",
    "TIER1_FEM_REGISTRY",
    "TopologicalDimension",
    "assemble_plan_to_graph",
    "build_uniclass_index",
    "compute_orthotropic_panel_properties",
    "critic_gate1_topology_ports",
    "critic_gate2_fidelity",
    "critic_gate3_opensees_smoke",
    "get_analytical_counterpart",
    "get_compact_assembly_schema_prompt",
    "get_ifc4x3_structural_map",
    "get_prompt_catalog_context",
    "get_prompt_ifc_manifest",
    "get_prompt_port_contracts",
    "get_uniclass_code",
    "kn_to_n",
    "knm3_to_nmm3",
    "knm_to_nmm",
    "kpa_to_mpa",
    "list_domain_components",
    "list_section_families_summary",
    "load_domain_catalog",
    "load_ifc_manifest",
    "mesh_surface_to_quads",
    "mpa_to_kpa",
    "n_to_kn",
    "next_larger_section",
    "nmm_to_knm",
    "normalize_assembly_plan_dict",
    "resolve_codes_for_component",
    "resolve_domain_component",
    "resolve_end_release",
    "resolve_section",
    "search_uniclass",
    "section_properties_n_mm",
    "validate_ifc_entity",
    "validate_link_port_compatibility",
    "validate_member_release_for_role",
    "validate_uniclass_code",
]
