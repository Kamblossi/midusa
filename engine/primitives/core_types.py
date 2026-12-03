"""Four Orthogonal Properties & Canonical Base Models for Midusa's 3-Tier Primitives Architecture."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TopologicalDimension(str, Enum):
    D0_POINT = "D0_POINT"
    D1_CURVE = "D1_CURVE"
    D2_SURFACE = "D2_SURFACE"
    D3_VOLUME = "D3_VOLUME"


class ActiveForceState(str, Enum):
    AXIAL_N = "AXIAL_N"
    SHEAR_VY_VZ = "SHEAR_VY_VZ"
    BENDING_MY_MZ = "BENDING_MY_MZ"
    TORSION_T = "TORSION_T"
    MEMBRANE_IN_PLANE = "MEMBRANE_IN_PLANE"
    PLATE_BENDING = "PLATE_BENDING"
    SOLID_3D_STRESS = "SOLID_3D_STRESS"


class NonlinearityFlag(str, Enum):
    LINEAR_ELASTIC = "LINEAR_ELASTIC"
    TENSION_ONLY = "TENSION_ONLY"
    COMPRESSION_ONLY = "COMPRESSION_ONLY"
    PLASTIC_HINGE = "PLASTIC_HINGE"
    P_DELTA_LARGE_DISP = "P_DELTA_LARGE_DISP"


class BoundaryInterface(str, Enum):
    RIGID = "RIGID"
    PINNED = "PINNED"
    SEMI_RIGID_SPRING = "SEMI_RIGID_SPRING"
    GAP_CONTACT = "GAP_CONTACT"
    WINKLER_SOIL_SSI = "WINKLER_SOIL_SSI"


class OrthogonalProperties(BaseModel):
    """Every Tier 1/2/3 primitive is defined along these 4 orthogonal axes."""

    dimension: TopologicalDimension
    force_states: list[ActiveForceState] = Field(default_factory=list)
    nonlinearity: list[NonlinearityFlag] = Field(default_factory=lambda: [NonlinearityFlag.LINEAR_ELASTIC])
    boundary_interface: BoundaryInterface = BoundaryInterface.RIGID


class PrimitiveProvenance(BaseModel):
    tier3_id: str = ""
    display_name: str = ""
    uniclass_ef: str = ""
    uniclass_ss: str = ""
    uniclass_pr: str = ""
    ifc_physical_entity: str = ""
    ifc_analytical_entity: str = ""
    tier1_fem_type: str = ""
    orthogonal: OrthogonalProperties | None = None
    eurocode_clauses: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
