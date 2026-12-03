"""Tier 2: IFC4X3_ADD2-Aligned Analytical Structural Primitives & Eurocode Verification Hooks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from engine.primitives.core_types import (
    ActiveForceState,
    BoundaryInterface,
    NonlinearityFlag,
    OrthogonalProperties,
    TopologicalDimension,
)


class CurveMember(BaseModel):
    id: str
    ifc_entity: str = "IfcStructuralCurveMember"
    role: str = "beam"
    tier1_fem_type: Literal["fem_beam_column_1d", "fem_truss_1d"] = "fem_beam_column_1d"
    orthogonal: OrthogonalProperties = Field(
        default_factory=lambda: OrthogonalProperties(
            dimension=TopologicalDimension.D1_CURVE,
            force_states=[ActiveForceState.AXIAL_N, ActiveForceState.SHEAR_VY_VZ, ActiveForceState.BENDING_MY_MZ],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.RIGID,
        )
    )
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1992-1-1", "EN 1993-1-1"])


class SurfaceMember(BaseModel):
    id: str
    ifc_entity: str = "IfcStructuralSurfaceMember"
    role: str = "slab"
    tier1_fem_type: Literal["fem_shell_2d"] = "fem_shell_2d"
    thickness_mm: float = 200.0
    orthogonal: OrthogonalProperties = Field(
        default_factory=lambda: OrthogonalProperties(
            dimension=TopologicalDimension.D2_SURFACE,
            force_states=[ActiveForceState.MEMBRANE_IN_PLANE, ActiveForceState.PLATE_BENDING],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.RIGID,
        )
    )
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1992-1-1 §6.1", "EN 1992-1-1 §6.2.2"])


class PointSupport(BaseModel):
    id: str
    ifc_entity: str = "IfcStructuralPointConnection"
    foundation_type: str = "pad_footing"
    q_allow_kpa: float = 150.0
    orthogonal: OrthogonalProperties = Field(
        default_factory=lambda: OrthogonalProperties(
            dimension=TopologicalDimension.D0_POINT,
            force_states=[ActiveForceState.AXIAL_N, ActiveForceState.SHEAR_VY_VZ, ActiveForceState.BENDING_MY_MZ],
            nonlinearity=[NonlinearityFlag.COMPRESSION_ONLY],
            boundary_interface=BoundaryInterface.RIGID,
        )
    )
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1997-1 §6.5", "EN 1992-1-1 §6.4"])


class CurveSupport(BaseModel):
    id: str
    ifc_entity: str = "IfcStructuralCurveConnection"
    foundation_type: str = "strip_footing"
    q_allow_kpa: float = 150.0
    scour_depth_mm: float = 0.0
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1997-1 §6.5", "EN 1997-1 §2.4.2"])


class SurfaceSupport(BaseModel):
    id: str
    ifc_entity: str = "IfcStructuralSurfaceConnection"
    subgrade_ks_kn_m3: float = 25000.0
    q_allow_kpa: float = 150.0
    orthogonal: OrthogonalProperties = Field(
        default_factory=lambda: OrthogonalProperties(
            dimension=TopologicalDimension.D2_SURFACE,
            force_states=[ActiveForceState.AXIAL_N],
            nonlinearity=[NonlinearityFlag.COMPRESSION_ONLY],
            boundary_interface=BoundaryInterface.WINKLER_SOIL_SSI,
        )
    )
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1997-1 §6.5", "EN 1997-1 §6.6"])


class LinkConnection(BaseModel):
    id: str
    ifc_entity: str = "IfcBoundaryNodeCondition"
    link_type: str = "elastomeric_bearing"
    stiffness_kn_mm: float = 50.0
    orthogonal: OrthogonalProperties = Field(
        default_factory=lambda: OrthogonalProperties(
            dimension=TopologicalDimension.D0_POINT,
            force_states=[ActiveForceState.AXIAL_N, ActiveForceState.SHEAR_VY_VZ],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.SEMI_RIGID_SPRING,
        )
    )
    eurocode_hooks: list[str] = Field(default_factory=lambda: ["EN 1337", "EN 1991-1-5"])
