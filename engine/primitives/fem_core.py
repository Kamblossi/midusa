"""Tier 1: Domain-Agnostic OpenSeesPy FEM Element Registry & Strict N/mm/MPa Unit Guards."""

from __future__ import annotations

import math
from typing import Any

from engine.primitives.core_types import (
    ActiveForceState,
    BoundaryInterface,
    NonlinearityFlag,
    OrthogonalProperties,
    TopologicalDimension,
)

# ---- Canonical Internal Solver Unit System: N, mm, MPa (N/mm^2) ----


def kn_to_n(val_kn: float) -> float:
    return float(val_kn) * 1000.0


def n_to_kn(val_n: float) -> float:
    return float(val_n) / 1000.0


def knm_to_nmm(val_knm: float) -> float:
    return float(val_knm) * 1.0e6


def nmm_to_knm(val_nmm: float) -> float:
    return float(val_nmm) / 1.0e6


def kpa_to_mpa(val_kpa: float) -> float:
    return float(val_kpa) * 0.001


def mpa_to_kpa(val_mpa: float) -> float:
    return float(val_mpa) * 1000.0


def knm3_to_nmm3(val_knm3: float) -> float:
    """Convert Winkler subgrade modulus k_s from kN/m^3 to N/mm^3 (1 kN/m^3 = 1e-6 N/mm^3)."""
    return float(val_knm3) * 1.0e-6


TIER1_FEM_REGISTRY: dict[str, dict[str, Any]] = {
    "fem_node_0d": {
        "opensees_cmd": "ops.node(tag, x_mm, y_mm, z_mm)",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D0_POINT,
            force_states=[],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.RIGID,
        ),
    },
    "fem_truss_1d": {
        "opensees_cmd": "ops.element('truss', tag, i, j, A_mm2, matTag)",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D1_CURVE,
            force_states=[ActiveForceState.AXIAL_N],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC, NonlinearityFlag.TENSION_ONLY],
            boundary_interface=BoundaryInterface.PINNED,
        ),
    },
    "fem_beam_column_1d": {
        "opensees_cmd": "ops.element('elasticBeamColumn', tag, i, j, A_mm2, E_mpa, G_mpa, J_mm4, Iy_mm4, Iz_mm4, transfTag)",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D1_CURVE,
            force_states=[
                ActiveForceState.AXIAL_N,
                ActiveForceState.SHEAR_VY_VZ,
                ActiveForceState.BENDING_MY_MZ,
                ActiveForceState.TORSION_T,
            ],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.RIGID,
        ),
    },
    "fem_shell_2d": {
        "opensees_cmd": "ops.element('ShellMITC4', tag, n1, n2, n3, n4, secTag)",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D2_SURFACE,
            force_states=[ActiveForceState.MEMBRANE_IN_PLANE, ActiveForceState.PLATE_BENDING],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.RIGID,
        ),
    },
    "fem_zerolength_link": {
        "opensees_cmd": "ops.element('zeroLength', tag, i, j, '-mat', *mats, '-dir', *dirs)",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D0_POINT,
            force_states=[ActiveForceState.AXIAL_N, ActiveForceState.SHEAR_VY_VZ],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC, NonlinearityFlag.COMPRESSION_ONLY],
            boundary_interface=BoundaryInterface.WINKLER_SOIL_SSI,
        ),
    },
    "fem_solid_3d_equiv": {
        "opensees_cmd": "Thick ShellMITC4 / rigid-offset elasticBeamColumn + zeroLength SSI",
        "orthogonal": OrthogonalProperties(
            dimension=TopologicalDimension.D3_VOLUME,
            force_states=[ActiveForceState.SOLID_3D_STRESS],
            nonlinearity=[NonlinearityFlag.LINEAR_ELASTIC],
            boundary_interface=BoundaryInterface.WINKLER_SOIL_SSI,
        ),
    },
}


def section_properties_n_mm(
    section_type: str,
    width_mm: float,
    depth_mm: float,
    wall_thick_mm: float,
    material: str,
    release: str = "rigid",
) -> dict[str, float]:
    """Compute exact section and material properties in canonical N, mm, MPa units."""
    w = max(20.0, float(width_mm))
    d = max(20.0, float(depth_mm))
    t = max(2.0, float(wall_thick_mm or 6.0))
    stype = (section_type or "rhs").lower()

    if stype == "rect":
        area = w * d
        iy = (w * (d ** 3)) / 12.0
        iz = (d * (w ** 3)) / 12.0
        j = 0.141 * (min(w, d) ** 3) * max(w, d)
    elif stype == "circ":
        r = w / 2.0
        area = math.pi * (r ** 2)
        iy = iz = (math.pi * (r ** 4)) / 4.0
        j = 2.0 * iy
    elif stype == "chs":
        ro = w / 2.0
        ri = max(2.0, ro - t)
        area = math.pi * (ro ** 2 - ri ** 2)
        iy = iz = (math.pi * (ro ** 4 - ri ** 4)) / 4.0
        j = 2.0 * iy
    else:
        wi = max(5.0, w - 2.0 * t)
        di = max(5.0, d - 2.0 * t)
        area = max(100.0, w * d - wi * di)
        iy = max(1.0e5, (w * (d ** 3) - wi * (di ** 3)) / 12.0)
        iz = max(1.0e5, (d * (w ** 3) - di * (wi ** 3)) / 12.0)
        j = max(1.0e5, (iy + iz) * 0.5)

    mat = (material or "S275").upper()
    if "C30" in mat:
        e_mpa, nu, strength_mpa, is_steel = 33000.0, 0.20, 30.0, False
    elif "C25" in mat or "C20" in mat or "RC" in mat or "CONC" in mat:
        e_mpa, nu, strength_mpa, is_steel = 31000.0, 0.20, 25.0, False
    elif "TIMBER" in mat or "C24" in mat:
        e_mpa, nu, strength_mpa, is_steel = 11000.0, 0.30, 24.0, False
    elif "S355" in mat:
        e_mpa, nu, strength_mpa, is_steel = 210000.0, 0.30, 355.0, True
    else:
        e_mpa, nu, strength_mpa, is_steel = 210000.0, 0.30, 275.0, True

    g_mpa = e_mpa / (2.0 * (1.0 + nu))
    iy_gross = iy
    iz_gross = iz
    if release in {"pinned_ends", "tension_only"}:
        iy *= 0.10
        iz *= 0.10

    return {
        "A_mm2": area,
        "Iy_mm4": iy,
        "Iz_mm4": iz,
        "Iy_gross_mm4": iy_gross,
        "Iz_gross_mm4": iz_gross,
        "J_mm4": j,
        "E_mpa": e_mpa,
        "G_mpa": g_mpa,
        "nu": nu,
        "strength_mpa": strength_mpa,
        "is_steel": 1.0 if is_steel else 0.0,
    }
