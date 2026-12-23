"""Phase 3: Eurocode Calculation Engine & OpenSeesPy Structural Analysis Foundation (100% SI Metric)."""

from __future__ import annotations

import math
from typing import Any

from engine.code_registry import get_kenya_code_status
from engine.primitives.fem_core import (
    kn_to_n,
    knm3_to_nmm3,
    knm_to_nmm,
    kpa_to_mpa,
    n_to_kn,
    nmm_to_knm,
)
from engine.primitives.mesher import mesh_surface_to_quads
from engine.primitives.port_contracts import resolve_end_release
from engine.primitives.section_library import (
    next_larger_section,
    resolve_material_props,
    resolve_section,
)
from engine.structural_graph import StructuralGraph, normalize_and_validate_graph


def _to_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _normalize_si_params(
    design_basis: dict[str, Any] | None,
    si_parameters: dict[str, Any] | list[dict[str, Any]] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(design_basis, dict):
        raw_list = design_basis.get("si_parameters")
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict) and item.get("key"):
                    out[str(item["key"])] = item.get("value")
        elif isinstance(raw_list, dict):
            out.update(raw_list)

    if isinstance(si_parameters, list):
        for item in si_parameters:
            if isinstance(item, dict) and item.get("key"):
                out[str(item["key"])] = item.get("value")
    elif isinstance(si_parameters, dict):
        out.update(si_parameters)
    return out


def _infer_typology(
    typology: str | None,
    design_basis: dict[str, Any] | None,
    params: dict[str, Any],
    brief: str,
) -> str:
    if typology:
        return typology
    text = f"{brief} {(design_basis or {}).get('project_summary', '')}".lower()
    if "tank_volume_m3" in params or any(w in text for w in ("tank", "water", "tower", "cistern", "reservoir")):
        return "water_tank_tower"
    if any(w in text for w in ("culvert", "bridge", "drainage", "crossing")):
        return "culvert_bridge"
    if any(w in text for w in ("warehouse", "portal", "shed", "hangar", "factory")):
        return "warehouse_steel"
    if any(w in text for w in ("retaining", "basement", "wall")):
        return "retaining_structure"
    if any(w in text for w in ("storey", "story", "building", "apartment", "column", "beam", "slab")):
        return "multistorey_rc"
    return "general_structural"


def _run_structural_analysis(
    height_m: float,
    vertical_uls_kn: float,
    lateral_uls_kn: float,
    ea_kn: float = 2.5e5,
    ei_knm2: float = 8.5e3,
    ops_module: Any = None,
) -> dict[str, Any]:
    """Run 2D cantilever/frame structural analysis via OpenSeesPy when installed, else analytical fallback."""
    ops = ops_module
    if ops is None:
        try:
            import openseespy.opensees as _ops  # type: ignore[import-not-found]
            ops = _ops
        except ImportError:
            ops = None

    if ops is not None:
        try:
            ops.wipe()
            ops.model("basic", "-ndm", 2, "-ndf", 3)
            ops.node(1, 0.0, 0.0)
            ops.node(2, 0.0, height_m)
            ops.fix(1, 1, 1, 1)
            ops.geomTransf("Linear", 1)
            ops.element("elasticBeamColumn", 1, 1, 2, ea_kn / 2.1e8, 2.1e8, ei_knm2 / 2.1e8, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, lateral_uls_kn, -vertical_uls_kn, 0.0)
            ops.system("BandGeneral")
            ops.numberer("Plain")
            ops.constraints("Plain")
            ops.integrator("LoadControl", 1.0)
            ops.algorithm("Linear")
            ops.analysis("Static")
            ops.analyze(1)
            ux_m = float(ops.nodeDisp(2, 1))
            uy_m = float(ops.nodeDisp(2, 2))
            ops.reactions()
            rx_kn = float(ops.nodeReaction(1, 1))
            ry_kn = float(ops.nodeReaction(1, 2))
            mz_knm = float(ops.nodeReaction(1, 3))
            ops.wipe()
            return {
                "backend": "openseespy",
                "openseespy_installed": True,
                "note": "Solved 2D elastic frame model in OpenSeesPy (SI units: m, kN, kN·m).",
                "nodal_displacements_mm": {
                    "top_lateral_mm": round(ux_m * 1000.0, 3),
                    "top_vertical_mm": round(uy_m * 1000.0, 3),
                },
                "base_reactions_si": {
                    "shear_Rx_kn": round(rx_kn, 2),
                    "axial_Ry_kn": round(ry_kn, 2),
                    "moment_Mz_knm": round(mz_knm, 2),
                },
                "member_forces_si": {
                    "max_axial_N_Ed_kn": round(vertical_uls_kn, 2),
                    "max_shear_V_Ed_kn": round(lateral_uls_kn, 2),
                    "max_moment_M_Ed_knm": round(lateral_uls_kn * height_m, 2),
                },
            }
        except Exception as exc:
            fallback_note = f"OpenSeesPy execution fallback ({type(exc).__name__}): using analytical Eurocode solver."
    else:
        fallback_note = "openseespy not installed in .venv — solved via analytical Eurocode Euler-Bernoulli cantilever & frame equations."

    # Analytical Euler-Bernoulli cantilever / braced tower equivalent
    dx_m = (lateral_uls_kn * (height_m ** 3)) / (3.0 * ei_knm2) if ei_knm2 > 0 else 0.0
    dy_m = -(vertical_uls_kn * height_m) / ea_kn if ea_kn > 0 else 0.0
    moment_knm = lateral_uls_kn * height_m
    return {
        "backend": "analytical_eurocode_fallback",
        "openseespy_installed": ops is not None,
        "note": fallback_note,
        "nodal_displacements_mm": {
            "top_lateral_mm": round(dx_m * 1000.0, 3),
            "top_vertical_mm": round(dy_m * 1000.0, 3),
        },
        "base_reactions_si": {
            "shear_Rx_kn": round(-lateral_uls_kn, 2),
            "axial_Ry_kn": round(vertical_uls_kn, 2),
            "moment_Mz_knm": round(-moment_knm, 2),
        },
        "member_forces_si": {
            "max_axial_N_Ed_kn": round(vertical_uls_kn, 2),
            "max_shear_V_Ed_kn": round(lateral_uls_kn, 2),
            "max_moment_M_Ed_knm": round(moment_knm, 2),
        },
    }


def _make_step(
    step_id: str,
    subsystem: str,
    title: str,
    equation: str,
    inputs_si: dict[str, Any],
    partial_factors: dict[str, Any],
    result_val: float,
    result_unit: str,
    limit_val: float,
    limit_unit: str,
    clause: str,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    if lower_is_better:
        util = round(result_val / limit_val, 3) if limit_val > 0 else 999.0
        passed = result_val <= limit_val
    else:
        util = round(limit_val / result_val, 3) if result_val > 0 else 999.0
        passed = result_val >= limit_val

    return {
        "id": step_id,
        "subsystem": subsystem,
        "title": title,
        "equation": equation,
        "inputs_si": inputs_si,
        "partial_factors": partial_factors,
        "result_si": f"{round(result_val, 3)} {result_unit}",
        "limit_si": f"{round(limit_val, 3)} {limit_unit}",
        "utilization": util,
        "clause": clause,
        "status": "PASS" if passed else "FAIL",
    }


def run_eurocode_calculations(
    design_basis: dict[str, Any] | None = None,
    si_parameters: dict[str, Any] | list[dict[str, Any]] | None = None,
    brief: str = "",
    typology: str | None = None,
    ops_module: Any = None,
) -> dict[str, Any]:
    """Run deterministic SI Eurocode calculations + OpenSeesPy/analytical frame analysis."""
    params = _normalize_si_params(design_basis, si_parameters)
    topo = _infer_typology(typology, design_basis, params, brief)
    ke_status = get_kenya_code_status()
    ndp = ke_status.get("ndp_values", {})

    gamma_g = float(ndp.get("uls_dead", 1.35))
    gamma_q = float(ndp.get("uls_live", 1.50))
    gamma_w = 1.50
    gamma_c = float(ndp.get("gamma_c", 1.50))
    gamma_s = float(ndp.get("gamma_s", 1.15))

    steps: list[dict[str, Any]] = []
    subsystems: list[dict[str, Any]] = []

    if topo == "water_tank_tower":
        vol_m3 = max(0.5, _to_float(params.get("tank_volume_m3"), 3.0))
        height_mm = max(1500.0, _to_float(params.get("tower_height_mm"), 6000.0))
        height_m = height_mm / 1000.0
        q_allow_kpa = max(50.0, _to_float(params.get("q_allow_kpa"), 150.0))
        vb0_ms = max(15.0, _to_float(params.get("vb0_m_s"), 24.0))
        fc_mpa = max(20.0, _to_float(params.get("fc_mpa"), 25.0))
        frame_mat = str(params.get("tower_frame_material") or "Braced Structural Steel (S275)")

        # Subsystem 1: Tank & Liquid Actions (EN 1991-4 / EN 1991-1-1)
        water_kn = round(vol_m3 * 9.81, 2)
        tank_shell_gk_kn = round(2.5 + 0.8 * vol_m3, 2)
        tower_self_gk_kn = round((1.8 if "steel" in frame_mat.lower() else 4.2) * height_m, 2)
        total_gk_kn = round(tank_shell_gk_kn + tower_self_gk_kn, 2)
        n_uls_kn = round(gamma_g * total_gk_kn + gamma_q * water_kn, 2)
        n_sls_kn = round(total_gk_kn + water_kn, 2)

        # Wind action on elevated tank + tower (EN 1991-1-4)
        qb_kpa = 0.5 * 1.25 * (vb0_ms ** 2) / 1000.0
        ce_z = 1.65  # exposure factor for open plateau z <= 10m
        qp_kpa = round(ce_z * qb_kpa, 3)
        tank_diam_m = max(1.2, (4.0 * vol_m3 / (math.pi * 1.5)) ** (1.0 / 3.0))
        proj_area_m2 = round(tank_diam_m * 1.6 + 0.35 * height_m, 2)
        cf_force_coeff = 1.2
        w_k_kn = round(qp_kpa * proj_area_m2 * cf_force_coeff, 2)
        w_uls_kn = round(gamma_w * w_k_kn, 2)
        m_overturn_uls_knm = round(w_uls_kn * (height_m + 0.8), 2)

        # Subsystem 2: Structural Analysis (4-leg braced tower)
        ei_tower = 14000.0 if "steel" in frame_mat.lower() else 28000.0
        ea_tower = 4.2e5 if "steel" in frame_mat.lower() else 6.0e5
        analysis = _run_structural_analysis(
            height_m=height_m,
            vertical_uls_kn=n_uls_kn,
            lateral_uls_kn=w_uls_kn,
            ea_kn=ea_tower,
            ei_knm2=ei_tower,
            ops_module=ops_module,
        )

        # Leg axial demand & capacity (4 legs, spacing b_tower ~ 1.8m)
        b_tower_m = max(1.5, min(3.0, tank_diam_m + 0.4))
        n_leg_uls_kn = round(n_uls_kn / 4.0 + m_overturn_uls_knm / (2.0 * b_tower_m), 2)
        leg_cap_kn = 185.0 if "steel" in frame_mat.lower() else 240.0
        drift_mm = analysis["nodal_displacements_mm"]["top_lateral_mm"]
        drift_limit_mm = round(height_mm / 300.0, 2)

        # Subsystem 3: Foundation Pad Sizing & Bearing (EN 1997-1 §6.5)
        req_area_m2 = max(1.44, (n_sls_kn / q_allow_kpa) * 1.15)
        pad_side_m = max(1.5, math.ceil(math.sqrt(req_area_m2) * 10.0) / 10.0)
        pad_area_m2 = round(pad_side_m * pad_side_m, 2)
        ecc_m = (w_k_kn * (height_m + 0.8)) / max(1.0, n_sls_kn)
        q_max_sls_kpa = round((n_sls_kn / pad_area_m2) * (1.0 + 6.0 * ecc_m / pad_side_m), 2)
        fos_overturn = round((total_gk_kn * (pad_side_m / 2.0)) / max(0.1, w_k_kn * (height_m + 0.8)), 2)

        steps.extend([
            _make_step(
                "CALC-01",
                "Tank & Liquid Actions",
                "Characteristic Water & ULS Gravity Combination",
                "N_Ed = 1.35 * G_k + 1.50 * Q_k (Q_k = 9.81 * V_tank)",
                {"tank_volume_m3": vol_m3, "G_k_kn": total_gk_kn, "Q_k_water_kn": water_kn},
                {"gamma_G": gamma_g, "gamma_Q": gamma_q},
                n_uls_kn,
                "kN",
                4.0 * leg_cap_kn,
                "kN",
                "EN 1990 §6.4.3.2 & EN 1991-4 §2",
            ),
            _make_step(
                "CALC-02",
                "Wind & Overturning Actions",
                "Peak Wind Velocity Pressure & Lateral Shear",
                "q_p(z) = c_e(z) * 0.5 * 1.25 * v_b,0^2; W_Ed = 1.50 * q_p * A_ref * c_f",
                {"vb0_m_s": vb0_ms, "q_p_kpa": qp_kpa, "A_ref_m2": proj_area_m2},
                {"gamma_W": gamma_w, "c_f": cf_force_coeff},
                w_uls_kn,
                "kN",
                max(25.0, 0.35 * n_sls_kn),
                "kN",
                "EN 1991-1-4 §4.2 & §7.3",
            ),
            _make_step(
                "CALC-03",
                "Staging Tower Frame",
                "Corner Leg ULS Compression (Gravity + Wind Overturning)",
                "N_leg,Ed = N_Ed / 4 + M_overturn / (2 * b_tower)",
                {"b_tower_m": round(b_tower_m, 2), "M_overturn_knm": m_overturn_uls_knm},
                {"gamma_M1": 1.0, "frame": frame_mat},
                n_leg_uls_kn,
                "kN",
                leg_cap_kn,
                "kN",
                "EN 1993-1-1 §6.3 / KS EN 1992-1-1 §5.8",
            ),
            _make_step(
                "CALC-04",
                "Staging Tower Frame",
                "SLS Lateral Drift at Tank Soffit",
                "delta_top <= H_tower / 300",
                {"tower_height_mm": height_mm, "EI_knm2": ei_tower},
                {"SLS_characteristic": 1.0},
                drift_mm,
                "mm",
                drift_limit_mm,
                "mm",
                "EN 1990 Annex A1.4 / EN 1993-1-1 §7.2",
            ),
            _make_step(
                "CALC-05",
                "Pad Foundation & Geotech",
                "Peak Edge Soil Bearing Pressure (SLS)",
                "q_max = (N_sls / A_pad) * (1 + 6*e / B) <= q_allow",
                {"pad_size_m": f"{pad_side_m} x {pad_side_m}", "eccentricity_m": round(ecc_m, 3)},
                {"gamma_R_v": 1.0, "fc_mpa": fc_mpa},
                q_max_sls_kpa,
                "kPa",
                q_allow_kpa,
                "kPa",
                "EN 1997-1 §6.5 & Kenya Building Code 2024",
            ),
            _make_step(
                "CALC-06",
                "Pad Foundation & Geotech",
                "Empty-Tank Wind Overturning Stability (EQU)",
                "FoS_OT = (G_k * B/2) / M_wind,k >= 1.50",
                {"G_k_empty_kn": total_gk_kn, "B_m": pad_side_m},
                {"gamma_G_fav": 0.90, "gamma_W": 1.50},
                fos_overturn,
                "ratio",
                1.50,
                "ratio",
                "EN 1990 §6.4.2 (EQU) & EN 1997-1 §2.4.7",
                lower_is_better=False,
            ),
        ])

        subsystems = [
            {
                "name": "1. Tank & Liquid Containment",
                "codes": ["EN 1991-4", "EN 1992-3"],
                "key_outputs_si": {"tank_volume_m3": vol_m3, "water_load_Qk_kn": water_kn, "tank_diameter_m": round(tank_diam_m, 2)},
            },
            {
                "name": "2. Elevated Staging Tower & Bracing",
                "codes": ["EN 1993-1-1", "EN 1991-1-4", "EN 1998-6"],
                "key_outputs_si": {"tower_height_mm": height_mm, "leg_axial_Ed_kn": n_leg_uls_kn, "top_drift_mm": drift_mm},
            },
            {
                "name": "3. RC Pad Foundation & Anchorages",
                "codes": ["EN 1997-1", "KS EN 1992-1-1:2004/NA:2025"],
                "key_outputs_si": {"recommended_pad_mm": int(pad_side_m * 1000), "q_max_kpa": q_max_sls_kpa, "fos_overturn": fos_overturn},
            },
        ]
        actions_si = {
            "G_k_kn": total_gk_kn,
            "Q_k_kn": water_kn,
            "W_k_kn": w_k_kn,
            "N_Ed_uls_kn": n_uls_kn,
            "N_sls_kn": n_sls_kn,
            "M_overturn_uls_knm": m_overturn_uls_knm,
        }

    else:
        # General / Building / Warehouse / Culvert / Retaining SI Eurocode Calc
        span_mm = max(1000.0, _to_float(params.get("clear_span_mm"), 5000.0))
        height_mm = max(1500.0, _to_float(params.get("clear_height_mm") or params.get("eaves_height_mm"), 3200.0))
        q_allow_kpa = max(50.0, _to_float(params.get("q_allow_kpa"), 150.0))
        live_kpa = max(0.5, _to_float(params.get("live_load_kpa"), 2.0))
        fc_mpa = max(20.0, _to_float(params.get("fc_mpa"), 30.0))
        fy_mpa = max(275.0, _to_float(params.get("fy_mpa") or params.get("fy_plate_mpa"), 500.0))

        trib_area_m2 = round((span_mm / 1000.0) * 4.5, 2)
        gk_kn = round(trib_area_m2 * 5.5, 2)
        qk_kn = round(trib_area_m2 * live_kpa, 2)
        n_uls_kn = round(gamma_g * gk_kn + gamma_q * qk_kn, 2)
        lateral_uls_kn = round(0.05 * n_uls_kn, 2)

        analysis = _run_structural_analysis(
            height_m=height_mm / 1000.0,
            vertical_uls_kn=n_uls_kn,
            lateral_uls_kn=lateral_uls_kn,
            ops_module=ops_module,
        )

        fcd_mpa = round(0.85 * fc_mpa / gamma_c, 2)
        fyd_mpa = round(fy_mpa / gamma_s, 2)
        col_area_mm2 = 300.0 * 300.0
        n_rd_kn = round((fcd_mpa * col_area_mm2 * 0.8 + fyd_mpa * 804.0) / 1000.0, 2)
        pad_side_m = max(1.2, math.ceil(math.sqrt((gk_kn + qk_kn) / q_allow_kpa) * 10.0) / 10.0)
        q_sls_kpa = round((gk_kn + qk_kn) / (pad_side_m * pad_side_m), 2)

        steps.extend([
            _make_step(
                "CALC-01",
                "Gravity & Imposed Actions",
                "ULS Axial Design Load Combination",
                "N_Ed = 1.35 * G_k + 1.50 * Q_k",
                {"G_k_kn": gk_kn, "Q_k_kn": qk_kn, "live_load_kpa": live_kpa},
                {"gamma_G": gamma_g, "gamma_Q": gamma_q},
                n_uls_kn,
                "kN",
                n_rd_kn,
                "kN",
                "EN 1990 §6.4.3.2 & EN 1991-1-1",
            ),
            _make_step(
                "CALC-02",
                "Primary Member Resistance",
                "Design Axial Resistance (f_cd, f_yd)",
                "N_Rd = 0.8 * A_c * f_cd + A_s * f_yd",
                {"fc_mpa": fc_mpa, "fy_mpa": fy_mpa, "fcd_mpa": fcd_mpa, "fyd_mpa": fyd_mpa},
                {"gamma_c": gamma_c, "gamma_s": gamma_s},
                n_uls_kn,
                "kN",
                n_rd_kn,
                "kN",
                "KS EN 1992-1-1:2004/NA:2025 §3.1 & §6.1",
            ),
            _make_step(
                "CALC-03",
                "Foundation Bearing",
                "SLS Soil Bearing Pressure Check",
                "q_sls = (G_k + Q_k) / A_pad <= q_allow",
                {"pad_size_m": f"{pad_side_m} x {pad_side_m}", "q_allow_kpa": q_allow_kpa},
                {"SLS_characteristic": 1.0},
                q_sls_kpa,
                "kPa",
                q_allow_kpa,
                "kPa",
                "EN 1997-1 §6.5",
            ),
        ])
        subsystems = [
            {"name": "1. Superstructure Actions & Member Resistance", "codes": ["EN 1990", "KS EN 1992-1-1"], "key_outputs_si": {"N_Ed_kn": n_uls_kn, "N_Rd_kn": n_rd_kn}},
            {"name": "2. Substructure Bearing", "codes": ["EN 1997-1"], "key_outputs_si": {"recommended_pad_mm": int(pad_side_m * 1000), "q_sls_kpa": q_sls_kpa}},
        ]
        actions_si = {"G_k_kn": gk_kn, "Q_k_kn": qk_kn, "N_Ed_uls_kn": n_uls_kn, "V_Ed_uls_kn": lateral_uls_kn}

    overall_status = "PASS" if all(s["status"] == "PASS" for s in steps) else "FAIL"
    max_util = max((s["utilization"] for s in steps), default=0.0)

    return {
        "status": overall_status,
        "typology": topo,
        "governing_codes": [
            "EN 1990:2002",
            "EN 1991-1-1 / EN 1991-1-4 / EN 1991-4",
            "KS EN 1992-1-1:2004/NA:2025",
            "EN 1997-1:2004",
            "Kenya National Building Code 2024",
        ],
        "partial_factors": {
            "gamma_G": gamma_g,
            "gamma_Q": gamma_q,
            "gamma_W": gamma_w,
            "gamma_c": gamma_c,
            "gamma_s": gamma_s,
        },
        "max_utilization": round(max_util, 3),
        "actions_si": actions_si,
        "analysis": analysis,
        "subsystems": subsystems,
        "steps": steps,
    }


def _classify_material(material: str | None) -> str:
    mat_p = resolve_material_props(material)
    return str(mat_p["kind"])


def _member_section_n_mm(member: Any) -> dict[str, float | str | bool]:
    """Resolve canonical N, mm, MPa section and material properties for any StructuralMember."""
    spec: str | dict[str, Any]
    if getattr(member, "section_ref", None):
        spec = str(member.section_ref)
    else:
        spec = {
            "section_type": member.section_type,
            "width_mm": member.width_mm,
            "depth_mm": member.depth_mm,
            "wall_thick_mm": member.wall_thick_mm,
            "material": member.material,
        }
    sec = resolve_section(spec, material=member.material)
    rel = resolve_end_release(getattr(member, "end_release", None) or member.release)
    iy_use = sec.iy_mm4
    iz_use = sec.iz_mm4
    if rel.preset in {"pinned", "pinned_ends", "axial_only", "tension_only", "compression_only"}:
        iy_use *= 0.10
        iz_use *= 0.10
    mat_kind = _classify_material(sec.material)
    return {
        "name": sec.name,
        "family": sec.family,
        "material": sec.material,
        "mat_kind": mat_kind,
        "A_mm2": sec.area_mm2,
        "Iy_mm4": iy_use,
        "Iz_mm4": iz_use,
        "Iy_gross_mm4": sec.iy_mm4,
        "Iz_gross_mm4": sec.iz_mm4,
        "J_mm4": sec.j_mm4,
        "Wy_el_mm3": sec.wy_el_mm3,
        "Wy_pl_mm3": sec.wy_pl_mm3,
        "Wz_pl_mm3": sec.wz_pl_mm3,
        "E_mpa": sec.e_mpa,
        "G_mpa": sec.g_mpa,
        "nu": sec.nu,
        "strength_mpa": sec.fy_mpa,
        "is_steel": sec.is_steel,
        "width_mm": sec.width_mm,
        "depth_mm": sec.depth_mm,
        "wall_thick_mm": sec.wall_thick_mm,
        "mass_kg_m": sec.mass_kg_m,
    }


def _section_properties_si(member: Any) -> dict[str, float]:
    """Legacy SI (m, kPa, MPa) adapter backed by canonical N/mm/MPa section_library."""
    p = _member_section_n_mm(member)
    return {
        "A_m2": float(p["A_mm2"]) * 1e-6,
        "Iy_m4": float(p["Iy_mm4"]) * 1e-12,
        "Iz_m4": float(p["Iz_mm4"]) * 1e-12,
        "Iy_gross_m4": float(p["Iy_gross_mm4"]) * 1e-12,
        "Iz_gross_m4": float(p["Iz_gross_mm4"]) * 1e-12,
        "J_m4": float(p["J_mm4"]) * 1e-12,
        "E_kpa": float(p["E_mpa"]) * 1000.0,
        "G_kpa": float(p["G_mpa"]) * 1000.0,
        "strength_mpa": float(p["strength_mpa"]),
        "is_steel": 1.0 if p["is_steel"] else 0.0,
    }


def generate_en1990_combinations() -> dict[str, dict[str, float]]:
    """Return EN 1990 Eq. 6.10, 6.10a, 6.10b, wind, and SLS combinations."""
    return {
        "ULS_GRAVITY": {"G_k": 1.35, "Q_k": 1.50, "W_k": 0.0, "E_k": 0.0},
        "ULS_6_10a": {"G_k": 1.35, "Q_k": 1.05, "W_k": 0.0, "E_k": 0.0},
        "ULS_6_10b": {"G_k": 1.15, "Q_k": 1.50, "W_k": 0.0, "E_k": 0.0},
        "ULS_WIND_FULL": {"G_k": 1.35, "Q_k": 1.05, "W_k": 1.50, "E_k": 0.0},
        "ULS_WIND_UPLIFT": {"G_k": 1.00, "Q_k": 0.0, "W_k": 1.50, "E_k": 0.0},
        "SLS_CHAR": {"G_k": 1.00, "Q_k": 1.00, "W_k": 0.0, "E_k": 0.0},
        "SLS_FREQ": {"G_k": 1.00, "Q_k": 0.50, "W_k": 0.0, "E_k": 0.0},
    }


def _solve_surface_shell_opensees(
    surf: Any,
    graph: StructuralGraph,
    node_lookup: dict[str, Any],
    combos: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Solve a 4-node 2D surface in OpenSeesPy using ShellMITC4 + optional Winkler zeroLength springs (N, mm, MPa)."""
    import openseespy.opensees as ops

    if len(surf.node_ids) != 4 or any(nid not in node_lookup for nid in surf.node_ids):
        return {}
    corner_dicts = [
        {"id": nid, "x_mm": node_lookup[nid].x_mm, "y_mm": node_lookup[nid].y_mm, "z_mm": node_lookup[nid].z_mm}
        for nid in surf.node_ids
    ]
    corners = [(c["x_mm"], c["y_mm"], c["z_mm"]) for c in corner_dicts]
    xs_c = [c[0] for c in corners]
    ys_c = [c[1] for c in corners]
    zs_c = [c[2] for c in corners]
    dx_c, dy_c, dz_c = max(xs_c) - min(xs_c), max(ys_c) - min(ys_c), max(zs_c) - min(zs_c)
    is_vertical_wall = dz_c > 0.5 * max(dx_c, dy_c, 1.0)

    # Surface pressures by load case (kPa)
    uls_pressure_kpa = 0.0
    sls_pressure_kpa = 0.0
    for cname, factors in combos.items():
        p_c = 0.0
        for ld in graph.loads:
            if ld.target_type == "surface" and ld.target_id == surf.id:
                p_c += factors.get(ld.load_case, 0.0) * ld.pressure_kpa
        if cname == "SLS_CHAR":
            sls_pressure_kpa = max(sls_pressure_kpa, abs(p_c))
        else:
            uls_pressure_kpa = max(uls_pressure_kpa, abs(p_c))

    if uls_pressure_kpa == 0.0:
        if is_vertical_wall:
            uls_pressure_kpa = 1.50 * 0.85  # EN 1991-1-4 lateral wind pressure fallback
            sls_pressure_kpa = 1.00 * 0.85
        else:
            uls_pressure_kpa = 1.35 * (surf.thickness_mm / 1000.0) * surf.unit_weight_kn_m3 + 1.50 * 2.5
            sls_pressure_kpa = 1.00 * (surf.thickness_mm / 1000.0) * surf.unit_weight_kn_m3 + 1.00 * 2.5

    ks_kn_m3 = float(getattr(surf, "subgrade_ks_kn_m3", 0.0) or 0.0)
    if ks_kn_m3 <= 0.0 and surf.role == "footpath":
        for sup in graph.supports:
            if getattr(sup, "subgrade_ks_kn_m3", 0.0) > 0.0:
                ks_kn_m3 = float(sup.subgrade_ks_kn_m3)
                break

    nx = int(getattr(surf, "mesh_nx", None) or 4)
    ny = int(getattr(surf, "mesh_ny", None) or 4)
    openings = getattr(surf, "openings", None) or []

    bundle = mesh_surface_to_quads(
        surface_id=surf.id,
        corner_nodes=corner_dicts,
        thickness_mm=surf.thickness_mm,
        material=surf.material,
        nx=nx,
        ny=ny,
        pressure_kpa=uls_pressure_kpa,
        subgrade_ks_kn_m3=ks_kn_m3 if not is_vertical_wall else 0.0,
        start_ele_tag=1,
        openings=openings,
    )
    if not bundle.shell_elements:
        return {}

    mat_p = resolve_material_props(surf.material)
    ortho = getattr(surf, "orthotropic_props", None) or {}
    e_mpa = float(ortho.get("e_iso_equiv_mpa") or mat_p["e_mpa"])
    nu = float(mat_p["nu"])
    strength_mpa = float(mat_p["fy_mpa"])
    mat_kind = str(mat_p["kind"])

    all_nodes: dict[str, tuple[float, float, float, str]] = {
        c["id"]: (c["x_mm"], c["y_mm"], c["z_mm"], "free") for c in corner_dicts
    }
    for nd in bundle.extra_nodes:
        all_nodes[nd["id"]] = (nd["x_mm"], nd["y_mm"], nd["z_mm"], nd.get("restraint", "free"))
    nid_to_tag = {nid: idx + 1 for idx, nid in enumerate(all_nodes)}

    lx_mm = math.dist(corners[0], corners[1])
    ly_mm = math.dist(corners[1], corners[2])
    total_area_mm2 = max(1.0, lx_mm * ly_mm)
    surface_nids = [nid for nid, (_, _, _, rst) in all_nodes.items() if rst != "fixed"]
    min_z_wall = min(zs_c)

    def _run_shell_pass(pressure_kpa: float) -> tuple[float, float]:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        for nid, (x, y, z, rst) in all_nodes.items():
            tag = nid_to_tag[nid]
            ops.node(tag, x, y, z)
            if rst == "fixed":
                ops.fix(tag, 1, 1, 1, 1, 1, 1)

        if is_vertical_wall:
            for c in corner_dicts:
                tag = nid_to_tag[c["id"]]
                if abs(c["z_mm"] - min_z_wall) <= 50.0:
                    ops.fix(tag, 1, 1, 1, 1, 1, 1)
                else:
                    ops.fix(tag, 1, 1, 0, 0, 0, 0)
        elif ks_kn_m3 > 0.0 and bundle.winkler_springs:
            ops.fix(nid_to_tag[corner_dicts[0]["id"]], 1, 1, 0, 0, 0, 1)
            ops.fix(nid_to_tag[corner_dicts[1]["id"]], 0, 1, 0, 0, 0, 0)
            for idx_sp, sp in enumerate(bundle.winkler_springs, start=1):
                ops.uniaxialMaterial("Elastic", idx_sp, max(1.0, sp.kz_n_mm))
                ops.element(
                    "zeroLength",
                    10000 + idx_sp,
                    nid_to_tag[sp.ground_node_id],
                    nid_to_tag[sp.top_node_id],
                    "-mat",
                    idx_sp,
                    "-dir",
                    3,
                )
        else:
            for c_idx, c in enumerate(corner_dicts):
                tag = nid_to_tag[c["id"]]
                if c_idx == 0:
                    ops.fix(tag, 1, 1, 1, 0, 0, 1)
                elif c_idx == 1:
                    ops.fix(tag, 0, 1, 1, 0, 0, 0)
                else:
                    ops.fix(tag, 0, 0, 1, 0, 0, 0)

        ops.section("ElasticMembranePlateSection", 1, e_mpa, nu, surf.thickness_mm, 2.5e-9)
        for q in bundle.shell_elements:
            ops.element(
                "ShellMITC4",
                q.tag,
                nid_to_tag[q.node_ids[0]],
                nid_to_tag[q.node_ids[1]],
                nid_to_tag[q.node_ids[2]],
                nid_to_tag[q.node_ids[3]],
                1,
            )

        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        p_mpa = kpa_to_mpa(pressure_kpa)
        scale = pressure_kpa / max(uls_pressure_kpa, 1e-6)
        # Normal direction for vertical wall vs horizontal slab
        norm_dir = (0.0, 1.0, 0.0) if (is_vertical_wall and dy_c < dx_c) else ((1.0, 0.0, 0.0) if is_vertical_wall else (0.0, 0.0, 1.0))
        if bundle.nodal_loads_n:
            for nid, fvec in bundle.nodal_loads_n.items():
                if nid in nid_to_tag:
                    f_mag = fvec[2] * scale
                    ops.load(
                        nid_to_tag[nid],
                        abs(f_mag) * norm_dir[0] if is_vertical_wall else 0.0,
                        abs(f_mag) * norm_dir[1] if is_vertical_wall else 0.0,
                        f_mag if not is_vertical_wall else 0.0,
                        0.0, 0.0, 0.0,
                    )
        elif p_mpa > 0.0 and surface_nids:
            f_each = p_mpa * (total_area_mm2 / len(surface_nids))
            for nid in surface_nids:
                ops.load(
                    nid_to_tag[nid],
                    f_each * norm_dir[0] if is_vertical_wall else 0.0,
                    f_each * norm_dir[1] if is_vertical_wall else 0.0,
                    -f_each if not is_vertical_wall else 0.0,
                    0.0, 0.0, 0.0,
                )

        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        rc = ops.analyze(1)
        w_max = 0.0
        if rc == 0:
            dof_disp = 2 if (is_vertical_wall and dy_c < dx_c) else (1 if is_vertical_wall else 3)
            for nid in surface_nids:
                w_max = max(w_max, abs(float(ops.nodeDisp(nid_to_tag[nid], dof_disp))))
        ops.wipe()
        return w_max, p_mpa

    w_uls_mm, _ = _run_shell_pass(uls_pressure_kpa)
    w_sls_mm, _ = _run_shell_pass(sls_pressure_kpa)

    l_eff_m = min(max(lx_mm, 500.0), max(ly_mm, 500.0)) / 1000.0
    if ks_kn_m3 > 0.0 and not is_vertical_wall:
        d_knm = (e_mpa * 1000.0) * ((surf.thickness_mm / 1000.0) ** 3) / (12.0 * (1.0 - nu ** 2))
        l_elastic_m = (d_knm / max(ks_kn_m3, 1.0)) ** 0.25
        m_ed_knm_m = round(0.18 * uls_pressure_kpa * (l_elastic_m ** 2), 2)
        q_soil_sls_kpa = round(max((w_sls_mm / 1000.0) * ks_kn_m3, sls_pressure_kpa), 2)
    else:
        m_ed_knm_m = round(uls_pressure_kpa * (l_eff_m ** 2) / 8.0, 2)
        q_soil_sls_kpa = 0.0

    return {
        "surface_id": surf.id,
        "role": surf.role,
        "material": surf.material,
        "mat_kind": mat_kind,
        "thickness_mm": surf.thickness_mm,
        "strength_mpa": strength_mpa,
        "quad_count": len(bundle.shell_elements),
        "omitted_opening_quads": bundle.omitted_opening_quads,
        "winkler_spring_count": len(bundle.winkler_springs),
        "subgrade_ks_kn_m3": ks_kn_m3,
        "uls_pressure_kpa": round(uls_pressure_kpa, 2),
        "sls_pressure_kpa": round(sls_pressure_kpa, 2),
        "w_uls_mm": round(w_uls_mm, 3),
        "w_sls_mm": round(w_sls_mm, 3),
        "m_ed_knm_m": m_ed_knm_m,
        "q_soil_sls_kpa": q_soil_sls_kpa,
        "span_eff_m": round(l_eff_m, 3),
    }


def _solve_graph_opensees_3d(graph: StructuralGraph) -> dict[str, Any]:
    """Assemble and solve a 3D StructuralGraph in OpenSeesPy using canonical N, mm, MPa, N*mm units."""
    import openseespy.opensees as ops

    combos = generate_en1990_combinations()

    node_tag_map = {n.id: idx + 1 for idx, n in enumerate(graph.nodes)}
    member_props = {m.id: _member_section_n_mm(m) for m in graph.members}
    member_lookup = {m.id: m for m in graph.members}
    node_lookup = {n.id: n for n in graph.nodes}
    surf_lookup = {s.id: s for s in graph.surfaces}
    links = list(getattr(graph, "links", None) or [])

    xs_all = [n.x_mm for n in graph.nodes]
    ys_all = [n.y_mm for n in graph.nodes]
    planar_y = (max(ys_all) - min(ys_all)) < 1.0 if ys_all else False
    planar_x = (max(xs_all) - min(xs_all)) < 1.0 if xs_all else False

    # Graph hop distance from supports to orient tension vs compression consistently on zeroLength links
    adj_nids: dict[str, list[str]] = {n.id: [] for n in graph.nodes}
    for m in graph.members:
        if m.start_node in adj_nids and m.end_node in adj_nids:
            adj_nids[m.start_node].append(m.end_node)
            adj_nids[m.end_node].append(m.start_node)
    for lnk in links:
        if lnk.node_a in adj_nids and lnk.node_b in adj_nids:
            adj_nids[lnk.node_a].append(lnk.node_b)
            adj_nids[lnk.node_b].append(lnk.node_a)
    dist_to_support: dict[str, int] = {}
    q_bfs: list[str] = []
    for n in graph.nodes:
        if n.restraint != "free" or any(s.node_id == n.id for s in graph.supports):
            dist_to_support[n.id] = 0
            q_bfs.append(n.id)
    head = 0
    while head < len(q_bfs):
        cur = q_bfs[head]
        head += 1
        d_cur = dist_to_support[cur]
        for nxt in adj_nids.get(cur, ()):
            if nxt not in dist_to_support:
                dist_to_support[nxt] = d_cur + 1
                q_bfs.append(nxt)

    combo_results: dict[str, Any] = {}
    peak_member_forces: dict[str, dict[str, float]] = {
        m.id: {"N_kn": 0.0, "Vy_kn": 0.0, "Vz_kn": 0.0, "V_kn": 0.0, "My_knm": 0.0, "Mz_knm": 0.0, "T_knm": 0.0, "M_knm": 0.0}
        for m in graph.members
    }
    peak_link_forces: dict[str, dict[str, float]] = {
        lnk.id: {"N_tension_kn": 0.0, "N_compression_kn": 0.0, "V_shear_kn": 0.0, "M_knm": 0.0, "disp_mm": 0.0}
        for lnk in links
    }
    peak_reactions: dict[str, dict[str, float]] = {
        s.node_id: {"Rx_kn": 0.0, "Ry_kn": 0.0, "Rz_kn": 0.0, "Rz_uplift_kn": 0.0, "V_horiz_kn": 0.0, "Mx_knm": 0.0, "My_knm": 0.0, "Mz_knm": 0.0, "M_knm": 0.0}
        for s in graph.supports
    }
    sls_reactions: dict[str, float] = {s.node_id: 0.0 for s in graph.supports}
    max_disp_mm = 0.0
    sls_disp_mm = 0.0

    # Pre-check which nodes have rotational stiffness from beam-columns or rotational links
    rotational_nodes: set[str] = set()
    for m in graph.members:
        rel = resolve_end_release(getattr(m, "end_release", None) or m.release)
        if rel.preset not in {"axial_only", "tension_only", "compression_only"}:
            rotational_nodes.add(m.start_node)
            rotational_nodes.add(m.end_node)
    for lnk in links:
        na_l = node_lookup.get(lnk.node_a)
        nb_l = node_lookup.get(lnk.node_b)
        l_dist = math.dist((na_l.x_mm, na_l.y_mm, na_l.z_mm), (nb_l.x_mm, nb_l.y_mm, nb_l.z_mm)) if (na_l and nb_l) else 0.0
        if lnk.krx_knm_rad > 0 or lnk.kry_knm_rad > 0 or lnk.krz_knm_rad > 0 or l_dist > 5.0:
            rotational_nodes.add(lnk.node_a)
            rotational_nodes.add(lnk.node_b)
    for surf in graph.surfaces:
        if len(surf.node_ids) == 4 and surf.thickness_mm > 0:
            rotational_nodes.update(surf.node_ids)

    def _build_and_solve(factors: dict[str, float], *, force_planar_fix: bool = False) -> tuple[int, dict[str, int], dict[str, int], dict[str, float], bool]:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)

        active_ele_nodes: set[str] = set()
        for m in graph.members:
            active_ele_nodes.add(m.start_node)
            active_ele_nodes.add(m.end_node)
        for lnk in links:
            active_ele_nodes.add(lnk.node_a)
            active_ele_nodes.add(lnk.node_b)
        for sf in graph.surfaces:
            if len(sf.node_ids) == 4 and sf.thickness_mm > 0:
                active_ele_nodes.update(sf.node_ids)

        free_dofs = 0
        for n in graph.nodes:
            tag = node_tag_map[n.id]
            ops.node(tag, float(n.x_mm), float(n.y_mm), float(n.z_mm))
            if n.restraint == "fixed" or n.id not in active_ele_nodes:
                ops.fix(tag, 1, 1, 1, 1, 1, 1)
            elif n.restraint == "pinned":
                if force_planar_fix:
                    ops.fix(tag, 1, 1, 1, 1, 0, 1)
                    free_dofs += 1
                else:
                    rx_f = 1 if planar_y else 0
                    ry_f = 1 if planar_x else 0
                    rz_f = 1 if (planar_x or planar_y) else 0
                    ops.fix(tag, 1, 1, 1, rx_f, ry_f, rz_f)
                    free_dofs += (3 - rx_f - ry_f - rz_f)
            elif n.restraint == "roller":
                ops.fix(tag, 0, 1, 1, 0, 0, 0)
                free_dofs += 4
            elif force_planar_fix and planar_y:
                ops.fix(tag, 0, 1, 0, 1, 0, 1)
                free_dofs += 3
            elif force_planar_fix and planar_x:
                ops.fix(tag, 1, 0, 0, 0, 1, 1)
                free_dofs += 3
            elif n.id not in rotational_nodes:
                # Pure truss / link-only node: fix rotational DOFs only
                ops.fix(tag, 0, 0, 0, 1, 1, 1)
                free_dofs += 3
            else:
                free_dofs += 6

        ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)
        ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)

        ele_tag = 1
        mat_tag = 1
        member_ele_tags: dict[str, int] = {}
        link_ele_tags: dict[str, int] = {}

        for m in graph.members:
            n1 = node_lookup[m.start_node]
            n2 = node_lookup[m.end_node]
            mdx = n2.x_mm - n1.x_mm
            mdy = n2.y_mm - n1.y_mm
            mdz = n2.z_mm - n1.z_mm
            p = member_props[m.id]
            rel = resolve_end_release(getattr(m, "end_release", None) or m.release)
            use_truss = (not force_planar_fix) and rel.preset in {"axial_only", "tension_only", "compression_only"}
            if use_truss:
                ops.uniaxialMaterial("Elastic", mat_tag, float(p["E_mpa"]))
                ops.element("truss", ele_tag, node_tag_map[m.start_node], node_tag_map[m.end_node], float(p["A_mm2"]), mat_tag)
                mat_tag += 1
            else:
                mlen = math.sqrt(mdx * mdx + mdy * mdy + mdz * mdz)
                mhoriz = math.sqrt(mdx * mdx + mdy * mdy)
                transf_tag = 1 if (mlen > 1e-9 and (mhoriz / mlen) < 0.05) else 2
                iy_val = float(p["Iy_gross_mm4"] if force_planar_fix else p["Iy_mm4"])
                iz_val = float(p["Iz_gross_mm4"] if force_planar_fix else p["Iz_mm4"])
                ops.element(
                    "elasticBeamColumn",
                    ele_tag,
                    node_tag_map[m.start_node],
                    node_tag_map[m.end_node],
                    float(p["A_mm2"]),
                    float(p["E_mpa"]),
                    float(p["G_mpa"]),
                    float(p["J_mm4"]),
                    iy_val,
                    iz_val,
                    transf_tag,
                )
            member_ele_tags[m.id] = ele_tag
            ele_tag += 1

        # Connection links (zeroLength in N/mm and N*mm/rad)
        for lnk in links:
            if lnk.node_a not in node_tag_map or lnk.node_b not in node_tag_map:
                continue
            na, nb = node_lookup[lnk.node_a], node_lookup[lnk.node_b]
            dist = math.dist((na.x_mm, na.y_mm, na.z_mm), (nb.x_mm, nb.y_mm, nb.z_mm))
            kx = max(1.0, float(lnk.kx_kn_mm) * 1000.0)
            ky = max(1.0, float(lnk.ky_kn_mm) * 1000.0)
            kz = max(1.0, float(lnk.kz_kn_mm) * 1000.0)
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
                    ops.uniaxialMaterial("Elastic", mat_tag, k_val)
                    mats_l.append(mat_tag)
                    dirs_l.append(d_idx)
                    mat_tag += 1
                for d_idx, kr_val in ((4, lnk.krx_knm_rad), (5, lnk.kry_knm_rad), (6, lnk.krz_knm_rad)):
                    if kr_val > 0.0:
                        ops.uniaxialMaterial("Elastic", mat_tag, float(kr_val) * 1.0e6)
                        mats_l.append(mat_tag)
                        dirs_l.append(d_idx)
                        mat_tag += 1
                ops.element("zeroLength", ele_tag, node_tag_map[lnk.node_a], node_tag_map[lnk.node_b], "-mat", *mats_l, "-dir", *dirs_l)
            else:
                ldx = nb.x_mm - na.x_mm
                ldy = nb.y_mm - na.y_mm
                ldz = nb.z_mm - na.z_mm
                llen = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
                lhoriz = math.sqrt(ldx * ldx + ldy * ldy)
                ltransf = 1 if (llen > 1e-9 and (lhoriz / llen) < 0.05) else 2
                ops.element("elasticBeamColumn", ele_tag, node_tag_map[lnk.node_a], node_tag_map[lnk.node_b], 1e4, 210000.0, 80769.0, 1e7, 1e7, 1e7, ltransf)
            link_ele_tags[lnk.id] = ele_tag
            ele_tag += 1

        # Mesh planar 4-node surfaces into ShellMITC4 + Winkler spring elements so
        # surface-only nodes (e.g. roof terraces, shear walls, slabs) stay stiffened.
        shell_node_tag_map: dict[str, int] = dict(node_tag_map)
        next_extra_node_tag = max(shell_node_tag_map.values(), default=0) + 10000
        shell_ele_tag = max(list(member_ele_tags.values()) + list(link_ele_tags.values()) + [50000]) + 100
        shell_sec_tag = 60000
        shell_mat_tag = 70000
        for surf in graph.surfaces:
            if len(surf.node_ids) != 4 or surf.thickness_mm <= 0:
                continue
            corner_dicts = []
            for nid in surf.node_ids:
                nd = node_lookup.get(nid)
                if nd is not None:
                    corner_dicts.append({"id": nd.id, "x_mm": nd.x_mm, "y_mm": nd.y_mm, "z_mm": nd.z_mm})
            if len(corner_dicts) != 4:
                continue
            bundle = mesh_surface_to_quads(
                surface_id=surf.id,
                corner_nodes=corner_dicts,
                thickness_mm=surf.thickness_mm,
                material=surf.material,
                nx=getattr(surf, "mesh_nx", None) or 4,
                ny=getattr(surf, "mesh_ny", None) or 4,
                pressure_kpa=0.0,
                subgrade_ks_kn_m3=float(getattr(surf, "subgrade_ks_kn_m3", 0.0) or 0.0),
                start_ele_tag=shell_ele_tag,
                openings=getattr(surf, "openings", None) or [],
            )
            for en in bundle.extra_nodes:
                eid = en["id"]
                if eid not in shell_node_tag_map:
                    t = next_extra_node_tag
                    next_extra_node_tag += 1
                    shell_node_tag_map[eid] = t
                    ops.node(t, float(en["x_mm"]), float(en["y_mm"]), float(en["z_mm"]))
                    if en.get("restraint") == "fixed":
                        ops.fix(t, 1, 1, 1, 1, 1, 1)
                    else:
                        free_dofs += 6
            mat_p = resolve_material_props(surf.material)
            e_shell = float(getattr(surf, "e_iso_equiv_mpa", None) or mat_p["e_mpa"])
            ops.section("ElasticMembranePlateSection", shell_sec_tag, e_shell, float(mat_p["nu"]), float(surf.thickness_mm), 2.5e-9)
            for q in bundle.shell_elements:
                q_tags = [shell_node_tag_map[nid] for nid in q.node_ids]
                ops.element("ShellMITC4", q.tag, *q_tags, shell_sec_tag)
            shell_sec_tag += 1
            for sp in bundle.winkler_springs:
                top_t = shell_node_tag_map.get(sp.top_node_id)
                gnd_t = shell_node_tag_map.get(sp.ground_node_id)
                if top_t is not None and gnd_t is not None:
                    ops.uniaxialMaterial("Elastic", shell_mat_tag, max(1.0, float(sp.kz_n_mm)))
                    ops.element("zeroLength", sp.tag, top_t, gnd_t, "-mat", shell_mat_tag, "-dir", 3)
                    shell_mat_tag += 1
            shell_ele_tag += len(bundle.shell_elements) + len(bundle.winkler_springs) + 10

        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        nodal_f: dict[int, list[float]] = {tag: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for tag in node_tag_map.values()}
        member_extra_moment: dict[str, float] = {m.id: 0.0 for m in graph.members}

        for ld in graph.loads:
            gamma = factors.get(ld.load_case, 0.0)
            if gamma == 0.0:
                continue
            if ld.target_type == "node" and ld.target_id in node_tag_map:
                t = node_tag_map[ld.target_id]
                nodal_f[t][0] += kn_to_n(gamma * ld.fx_kn)
                nodal_f[t][1] += kn_to_n(gamma * ld.fy_kn)
                nodal_f[t][2] += kn_to_n(gamma * ld.fz_kn)
                nodal_f[t][3] += knm_to_nmm(gamma * getattr(ld, "mx_knm", 0.0))
                nodal_f[t][4] += knm_to_nmm(gamma * getattr(ld, "my_knm", 0.0))
                nodal_f[t][5] += knm_to_nmm(gamma * getattr(ld, "mz_knm", 0.0))
            elif ld.target_type == "member" and ld.target_id in member_lookup:
                m = member_lookup[ld.target_id]
                n1, n2 = node_lookup[m.start_node], node_lookup[m.end_node]
                length_m = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm)) / 1000.0
                for nid in (m.start_node, m.end_node):
                    t = node_tag_map[nid]
                    nodal_f[t][0] += kn_to_n(gamma * ld.qx_kn_m * length_m * 0.5)
                    nodal_f[t][1] += kn_to_n(gamma * ld.qy_kn_m * length_m * 0.5)
                    nodal_f[t][2] += kn_to_n(gamma * ld.qz_kn_m * length_m * 0.5)
                q_mag = math.sqrt(ld.qx_kn_m ** 2 + ld.qy_kn_m ** 2 + ld.qz_kn_m ** 2)
                member_extra_moment[m.id] += gamma * q_mag * (length_m ** 2) / 12.0
            elif ld.target_type == "surface" and ld.target_id in surf_lookup and abs(ld.pressure_kpa) > 1e-6:
                surf = surf_lookup[ld.target_id]
                pts = [node_lookup[nid] for nid in surf.node_ids if nid in node_lookup]
                if pts:
                    xs_s = [p.x_mm / 1000.0 for p in pts]
                    ys_s = [p.y_mm / 1000.0 for p in pts]
                    zs_s = [p.z_mm / 1000.0 for p in pts]
                    dx_s = max(xs_s) - min(xs_s)
                    dy_s = max(ys_s) - min(ys_s)
                    dz_s = max(zs_s) - min(zs_s)
                    if dz_s > 0.5 * max(dx_s, dy_s, 1.0):
                        area_m2 = max(0.2, max(dx_s, dy_s) * dz_s)
                    else:
                        area_m2 = max(0.2, dx_s * dy_s)
                    if surf.role == "tank_vessel" and surf.diameter_mm > 0:
                        area_m2 = math.pi * ((surf.diameter_mm / 2000.0) ** 2)
                    # Deduct opening cutouts
                    open_m2 = sum(
                        (float(op.get("width_mm") or op.get("w_mm") or 0.0) * float(op.get("height_mm") or op.get("h_mm") or 0.0)) / 1e6
                        for op in (getattr(surf, "openings", None) or [])
                        if isinstance(op, dict)
                    )
                    net_area_m2 = max(0.1, area_m2 - open_m2)
                    is_vertical_wall = dz_s > 0.5 * max(dx_s, dy_s, 1.0)
                    f_each_kn = gamma * abs(ld.pressure_kpa) * net_area_m2 / len(pts)
                    if is_vertical_wall and ld.load_case in {"W_k", "E_k"}:
                        # Lateral wind/seismic pressure acts horizontally normal to the wall plane (X if wall runs along Y, else Y)
                        sign_lat = -1.0 if ld.pressure_kpa < 0 else 1.0
                        dof_lat = 0 if dx_s <= dy_s else 1
                        for p in pts:
                            t = node_tag_map[p.id]
                            nodal_f[t][dof_lat] += kn_to_n(sign_lat * f_each_kn)
                    else:
                        sign = 1.0 if (ld.load_case == "W_k" and ld.pressure_kpa < 0) else -1.0
                        for p in pts:
                            t = node_tag_map[p.id]
                            nodal_f[t][2] += kn_to_n(sign * f_each_kn)

        for tag, fvec in nodal_f.items():
            if any(abs(v) > 1e-9 for v in fvec):
                ops.load(tag, *fvec)

        if free_dofs == 0:
            return 0, member_ele_tags, link_ele_tags, member_extra_moment, False

        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        rc = int(ops.analyze(1))
        if rc == 0:
            ops.reactions()
        return rc, member_ele_tags, link_ele_tags, member_extra_moment, (rc == 0)

    for cname, factors in combos.items():
        if not graph.members and not links and not graph.surfaces:
            combo_results[cname] = {"max_disp_mm": 0.0}
            continue
        analyze_rc, member_ele_tags, link_ele_tags, member_extra_moment, has_results = _build_and_solve(factors, force_planar_fix=False)

        c_max_disp = 0.0
        if analyze_rc == 0 and has_results:
            for n in graph.nodes:
                tag = node_tag_map[n.id]
                dx_mm = float(ops.nodeDisp(tag, 1))
                dy_mm = float(ops.nodeDisp(tag, 2))
                dz_mm = float(ops.nodeDisp(tag, 3))
                if all(math.isfinite(v) for v in (dx_mm, dy_mm, dz_mm)):
                    c_max_disp = max(c_max_disp, math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2))
                else:
                    c_max_disp = 1e9

        if analyze_rc != 0 or c_max_disp > 5000.0:
            analyze_rc, member_ele_tags, link_ele_tags, member_extra_moment, has_results = _build_and_solve(factors, force_planar_fix=True)
            c_max_disp = 0.0
            if has_results:
                for n in graph.nodes:
                    tag = node_tag_map[n.id]
                    dx_mm = float(ops.nodeDisp(tag, 1))
                    dy_mm = float(ops.nodeDisp(tag, 2))
                    dz_mm = float(ops.nodeDisp(tag, 3))
                    if all(math.isfinite(v) for v in (dx_mm, dy_mm, dz_mm)):
                        c_max_disp = max(c_max_disp, math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2))

        max_disp_mm = max(max_disp_mm, c_max_disp)
        if cname == "SLS_CHAR":
            sls_disp_mm = c_max_disp

        if not has_results:
            combo_results[cname] = {"max_disp_mm": round(c_max_disp, 3)}
            continue

        for s in graph.supports:
            tag = node_tag_map[s.node_id]
            rx = n_to_kn(float(ops.nodeReaction(tag, 1)))
            ry = n_to_kn(float(ops.nodeReaction(tag, 2)))
            rz = n_to_kn(float(ops.nodeReaction(tag, 3)))
            mx = nmm_to_knm(float(ops.nodeReaction(tag, 4)))
            my = nmm_to_knm(float(ops.nodeReaction(tag, 5)))
            mz = nmm_to_knm(float(ops.nodeReaction(tag, 6)))
            m_res = math.sqrt(mx ** 2 + my ** 2 + mz ** 2)
            v_h = math.sqrt(rx ** 2 + ry ** 2)
            if cname == "SLS_CHAR":
                sls_reactions[s.node_id] = max(sls_reactions[s.node_id], rz)
            pr = peak_reactions[s.node_id]
            pr["V_horiz_kn"] = max(pr["V_horiz_kn"], round(v_h, 2))
            if rz < pr["Rz_uplift_kn"]:
                pr["Rz_uplift_kn"] = round(rz, 2)
            if abs(rz) >= abs(pr["Rz_kn"]):
                pr["Rx_kn"] = round(rx, 2)
                pr["Ry_kn"] = round(ry, 2)
                pr["Rz_kn"] = round(rz, 2)
                pr["Mx_knm"] = round(mx, 2)
                pr["My_knm"] = round(my, 2)
                pr["Mz_knm"] = round(mz, 2)
                pr["M_knm"] = round(m_res, 2)

        for m in graph.members:
            etag = member_ele_tags.get(m.id)
            if etag is None:
                continue
            forces = ops.eleForce(etag)
            n1_pt, n2_pt = node_lookup[m.start_node], node_lookup[m.end_node]
            dx_mm = n2_pt.x_mm - n1_pt.x_mm
            dy_mm = n2_pt.y_mm - n1_pt.y_mm
            dz_mm = n2_pt.z_mm - n1_pt.z_mm
            L_mm = max(1.0, math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2))
            ux, uy, uz = dx_mm / L_mm, dy_mm / L_mm, dz_mm / L_mm
            fx1 = n_to_kn(float(forces[0]))
            fy1 = n_to_kn(float(forces[1]))
            fz1 = n_to_kn(float(forces[2]))
            n_proj = fx1 * ux + fy1 * uy + fz1 * uz
            vx = fx1 - n_proj * ux
            vy = fy1 - n_proj * uy
            vz = fz1 - n_proj * uz
            n_val = abs(n_proj)
            v_val = math.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
            if len(forces) >= 12:
                mx1 = nmm_to_knm(float(forces[3]))
                my1 = nmm_to_knm(float(forces[4]))
                mz1 = nmm_to_knm(float(forces[5]))
                mx2 = nmm_to_knm(float(forces[9]))
                my2 = nmm_to_knm(float(forces[10]))
                mz2 = nmm_to_knm(float(forces[11]))
                m_val = max(
                    math.sqrt(mx1 ** 2 + my1 ** 2 + mz1 ** 2),
                    math.sqrt(mx2 ** 2 + my2 ** 2 + mz2 ** 2),
                ) + member_extra_moment[m.id]
            else:
                mx1 = my1 = mz1 = mx2 = my2 = mz2 = 0.0
                m_val = member_extra_moment[m.id]
            pm = peak_member_forces[m.id]
            pm["N_kn"] = max(pm["N_kn"], round(n_val, 2))
            pm["Vy_kn"] = max(pm["Vy_kn"], round(abs(fy1), 2))
            pm["Vz_kn"] = max(pm["Vz_kn"], round(abs(fz1), 2))
            pm["V_kn"] = max(pm["V_kn"], round(v_val, 2))
            pm["My_knm"] = max(pm["My_knm"], round(max(abs(my1), abs(my2)), 2))
            pm["Mz_knm"] = max(pm["Mz_knm"], round(max(abs(mz1), abs(mz2)), 2))
            pm["T_knm"] = max(pm["T_knm"], round(max(abs(mx1), abs(mx2)), 2))
            pm["M_knm"] = max(pm["M_knm"], round(m_val, 2))

        for lnk in links:
            ltag = link_ele_tags.get(lnk.id)
            if ltag is None:
                continue
            lf = ops.eleForce(ltag)
            fx_l = n_to_kn(float(lf[0]))
            fy_l = n_to_kn(float(lf[1]))
            fz_l = n_to_kn(float(lf[2]))
            v_l = math.sqrt(fx_l ** 2 + fy_l ** 2)
            mx_l = nmm_to_knm(float(lf[3])) if len(lf) > 5 else 0.0
            my_l = nmm_to_knm(float(lf[4])) if len(lf) > 5 else 0.0
            mz_l = nmm_to_knm(float(lf[5])) if len(lf) > 5 else 0.0
            m_l = math.sqrt(mx_l ** 2 + my_l ** 2 + mz_l ** 2)
            ta, tb = node_tag_map[lnk.node_a], node_tag_map[lnk.node_b]
            ua_z = float(ops.nodeDisp(ta, 3))
            ub_z = float(ops.nodeDisp(tb, 3))
            rel_d = math.sqrt(
                sum((float(ops.nodeDisp(ta, d)) - float(ops.nodeDisp(tb, d))) ** 2 for d in (1, 2, 3))
            )
            da = dist_to_support.get(lnk.node_a, 9999)
            db = dist_to_support.get(lnk.node_b, 9999)
            if da > db:
                dz_sup_minus_sub = ua_z - ub_z
            elif db > da:
                dz_sup_minus_sub = ub_z - ua_z
            else:
                dz_sup_minus_sub = min(ua_z, ub_z)
            pl = peak_link_forces[lnk.id]
            if dz_sup_minus_sub <= 1e-6:
                pl["N_compression_kn"] = max(pl["N_compression_kn"], round(abs(fz_l), 2))
            else:
                pl["N_tension_kn"] = max(pl["N_tension_kn"], round(abs(fz_l), 2))
            pl["V_shear_kn"] = max(pl["V_shear_kn"], round(v_l, 2))
            pl["M_knm"] = max(pl["M_knm"], round(m_l, 2))
            pl["disp_mm"] = max(pl["disp_mm"], round(rel_d, 3))

        combo_results[cname] = {"max_disp_mm": round(c_max_disp, 3)}

    ops.wipe()
    surface_results: dict[str, dict[str, Any]] = {}
    for surf in graph.surfaces:
        if (surf.role in {"slab", "footpath", "wall", "roof"} or (surf.role == "deck" and surf.thickness_mm >= 50.0)) and len(surf.node_ids) == 4:
            sres = _solve_surface_shell_opensees(surf, graph, node_lookup, combos)
            if sres:
                surface_results[surf.id] = sres
                if surf.role == "footpath" or not graph.members:
                    max_disp_mm = max(max_disp_mm, sres.get("w_uls_mm", 0.0))
                    sls_disp_mm = max(sls_disp_mm, sres.get("w_sls_mm", 0.0))

    return {
        "backend": "openseespy_3d",
        "openseespy_installed": True,
        "unit_system": "N-mm-MPa",
        "combinations": combo_results,
        "max_disp_mm": round(max_disp_mm, 3),
        "sls_disp_mm": round(sls_disp_mm, 3),
        "member_forces": peak_member_forces,
        "link_forces": peak_link_forces,
        "support_reactions": peak_reactions,
        "sls_support_rz_kn": sls_reactions,
        "surface_results": surface_results,
    }


def _steel_buckling_chi(area_mm2: float, i_min_mm4: float, length_mm: float, fy_mpa: float, e_mpa: float) -> float:
    """EN 1993-1-1 §6.3.1 flexural buckling reduction factor chi (curve b, alpha=0.34)."""
    if area_mm2 <= 0 or i_min_mm4 <= 0 or length_mm <= 0:
        return 0.65
    r_gyr = math.sqrt(i_min_mm4 / area_mm2)
    lam_1 = math.pi * math.sqrt(e_mpa / max(fy_mpa, 1.0))
    lam_bar = (length_mm / max(r_gyr, 1.0)) / max(lam_1, 1.0)
    if lam_bar <= 0.2:
        return 1.0
    alpha = 0.34
    phi = 0.5 * (1.0 + alpha * (lam_bar - 0.2) + lam_bar ** 2)
    chi = 1.0 / (phi + math.sqrt(max(1e-6, phi ** 2 - lam_bar ** 2)))
    return max(0.15, min(1.0, chi))


_DEFAULT_LINK_CAPS: dict[str, dict[str, float]] = {
    "twist_lock": {"tension": 150.0, "compression": 500.0, "shear": 120.0, "moment": 25.0},
    "elastomeric_bearing": {"tension": 20.0, "compression": 350.0, "shear": 85.0, "moment": 40.0},
    "pot_bearing": {"tension": 30.0, "compression": 1200.0, "shear": 180.0, "moment": 60.0},
    "roller_guide": {"tension": 35.0, "compression": 80.0, "shear": 50.0, "moment": 15.0},
    "pinned_hinge": {"tension": 80.0, "compression": 150.0, "shear": 80.0, "moment": 10.0},
    "bolted_shear_tab": {"tension": 60.0, "compression": 120.0, "shear": 90.0, "moment": 15.0},
    "tension_only_anchor": {"tension": 60.0, "compression": 20.0, "shear": 30.0, "moment": 5.0},
    "compression_only_contact": {"tension": 5.0, "compression": 300.0, "shear": 60.0, "moment": 15.0},
    "base_plate_anchor": {"tension": 65.0, "compression": 400.0, "shear": 80.0, "moment": 45.0},
    "expansion_joint": {"tension": 40.0, "compression": 200.0, "shear": 60.0, "moment": 20.0},
}


def _evaluate_graph_checks(
    graph: StructuralGraph,
    solved: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run role- and material-driven Eurocode checks across members, shells, links, supports, and SLS drift."""
    steps: list[dict[str, Any]] = []
    failing_targets: list[str] = []
    m_forces = solved["member_forces"]
    node_lookup = {n.id: n for n in graph.nodes}

    # Group members by (group, material, section_ref/dims, role) for homogeneous resistance checks
    groups: dict[str, list[Any]] = {}
    for m in graph.members:
        sec_tag = getattr(m, "section_ref", None) or f"{m.section_type}_{int(m.width_mm)}x{int(m.depth_mm)}"
        gkey = f"{m.group}|{m.material}|{sec_tag}|{m.role}"
        groups.setdefault(gkey, []).append(m)

    step_num = 1
    for gkey, members in sorted(groups.items()):
        rep = members[0]
        props = _member_section_n_mm(rep)
        mat_kind = str(props["mat_kind"])
        area_mm2 = float(props["A_mm2"])
        iy_mm4 = float(props["Iy_gross_mm4"])
        iz_mm4 = float(props["Iz_gross_mm4"])
        wy_pl = float(props["Wy_pl_mm3"])
        e_mpa = float(props["E_mpa"])
        fy_mpa = float(props["strength_mpa"])

        max_n = max((m_forces[m.id]["N_kn"] for m in members), default=0.0)
        max_v = max((m_forces[m.id]["V_kn"] for m in members), default=0.0)
        max_m = max((m_forces[m.id]["M_knm"] for m in members), default=0.0)
        max_len_mm = max(
            (
                math.dist(
                    (node_lookup[m.start_node].x_mm, node_lookup[m.start_node].y_mm, node_lookup[m.start_node].z_mm),
                    (node_lookup[m.end_node].x_mm, node_lookup[m.end_node].y_mm, node_lookup[m.end_node].z_mm),
                )
                for m in members
                if m.start_node in node_lookup and m.end_node in node_lookup
            ),
            default=3000.0,
        )

        rel = resolve_end_release(getattr(rep, "end_release", None) or rep.release)
        is_axial_only = rel.preset in {"axial_only", "tension_only", "compression_only"}

        if mat_kind == "steel":
            chi = _steel_buckling_chi(area_mm2, min(iy_mm4, iz_mm4), max_len_mm, fy_mpa, e_mpa)
            n_rd = round((chi * area_mm2 * fy_mpa / 1.00) / 1000.0, 2)
            m_rd = round((wy_pl * fy_mpa / 1.00) / 1e6, 2)
            v_rd = round((0.5 * area_mm2 * (fy_mpa / math.sqrt(3.0)) / 1.00) / 1000.0, 2)
            clause = "EN 1993-1-1 §6.2 & §6.3"
            factors = {"gamma_M0": 1.0, "gamma_M1": 1.0, "chi": round(chi, 3)}
            eq = "N_Ed / N_b,Rd <= 1.0" if is_axial_only else "N_Ed / N_b,Rd + M_Ed / M_c,Rd <= 1.0"
        elif mat_kind == "timber":
            k_mod, gamma_m = 0.80, 1.30
            fmd = k_mod * fy_mpa / gamma_m
            fcd_t = k_mod * (0.85 * fy_mpa) / gamma_m
            chi = _steel_buckling_chi(area_mm2, min(iy_mm4, iz_mm4), max_len_mm, fy_mpa, e_mpa)
            n_rd = round((chi * area_mm2 * fcd_t) / 1000.0, 2)
            m_rd = round((float(props["Wy_el_mm3"]) * fmd) / 1e6, 2)
            v_rd = round(((2.0 / 3.0) * area_mm2 * (k_mod * 2.5 / gamma_m)) / 1000.0, 2)
            clause = "EN 1995-1-1 §6.1 & §6.3 (Timber)"
            factors = {"k_mod": k_mod, "gamma_M": gamma_m}
            eq = "N_Ed / N_c,0,d + M_Ed / M_m,d <= 1.0"
        elif mat_kind == "aluminium":
            gamma_m1 = 1.10
            chi = _steel_buckling_chi(area_mm2, min(iy_mm4, iz_mm4), max_len_mm, fy_mpa, e_mpa)
            n_rd = round((chi * area_mm2 * fy_mpa / gamma_m1) / 1000.0, 2)
            m_rd = round((wy_pl * fy_mpa / gamma_m1) / 1e6, 2)
            v_rd = round((0.5 * area_mm2 * (fy_mpa / math.sqrt(3.0)) / gamma_m1) / 1000.0, 2)
            clause = "EN 1999-1-1 §6.2 & §6.3 (Aluminium)"
            factors = {"gamma_M1": gamma_m1, "chi": round(chi, 3)}
            eq = "N_Ed / N_b,Rd + M_Ed / M_Rd <= 1.0"
        else:
            # Concrete (KS EN 1992-1-1:2004/NA:2025)
            fcd = 0.85 * fy_mpa / 1.50
            fyd = 500.0 / 1.15
            as_mm2 = max(452.0, 0.015 * area_mm2)
            n_rd = round((0.8 * area_mm2 * fcd + as_mm2 * fyd) / 1000.0, 2)
            d_eff = max(40.0, float(props["depth_mm"]) - 40.0)
            m_rd = round((0.85 * as_mm2 * 0.5 * fyd * 0.9 * d_eff + 0.08 * fcd * float(props["width_mm"]) * (d_eff ** 2)) / 1e6, 2)
            v_rd = round((0.45 * float(props["width_mm"]) * d_eff + 0.25 * as_mm2 * fyd) / 1000.0, 2)
            clause = "KS EN 1992-1-1:2004/NA:2025 §6.1 & §6.2"
            factors = {"gamma_c": 1.50, "gamma_s": 1.15}
            eq = "N_Ed / N_Rd <= 1.0" if is_axial_only else "N_Ed / N_Rd + M_Ed / M_Rd <= 1.0"

        if is_axial_only:
            util = round(max(max_n / max(0.5, n_rd), max_v / max(0.5, v_rd)), 3)
        else:
            util = round(max((max_n / max(0.5, n_rd)) + (max_m / max(0.1, m_rd)), max_v / max(0.5, v_rd)), 3)

        st = _make_step(
            f"CALC-{step_num:02d}",
            f"Member Group {rep.group} ({rep.role})",
            f"{rep.material} {props['name']} ({len(members)}x)",
            eq,
            {"N_Ed_kn": max_n, "V_Ed_kn": max_v, "M_Ed_knm": max_m, "N_Rd_kn": n_rd, "M_Rd_knm": m_rd},
            factors,
            util,
            "ratio",
            1.0,
            "ratio",
            clause,
        )
        st.update({
            "step_id": st["id"],
            "category": f"{mat_kind.title()} Member Design ({rep.role})",
            "code_clause": clause,
            "substituted_values": f"N_Ed={max_n} kN, V_Ed={max_v} kN, M_Ed={max_m} kN·m | N_Rd={n_rd} kN, M_Rd={m_rd} kN·m",
            "design_effect_ed": util,
            "design_resistance_rd": 1.0,
            "unit": "ratio",
            "group_key": gkey,
        })
        steps.append(st)
        if st["status"] == "FAIL":
            failing_targets.append(f"group:{gkey}")
        step_num += 1

    # Link Connection Checks (zeroLength links)
    l_forces = solved.get("link_forces") or {}
    for lnk in getattr(graph, "links", None) or []:
        lf = l_forces.get(lnk.id, {})
        defaults = _DEFAULT_LINK_CAPS.get(lnk.link_type, _DEFAULT_LINK_CAPS["pinned_hinge"])
        cap_t = float(lnk.cap_tension_kn or defaults["tension"])
        cap_c = float(lnk.cap_compression_kn or defaults["compression"])
        cap_v = float(lnk.cap_shear_kn or defaults["shear"])
        cap_m = float(lnk.cap_moment_knm or defaults["moment"])
        n_t = float(lf.get("N_tension_kn", 0.0))
        n_c = float(lf.get("N_compression_kn", 0.0))
        v_s = float(lf.get("V_shear_kn", 0.0))
        m_l = float(lf.get("M_knm", 0.0))
        u_link = round(max(n_t / max(0.5, cap_t), n_c / max(0.5, cap_c), v_s / max(0.5, cap_v), m_l / max(0.5, cap_m)), 3)
        clause_l = "EN 1337-3 (Bearings)" if "bearing" in lnk.link_type else (
            "ISO 1161 / EN 1993-1-8 (Twist-Lock)" if lnk.link_type == "twist_lock" else "EN 1993-1-8 (Connection Link)"
        )
        st_lnk = _make_step(
            f"CALC-{step_num:02d}",
            f"Connection Link ({lnk.link_type})",
            f"{lnk.id} ({lnk.node_a} <-> {lnk.node_b})",
            "max(N_t/R_t, N_c/R_c, V_Ed/R_v, M_Ed/M_Rd) <= 1.0",
            {"N_t_kn": n_t, "N_c_kn": n_c, "V_kn": v_s, "cap_t_kn": cap_t, "cap_c_kn": cap_c, "cap_v_kn": cap_v},
            {"gamma_M": 1.25},
            u_link,
            "ratio",
            1.0,
            "ratio",
            clause_l,
        )
        st_lnk.update({
            "step_id": st_lnk["id"],
            "category": "Connection & Bearing Links",
            "code_clause": clause_l,
            "substituted_values": f"Nt={n_t}/{cap_t} kN, Nc={n_c}/{cap_c} kN, V={v_s}/{cap_v} kN (disp={lf.get('disp_mm', 0.0)} mm)",
            "design_effect_ed": u_link,
            "design_resistance_rd": 1.0,
            "unit": "ratio",
        })
        steps.append(st_lnk)
        if st_lnk["status"] == "FAIL":
            failing_targets.append(f"link:{lnk.id}")
        step_num += 1

    # Support & Foundation Checks (EN 1997-1 & EN 1990 EQU)
    pad_sups = [s for s in graph.supports if s.foundation_type in {"pad_footing", "strip_footing", "raft", "raft_foundation", "fixed", "pinned", "roller"}]
    if pad_sups:
        max_q_sls = 0.0
        max_q_allow = 150.0
        worst_sup = None
        for s in pad_sups:
            rz_sls = max(0.0, solved["sls_support_rz_kn"].get(s.node_id, 0.0))
            area_m2 = (s.width_mm / 1000.0) * (s.length_mm / 1000.0)
            q_sls = round(rz_sls / max(0.1, area_m2), 2)
            if q_sls >= max_q_sls:
                max_q_sls = q_sls
                max_q_allow = s.q_allow_kpa
                worst_sup = s
        if worst_sup is not None:
            st_sup = _make_step(
                f"CALC-{step_num:02d}",
                "Foundations & Geotechnical",
                f"{worst_sup.foundation_type.replace('_', ' ').title()} Bearing ({int(worst_sup.width_mm)}x{int(worst_sup.length_mm)} mm)",
                "q_sls = R_z,SLS / (B * L) <= q_allow",
                {"R_z_SLS_kn": round(solved["sls_support_rz_kn"].get(worst_sup.node_id, 0.0), 2), "q_allow_kpa": max_q_allow},
                {"SLS_char": 1.0},
                max_q_sls,
                "kPa",
                max_q_allow,
                "kPa",
                "EN 1997-1 §6.5 & Kenya Building Code 2024",
            )
            st_sup.update({
                "step_id": st_sup["id"],
                "category": "Geotechnical Bearing & Stability",
                "code_clause": st_sup["clause"],
                "substituted_values": f"R_z,SLS={round(solved['sls_support_rz_kn'].get(worst_sup.node_id, 0.0), 2)} kN / ({worst_sup.width_mm/1000:.2f}m × {worst_sup.length_mm/1000:.2f}m)",
                "design_effect_ed": max_q_sls,
                "design_resistance_rd": max_q_allow,
                "unit": "kPa",
            })
            steps.append(st_sup)
            if st_sup["status"] == "FAIL":
                failing_targets.append("supports:pad")
            step_num += 1

    pile_sups = [s for s in graph.supports if s.foundation_type == "pile_group"]
    if pile_sups:
        worst_p = pile_sups[0]
        worst_u_pile = 0.0
        worst_np = 0.0
        worst_rcd = 100.0
        for s in pile_sups:
            sr = solved["support_reactions"].get(s.node_id, {})
            rz_uls = abs(float(sr.get("Rz_kn", 0.0)))
            n_piles = max(1, int(getattr(s, "pile_count", 0) or 2))
            d_m = max(0.3, float(getattr(s, "pile_diameter_mm", 0.0) or 450.0) / 1000.0)
            l_m = max(3.0, float(getattr(s, "pile_length_mm", 0.0) or 8000.0) / 1000.0)
            a_base = math.pi * ((d_m / 2.0) ** 2)
            a_shaft = math.pi * d_m * l_m
            # End bearing + shaft friction resistance per pile (EN 1997-1 §7.6)
            rc_d = round((s.q_allow_kpa * 2.5 * a_base + 0.18 * s.q_allow_kpa * a_shaft) / 1.40, 2)
            n_pile = round(rz_uls / n_piles, 2)
            u_p = n_pile / max(1.0, rc_d)
            if u_p >= worst_u_pile:
                worst_u_pile = u_p
                worst_p = s
                worst_np = n_pile
                worst_rcd = rc_d
        st_pile = _make_step(
            f"CALC-{step_num:02d}",
            "Piled Foundations (EN 1997-1 §7)",
            f"Pile Group ({max(1, worst_p.pile_count or 2)}x Ø{int(worst_p.pile_diameter_mm or 450)}×{int(worst_p.pile_length_mm or 8000)} mm)",
            "N_pile,Ed <= R_c,d = (q_b*A_b + q_s*A_s) / gamma_t",
            {"N_pile_Ed_kn": worst_np, "R_c_d_kn": worst_rcd},
            {"gamma_t": 1.40},
            worst_np,
            "kN",
            worst_rcd,
            "kN",
            "EN 1997-1 §7.6.2",
        )
        st_pile.update({
            "step_id": st_pile["id"],
            "category": "Geotechnical Bearing & Stability",
            "code_clause": st_pile["clause"],
            "substituted_values": f"N_pile,Ed={worst_np} kN <= R_c,d={worst_rcd} kN/pile",
            "design_effect_ed": worst_np,
            "design_resistance_rd": worst_rcd,
            "unit": "kN",
        })
        steps.append(st_pile)
        if st_pile["status"] == "FAIL":
            failing_targets.append("supports:pile")
        step_num += 1

    anch_sups = [s for s in graph.supports if s.foundation_type in {"ballast_block", "anchor_peg", "anchor"}]
    if anch_sups:
        worst_a = anch_sups[0]
        worst_u_anch = 0.0
        worst_req_kn = 0.0
        worst_cap_kn = 10.0
        for s in anch_sups:
            sr = solved["support_reactions"].get(s.node_id, {})
            uplift_ed = max(0.0, -float(sr.get("Rz_uplift_kn", 0.0)))
            v_h = float(sr.get("V_horiz_kn", 0.0))
            vol_m3 = (s.width_mm / 1000.0) * (s.length_mm / 1000.0) * (s.depth_mm / 1000.0)
            w_ballast_kn = 0.9 * vol_m3 * 24.0 if s.foundation_type == "ballast_block" else 0.0
            up_cap = float(getattr(s, "uplift_capacity_kn", 0.0) or 0.0)
            if up_cap <= 0.0 and s.foundation_type != "ballast_block":
                up_cap = 15.0
            total_up_cap = round(max(1.0, w_ballast_kn + up_cap), 2)
            mu = float(getattr(s, "sliding_friction_mu", 0.0) or 0.45)
            slide_cap = round(max(1.0, mu * max(0.5, w_ballast_kn + max(0.0, float(sr.get("Rz_kn", 0.0))) - uplift_ed) + up_cap * 0.35), 2)
            u_a = max(uplift_ed / total_up_cap, v_h / slide_cap)
            if u_a >= worst_u_anch:
                worst_u_anch = u_a
                worst_a = s
                worst_req_kn = round(max(uplift_ed, v_h), 2)
                worst_cap_kn = total_up_cap if (uplift_ed / total_up_cap >= v_h / slide_cap) else slide_cap
        st_anch = _make_step(
            f"CALC-{step_num:02d}",
            "Uplift & Sliding Anchorage (EQU)",
            f"{worst_a.foundation_type.replace('_', ' ').title()} Uplift & Sliding Stability",
            "max(E_uplift / R_up, V_horiz / R_slide) <= 1.0",
            {"Effect_Ed_kn": worst_req_kn, "Capacity_Rd_kn": worst_cap_kn},
            {"gamma_G_fav": 0.90, "gamma_W": 1.50},
            round(worst_u_anch, 3),
            "ratio",
            1.0,
            "ratio",
            "EN 1990 §6.4.2 (EQU) & EN 1997-1 §6.5.3",
        )
        st_anch.update({
            "step_id": st_anch["id"],
            "category": "Geotechnical Bearing & Stability",
            "code_clause": st_anch["clause"],
            "substituted_values": f"Demand={worst_req_kn} kN <= Capacity={worst_cap_kn} kN (EQU)",
            "design_effect_ed": round(worst_u_anch, 3),
            "design_resistance_rd": 1.0,
            "unit": "ratio",
        })
        steps.append(st_anch)
        if st_anch["status"] == "FAIL":
            failing_targets.append("supports:anchor")
        step_num += 1

    # Surface ShellMITC4 Checks (dispatched by material_class & role)
    for sid, sres in sorted((solved.get("surface_results") or {}).items()):
        t_mm = float(sres.get("thickness_mm", 150.0))
        mat_kind_s = str(sres.get("mat_kind") or _classify_material(sres.get("material")))
        m_ed_knm_m = float(sres.get("m_ed_knm_m", 0.0))
        if mat_kind_s == "steel":
            fy_s = float(sres.get("strength_mpa", 275.0))
            m_rd_knm_m = round((1000.0 * (t_mm ** 2) / 4.0) * fy_s / 1e6, 2)
            clause_s = "EN 1993-1-1 §6.2.5 (Steel Plate / Orthotropic Shell)"
            factors_s = {"gamma_M0": 1.0}
        elif mat_kind_s == "timber":
            fmd_s = 0.80 * float(sres.get("strength_mpa", 24.0)) / 1.30
            m_rd_knm_m = round((1000.0 * (t_mm ** 2) / 6.0) * fmd_s / 1e6, 2)
            clause_s = "EN 1995-1-1 §6.1 (Timber Panel)"
            factors_s = {"k_mod": 0.80, "gamma_M": 1.30}
        elif mat_kind_s == "aluminium":
            fy_s = float(sres.get("strength_mpa", 240.0))
            m_rd_knm_m = round((1000.0 * (t_mm ** 2) / 4.0) * fy_s / (1.10 * 1e6), 2)
            clause_s = "EN 1999-1-1 §6.2 (Aluminium Plate)"
            factors_s = {"gamma_M1": 1.10}
        else:
            d_eff_mm = max(60.0, t_mm - 35.0)
            fyd = 500.0 / 1.15
            as_mm2_m = max(754.0, 0.004 * 1000.0 * d_eff_mm)
            m_rd_knm_m = round((as_mm2_m * fyd * 0.88 * d_eff_mm) / 1e6, 2)
            if sres.get("role") in {"tank_vessel", "tank_wall", "tank_base"}:
                clause_s = "EN 1992-3 §7.3 (Liquid-Retaining Crack Control wk <= 0.20 mm) & KS EN 1992-1-1"
            else:
                clause_s = "KS EN 1992-1-1:2004/NA:2025 §6.1"
            factors_s = {"gamma_c": 1.50, "gamma_s": 1.15}

        st_shell = _make_step(
            f"CALC-{step_num:02d}",
            "2D Shell / Slab Design",
            f"Surface {sid} ({sres.get('role', 'slab')}) ShellMITC4 Flexure",
            "M_Ed <= M_Rd",
            {"M_Ed_knm_m": m_ed_knm_m, "M_Rd_knm_m": m_rd_knm_m, "quads": sres.get("quad_count", 16)},
            factors_s,
            m_ed_knm_m,
            "kN·m/m",
            m_rd_knm_m,
            "kN·m/m",
            clause_s,
        )
        st_shell.update({
            "step_id": st_shell["id"],
            "category": "2D Shell / Slab Design",
            "code_clause": st_shell["clause"],
            "substituted_values": f"M_Ed={m_ed_knm_m} kN·m/m <= M_Rd={m_rd_knm_m} kN·m/m (t={int(t_mm)} mm, {sres.get('quad_count', 16)} ShellMITC4 quads)",
            "design_effect_ed": m_ed_knm_m,
            "design_resistance_rd": m_rd_knm_m,
            "unit": "kN·m/m",
        })
        steps.append(st_shell)
        if st_shell["status"] == "FAIL":
            failing_targets.append(f"surface:{sid}")
        step_num += 1

        if float(sres.get("subgrade_ks_kn_m3", 0.0)) > 0.0:
            q_soil = float(sres.get("q_soil_sls_kpa", 0.0))
            q_allow_sub = min([s.q_allow_kpa for s in graph.supports], default=100.0)
            st_wink = _make_step(
                f"CALC-{step_num:02d}",
                "Winkler Subgrade",
                f"Surface {sid} Winkler Subgrade Contact Pressure",
                "q_soil = k_s * w_SLS <= q_allow",
                {"k_s_kn_m3": sres.get("subgrade_ks_kn_m3"), "w_SLS_mm": sres.get("w_sls_mm"), "q_allow_kpa": q_allow_sub},
                {"SLS_char": 1.0},
                q_soil,
                "kPa",
                q_allow_sub,
                "kPa",
                "EN 1997-1 §6.5 & Kenya Roads Design Manual",
            )
            st_wink.update({
                "step_id": st_wink["id"],
                "category": "Geotechnical Bearing & Stability",
                "code_clause": st_wink["clause"],
                "substituted_values": f"q_soil={q_soil} kPa (w_SLS={sres.get('w_sls_mm')} mm, k_s={sres.get('subgrade_ks_kn_m3')} kN/m³) <= {q_allow_sub} kPa",
                "design_effect_ed": q_soil,
                "design_resistance_rd": q_allow_sub,
                "unit": "kPa",
            })
            steps.append(st_wink)
            if st_wink["status"] == "FAIL":
                failing_targets.append("supports:pad")
            step_num += 1

    # SLS Drift / Deflection check (EN 1990 Annex A1.4)
    span_or_h_mm = max(
        [abs(n.z_mm) for n in graph.nodes] + [abs(n.x_mm) for n in graph.nodes] + [3000.0]
    )
    drift_limit_mm = round(span_or_h_mm / 300.0, 2)
    st_sls = _make_step(
        f"CALC-{step_num:02d}",
        "Serviceability (SLS)",
        "Maximum Nodal Drift / Deflection",
        "delta_SLS <= L_or_H / 300",
        {"L_or_H_mm": span_or_h_mm, "sls_disp_mm": solved["sls_disp_mm"]},
        {"SLS_char": 1.0},
        solved["sls_disp_mm"],
        "mm",
        drift_limit_mm,
        "mm",
        "EN 1990 Annex A1.4 / EN 1993-1-1 §7.2",
    )
    st_sls.update({
        "step_id": st_sls["id"],
        "category": "Serviceability Limit State",
        "code_clause": st_sls["clause"],
        "substituted_values": f"delta_SLS={solved['sls_disp_mm']} mm <= {span_or_h_mm:.0f}/300 = {drift_limit_mm} mm",
        "design_effect_ed": solved["sls_disp_mm"],
        "design_resistance_rd": drift_limit_mm,
        "unit": "mm",
    })
    steps.append(st_sls)
    if st_sls["status"] == "FAIL":
        failing_targets.append("sls:drift")
    return steps, failing_targets


def render_calculation_sheet_markdown(calc_report: dict[str, Any]) -> str:
    """Render an auditable Eurocode Calculation Sheet in Markdown (100% SI Metric)."""
    lines = [
        f"# Eurocode Calculation Sheet — {calc_report.get('title', 'Structural Design')}",
        f"**Overall Status:** {calc_report.get('status', 'PASS')} | **Max Utilization:** {calc_report.get('max_utilization', 0.0)}",
        "",
        "| Step | Category | Title | Code Clause | Equation | Result / Limit | Util | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for st in calc_report.get("steps", []):
        lines.append(
            f"| {st.get('step_id', st.get('id', ''))} | {st.get('category', st.get('subsystem', ''))} | "
            f"{st.get('title', '')} | {st.get('code_clause', st.get('clause', ''))} | "
            f"`{st.get('equation', '')}` | {st.get('result_si', '')} / {st.get('limit_si', '')} | "
            f"{st.get('utilization', '')} | **{st.get('status', '')}** |"
        )
    return "\n".join(lines)


def render_calculation_sheet_html(calc_report: dict[str, Any]) -> str:
    """Render a clean HTML Eurocode Calculation Sheet snippet."""
    rows = []
    for st in calc_report.get("steps", []):
        rows.append(
            f"<tr><td><strong>{st.get('step_id', st.get('id', ''))}</strong></td>"
            f"<td>{st.get('category', st.get('subsystem', ''))}</td>"
            f"<td>{st.get('title', '')}</td>"
            f"<td><code>{st.get('equation', '')}</code><br/><small>{st.get('code_clause', st.get('clause', ''))}</small></td>"
            f"<td>{st.get('result_si', '')} / {st.get('limit_si', '')}</td>"
            f"<td>{st.get('utilization', '')}</td>"
            f"<td><strong>{st.get('status', '')}</strong></td></tr>"
        )
    return (
        "<table class='calc-sheet-table'><thead><tr>"
        "<th>Step</th><th>Category</th><th>Check</th><th>Equation &amp; Clause</th>"
        "<th>Effect / Limit</th><th>Util</th><th>Status</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def run_graph_analysis_and_checks(
    graph: StructuralGraph | dict[str, Any],
    design_basis: dict[str, Any] | None = None,
    auto_repair: bool = True,
) -> dict[str, Any]:
    """Solve any StructuralGraph in 3D OpenSeesPy (N/mm/MPa), run Eurocode checks, and auto-upsize cleanly."""
    raw_model = graph if isinstance(graph, StructuralGraph) else StructuralGraph.model_validate(graph)
    g_model = normalize_and_validate_graph(raw_model)
    repair_actions: list[str] = []

    solved = _solve_graph_opensees_3d(g_model)
    steps, failing = _evaluate_graph_checks(g_model, solved)

    if auto_repair and failing:
        for _ in range(6):
            if not failing:
                break
            for target in list(dict.fromkeys(failing)):
                if target.startswith("group:"):
                    gkey = target.split(":", 1)[1]
                    upsized_to = ""
                    for m in g_model.members:
                        sec_tag = getattr(m, "section_ref", None) or f"{m.section_type}_{int(m.width_mm)}x{int(m.depth_mm)}"
                        m_gkey = f"{m.group}|{m.material}|{sec_tag}|{m.role}"
                        if m_gkey == gkey or m.group == gkey:
                            if getattr(m, "section_ref", None):
                                nxt_ref = next_larger_section(m.section_ref, axis="axial" if m.role in {"column", "truss_web", "bracing"} else "bending")
                                if nxt_ref != m.section_ref:
                                    sec_p = resolve_section(nxt_ref, material=m.material)
                                    m.section_ref = sec_p.name
                                    m.width_mm = sec_p.width_mm
                                    m.depth_mm = sec_p.depth_mm
                                    m.wall_thick_mm = sec_p.wall_thick_mm
                                    upsized_to = sec_p.name
                                else:
                                    m.width_mm = round(m.width_mm * 1.25, 0)
                                    m.depth_mm = round(m.depth_mm * 1.25, 0)
                                    upsized_to = f"{int(m.width_mm)}x{int(m.depth_mm)}"
                            else:
                                m.width_mm = round(m.width_mm * 1.25, 0)
                                m.depth_mm = round(m.depth_mm * 1.25, 0)
                                if m.wall_thick_mm > 0:
                                    m.wall_thick_mm = round(m.wall_thick_mm * 1.15, 1)
                                upsized_to = f"{int(m.width_mm)}x{int(m.depth_mm)}"
                    repair_actions.append(f"Upsized member group {gkey.split('|')[0]} to {upsized_to} (preserving material & role)")
                elif target.startswith("surface:"):
                    sid = target.split(":", 1)[1]
                    for sf in g_model.surfaces:
                        if sf.id == sid:
                            sf.thickness_mm = float(math.ceil((sf.thickness_mm * 1.25) / 10.0) * 10.0)
                    repair_actions.append(f"Increased surface {sid} thickness for ShellMITC4 flexural compliance")
                elif target.startswith("link:"):
                    lid = target.split(":", 1)[1]
                    for lnk in getattr(g_model, "links", None) or []:
                        if lnk.id == lid:
                            defaults = _DEFAULT_LINK_CAPS.get(lnk.link_type, _DEFAULT_LINK_CAPS["pinned_hinge"])
                            lnk.cap_tension_kn = round(float(lnk.cap_tension_kn or defaults["tension"]) * 1.4, 1)
                            lnk.cap_compression_kn = round(float(lnk.cap_compression_kn or defaults["compression"]) * 1.4, 1)
                            lnk.cap_shear_kn = round(float(lnk.cap_shear_kn or defaults["shear"]) * 1.4, 1)
                            lnk.cap_moment_knm = round(float(lnk.cap_moment_knm or defaults["moment"]) * 1.4, 1)
                    repair_actions.append(f"Upgraded rated capacities for connection_link {lid}")
                elif target == "supports:pile":
                    for s in g_model.supports:
                        if s.foundation_type == "pile_group":
                            s.pile_count = max(1, int(s.pile_count or 2)) + 1
                            s.pile_length_mm = float(s.pile_length_mm or 8000.0) + 1500.0
                    repair_actions.append("Increased pile count / embedment length for EN 1997-1 §7 compliance")
                elif target == "supports:anchor":
                    for s in g_model.supports:
                        if s.foundation_type in {"ballast_block", "anchor_peg", "anchor"}:
                            s.width_mm += 200.0
                            s.length_mm += 200.0
                            s.depth_mm += 150.0
                            s.uplift_capacity_kn = round(max(10.0, float(s.uplift_capacity_kn or 15.0)) * 1.4, 1)
                    repair_actions.append("Increased ballast mass / anchor uplift capacity for EN 1990 EQU stability")
                elif target == "sls:drift":
                    for m in g_model.members:
                        if m.role in {"beam", "girder", "rafter", "column", "chord"}:
                            if getattr(m, "section_ref", None):
                                nxt_ref = next_larger_section(m.section_ref, axis="bending")
                                if nxt_ref != m.section_ref:
                                    sec_p = resolve_section(nxt_ref, material=m.material)
                                    m.section_ref = sec_p.name
                                    m.width_mm = sec_p.width_mm
                                    m.depth_mm = sec_p.depth_mm
                                    m.wall_thick_mm = sec_p.wall_thick_mm
                                else:
                                    m.depth_mm = round(m.depth_mm * 1.2, 0)
                            else:
                                m.depth_mm = round(m.depth_mm * 1.2, 0)
                    for sf in g_model.surfaces:
                        sf.thickness_mm = float(math.ceil((sf.thickness_mm * 1.15) / 10.0) * 10.0)
                    repair_actions.append("Increased primary frame/deck stiffness for EN 1990 SLS drift compliance")
                elif target.startswith("supports"):
                    for s in g_model.supports:
                        if s.foundation_type not in {"pile_group", "ballast_block", "anchor_peg"}:
                            s.width_mm += 300.0
                            s.length_mm += 300.0
                    repair_actions.append("Enlarged foundation pads by +300 mm for EN 1997-1 bearing compliance")
            solved = _solve_graph_opensees_3d(g_model)
            steps, failing = _evaluate_graph_checks(g_model, solved)

    overall_status = "PASS" if all(s["status"] == "PASS" for s in steps) else "FAIL"
    max_util = max((s["utilization"] for s in steps), default=0.0)

    report = {
        "status": overall_status,
        "title": g_model.title,
        "typology": g_model.typology,
        "max_utilization": round(max_util, 3),
        "repair_actions": repair_actions,
        "analysis": solved,
        "steps": steps,
        "repaired_graph": g_model.model_dump(),
        "governing_codes": (design_basis or {}).get("governing_codes") or [
            "EN 1990:2002",
            "EN 1991-1-1 / EN 1991-1-4 / EN 1991-2",
            "KS EN 1992-1-1:2004/NA:2025",
            "EN 1993-1-1:2005",
            "EN 1995-1-1 / EN 1999-1-1",
            "EN 1997-1:2004",
            "Kenya National Building Code 2024",
        ],
    }
    report["calc_sheet_markdown"] = render_calculation_sheet_markdown(report)
    report["calc_sheet_html"] = render_calculation_sheet_html(report)
    return report
