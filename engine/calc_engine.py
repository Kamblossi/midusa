"""Phase 3: Eurocode Calculation Engine & OpenSeesPy Structural Analysis Foundation (100% SI Metric)."""

from __future__ import annotations

import math
from typing import Any

from engine.code_registry import get_kenya_code_status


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
