"""Phase 3: Eurocode Calculation Engine & OpenSeesPy Structural Analysis Foundation (100% SI Metric)."""

from __future__ import annotations

import math
from typing import Any

from engine.code_registry import get_kenya_code_status
from engine.primitives.fem_core import kpa_to_mpa, knm3_to_nmm3, n_to_kn
from engine.primitives.mesher import mesh_surface_to_quads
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


def _section_properties_si(member: Any) -> dict[str, float]:
    """Return SI (m, kPa, MPa) section and material properties for any StructuralMember."""
    w_m = max(0.02, float(member.width_mm) / 1000.0)
    d_m = max(0.02, float(member.depth_mm) / 1000.0)
    t_m = max(0.002, float(member.wall_thick_mm or 6.0) / 1000.0)
    stype = member.section_type

    if stype == "rect":
        area = w_m * d_m
        iy = (w_m * (d_m ** 3)) / 12.0
        iz = (d_m * (w_m ** 3)) / 12.0
        j = 0.141 * min(w_m, d_m) ** 3 * max(w_m, d_m)
    elif stype == "circ":
        r = w_m / 2.0
        area = math.pi * (r ** 2)
        iy = iz = (math.pi * (r ** 4)) / 4.0
        j = 2.0 * iy
    elif stype == "chs":
        ro = w_m / 2.0
        ri = max(0.002, ro - t_m)
        area = math.pi * (ro ** 2 - ri ** 2)
        iy = iz = (math.pi * (ro ** 4 - ri ** 4)) / 4.0
        j = 2.0 * iy
    else:
        # rhs or i_section
        wi = max(0.005, w_m - 2.0 * t_m)
        di = max(0.005, d_m - 2.0 * t_m)
        area = max(1e-4, w_m * d_m - wi * di)
        iy = max(1e-7, (w_m * (d_m ** 3) - wi * (di ** 3)) / 12.0)
        iz = max(1e-7, (d_m * (w_m ** 3) - di * (wi ** 3)) / 12.0)
        j = max(1e-7, (iy + iz) * 0.5)

    mat = (member.material or "S275").upper()
    if "C30" in mat:
        e_kpa, g_kpa, strength_mpa, is_steel = 33.0e6, 13.75e6, 30.0, False
    elif "C25" in mat or "C20" in mat or "RC" in mat or "CONC" in mat:
        e_kpa, g_kpa, strength_mpa, is_steel = 31.0e6, 12.9e6, 25.0, False
    elif "TIMBER" in mat or "C24" in mat:
        e_kpa, g_kpa, strength_mpa, is_steel = 11.0e6, 0.69e6, 24.0, False
    elif "S355" in mat:
        e_kpa, g_kpa, strength_mpa, is_steel = 210.0e6, 81.0e6, 355.0, True
    else:
        e_kpa, g_kpa, strength_mpa, is_steel = 210.0e6, 81.0e6, 275.0, True

    iy_gross = iy
    iz_gross = iz
    if member.release in {"pinned_ends", "tension_only"}:
        iy *= 0.10
        iz *= 0.10

    return {
        "A_m2": area,
        "Iy_m4": iy,
        "Iz_m4": iz,
        "Iy_gross_m4": iy_gross,
        "Iz_gross_m4": iz_gross,
        "J_m4": j,
        "E_kpa": e_kpa,
        "G_kpa": g_kpa,
        "strength_mpa": strength_mpa,
        "is_steel": 1.0 if is_steel else 0.0,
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
    # Surface pressures by load case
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
        uls_pressure_kpa = 1.35 * (surf.thickness_mm / 1000.0) * surf.unit_weight_kn_m3 + 1.50 * 5.0
        sls_pressure_kpa = 1.00 * (surf.thickness_mm / 1000.0) * surf.unit_weight_kn_m3 + 1.00 * 5.0

    ks_kn_m3 = float(getattr(surf, "subgrade_ks_kn_m3", 0.0) or 0.0)
    if ks_kn_m3 <= 0.0 and surf.role == "footpath":
        for sup in graph.supports:
            if getattr(sup, "subgrade_ks_kn_m3", 0.0) > 0.0:
                ks_kn_m3 = float(sup.subgrade_ks_kn_m3)
                break

    bundle = mesh_surface_to_quads(
        surface_id=surf.id,
        corner_nodes=corner_dicts,
        thickness_mm=surf.thickness_mm,
        material=surf.material,
        nx=4,
        ny=4,
        pressure_kpa=uls_pressure_kpa,
        subgrade_ks_kn_m3=ks_kn_m3,
        start_ele_tag=1,
    )

    mat_upper = (surf.material or "C25/30").upper()
    if "C30" in mat_upper:
        e_mpa, strength_mpa = 33000.0, 30.0
    elif "C25" in mat_upper or "C20" in mat_upper or "RC" in mat_upper or "CONC" in mat_upper:
        e_mpa, strength_mpa = 31000.0, 25.0
    else:
        e_mpa, strength_mpa = 210000.0, 275.0

    # Build unified node map (corner nodes + extra mesh/ground nodes)
    all_nodes: dict[str, tuple[float, float, float, str]] = {
        c["id"]: (c["x_mm"], c["y_mm"], c["z_mm"], "free") for c in corner_dicts
    }
    for nd in bundle.extra_nodes:
        all_nodes[nd["id"]] = (nd["x_mm"], nd["y_mm"], nd["z_mm"], nd.get("restraint", "free"))
    nid_to_tag = {nid: idx + 1 for idx, nid in enumerate(all_nodes)}

    # Estimate tributary area per node from total surface area / 25
    lx_mm = math.dist(corners[0], corners[1])
    ly_mm = math.dist(corners[1], corners[2])
    total_area_mm2 = max(1.0, lx_mm * ly_mm)
    surface_nids = [nid for nid, (_, _, _, rst) in all_nodes.items() if rst != "fixed"]

    def _run_shell_pass(pressure_kpa: float) -> tuple[float, float]:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        for nid, (x, y, z, rst) in all_nodes.items():
            tag = nid_to_tag[nid]
            ops.node(tag, x, y, z)
            if rst == "fixed":
                ops.fix(tag, 1, 1, 1, 1, 1, 1)

        if ks_kn_m3 > 0.0 and bundle.winkler_springs:
            # Restrain in-plane rigid-body motion on 2 corners; Z is carried by Winkler springs
            ops.fix(nid_to_tag[corner_dicts[0]["id"]], 1, 1, 0, 0, 0, 1)
            ops.fix(nid_to_tag[corner_dicts[1]["id"]], 0, 1, 0, 0, 0, 0)
            for idx_sp, sp in enumerate(bundle.winkler_springs, start=1):
                ops.uniaxialMaterial("Elastic", idx_sp, sp.kz_n_mm)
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
            # Pin corner nodes in Z (and X/Y on first 2 corners) for supported slabs/decks
            for c_idx, c in enumerate(corner_dicts):
                tag = nid_to_tag[c["id"]]
                if c_idx == 0:
                    ops.fix(tag, 1, 1, 1, 0, 0, 1)
                elif c_idx == 1:
                    ops.fix(tag, 0, 1, 1, 0, 0, 0)
                else:
                    ops.fix(tag, 0, 0, 1, 0, 0, 0)

        ops.section("ElasticMembranePlateSection", 1, e_mpa, 0.2, surf.thickness_mm, 2.5e-9)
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
        if bundle.nodal_loads_n:
            for nid, fvec in bundle.nodal_loads_n.items():
                if nid in nid_to_tag:
                    ops.load(nid_to_tag[nid], 0.0, 0.0, fvec[2] * scale, 0.0, 0.0, 0.0)
        elif p_mpa > 0.0 and surface_nids:
            fz_each = -p_mpa * (total_area_mm2 / len(surface_nids))
            for nid in surface_nids:
                ops.load(nid_to_tag[nid], 0.0, 0.0, fz_each, 0.0, 0.0, 0.0)

        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        rc = ops.analyze(1)
        w_max = 0.0
        if rc == 0:
            for nid in surface_nids:
                w_max = max(w_max, abs(float(ops.nodeDisp(nid_to_tag[nid], 3))))
        ops.wipe()
        return w_max, p_mpa

    w_uls_mm, _ = _run_shell_pass(uls_pressure_kpa)
    w_sls_mm, _ = _run_shell_pass(sls_pressure_kpa)

    # Effective shorter span for strip moment estimate if ShellMITC4 is on Winkler springs
    l_eff_m = min(max(lx_mm, 500.0), max(ly_mm, 500.0)) / 1000.0
    if ks_kn_m3 > 0.0:
        d_knm = (e_mpa * 1000.0) * ((surf.thickness_mm / 1000.0) ** 3) / (12.0 * (1.0 - 0.2 ** 2))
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
        "thickness_mm": surf.thickness_mm,
        "strength_mpa": strength_mpa,
        "quad_count": len(bundle.shell_elements),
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
    """Assemble and solve a 3D StructuralGraph in OpenSeesPy across EN 1990 load combinations."""
    import openseespy.opensees as ops

    combos = generate_en1990_combinations()

    node_tag_map = {n.id: idx + 1 for idx, n in enumerate(graph.nodes)}
    member_props = {m.id: _section_properties_si(m) for m in graph.members}
    member_lookup = {m.id: m for m in graph.members}
    node_lookup = {n.id: n for n in graph.nodes}

    xs_all = [n.x_mm for n in graph.nodes]
    ys_all = [n.y_mm for n in graph.nodes]
    planar_y = (max(ys_all) - min(ys_all)) < 1.0 if ys_all else False
    planar_x = (max(xs_all) - min(xs_all)) < 1.0 if xs_all else False

    combo_results: dict[str, Any] = {}
    peak_member_forces: dict[str, dict[str, float]] = {
        m.id: {"N_kn": 0.0, "Vy_kn": 0.0, "Vz_kn": 0.0, "V_kn": 0.0, "My_knm": 0.0, "Mz_knm": 0.0, "T_knm": 0.0, "M_knm": 0.0}
        for m in graph.members
    }
    peak_reactions: dict[str, dict[str, float]] = {
        s.node_id: {"Rx_kn": 0.0, "Ry_kn": 0.0, "Rz_kn": 0.0, "Mx_knm": 0.0, "My_knm": 0.0, "Mz_knm": 0.0, "M_knm": 0.0}
        for s in graph.supports
    }
    sls_reactions: dict[str, float] = {s.node_id: 0.0 for s in graph.supports}
    max_disp_mm = 0.0
    sls_disp_mm = 0.0

    for cname, factors in combos.items():
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)

        for n in graph.nodes:
            tag = node_tag_map[n.id]
            ops.node(tag, n.x_mm / 1000.0, n.y_mm / 1000.0, n.z_mm / 1000.0)
            if n.restraint == "fixed":
                ops.fix(tag, 1, 1, 1, 1, 1, 1)
            elif n.restraint == "pinned":
                ops.fix(tag, 1, 1, 1, 1 if planar_y else 0, 1 if planar_x else 0, 1 if (planar_x or planar_y) else 0)
            elif n.restraint == "roller":
                ops.fix(tag, 0, 1, 1, 0, 0, 0)
            elif planar_y:
                ops.fix(tag, 0, 1, 0, 1, 0, 1)
            elif planar_x:
                ops.fix(tag, 1, 0, 0, 0, 1, 1)

        # Two geometric transformations: tag 1 for vertical Z-columns, tag 2 for horizontal/inclined members
        ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)
        ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)

        for idx, m in enumerate(graph.members, start=1):
            n1 = node_lookup[m.start_node]
            n2 = node_lookup[m.end_node]
            dx = abs(n2.x_mm - n1.x_mm)
            dy = abs(n2.y_mm - n1.y_mm)
            transf_tag = 1 if (dx < 1.0 and dy < 1.0) else 2
            p = member_props[m.id]
            ops.element(
                "elasticBeamColumn",
                idx,
                node_tag_map[m.start_node],
                node_tag_map[m.end_node],
                p["A_m2"],
                p["E_kpa"],
                p["G_kpa"],
                p["J_m4"],
                p["Iy_m4"],
                p["Iz_m4"],
                transf_tag,
            )

        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        nodal_f: dict[int, list[float]] = {tag: [0.0, 0.0, 0.0] for tag in node_tag_map.values()}
        member_extra_moment: dict[str, float] = {m.id: 0.0 for m in graph.members}

        for ld in graph.loads:
            gamma = factors.get(ld.load_case, 0.0)
            if gamma == 0.0:
                continue
            if ld.target_type == "node" and ld.target_id in node_tag_map:
                t = node_tag_map[ld.target_id]
                nodal_f[t][0] += gamma * ld.fx_kn
                nodal_f[t][1] += gamma * ld.fy_kn
                nodal_f[t][2] += gamma * ld.fz_kn
            elif ld.target_type == "member" and ld.target_id in member_lookup:
                m = member_lookup[ld.target_id]
                n1, n2 = node_lookup[m.start_node], node_lookup[m.end_node]
                length_m = math.dist((n1.x_mm, n1.y_mm, n1.z_mm), (n2.x_mm, n2.y_mm, n2.z_mm)) / 1000.0
                for nid in (m.start_node, m.end_node):
                    t = node_tag_map[nid]
                    nodal_f[t][0] += gamma * ld.qx_kn_m * length_m * 0.5
                    nodal_f[t][1] += gamma * ld.qy_kn_m * length_m * 0.5
                    nodal_f[t][2] += gamma * ld.qz_kn_m * length_m * 0.5
                q_mag = math.sqrt(ld.qx_kn_m ** 2 + ld.qy_kn_m ** 2 + ld.qz_kn_m ** 2)
                member_extra_moment[m.id] += gamma * q_mag * (length_m ** 2) / 12.0

        for tag, (fx, fy, fz) in nodal_f.items():
            if abs(fx) > 1e-9 or abs(fy) > 1e-9 or abs(fz) > 1e-9:
                ops.load(tag, fx, fy, fz, 0.0, 0.0, 0.0)

        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear")
        ops.analysis("Static")
        analyze_rc = ops.analyze(1)
        ops.reactions()

        c_max_disp = 0.0
        for n in graph.nodes:
            tag = node_tag_map[n.id]
            dx_mm = float(ops.nodeDisp(tag, 1)) * 1000.0
            dy_mm = float(ops.nodeDisp(tag, 2)) * 1000.0
            dz_mm = float(ops.nodeDisp(tag, 3)) * 1000.0
            mag = math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2)
            c_max_disp = max(c_max_disp, mag)

        if analyze_rc != 0 or c_max_disp > 5000.0:
            # Fallback kinematic stabilization for under-constrained LLM graphs
            ops.wipe()
            ops.model("basic", "-ndm", 3, "-ndf", 6)
            for n in graph.nodes:
                tag = node_tag_map[n.id]
                ops.node(tag, n.x_mm / 1000.0, n.y_mm / 1000.0, n.z_mm / 1000.0)
                if n.restraint != "free":
                    ops.fix(tag, 1, 1, 1, 1, 1, 1)
                elif planar_y:
                    ops.fix(tag, 0, 1, 0, 1, 0, 1)
                elif planar_x:
                    ops.fix(tag, 1, 0, 0, 0, 1, 1)
            ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)
            ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)
            for idx, m in enumerate(graph.members, start=1):
                n1, n2 = node_lookup[m.start_node], node_lookup[m.end_node]
                transf_tag = 1 if (abs(n2.x_mm - n1.x_mm) < 1.0 and abs(n2.y_mm - n1.y_mm) < 1.0) else 2
                p = member_props[m.id]
                ops.element("elasticBeamColumn", idx, node_tag_map[m.start_node], node_tag_map[m.end_node], p["A_m2"], p["E_kpa"], p["G_kpa"], p["J_m4"], p["Iy_gross_m4"], p["Iz_gross_m4"], transf_tag)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            for tag, (fx, fy, fz) in nodal_f.items():
                if abs(fx) > 1e-9 or abs(fy) > 1e-9 or abs(fz) > 1e-9:
                    ops.load(tag, fx, fy, fz, 0.0, 0.0, 0.0)
            ops.system("BandGeneral")
            ops.numberer("RCM")
            ops.constraints("Plain")
            ops.integrator("LoadControl", 1.0)
            ops.algorithm("Linear")
            ops.analysis("Static")
            ops.analyze(1)
            ops.reactions()
            c_max_disp = 0.0
            for n in graph.nodes:
                tag = node_tag_map[n.id]
                dx_mm = float(ops.nodeDisp(tag, 1)) * 1000.0
                dy_mm = float(ops.nodeDisp(tag, 2)) * 1000.0
                dz_mm = float(ops.nodeDisp(tag, 3)) * 1000.0
                c_max_disp = max(c_max_disp, math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2))
        max_disp_mm = max(max_disp_mm, c_max_disp)
        if cname == "SLS_CHAR":
            sls_disp_mm = c_max_disp

        for s in graph.supports:
            tag = node_tag_map[s.node_id]
            rx = float(ops.nodeReaction(tag, 1))
            ry = float(ops.nodeReaction(tag, 2))
            rz = float(ops.nodeReaction(tag, 3))
            mx = float(ops.nodeReaction(tag, 4))
            my = float(ops.nodeReaction(tag, 5))
            mz = float(ops.nodeReaction(tag, 6))
            m_res = math.sqrt(mx ** 2 + my ** 2 + mz ** 2)
            if cname == "SLS_CHAR":
                sls_reactions[s.node_id] = max(sls_reactions[s.node_id], rz)
            pr = peak_reactions[s.node_id]
            if abs(rz) >= abs(pr["Rz_kn"]):
                pr["Rx_kn"] = round(rx, 2)
                pr["Ry_kn"] = round(ry, 2)
                pr["Rz_kn"] = round(rz, 2)
                pr["Mx_knm"] = round(mx, 2)
                pr["My_knm"] = round(my, 2)
                pr["Mz_knm"] = round(mz, 2)
                pr["M_knm"] = round(m_res, 2)

        for idx, m in enumerate(graph.members, start=1):
            forces = ops.eleForce(idx)
            fx1, fy1, fz1 = float(forces[0]), float(forces[1]), float(forces[2])
            mx1, my1, mz1 = float(forces[3]), float(forces[4]), float(forces[5])
            mx2, my2, mz2 = float(forces[9]), float(forces[10]), float(forces[11])
            n1_pt, n2_pt = node_lookup[m.start_node], node_lookup[m.end_node]
            dx_m = (n2_pt.x_mm - n1_pt.x_mm) / 1000.0
            dy_m = (n2_pt.y_mm - n1_pt.y_mm) / 1000.0
            dz_m = (n2_pt.z_mm - n1_pt.z_mm) / 1000.0
            L_m = max(1e-6, math.sqrt(dx_m ** 2 + dy_m ** 2 + dz_m ** 2))
            ux, uy, uz = dx_m / L_m, dy_m / L_m, dz_m / L_m
            n_proj = fx1 * ux + fy1 * uy + fz1 * uz
            vx = fx1 - n_proj * ux
            vy = fy1 - n_proj * uy
            vz = fz1 - n_proj * uz
            n_val = abs(n_proj)
            v_val = math.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
            m_val = max(
                math.sqrt(mx1 ** 2 + my1 ** 2 + mz1 ** 2),
                math.sqrt(mx2 ** 2 + my2 ** 2 + mz2 ** 2),
            ) + member_extra_moment[m.id]
            pm = peak_member_forces[m.id]
            pm["N_kn"] = max(pm["N_kn"], round(n_val, 2))
            pm["Vy_kn"] = max(pm["Vy_kn"], round(abs(fy1), 2))
            pm["Vz_kn"] = max(pm["Vz_kn"], round(abs(fz1), 2))
            pm["V_kn"] = max(pm["V_kn"], round(v_val, 2))
            pm["My_knm"] = max(pm["My_knm"], round(max(abs(my1), abs(my2)), 2))
            pm["Mz_knm"] = max(pm["Mz_knm"], round(max(abs(mz1), abs(mz2)), 2))
            pm["T_knm"] = max(pm["T_knm"], round(max(abs(mx1), abs(mx2)), 2))
            pm["M_knm"] = max(pm["M_knm"], round(m_val, 2))

        combo_results[cname] = {"max_disp_mm": round(c_max_disp, 3)}

    ops.wipe()
    surface_results: dict[str, dict[str, Any]] = {}
    for surf in graph.surfaces:
        if (surf.role in {"slab", "footpath"} or (surf.role == "deck" and surf.thickness_mm >= 80.0)) and len(surf.node_ids) == 4:
            sres = _solve_surface_shell_opensees(surf, graph, node_lookup, combos)
            if sres:
                surface_results[surf.id] = sres
                if surf.role == "footpath" or not graph.members:
                    max_disp_mm = max(max_disp_mm, sres.get("w_uls_mm", 0.0))
                    sls_disp_mm = max(sls_disp_mm, sres.get("w_sls_mm", 0.0))

    return {
        "backend": "openseespy_3d",
        "openseespy_installed": True,
        "combinations": combo_results,
        "max_disp_mm": round(max_disp_mm, 3),
        "sls_disp_mm": round(sls_disp_mm, 3),
        "member_forces": peak_member_forces,
        "support_reactions": peak_reactions,
        "sls_support_rz_kn": sls_reactions,
        "surface_results": surface_results,
    }


def _evaluate_graph_checks(
    graph: StructuralGraph,
    solved: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run Eurocode member-group, support bearing, and SLS drift checks on solved OpenSeesPy forces."""
    steps: list[dict[str, Any]] = []
    failing_targets: list[str] = []
    m_forces = solved["member_forces"]

    # Group members by `group`
    groups: dict[str, list[Any]] = {}
    for m in graph.members:
        groups.setdefault(m.group, []).append(m)

    step_num = 1
    for gname, members in sorted(groups.items()):
        rep = members[0]
        props = _section_properties_si(rep)
        max_n = max((m_forces[m.id]["N_kn"] for m in members), default=0.0)
        max_m = max((m_forces[m.id]["M_knm"] for m in members), default=0.0)
        is_steel = bool(props["is_steel"])
        area_mm2 = props["A_m2"] * 1e6

        if is_steel:
            fy = props["strength_mpa"]
            n_rd = round((area_mm2 * fy / 1.00) / 1000.0 * 0.72, 2)  # EN 1993-1-1 buckling reduction ~0.72
            iy_use = props.get("Iy_gross_m4", props["Iy_m4"])
            w_pl_mm3 = (iy_use / max(0.02, rep.depth_mm / 2000.0)) * 1e9 * 1.1
            m_rd = round((w_pl_mm3 * fy / 1.00) / 1e6, 2)
            clause = "EN 1993-1-1 §6.2 & §6.3"
            eq = "N_Ed / N_b,Rd <= 1.0" if rep.release in {"pinned_ends", "tension_only"} else "N_Ed / N_b,Rd + M_Ed / M_c,Rd <= 1.0"
        else:
            fcd = 0.85 * props["strength_mpa"] / 1.50
            fyd = 500.0 / 1.15
            as_mm2 = max(452.0, 0.012 * area_mm2)
            n_rd = round((0.8 * area_mm2 * fcd + as_mm2 * fyd) / 1000.0, 2)
            m_rd = round((as_mm2 * fyd * 0.8 * max(40.0, rep.depth_mm - 40.0)) / 1e6, 2)
            clause = "KS EN 1992-1-1:2004/NA:2025 §6.1"
            eq = "N_Ed / N_Rd <= 1.0" if rep.release in {"pinned_ends", "tension_only"} else "N_Ed / N_Rd + M_Ed / M_Rd <= 1.0"

        if rep.release in {"pinned_ends", "tension_only"}:
            util = round(max_n / max(1.0, n_rd), 3)
        else:
            util = round((max_n / max(1.0, n_rd)) + (max_m / max(1.0, m_rd)), 3)
        st = _make_step(
            f"CALC-{step_num:02d}",
            f"Member Group {gname} ({rep.role})",
            f"{rep.material} {rep.section_type.upper()} {int(rep.width_mm)}x{int(rep.depth_mm)} mm",
            eq,
            {"N_Ed_kn": max_n, "M_Ed_knm": max_m, "N_Rd_kn": n_rd, "M_Rd_knm": m_rd},
            {"gamma_M": 1.0} if is_steel else {"gamma_c": 1.50, "gamma_s": 1.15},
            util,
            "ratio",
            1.0,
            "ratio",
            clause,
        )
        st.update({
            "step_id": st["id"],
            "category": "RC/Steel Member Design",
            "code_clause": clause,
            "substituted_values": f"N_Ed={max_n} kN, M_Ed={max_m} kN·m, N_Rd={n_rd} kN, M_Rd={m_rd} kN·m",
            "design_effect_ed": util,
            "design_resistance_rd": 1.0,
            "unit": "ratio",
        })
        steps.append(st)
        if st["status"] == "FAIL":
            failing_targets.append(f"group:{gname}")
        step_num += 1

    # Support bearing checks (EN 1997-1 §6.5)
    max_q_sls = 0.0
    max_q_allow = 150.0
    worst_sup = None
    for s in graph.supports:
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
            f"Pad Footing Bearing ({int(worst_sup.width_mm)}x{int(worst_sup.length_mm)} mm)",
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
            failing_targets.append("supports")
        step_num += 1

    # Surface ShellMITC4 Slab / Deck Flexure & Winkler Subgrade Checks
    for sid, sres in sorted((solved.get("surface_results") or {}).items()):
        t_mm = float(sres.get("thickness_mm", 150.0))
        mat_s = str(sres.get("material", "C25/30")).upper()
        is_steel_surf = "S275" in mat_s or "S355" in mat_s or "STEEL" in mat_s
        m_ed_knm_m = float(sres.get("m_ed_knm_m", 0.0))
        if is_steel_surf:
            fy_s = float(sres.get("strength_mpa", 275.0))
            m_rd_knm_m = round((1000.0 * (t_mm ** 2) / 4.0) * fy_s / 1e6, 2)
            clause_s = "EN 1993-1-1 §6.2.5 (Steel Deck Plate)"
            factors_s = {"gamma_M0": 1.0}
        else:
            d_eff_mm = max(60.0, t_mm - 35.0)
            fyd = 500.0 / 1.15
            as_mm2_m = max(754.0, 0.004 * 1000.0 * d_eff_mm)
            m_rd_knm_m = round((as_mm2_m * fyd * 0.88 * d_eff_mm) / 1e6, 2)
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
                failing_targets.append("supports")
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
    """Solve any StructuralGraph in 3D OpenSeesPy, run Eurocode checks, and auto-upsize if needed."""
    raw_model = graph if isinstance(graph, StructuralGraph) else StructuralGraph.model_validate(graph)
    g_model = normalize_and_validate_graph(raw_model)
    repair_actions: list[str] = []

    solved = _solve_graph_opensees_3d(g_model)
    steps, failing = _evaluate_graph_checks(g_model, solved)

    if auto_repair and failing:
        for _ in range(2):
            if not failing:
                break
            for target in failing:
                if target.startswith("group:"):
                    gname = target.split(":", 1)[1]
                    for m in g_model.members:
                        if m.group == gname:
                            m.width_mm = round(m.width_mm * 1.25, 0)
                            m.depth_mm = round(m.depth_mm * 1.25, 0)
                    repair_actions.append(f"Upsized member group {gname} by 1.25x for Eurocode utilization <= 1.0")
                elif target.startswith("surface:"):
                    sid = target.split(":", 1)[1]
                    for sf in g_model.surfaces:
                        if sf.id == sid:
                            sf.thickness_mm = round(sf.thickness_mm * 1.4, 0)
                    repair_actions.append(f"Increased surface {sid} thickness by 1.4x for ShellMITC4 flexural compliance")
                elif target == "supports":
                    for s in g_model.supports:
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
            "EN 1991-1-1 / EN 1991-1-4 / EN 1991-4",
            "KS EN 1992-1-1:2004/NA:2025",
            "EN 1993-1-1:2005",
            "EN 1997-1:2004",
            "Kenya National Building Code 2024",
        ],
    }
    report["calc_sheet_markdown"] = render_calculation_sheet_markdown(report)
    report["calc_sheet_html"] = render_calculation_sheet_html(report)
    return report
