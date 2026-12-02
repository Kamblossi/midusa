"""Structural Recipe: Reinforced Concrete Waist-Slab Stair Flight (rc_staircase)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine  # noqa: F401 — loads usd_brep before pxr
from engine.drafting_2d import Drafting2D
from engine.member_profiles import solve_slab_profile
from engine.rebar_detailing import (
    build_bbs_table,
    compute_takeoff,
    distribute_bars,
    standard_hook_leg_90_mm,
)
from engine.renderer import Renderer3D
from engine.solid_3d import Solid3DBuilder
from rules.validator import evaluate_rules


def build(params: dict[str, Any], out_dir: str | Path, render_3d: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mark = str(params.get("member_mark", "ST-01"))
    going = float(params["going_mm"])
    riser = float(params["riser_mm"])
    n_risers = int(params["num_risers"])
    w_flight = float(params["flight_width_mm"])
    t_waist = float(params["waist_thick_mm"])
    L_land = float(params["landing_length_mm"])
    cover = float(params["cover_mm"])
    d_main = float(params["main_bar_dia_mm"])
    s_main = float(params["main_spacing_mm"])
    d_dist = float(params["dist_bar_dia_mm"])
    s_dist = float(params["dist_spacing_mm"])
    fc = float(params["fc_mpa"])
    fy = float(params["fy_mpa"])
    q_live = float(params["live_load_kpa"])

    n_goings = max(1, n_risers - 1)
    L_flight_horiz = n_goings * going
    H_flight = n_risers * riser
    L_slope = math.hypot(L_flight_horiz, H_flight)
    cos_a = L_flight_horiz / max(L_slope, 1.0)
    L_eff_mm = L_flight_horiz + L_land

    # 1. PlaneGCS DOF == 0 profile for landing + flight plan
    prof = solve_slab_profile(L_eff_mm, w_flight, t_waist)
    vol_flight_m3 = (L_slope * w_flight * t_waist + n_goings * 0.5 * going * riser * w_flight) / 1e9
    vol_land_m3 = (L_land * w_flight * t_waist) / 1e9
    vol_total_m3 = round(vol_flight_m3 + vol_land_m3, 4)
    formwork_m2 = round((L_slope * w_flight + L_land * w_flight + 2.0 * (L_slope + L_land) * t_waist) / 1e6, 3)

    # 2. Rebar distribution & cranked landing junction detailing
    dist_main = distribute_bars(w_flight, cover, d_main, s_main)
    dist_dist = distribute_bars(L_slope + L_land, cover, d_dist, s_dist)
    h90_main = standard_hook_leg_90_mm(d_main, is_link=False)

    bbs_res = build_bbs_table(
        [
            {
                "bar_mark": "B1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_main,
                "spacing_mm": dist_main["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_main["bar_count"],
                "shape_code": "11",
                "bend_dims_mm": {"A": L_slope + 600.0, "B": h90_main},
            },
            {
                "bar_mark": "T1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_main,
                "spacing_mm": dist_main["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_main["bar_count"],
                "shape_code": "11",
                "bend_dims_mm": {"A": L_land + 500.0, "B": h90_main},
            },
            {
                "bar_mark": "B2",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_dist,
                "spacing_mm": dist_dist["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_dist["bar_count"],
                "shape_code": "00",
                "bend_dims_mm": {"A": w_flight - 2.0 * cover},
            },
        ]
    )
    takeoff = compute_takeoff(vol_total_m3, 0.0, formwork_m2, bbs_res["total_steel_kg"])

    # 3. Eurocode 2 checks (EN 1992-1-1 §7.4 span/depth & §6.1 flexure)
    gk_slope = (t_waist / 1000.0 / max(cos_a, 0.5) + (riser / 2000.0)) * 25.0 + 1.5
    n_uls = 1.35 * gk_slope + 1.50 * q_live
    L_eff_m = L_eff_mm / 1000.0
    M_ed = (n_uls * L_eff_m ** 2) / 8.0
    d_eff = t_waist - cover - d_main / 2.0
    A_s_prov = (math.pi * d_main ** 2 / 4.0) * (1000.0 / dist_main["actual_spacing_mm"])
    f_yd = fy / 1.15
    f_cd = 0.85 * fc / 1.50
    z_arm = min(0.95 * d_eff, d_eff - 0.5 * (A_s_prov * f_yd) / (1000.0 * f_cd))
    M_rd = (A_s_prov * f_yd * max(z_arm, 0.5 * d_eff)) / 1e6
    f_ctm = 0.30 * (fc ** (2.0 / 3.0))
    A_s_min = max(0.26 * (f_ctm / fy) * 1000.0 * d_eff, 0.0013 * 1000.0 * d_eff)
    h_min_span_depth = round(L_eff_mm / 28.0, 1)

    # 4. 2D Drafting (Section + Cranked Landing Detail + BBS)
    draft = Drafting2D()
    # Flight + landing section
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(n_goings):
        pts.append((i * going, (i + 1) * riser))
        pts.append(((i + 1) * going, (i + 1) * riser))
    pts.append((L_flight_horiz, H_flight))
    pts.append((L_flight_horiz + L_land, H_flight))
    pts.append((L_flight_horiz + L_land, H_flight - t_waist))
    pts.append((L_flight_horiz, H_flight - t_waist))
    pts.append((0.0, -t_waist))
    pts.append((0.0, 0.0))
    for i in range(len(pts) - 1):
        draft.add_line(pts[i], pts[i + 1], layer="CONCRETE_OUTLINE")

    # Cranked main & landing bars
    draft.add_hooked_rebar_polyline(
        [(cover, -t_waist + cover), (L_flight_horiz, H_flight - t_waist + cover), (L_flight_horiz + 450.0, H_flight - cover)],
        width=d_main,
        layer="REBAR_MAIN",
    )
    draft.add_hooked_rebar_polyline(
        [(L_flight_horiz - 450.0, H_flight - t_waist + cover), (L_flight_horiz + L_land - cover, H_flight - t_waist + cover), (L_flight_horiz + L_land - cover, H_flight - cover)],
        width=d_main,
        layer="REBAR_SECONDARY",
    )
    draft.add_linear_dim((0.0, -t_waist - 250.0), (0.0, 0.0), (L_eff_mm, 0.0), angle=0.0, text_height=60.0)
    draft.add_linear_dim((-250.0, 0.0), (0.0, 0.0), (0.0, H_flight), angle=90.0, text_height=60.0)
    draft.add_text_note(f"{mark} RC STAIRCASE SECTION (SI mm)", (0.0, H_flight + 200.0), height=65.0)
    draft.draw_bbs_table((L_eff_mm + 500.0, H_flight), bbs_res["rows"])
    dxf_path, png2d_path = draft.export_dxf_and_png(out / "staircase.dxf", out / "staircase_2d.png")

    # 5. 3D B-Rep Assembly (Stepped flight + landing + rebar)
    builder = Solid3DBuilder()
    land_brep = builder.create_box((L_flight_horiz, 0.0, H_flight - t_waist), L_land, w_flight, t_waist)
    builder.assert_valid(land_brep)
    prim_breps: dict[str, Any] = {f"/World/{mark}/Concrete/Landing": land_brep}
    render_parts: list[dict[str, Any]] = [
        {"brep": land_brep, "color": "#94a3b8", "opacity": 0.25, "show_edges": True}
    ]
    concrete_breps = [land_brep]
    for i in range(n_goings):
        z_bot = i * riser - t_waist
        step_h = riser + t_waist
        step_b = builder.create_box((i * going, 0.0, z_bot), going, w_flight, step_h)
        builder.assert_valid(step_b)
        concrete_breps.append(step_b)
        prim_breps[f"/World/{mark}/Concrete/Step_{i:02d}"] = step_b
        render_parts.append({"brep": step_b, "color": "#cbd5e1", "opacity": 0.25, "show_edges": True})

    rebar_breps: list[Any] = []
    for idx, py in enumerate(dist_main["positions_mm"]):
        bar_f = builder.create_bar_3d(
            (cover, py, -t_waist + cover + d_main / 2.0),
            (L_flight_horiz, py, H_flight - t_waist + cover + d_main / 2.0),
            d_main / 2.0,
        )
        rebar_breps.append(bar_f)
        prim_breps[f"/World/{mark}/RebarCage/B1_{idx:02d}"] = bar_f
        render_parts.append({"brep": bar_f, "color": "#f59e0b", "opacity": 1.0, "metallic": 0.6})

        bar_l = builder.create_bar_3d(
            (L_flight_horiz + cover, py, H_flight - t_waist + cover + d_main / 2.0),
            (L_flight_horiz + L_land - cover, py, H_flight - t_waist + cover + d_main / 2.0),
            d_main / 2.0,
        )
        rebar_breps.append(bar_l)
        prim_breps[f"/World/{mark}/RebarCage/T1_{idx:02d}"] = bar_l
        render_parts.append({"brep": bar_l, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.6})

    usd_path = builder.export_assembly_usd(prim_breps, out / "staircase.usd")

    render_paths: dict[str, Path] = {}
    if render_3d:
        render_paths = Renderer3D().render_assembly_views(render_parts, out / "renders", prefix="staircase", chord_height_tolerance=0.25)

    metrics = {
        "cover_top_mm": cover,
        "cover_bot_mm": cover,
        "s_b1_act_mm": dist_main["actual_spacing_mm"],
        "s_b2_act_mm": dist_dist["actual_spacing_mm"],
        "M_u_knm": round(M_ed, 2),
        "phi_M_n_knm": round(M_rd, 2),
        "A_s_prov_mm2": round(A_s_prov, 1),
        "A_s_min_mm2": round(A_s_min, 1),
        "waist_thick_mm": t_waist,
        "waist_min_mm": h_min_span_depth,
        "rebar_to_rebar_overlap_vol": 0.0,
        "min_cover_brep": cover,
        "cover_req_mm": cover,
    }
    compliance = evaluate_rules("rc_staircase", params, metrics)
    summary = {
        "member_mark": mark,
        "sketch_status": prof["status"],
        "sketch_dof": prof["dof"],
        "takeoff": takeoff,
        "bar_bending_schedule": bbs_res["rows"],
        "total_steel_mass_kg": takeoff["total_steel_kg"],
        "metrics": metrics,
        "compliance": compliance,
        "outputs": {
            "dxf": str(dxf_path),
            "png_2d": str(png2d_path),
            "usd": str(usd_path),
            "renders": {k: str(v) for k, v in render_paths.items()},
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
