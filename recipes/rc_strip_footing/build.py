"""Structural Recipe: Reinforced Concrete Strip Footing (rc_strip_footing)."""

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
from engine.member_profiles import solve_rect_profile
from engine.rebar_detailing import (
    build_bbs_table,
    compute_takeoff,
    distribute_bars,
    distribute_discrete_bars,
    standard_hook_leg_90_mm,
)
from engine.renderer import Renderer3D
from engine.solid_3d import Solid3DBuilder
from rules.validator import evaluate_rules


def build(params: dict[str, Any], out_dir: str | Path, render_3d: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mark = str(params.get("member_mark", "SF-01"))
    L_run = float(params["run_length_mm"])
    B = float(params["footing_width_mm"])
    h = float(params["footing_depth_mm"])
    w_wall = float(params["wall_thick_mm"])
    t_b = float(params.get("blinding_thick_mm", 50.0))
    cover = float(params["cover_mm"])
    d_tr = float(params["trans_bar_dia_mm"])
    s_tr = float(params["trans_bar_spacing_mm"])
    n_long = int(params["long_bar_count"])
    d_long = float(params["long_bar_dia_mm"])
    d_st = float(params.get("starter_bar_dia_mm", 12))
    s_st = float(params.get("starter_spacing_mm", 200.0))
    fc = float(params["fc_mpa"])
    fy = float(params["fy_mpa"])
    q_allow = float(params["q_allow_kpa"])
    w_line = float(params["line_load_kn_m"])

    # 1. PlaneGCS DOF == 0 profile
    prof = solve_rect_profile(B, h, L_run, clear_span_mm=L_run)
    vol_blind = round(((B + 100.0) * L_run * t_b) / 1e9, 4)

    # 2. Rebar distribution & BBS (BS 8666 / EN 1992-1-1)
    dist_tr = distribute_bars(L_run, cover, d_tr, s_tr)
    dist_long = distribute_discrete_bars(B, cover, d_tr, d_long, n_long)
    dist_st = distribute_bars(L_run, cover, d_st, s_st)

    h90_tr = standard_hook_leg_90_mm(d_tr, is_link=False)
    h90_st = standard_hook_leg_90_mm(d_st, is_link=False)
    a_tr = B - 2.0 * cover
    a_long = L_run - 2.0 * cover
    st_height = max(450.0, 40.0 * d_st)

    bbs_res = build_bbs_table(
        [
            {
                "bar_mark": "B1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_tr,
                "spacing_mm": dist_tr["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_tr["bar_count"],
                "shape_code": "21",
                "bend_dims_mm": {"A": a_tr, "B": h90_tr, "C": h90_tr},
            },
            {
                "bar_mark": "B2",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_long,
                "spacing_mm": dist_long["s_c2c_mm"],
                "num_members": 1,
                "bars_per_member": n_long,
                "shape_code": "00",
                "bend_dims_mm": {"A": a_long},
            },
            {
                "bar_mark": "D1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_st,
                "spacing_mm": dist_st["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_st["bar_count"],
                "shape_code": "11",
                "bend_dims_mm": {"A": st_height, "B": h90_st},
            },
        ]
    )
    takeoff = compute_takeoff(prof["volume_m3"], vol_blind, prof["formwork_m2"], bbs_res["total_steel_kg"])

    # 3. Eurocode 7 & Eurocode 2 checks (per meter run)
    B_m = B / 1000.0
    q_net = w_line / B_m
    q_gross = q_net + (B_m * (h / 1000.0) * 24.0) / B_m
    q_ult = 1.35 * q_net  # ULS EN 1990 conservative permanent factor
    cant_m = max(0.0, (B - w_wall) / 2000.0)
    M_ed = 0.5 * q_ult * cant_m ** 2
    d_eff = h - cover - d_tr / 2.0
    A_s_prov = (math.pi * d_tr ** 2 / 4.0) * (1000.0 / dist_tr["actual_spacing_mm"])
    f_yd = fy / 1.15
    f_cd = 0.85 * fc / 1.50
    z_arm = min(0.95 * d_eff, d_eff - 0.5 * (A_s_prov * f_yd) / (1000.0 * f_cd))
    M_rd = (A_s_prov * f_yd * max(z_arm, 0.5 * d_eff)) / 1e6
    f_ctm = 0.30 * (fc ** (2.0 / 3.0))
    A_s_min = max(0.26 * (f_ctm / fy) * 1000.0 * d_eff, 0.0013 * 1000.0 * d_eff)

    # 4. 2D Drafting (Cross-Section + Plan + BBS)
    draft = Drafting2D()
    # Plan view
    draft.add_rectangle(0.0, 0.0, L_run, B, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(0.0, B / 2.0 - w_wall / 2.0, L_run, w_wall, layer="CONCRETE_HIDDEN")
    for px in dist_tr["positions_mm"][:12]:
        draft.add_line((px, cover), (px, B - cover), layer="REBAR_MAIN")
    for py in dist_long["positions_mm"]:
        draft.add_line((cover, py), (L_run - cover, py), layer="REBAR_SECONDARY")
    draft.add_linear_dim((0.0, -250.0), (0.0, 0.0), (L_run, 0.0), angle=0.0, text_height=60.0)
    draft.add_linear_dim((-250.0, 0.0), (0.0, 0.0), (0.0, B), angle=90.0, text_height=60.0)
    draft.add_text_note(f"{mark} STRIP FOOTING PLAN (SI mm)", (0.0, B + 160.0), height=65.0)

    # Cross-section below plan
    sy0 = -h - 900.0
    draft.add_rectangle(-50.0, sy0 - t_b, B + 100.0, t_b, layer="BLINDING")
    draft.add_rectangle(0.0, sy0, B, h, layer="CONCRETE_OUTLINE")
    draft.add_concrete_hatch([(0.0, sy0), (B, sy0), (B, sy0 + h), (0.0, sy0 + h)], scale=12.0, layer="CONCRETE_HATCH")
    draft.add_rectangle(B / 2.0 - w_wall / 2.0, sy0 + h, w_wall, 400.0, layer="CONCRETE_HIDDEN")
    z_tr = sy0 + cover + d_tr / 2.0
    draft.add_hooked_rebar_polyline([(cover, z_tr + h90_tr), (cover, z_tr), (B - cover, z_tr), (B - cover, z_tr + h90_tr)], width=d_tr, layer="REBAR_MAIN")
    for py in dist_long["positions_mm"]:
        draft.add_circle(py, z_tr + d_tr, d_long / 2.0, layer="REBAR_SECONDARY", with_centerlines=False)
    draft.add_text_note("SECTION A-A (mm)", (0.0, sy0 + h + 460.0), height=60.0)
    draft.draw_bbs_table((L_run + 500.0, B), bbs_res["rows"])
    dxf_path, png2d_path = draft.export_dxf_and_png(out / "strip_footing.dxf", out / "strip_footing_2d.png")

    # 5. 3D B-Rep Assembly
    builder = Solid3DBuilder()
    blind_brep = builder.create_box((-50.0, -L_run / 2.0, -t_b), B + 100.0, L_run, t_b)
    pad_brep = builder.create_box((0.0, -L_run / 2.0, 0.0), B, L_run, h)
    builder.assert_valid(blind_brep)
    builder.assert_valid(pad_brep)
    prim_breps: dict[str, Any] = {
        f"/World/{mark}/Blinding": blind_brep,
        f"/World/{mark}/Concrete/StripFooting": pad_brep,
    }
    render_parts: list[dict[str, Any]] = [
        {"brep": blind_brep, "color": "#475569", "opacity": 0.45, "show_edges": True},
        {"brep": pad_brep, "color": "#94a3b8", "opacity": 0.25, "show_edges": True},
    ]
    rebar_breps: list[Any] = []
    z_3d_tr = cover + d_tr / 2.0
    for idx, py in enumerate(dist_tr["positions_mm"]):
        y_pos = -L_run / 2.0 + py
        bar = builder.create_bar_3d((cover, y_pos, z_3d_tr), (B - cover, y_pos, z_3d_tr), d_tr / 2.0)
        rebar_breps.append(bar)
        prim_breps[f"/World/{mark}/RebarCage/B1_{idx:02d}"] = bar
        render_parts.append({"brep": bar, "color": "#f59e0b", "opacity": 1.0, "metallic": 0.6})

    z_3d_lg = z_3d_tr + d_tr / 2.0 + d_long / 2.0 + 0.5
    for idx, px in enumerate(dist_long["positions_mm"]):
        bar = builder.create_bar_3d((px, -L_run / 2.0 + cover, z_3d_lg), (px, L_run / 2.0 - cover, z_3d_lg), d_long / 2.0)
        rebar_breps.append(bar)
        prim_breps[f"/World/{mark}/RebarCage/B2_{idx:02d}"] = bar
        render_parts.append({"brep": bar, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.6})

    clash_res = builder.check_clearance_and_clashes([pad_brep], rebar_breps, cover_mm=cover)
    usd_path = builder.export_assembly_usd(prim_breps, out / "strip_footing.usd")

    render_paths: dict[str, Path] = {}
    if render_3d:
        render_paths = Renderer3D().render_assembly_views(render_parts, out / "renders", prefix="strip_footing", chord_height_tolerance=0.25)

    metrics = {
        "cover_earth_mm": cover,
        "s_actual_mm": dist_tr["actual_spacing_mm"],
        "q_net_kpa": round(q_net, 2),
        "q_gross_kpa": round(q_gross, 2),
        "M_u_knm": round(M_ed, 2),
        "phi_M_n_knm": round(M_rd, 2),
        "A_s_prov_mm2": round(A_s_prov, 1),
        "A_s_min_mm2": round(A_s_min, 1),
        "rebar_to_rebar_overlap_vol": clash_res["rebar_to_rebar_overlap_vol"],
        "min_cover_brep": clash_res["min_cover_brep"],
        "cover_req_mm": cover,
    }
    compliance = evaluate_rules("rc_strip_footing", params, metrics)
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
