"""Structural Recipe: Two-Column Combined Pad Footing (rc_combined_footing)."""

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
from engine.member_profiles import solve_pad_footing_profile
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

    mark = str(params.get("member_mark", "CF-01"))
    B = float(params["pad_width_mm"])
    L = float(params["pad_length_mm"])
    h = float(params["pad_depth_mm"])
    c1_x = float(params["col1_x_mm"])
    c2_x = float(params["col2_x_mm"])
    c_w = float(params["col_width_mm"])
    c_l = float(params["col_length_mm"])
    cover = float(params["cover_mm"])
    d_bot = float(params["bot_bar_dia_mm"])
    s_bot = float(params["bot_spacing_mm"])
    d_top = float(params["top_bar_dia_mm"])
    s_top = float(params["top_spacing_mm"])
    fc = float(params["fc_mpa"])
    fy = float(params["fy_mpa"])
    q_allow = float(params["q_allow_kpa"])
    P1 = float(params["P1_kn"])
    P2 = float(params["P2_kn"])

    # 1. PlaneGCS DOF == 0 profile
    prof = solve_pad_footing_profile(L, B, h, t_b_mm=50.0, p_b_mm=50.0)

    # 2. Rebar distributions (Bottom & Top longitudinal + transverse)
    dist_bx = distribute_bars(B, cover, d_bot, s_bot)
    dist_tx = distribute_bars(B, cover, d_top, s_top)
    dist_tr = distribute_bars(L, cover, d_bot, s_bot)

    h90_bot = standard_hook_leg_90_mm(d_bot, is_link=False)
    h90_top = standard_hook_leg_90_mm(d_top, is_link=False)

    bbs_res = build_bbs_table(
        [
            {
                "bar_mark": "B1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_bot,
                "spacing_mm": dist_bx["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_bx["bar_count"],
                "shape_code": "21",
                "bend_dims_mm": {"A": L - 2.0 * cover, "B": h90_bot, "C": h90_bot},
            },
            {
                "bar_mark": "T1",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_top,
                "spacing_mm": dist_tx["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_tx["bar_count"],
                "shape_code": "21",
                "bend_dims_mm": {"A": L - 2.0 * cover, "B": h90_top, "C": h90_top},
            },
            {
                "bar_mark": "B2",
                "member_mark": mark,
                "grade_prefix": "T",
                "dia_mm": d_bot,
                "spacing_mm": dist_tr["actual_spacing_mm"],
                "num_members": 1,
                "bars_per_member": dist_tr["bar_count"],
                "shape_code": "21",
                "bend_dims_mm": {"A": B - 2.0 * cover, "B": h90_bot, "C": h90_bot},
            },
        ]
    )
    takeoff = compute_takeoff(prof["volume_m3"], prof["blinding_m3"], prof["formwork_m2"], bbs_res["total_steel_kg"])

    # 3. Eurocode 7 & Eurocode 2 checks
    A_m2 = (B * L) / 1e6
    q_net = (P1 + P2) / A_m2
    q_gross = q_net + (prof["volume_m3"] * 24.0) / A_m2
    d_eff = h - cover - d_bot
    P_max = max(P1, P2)
    V_ed_punch = 1.40 * P_max
    u_1 = 2.0 * (c_w + c_l) + 4.0 * math.pi * d_eff
    v_ed_punch = (V_ed_punch * 1000.0) / (u_1 * max(d_eff, 1.0))
    k_d = min(2.0, 1.0 + math.sqrt(200.0 / max(d_eff, 1.0)))
    rho_l = min(0.02, (dist_bx["bar_count"] * math.pi * d_bot ** 2 / 4.0) / (B * max(d_eff, 1.0)))
    v_rd_c = max(0.035 * (k_d ** 1.5) * math.sqrt(fc), (0.18 / 1.50) * k_d * ((100.0 * rho_l * fc) ** (1.0 / 3.0)))

    span_m = abs(c2_x - c1_x) / 1000.0
    w_ult = 1.40 * (P1 + P2) / (L / 1000.0)
    M_ed_hog = (w_ult * span_m ** 2) / 8.0
    A_s_top = dist_tx["bar_count"] * (math.pi * d_top ** 2 / 4.0)
    f_yd = fy / 1.15
    f_cd = 0.85 * fc / 1.50
    z_arm = min(0.95 * d_eff, d_eff - 0.5 * (A_s_top * f_yd) / (B * f_cd))
    M_rd = (A_s_top * f_yd * max(z_arm, 0.5 * d_eff)) / 1e6
    f_ctm = 0.30 * (fc ** (2.0 / 3.0))
    A_s_min = max(0.26 * (f_ctm / fy) * B * d_eff, 0.0013 * B * d_eff)

    V_ed_1w = 1.40 * P_max * 0.45
    V_rd_1w = (v_rd_c * B * d_eff) / 1000.0

    # 4. 2D Drafting
    draft = Drafting2D()
    draft.add_rectangle(0.0, 0.0, L, B, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(c1_x - c_w / 2.0, B / 2.0 - c_l / 2.0, c_w, c_l, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(c2_x - c_w / 2.0, B / 2.0 - c_l / 2.0, c_w, c_l, layer="CONCRETE_OUTLINE")
    for py in dist_bx["positions_mm"]:
        draft.add_line((cover, py), (L - cover, py), layer="REBAR_MAIN")
    for px in dist_tr["positions_mm"][:12]:
        draft.add_line((px, cover), (px, B - cover), layer="REBAR_SECONDARY")
    draft.add_linear_dim((0.0, -250.0), (0.0, 0.0), (L, 0.0), angle=0.0, text_height=60.0)
    draft.add_linear_dim((-250.0, 0.0), (0.0, 0.0), (0.0, B), angle=90.0, text_height=60.0)
    draft.add_text_note(f"{mark} COMBINED FOOTING PLAN (SI mm)", (0.0, B + 160.0), height=65.0)

    sy0 = -h - 900.0
    draft.add_rectangle(-50.0, sy0 - 50.0, L + 100.0, 50.0, layer="BLINDING")
    draft.add_rectangle(0.0, sy0, L, h, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(c1_x - c_w / 2.0, sy0 + h, c_w, 400.0, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(c2_x - c_w / 2.0, sy0 + h, c_w, 400.0, layer="CONCRETE_OUTLINE")
    draft.add_line((cover, sy0 + cover), (L - cover, sy0 + cover), layer="REBAR_MAIN")
    draft.add_line((cover, sy0 + h - cover), (L - cover, sy0 + h - cover), layer="REBAR_SECONDARY")
    draft.add_text_note("LONGITUDINAL SECTION A-A (mm)", (0.0, sy0 + h + 460.0), height=60.0)
    draft.draw_bbs_table((L + 500.0, B), bbs_res["rows"])
    dxf_path, png2d_path = draft.export_dxf_and_png(out / "combined_footing.dxf", out / "combined_footing_2d.png")

    # 5. 3D B-Rep Assembly
    builder = Solid3DBuilder()
    blind_brep = builder.create_box((-50.0, -50.0, -50.0), L + 100.0, B + 100.0, 50.0)
    pad_brep = builder.create_box((0.0, 0.0, 0.0), L, B, h)
    c1_brep = builder.create_box((c1_x - c_w / 2.0, B / 2.0 - c_l / 2.0, h), c_w, c_l, 450.0)
    c2_brep = builder.create_box((c2_x - c_w / 2.0, B / 2.0 - c_l / 2.0, h), c_w, c_l, 450.0)
    for b_item in (blind_brep, pad_brep, c1_brep, c2_brep):
        builder.assert_valid(b_item)

    prim_breps: dict[str, Any] = {
        f"/World/{mark}/Blinding": blind_brep,
        f"/World/{mark}/Concrete/CombinedPad": pad_brep,
        f"/World/{mark}/Concrete/ColStub1": c1_brep,
        f"/World/{mark}/Concrete/ColStub2": c2_brep,
    }
    render_parts: list[dict[str, Any]] = [
        {"brep": blind_brep, "color": "#475569", "opacity": 0.45, "show_edges": True},
        {"brep": pad_brep, "color": "#94a3b8", "opacity": 0.25, "show_edges": True},
        {"brep": c1_brep, "color": "#cbd5e1", "opacity": 0.25, "show_edges": True},
        {"brep": c2_brep, "color": "#cbd5e1", "opacity": 0.25, "show_edges": True},
    ]
    rebar_breps: list[Any] = []
    z_bot = cover + d_bot / 2.0
    for idx, py in enumerate(dist_bx["positions_mm"]):
        bar = builder.create_bar_3d((cover, py, z_bot), (L - cover, py, z_bot), d_bot / 2.0)
        rebar_breps.append(bar)
        prim_breps[f"/World/{mark}/RebarCage/B1_{idx:02d}"] = bar
        render_parts.append({"brep": bar, "color": "#f59e0b", "opacity": 1.0, "metallic": 0.6})

    z_top = h - cover - d_top / 2.0
    for idx, py in enumerate(dist_tx["positions_mm"]):
        bar = builder.create_bar_3d((cover, py, z_top), (L - cover, py, z_top), d_top / 2.0)
        rebar_breps.append(bar)
        prim_breps[f"/World/{mark}/RebarCage/T1_{idx:02d}"] = bar
        render_parts.append({"brep": bar, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.6})

    clash_res = builder.check_clearance_and_clashes([pad_brep], rebar_breps, cover_mm=cover)
    usd_path = builder.export_assembly_usd(prim_breps, out / "combined_footing.usd")

    render_paths: dict[str, Path] = {}
    if render_3d:
        render_paths = Renderer3D().render_assembly_views(render_parts, out / "renders", prefix="combined_footing", chord_height_tolerance=0.25)

    metrics = {
        "cover_earth_mm": cover,
        "q_net_kpa": round(q_net, 2),
        "q_gross_kpa": round(q_gross, 2),
        "v_u_punch_mpa": round(v_ed_punch, 3),
        "phi_v_c_punch_mpa": round(v_rd_c, 3),
        "V_u_1w_kn": round(V_ed_1w, 2),
        "phi_V_c_1w_kn": round(V_rd_1w, 2),
        "M_u_knm": round(M_ed_hog, 2),
        "phi_M_n_knm": round(M_rd, 2),
        "A_s_prov_mm2": round(A_s_top, 1),
        "A_s_min_mm2": round(A_s_min, 1),
        "rebar_to_rebar_overlap_vol": clash_res["rebar_to_rebar_overlap_vol"],
        "min_cover_brep": clash_res["min_cover_brep"],
        "cover_req_mm": cover,
    }
    compliance = evaluate_rules("rc_combined_footing", params, metrics)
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
