"""Structural Recipe: Steel Column Base Plate Assembly (steel_base_plate, EN 1993-1-8 / EN 1992-1-1)."""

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
from engine.rebar_detailing import compute_takeoff
from engine.renderer import Renderer3D
from engine.sketch_bridge import SketchBridge
from engine.solid_3d import Solid3DBuilder
from rules.validator import evaluate_rules


def build(params: dict[str, Any], out_dir: str | Path, render_3d: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mark = str(params.get("member_mark", "BP-01"))
    bp_w = float(params["plate_width_mm"])
    bp_l = float(params["plate_length_mm"])
    bp_t = float(params["plate_thick_mm"])
    col_h_sec = float(params["col_depth_mm"])
    col_b_sec = float(params["col_width_mm"])
    t_f = float(params["col_flange_thick_mm"])
    t_w = float(params["col_web_thick_mm"])
    col_ht = float(params["col_height_mm"])
    bolt_d = float(params["bolt_dia_mm"])
    edge_d = float(params["bolt_edge_dist_mm"])
    grout_t = float(params["grout_thick_mm"])
    ped_w = float(params["pedestal_width_mm"])
    ped_l = float(params["pedestal_length_mm"])
    fc = float(params["fc_mpa"])
    fy_p = float(params["fy_plate_mpa"])
    N_ed = float(params["axial_kn"])

    hole_d = bolt_d + 2.0

    # 1. PlaneGCS DOF == 0 baseplate + 4 anchor holes
    sketch = SketchBridge()
    sketch.add_rectangle("plate", -bp_w / 2.0, -bp_l / 2.0, bp_w, bp_l, fix_origin=True)
    hole_pts = [
        ("h_bl", -bp_w / 2.0 + edge_d, -bp_l / 2.0 + edge_d),
        ("h_br", bp_w / 2.0 - edge_d, -bp_l / 2.0 + edge_d),
        ("h_tr", bp_w / 2.0 - edge_d, bp_l / 2.0 - edge_d),
        ("h_tl", -bp_w / 2.0 + edge_d, bp_l / 2.0 - edge_d),
    ]
    for name, hx, hy in hole_pts:
        cpt = sketch.add_point(f"{name}_c", hx, hy, fixed=True)
        sketch.add_circle(name, cpt, hole_d / 2.0)
        sketch.constrain_circle_diameter(name, hole_d)
    solved = sketch.solve(require_zero_dof=True)

    # 2. EN 1993-1-8 §6.2.5 / EN 1992-1-1 §6.7 Bearing & Plate Thickness
    ped_h = 400.0
    f_cd = 0.85 * fc / 1.50
    f_jd = 0.67 * 2.0 * f_cd  # EN 1993-1-8 effective bearing strength with beta_j=2/3, k_j=2.0
    A_eff_req_mm2 = (N_ed * 1000.0) / max(f_jd, 1.0)
    c_proj = math.sqrt(max(0.0, (fy_p / 1.0) / (3.0 * f_jd))) * bp_t
    A_bp_eff = min(bp_w, col_b_sec + 2.0 * c_proj) * min(bp_l, col_h_sec + 2.0 * c_proj)
    sigma_jd = (N_ed * 1000.0) / max(bp_w * bp_l, 1.0)
    cant_c = max(20.0, (bp_w - col_b_sec) / 2.0, (bp_l - col_h_sec) / 2.0)
    t_req = cant_c * math.sqrt((3.0 * sigma_jd) / max(fy_p / 1.0, 1.0))

    steel_vol_mm3 = (
        bp_w * bp_l * bp_t
        + (2.0 * col_b_sec * t_f + (col_h_sec - 2.0 * t_f) * t_w) * col_ht
        + 4.0 * math.pi * (bolt_d / 2.0) ** 2 * (bp_t + grout_t + 300.0)
    )
    steel_mass_kg = round(steel_vol_mm3 * 7.85e-6, 2)
    ped_vol_m3 = round((ped_w * ped_l * ped_h) / 1e9, 4)
    formwork_m2 = round((2.0 * (ped_w + ped_l) * ped_h) / 1e6, 3)
    takeoff = compute_takeoff(ped_vol_m3, 0.0, formwork_m2, steel_mass_kg)

    # 3. 2D Plan + Elevation + Bolt Schedule
    draft = Drafting2D()
    draft.add_rectangle(-ped_w / 2.0, -ped_l / 2.0, ped_w, ped_l, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(-bp_w / 2.0, -bp_l / 2.0, bp_w, bp_l, layer="REBAR_MAIN")
    # UC/H-section footprint
    draft.add_rectangle(-col_b_sec / 2.0, col_h_sec / 2.0 - t_f, col_b_sec, t_f, layer="REBAR_LINKS")
    draft.add_rectangle(-col_b_sec / 2.0, -col_h_sec / 2.0, col_b_sec, t_f, layer="REBAR_LINKS")
    draft.add_rectangle(-t_w / 2.0, -col_h_sec / 2.0 + t_f, t_w, col_h_sec - 2.0 * t_f, layer="REBAR_LINKS")
    for _, hx, hy in hole_pts:
        draft.add_circle(hx, hy, hole_d / 2.0, layer="REBAR_DOWELS", with_centerlines=True)

    draft.add_linear_dim((0.0, -ped_l / 2.0 - 120.0), (-bp_w / 2.0, -bp_l / 2.0), (bp_w / 2.0, -bp_l / 2.0), angle=0.0, text_height=22.0)
    draft.add_linear_dim((-ped_w / 2.0 - 120.0, 0.0), (-bp_w / 2.0, -bp_l / 2.0), (-bp_w / 2.0, bp_l / 2.0), angle=90.0, text_height=22.0)
    draft.add_text_note(f"{mark} BASE PLATE PLAN (SI mm) | 4xM{int(bolt_d)}", (-ped_w / 2.0, ped_l / 2.0 + 70.0), height=25.0)

    # Elevation below plan
    ey0 = -ped_l / 2.0 - ped_h - 350.0
    draft.add_rectangle(-ped_w / 2.0, ey0, ped_w, ped_h, layer="CONCRETE_OUTLINE")
    draft.add_rectangle(-bp_w / 2.0, ey0 + ped_h, bp_w, grout_t, layer="BLINDING")
    draft.add_rectangle(-bp_w / 2.0, ey0 + ped_h + grout_t, bp_w, bp_t, layer="REBAR_MAIN")
    draft.add_rectangle(-col_b_sec / 2.0, ey0 + ped_h + grout_t + bp_t, col_b_sec, col_ht * 0.5, layer="REBAR_LINKS")
    draft.add_text_note(f"ELEVATION | t_p={bp_t:.0f} mm | Grout={grout_t:.0f} mm", (-ped_w / 2.0, ey0 + ped_h + grout_t + bp_t + col_ht * 0.5 + 50.0), height=22.0)
    dxf_path, png2d_path = draft.export_dxf_and_png(out / "steel_base_plate.dxf", out / "steel_base_plate_2d.png")

    # 4. 3D B-Rep Assembly
    builder = Solid3DBuilder()
    ped_brep = builder.create_box((-ped_w / 2.0, -ped_l / 2.0, -ped_h), ped_w, ped_l, ped_h)
    grout_brep = builder.create_box((-bp_w / 2.0, -bp_l / 2.0, 0.0), bp_w, bp_l, grout_t)
    plate_brep = builder.create_box((-bp_w / 2.0, -bp_l / 2.0, grout_t), bp_w, bp_l, bp_t)
    for _, hx, hy in hole_pts:
        hole = builder.create_cylinder((hx, hy, grout_t - 1.0), hole_d / 2.0, bp_t + 2.0)
        plate_brep = builder.boolean_difference(plate_brep, hole)

    z_col = grout_t + bp_t
    fl_bot = builder.create_box((-col_b_sec / 2.0, -col_h_sec / 2.0, z_col), col_b_sec, t_f, col_ht)
    fl_top = builder.create_box((-col_b_sec / 2.0, col_h_sec / 2.0 - t_f, z_col), col_b_sec, t_f, col_ht)
    web = builder.create_box((-t_w / 2.0, -col_h_sec / 2.0 + t_f, z_col), t_w, col_h_sec - 2.0 * t_f, col_ht)

    for b_item in (ped_brep, grout_brep, plate_brep, fl_bot, fl_top, web):
        builder.assert_valid(b_item)

    prim_breps: dict[str, Any] = {
        f"/World/{mark}/Concrete/Pedestal": ped_brep,
        f"/World/{mark}/Blinding/GroutPad": grout_brep,
        f"/World/{mark}/Steel/BasePlate": plate_brep,
        f"/World/{mark}/Steel/ColumnFlange1": fl_bot,
        f"/World/{mark}/Steel/ColumnFlange2": fl_top,
        f"/World/{mark}/Steel/ColumnWeb": web,
    }
    render_parts: list[dict[str, Any]] = [
        {"brep": ped_brep, "color": "#94a3b8", "opacity": 0.25, "show_edges": True},
        {"brep": grout_brep, "color": "#64748b", "opacity": 0.55, "show_edges": True},
        {"brep": plate_brep, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.8},
        {"brep": fl_bot, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.8},
        {"brep": fl_top, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.8},
        {"brep": web, "color": "#38bdf8", "opacity": 1.0, "metallic": 0.8},
    ]
    for idx, (_, hx, hy) in enumerate(hole_pts):
        bolt = builder.create_cylinder((hx, hy, -250.0), bolt_d / 2.0, 250.0 + grout_t + bp_t + 60.0)
        builder.assert_valid(bolt)
        prim_breps[f"/World/{mark}/Steel/AnchorBolt_{idx:02d}"] = bolt
        render_parts.append({"brep": bolt, "color": "#f59e0b", "opacity": 1.0, "metallic": 0.8})

    usd_path = builder.export_assembly_usd(prim_breps, out / "steel_base_plate.usd")
    render_paths: dict[str, Path] = {}
    if render_3d:
        render_paths = Renderer3D().render_assembly_views(render_parts, out / "renders", prefix="steel_base_plate", chord_height_tolerance=0.25)

    bolt_schedule = [
        {
            "bar_mark": f"M{int(bolt_d)}",
            "member_mark": mark,
            "bar_type_grade": f"8.8-M{int(bolt_d)}",
            "shape_code": "11",
            "dia_mm": int(bolt_d),
            "spacing_mm": None,
            "total_qty": 4,
            "cut_length_mm": int(round((250.0 + grout_t + bp_t + 60.0) / 5.0) * 5),
            "total_mass_kg": round(4.0 * math.pi * (bolt_d / 2.0) ** 2 * 340.0 * 7.85e-6, 2),
        }
    ]

    metrics = {
        "plate_thick_mm": bp_t,
        "t_req_mm": round(t_req, 2),
        "sigma_jd_mpa": round(sigma_jd, 2),
        "f_jd_mpa": round(f_jd, 2),
        "A_eff_req_mm2": round(A_eff_req_mm2, 1),
        "A_bp_eff_mm2": round(A_bp_eff, 1),
    }
    compliance = evaluate_rules("steel_base_plate", params, metrics)
    summary = {
        "member_mark": mark,
        "sketch_status": solved["status"],
        "sketch_dof": solved["dof"],
        "takeoff": takeoff,
        "bar_bending_schedule": bolt_schedule,
        "total_steel_mass_kg": steel_mass_kg,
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
