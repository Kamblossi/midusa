"""Bounded self-repair loop with WorkspaceManager checkpoints and provenance logging."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any

from engine.code_registry import get_kenya_code_status
from engine.workspace import WorkspaceManager
from rules.validator import load_rules

REPO_ROOT = Path(__file__).resolve().parent.parent
RECIPES_DIR = REPO_ROOT / "recipes"

BAR_DIAS = [10, 12, 16, 20, 25, 32]


def _next_bar_dia(current: float) -> int:
    c = int(round(float(current)))
    for d in BAR_DIAS:
        if d > c:
            return d
    return c


def _ceil_step(val: float, step: float = 50.0) -> float:
    return float(math.ceil(val / step) * step)


def _rule_code_ref_map() -> dict[str, str]:
    try:
        return {
            r["rule_id"]: r.get("code_ref", "Kenya National Building Code 2024 Part VI")
            for r in load_rules()
        }
    except Exception:
        return {}


def _propose_repairs(
    recipe_name: str,
    params: dict[str, Any],
    compliance: dict[str, Any],
    metrics: dict[str, Any],
    strict_warnings: bool,
) -> tuple[dict[str, Any], list[str], list[dict[str, str]]]:
    """Compute analytical Kenyan Eurocode parameter edits with structured engineering reasoning."""
    findings = list(compliance.get("errors", []))
    if strict_warnings:
        findings.extend(compliance.get("warnings", []))

    code_refs = _rule_code_ref_map()
    updates: dict[str, Any] = {}
    applied: list[str] = []
    explanations: list[dict[str, str]] = []

    def _record(
        rid: str,
        param_changed: str,
        before_val: str,
        after_val: str,
        observed_vs_limit: str,
        reasoning: str,
    ) -> None:
        cref = code_refs.get(rid, "Kenya National Building Code 2024 (LN 47 Part VI)")
        explanations.append(
            {
                "rule_id": rid,
                "code_reference": f"{cref} / Kenya National Building Code 2024 Part VI",
                "param_changed": param_changed,
                "before_value": before_val,
                "after_value": after_val,
                "observed_vs_limit": observed_vs_limit,
                "reasoning": reasoning,
            }
        )

    for f in findings:
        rid = f["rule_id"]
        detail = str(f.get("detail", ""))

        if rid == "R-COV-01":
            if recipe_name == "rc_pad_footing":
                key = "pad_cover_mm"
            elif recipe_name in {"rc_strip_footing", "rc_combined_footing"}:
                key = "cover_mm"
            else:
                key = "cover_earth_mm"
            old_v = float(params.get(key, 0.0))
            if old_v < 75.0:
                updates[key] = 75.0
                applied.append(f"{rid}: {key}=75.0")
                _record(
                    rid,
                    key,
                    f"{old_v:.0f} mm",
                    "75 mm",
                    detail or f"{key} = {old_v:.0f} mm < 75 mm",
                    "Concrete cast against earth/blinding requires minimum nominal cover c_nom = 75 mm for durability and bond.",
                )
        elif rid == "R-COV-02":
            key = "cover_exposed_mm" if recipe_name == "retaining_wall" else "cover_mm"
            old_v = float(params.get(key, 0.0))
            if old_v < 40.0:
                updates[key] = 40.0
                applied.append(f"{rid}: {key}=40.0")
                _record(
                    rid,
                    key,
                    f"{old_v:.0f} mm",
                    "40 mm",
                    detail or f"{key} = {old_v:.0f} mm < 40 mm",
                    "Exposed XC3/XC4 concrete members require minimum nominal cover c_nom = 40 mm.",
                )
        elif rid == "R-COV-03":
            ct = float(params.get("cover_top_mm", 25.0))
            cb = float(params.get("cover_bot_mm", 25.0))
            updates["cover_top_mm"] = max(25.0, ct)
            updates["cover_bot_mm"] = max(25.0, cb)
            applied.append(f"{rid}: cover_top/bot >= 25.0")
            _record(
                rid,
                "cover_top_mm, cover_bot_mm",
                f"{ct:.0f} mm / {cb:.0f} mm",
                f"{updates['cover_top_mm']:.0f} mm / {updates['cover_bot_mm']:.0f} mm",
                detail or "slab cover < 20 mm",
                "Interior XC1 slab reinforcement requires minimum 25 mm nominal cover to top and bottom bars.",
            )
        elif rid == "R-SPC-01":
            old_w = float(params.get("width_mm", 250.0))
            s_clr = float(metrics.get("s_clear_mm", 20.0))
            s_req = float(metrics.get("s_clear_min_mm", 25.0))
            deficit = max(50.0, _ceil_step(s_req - s_clr + 20.0, 50.0))
            new_w = old_w + deficit
            updates["width_mm"] = new_w
            applied.append(f"{rid}: width_mm={new_w}")
            _record(
                rid,
                "width_mm",
                f"{old_w:.0f} mm",
                f"{new_w:.0f} mm",
                f"s_clear = {s_clr:.1f} mm < {s_req:.1f} mm",
                f"Clear bar spacing {s_clr:.1f} mm violates aggregate/bar clearance {s_req:.1f} mm; widened member by {deficit:.0f} mm.",
            )
        elif rid == "R-SPC-02" and recipe_name == "rc_pad_footing":
            h = float(updates.get("pad_depth_mm", params.get("pad_depth_mm", 400.0)))
            old_s = float(params.get("mat_spacing_mm", 150.0))
            new_s = float(int(min(3.0 * h, 450.0) // 25) * 25)
            updates["mat_spacing_mm"] = new_s
            applied.append(f"{rid}: mat_spacing_mm={new_s}")
            _record(
                rid,
                "mat_spacing_mm",
                f"{old_s:.0f} mm",
                f"{new_s:.0f} mm",
                detail or f"s_actual > min(3h, 450) = {min(3*h, 450):.0f} mm",
                f"Reduced mat spacing to {new_s:.0f} mm to satisfy s <= min(3h, 450 mm).",
            )
        elif rid == "R-SPC-03" and recipe_name == "rc_slab":
            h = float(params.get("thickness_mm", 150.0))
            old_b1 = float(params.get("b1_spacing_mm", 175.0))
            old_b2 = float(params.get("b2_spacing_mm", 200.0))
            new_b1 = min(old_b1, float(int(min(2.0 * h, 300.0) // 25) * 25))
            new_b2 = min(old_b2, float(int(min(3.0 * h, 450.0) // 25) * 25))
            updates["b1_spacing_mm"] = new_b1
            updates["b2_spacing_mm"] = new_b2
            applied.append(f"{rid}: b1/b2 spacing={new_b1}/{new_b2}")
            _record(
                rid,
                "b1_spacing_mm, b2_spacing_mm",
                f"{old_b1:.0f} / {old_b2:.0f} mm",
                f"{new_b1:.0f} / {new_b2:.0f} mm",
                detail or "slab spacing exceeds Eurocode 2 ceiling",
                f"Clamped main/distribution bar spacings within min(2h, 300 mm) and min(3h, 450 mm).",
            )
        elif rid == "R-STR-04" and recipe_name == "rc_column":
            cur_dia = int(params.get("vert_bar_dia_mm", 16))
            cur_cnt = int(params.get("vert_bar_count", 4))
            nxt = _next_bar_dia(cur_dia)
            if nxt > cur_dia:
                updates["vert_bar_dia_mm"] = nxt
                applied.append(f"{rid}: vert_bar_dia_mm {cur_dia}->{nxt}")
                _record(
                    rid,
                    "vert_bar_dia_mm",
                    f"T{cur_dia}",
                    f"T{nxt}",
                    f"rho_g = {metrics.get('rho_g', 0.0):.4f} not in [0.01, 0.04]",
                    f"Upgraded vertical bars from T{cur_dia} to T{nxt} to bring column longitudinal steel ratio within [0.01, 0.04].",
                )
            else:
                new_cnt = max(8, cur_cnt)
                updates["vert_bar_count"] = new_cnt
                applied.append(f"{rid}: vert_bar_count={new_cnt}")
                _record(
                    rid,
                    "vert_bar_count",
                    f"{cur_cnt} bars",
                    f"{new_cnt} bars",
                    f"rho_g = {metrics.get('rho_g', 0.0):.4f} not in [0.01, 0.04]",
                    f"Increased vertical bar count to {new_cnt} to satisfy minimum column reinforcement ratio.",
                )
        elif rid == "R-SPC-04" and recipe_name == "rc_column":
            old_cnt = int(params.get("vert_bar_count", 4))
            updates["vert_bar_count"] = max(8, old_cnt)
            updates["has_crossties"] = True
            applied.append(f"{rid}: vert_bar_count={updates['vert_bar_count']}, has_crossties=True")
            _record(
                rid,
                "vert_bar_count, has_crossties",
                f"{old_cnt} bars, crossties={bool(params.get('has_crossties', False))}",
                f"{updates['vert_bar_count']} bars, crossties=True",
                f"s_clr_face = {metrics.get('s_clr_face_mm', 0.0):.1f} mm > 150.0 mm",
                "Face clear bar spacing exceeds 150 mm lateral-restraint limit; added intermediate face bars (8 total) with crossties.",
            )
        elif rid in {"R-SPC-07", "R-SPC-08"} and recipe_name == "rc_column":
            old_sc = float(params.get("tie_conf_spacing_mm", 150.0))
            old_sm = float(params.get("tie_mid_spacing_mm", 200.0))
            s_conf_lim = float(metrics.get("s_conf_max_mm", 125.0))
            s_mid_lim = float(metrics.get("s_mid_max_mm", 200.0))
            new_sc = min(old_sc, s_conf_lim, 125.0)
            new_sm = min(old_sm, s_mid_lim, 200.0)
            h_col = float(params.get("depth_mm", 400.0))
            h_clr = float(params.get("clear_height_mm", 3200.0))
            new_lo = max(h_col, h_clr / 6.0, 450.0)
            updates["tie_conf_spacing_mm"] = new_sc
            updates["tie_mid_spacing_mm"] = new_sm
            updates["confinement_len_mm"] = new_lo
            applied.append(f"{rid}: tightened tie spacing and confinement_len_mm")
            _record(
                rid,
                "tie_conf_spacing_mm, tie_mid_spacing_mm, confinement_len_mm",
                f"{old_sc:.0f} / {old_sm:.0f} mm",
                f"{new_sc:.0f} / {new_sm:.0f} mm (l_o={new_lo:.0f} mm)",
                detail or "tie spacing exceeds Eurocode 2 column confinement limit",
                "Tightened confinement/mid-height tie spacing and set confinement zone l_o >= max(h, H_clr/6, 450 mm).",
            )
        elif rid == "R-DEV-03" and recipe_name == "rc_column":
            old_lap = float(params.get("lap_projection_mm", 0.0))
            l_sc = float(metrics.get("l_sc_mm", 720.0))
            new_lap = _ceil_step(l_sc, 5.0)
            updates["lap_projection_mm"] = new_lap
            applied.append(f"{rid}: lap_projection_mm={new_lap}")
            _record(
                rid,
                "lap_projection_mm",
                f"{old_lap:.0f} mm",
                f"{new_lap:.0f} mm",
                f"lap_projection = {old_lap:.0f} mm < l_0 = {l_sc:.1f} mm",
                f"Extended starter lap projection to {new_lap:.0f} mm (rounded up to 5 mm) to satisfy compression lap length l_0 = {l_sc:.1f} mm.",
            )
        elif rid == "R-DEV-03" and recipe_name == "rc_pad_footing":
            old_h = float(updates.get("pad_depth_mm", params.get("pad_depth_mm", 400.0)))
            emb = float(metrics.get("dowel_pad_emb_mm", 0.0))
            l_dc = float(metrics.get("l_dc_pad_mm", 441.6))
            deficit = max(25.0, l_dc - emb)
            new_h = _ceil_step(old_h + deficit, 25.0)
            updates["pad_depth_mm"] = new_h
            applied.append(f"{rid}: pad_depth_mm={new_h}")
            _record(
                rid,
                "pad_depth_mm",
                f"{old_h:.0f} mm",
                f"{new_h:.0f} mm",
                f"pad_emb = {emb:.1f} mm < l_bd_comp = {l_dc:.1f} mm",
                f"Dowel compression embedment ({emb:.1f} mm) is {l_dc - emb:.1f} mm short of required {l_dc:.1f} mm; increased pad_depth_mm by {_ceil_step(deficit, 25.0):.0f} mm to {new_h:.0f} mm.",
            )
        elif rid == "R-DEV-01" and recipe_name == "rc_pad_footing":
            old_b = float(updates.get("pad_width_mm", params.get("pad_width_mm", 1400.0)))
            old_l = float(updates.get("pad_length_mm", params.get("pad_length_mm", 1400.0)))
            avail = float(metrics.get("l_d_avail_mm", 500.0))
            req = float(metrics.get("l_dh_req_mm", metrics.get("l_d_req_mm", 700.0)))
            add_each_side = _ceil_step(max(50.0, (req - avail) * 2.0), 50.0)
            new_b = max(old_b + add_each_side, float(updates.get("pad_width_mm", 0.0)))
            new_l = max(old_l + add_each_side, float(updates.get("pad_length_mm", 0.0)))
            updates["pad_width_mm"] = new_b
            updates["pad_length_mm"] = new_l
            applied.append(f"{rid}: pad_width/length={new_b}/{new_l}")
            _record(
                rid,
                "pad_width_mm, pad_length_mm",
                f"{old_b:.0f} x {old_l:.0f} mm",
                f"{new_b:.0f} x {new_l:.0f} mm",
                f"l_bd_avail = {avail:.1f} mm < l_bd_req = {req:.1f} mm",
                f"Insufficient straight/hooked bar anchorage ({avail:.1f} < {req:.1f} mm); widened footing plan to {new_b:.0f} x {new_l:.0f} mm.",
            )
        elif rid == "R-DEV-02" and recipe_name == "rc_beam":
            req = float(metrics.get("l_dh_req_mm", 360.0))
            cov = float(params.get("cover_mm", 40.0))
            old_sl = float(params.get("support_width_left_mm", 300.0))
            old_sr = float(params.get("support_width_right_mm", 300.0))
            new_sup = _ceil_step(req + cov, 50.0)
            updates["support_width_left_mm"] = max(new_sup, old_sl)
            updates["support_width_right_mm"] = max(new_sup, old_sr)
            applied.append(f"{rid}: support_width_mm={new_sup}")
            _record(
                rid,
                "support_width_left_mm, support_width_right_mm",
                f"{old_sl:.0f} / {old_sr:.0f} mm",
                f"{updates['support_width_left_mm']:.0f} / {updates['support_width_right_mm']:.0f} mm",
                f"l_bd_avail = {metrics.get('l_dh_avail_mm', 0.0):.1f} mm < l_bd_req = {req:.1f} mm",
                f"Widened support bearing width to ceil(l_bd + c_nom) = {new_sup:.0f} mm to accommodate end anchorage.",
            )
        elif rid == "R-BRG-01" and recipe_name == "rc_pad_footing":
            old_b = float(params.get("pad_width_mm", 1400.0))
            old_l = float(params.get("pad_length_mm", 1400.0))
            q_gross = float(metrics.get("q_gross_kpa", 200.0))
            q_allow = float(params.get("q_allow_kpa", 150.0))
            area_old_m2 = (old_b * old_l) / 1e6
            total_load_kn = q_gross * area_old_m2
            area_req_m2 = (total_load_kn / max(q_allow, 1.0)) * 1.04  # 4% margin for added pad self-weight
            ratio_lb = old_l / max(old_b, 1.0)
            b_req = _ceil_step(math.sqrt(area_req_m2 / ratio_lb) * 1000.0, 50.0)
            l_req = _ceil_step(b_req * ratio_lb, 50.0)
            new_b = max(b_req, old_b + 100.0)
            new_l = max(l_req, old_l + 100.0)
            updates["pad_width_mm"] = max(new_b, float(updates.get("pad_width_mm", 0.0)))
            updates["pad_length_mm"] = max(new_l, float(updates.get("pad_length_mm", 0.0)))
            applied.append(f"{rid}: pad_width/length={updates['pad_width_mm']}x{updates['pad_length_mm']}")
            _record(
                rid,
                "pad_width_mm, pad_length_mm",
                f"{old_b:.0f} x {old_l:.0f} mm",
                f"{updates['pad_width_mm']:.0f} x {updates['pad_length_mm']:.0f} mm",
                f"q_gross = {q_gross:.2f} kPa > q_allow = {q_allow:.2f} kPa",
                f"Gross bearing pressure ({q_gross:.2f} kPa) exceeds allowable {q_allow:.2f} kPa under {total_load_kn:.1f} kN total load; required area A_req = {area_req_m2:.2f} m2 -> sized pad to {updates['pad_width_mm']:.0f} x {updates['pad_length_mm']:.0f} mm.",
            )
        elif rid == "R-BRG-01" and recipe_name == "rc_strip_footing":
            old_b = float(params.get("footing_width_mm", 800.0))
            q_gross = float(metrics.get("q_gross_kpa", 200.0))
            q_allow = float(params.get("q_allow_kpa", 150.0))
            new_b = max(old_b + 100.0, _ceil_step(old_b * (q_gross / max(q_allow, 1.0)) * 1.05, 50.0))
            updates["footing_width_mm"] = new_b
            applied.append(f"{rid}: footing_width_mm={new_b}")
            _record(
                rid,
                "footing_width_mm",
                f"{old_b:.0f} mm",
                f"{new_b:.0f} mm",
                f"q_gross = {q_gross:.2f} kPa > q_allow = {q_allow:.2f} kPa",
                f"Strip footing bearing pressure ({q_gross:.2f} kPa) exceeds allowable {q_allow:.2f} kPa; widened footing_width_mm to {new_b:.0f} mm.",
            )
        elif rid == "R-BRG-01" and recipe_name == "rc_combined_footing":
            old_b = float(params.get("pad_width_mm", 1400.0))
            q_gross = float(metrics.get("q_gross_kpa", 200.0))
            q_allow = float(params.get("q_allow_kpa", 180.0))
            new_b = max(old_b + 100.0, _ceil_step(old_b * (q_gross / max(q_allow, 1.0)) * 1.05, 50.0))
            updates["pad_width_mm"] = new_b
            applied.append(f"{rid}: pad_width_mm={new_b}")
            _record(
                rid,
                "pad_width_mm",
                f"{old_b:.0f} mm",
                f"{new_b:.0f} mm",
                f"q_gross = {q_gross:.2f} kPa > q_allow = {q_allow:.2f} kPa",
                f"Combined footing bearing pressure ({q_gross:.2f} kPa) exceeds allowable {q_allow:.2f} kPa; widened pad_width_mm to {new_b:.0f} mm.",
            )
        elif rid in {"R-STR-01", "R-STR-02"} and recipe_name in {"rc_pad_footing", "rc_combined_footing"}:
            old_h = float(updates.get("pad_depth_mm", params.get("pad_depth_mm", 400.0)))
            if rid == "R-STR-01":
                dem = float(metrics.get("v_u_punch_mpa", 1.0))
                cap = max(float(metrics.get("phi_v_c_punch_mpa", 1.0)), 0.05)
                obs = f"v_Ed = {dem:.3f} MPa > v_Rd,c = {cap:.3f} MPa"
            else:
                dem = float(metrics.get("V_u_1w_kn", 100.0))
                cap = max(float(metrics.get("phi_V_c_1w_kn", 100.0)), 1.0)
                obs = f"V_Ed = {dem:.2f} kN > V_Rd,c = {cap:.2f} kN"
            scale = max(1.1, dem / cap)
            inc = max(50.0, _ceil_step(old_h * (scale - 1.0), 25.0))
            new_h = max(old_h + inc, float(updates.get("pad_depth_mm", 0.0)))
            updates["pad_depth_mm"] = new_h
            applied.append(f"{rid}: pad_depth_mm={new_h}")
            _record(
                rid,
                "pad_depth_mm",
                f"{old_h:.0f} mm",
                f"{new_h:.0f} mm",
                obs,
                f"Shear demand exceeds concrete shear resistance ({obs}); increased pad_depth_mm to {new_h:.0f} mm to raise effective depth d.",
            )
        elif rid == "R-STR-03":
            if recipe_name == "rc_pad_footing":
                old_dia = int(params.get("mat_bar_dia_mm", 16))
                nxt = _next_bar_dia(old_dia)
                updates["mat_bar_dia_mm"] = nxt
                applied.append(f"{rid}: mat_bar_dia_mm {old_dia}->{nxt}")
                _record(rid, "mat_bar_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded pad mat bars from T{old_dia} to T{nxt} to satisfy M_Ed <= M_Rd and A_s,min.")
            elif recipe_name == "rc_beam":
                old_dia = int(params.get("bot_bar_dia_mm", 16))
                nxt = _next_bar_dia(old_dia)
                updates["bot_bar_dia_mm"] = nxt
                applied.append(f"{rid}: bot_bar_dia_mm {old_dia}->{nxt}")
                _record(rid, "bot_bar_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded beam bottom bars from T{old_dia} to T{nxt} to satisfy flexural capacity and A_s,min.")
            elif recipe_name == "retaining_wall":
                old_dia = int(params.get("s1_dia_mm", 16))
                nxt = _next_bar_dia(old_dia)
                updates["s1_dia_mm"] = nxt
                applied.append(f"{rid}: s1_dia_mm {old_dia}->{nxt}")
                _record(rid, "s1_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded stem main reinforcement from T{old_dia} to T{nxt} to satisfy flexural demand.")
            elif recipe_name == "rc_strip_footing":
                old_dia = int(params.get("trans_bar_dia_mm", 12))
                nxt = _next_bar_dia(old_dia)
                updates["trans_bar_dia_mm"] = nxt
                applied.append(f"{rid}: trans_bar_dia_mm {old_dia}->{nxt}")
                _record(rid, "trans_bar_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded strip footing transverse bars from T{old_dia} to T{nxt} to satisfy bending capacity and A_s,min.")
            elif recipe_name == "rc_combined_footing":
                old_dia = int(params.get("top_bar_dia_mm", 16))
                nxt = _next_bar_dia(old_dia)
                updates["top_bar_dia_mm"] = nxt
                applied.append(f"{rid}: top_bar_dia_mm {old_dia}->{nxt}")
                _record(rid, "top_bar_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded combined footing top hogging bars from T{old_dia} to T{nxt} to satisfy M_Ed <= M_Rd.")
            elif recipe_name == "rc_staircase":
                old_dia = int(params.get("main_bar_dia_mm", 10))
                nxt = _next_bar_dia(old_dia)
                updates["main_bar_dia_mm"] = nxt
                applied.append(f"{rid}: main_bar_dia_mm {old_dia}->{nxt}")
                _record(rid, "main_bar_dia_mm", f"T{old_dia}", f"T{nxt}", detail, f"Upgraded staircase main waist bars from T{old_dia} to T{nxt} to satisfy flexural resistance.")
        elif rid == "R-STR-06" and recipe_name == "rc_staircase":
            old_w = float(params.get("waist_thick_mm", 120.0))
            w_min = float(metrics.get("waist_min_mm", 160.0))
            new_w = max(old_w + 25.0, _ceil_step(w_min, 25.0))
            updates["waist_thick_mm"] = new_w
            applied.append(f"{rid}: waist_thick_mm={new_w}")
            _record(
                rid,
                "waist_thick_mm",
                f"{old_w:.0f} mm",
                f"{new_w:.0f} mm",
                f"waist_thick = {old_w:.0f} mm < L_eff/28 = {w_min:.1f} mm",
                f"Staircase waist thickness below span-to-depth limit ({w_min:.1f} mm); increased waist_thick_mm to {new_w:.0f} mm.",
            )
        elif rid == "R-STL-01" and recipe_name == "steel_base_plate":
            old_t = float(params.get("plate_thick_mm", 12.0))
            t_req = float(metrics.get("t_req_mm", 20.0))
            new_t = max(old_t + 2.0, _ceil_step(t_req + 1.0, 2.0))
            updates["plate_thick_mm"] = new_t
            applied.append(f"{rid}: plate_thick_mm={new_t}")
            _record(
                rid,
                "plate_thick_mm",
                f"{old_t:.0f} mm",
                f"{new_t:.0f} mm",
                f"t_p = {old_t:.1f} mm < t_req = {t_req:.2f} mm",
                f"Base plate thickness insufficient for cantilever bending under bearing pressure; increased plate_thick_mm to {new_t:.0f} mm per EN 1993-1-8 §6.2.5.",
            )
        elif rid == "R-STL-02" and recipe_name == "steel_base_plate":
            old_w = float(params.get("plate_width_mm", 340.0))
            old_l = float(params.get("plate_length_mm", 340.0))
            sig = float(metrics.get("sigma_jd_mpa", 10.0))
            fjd = max(float(metrics.get("f_jd_mpa", 10.0)), 1.0)
            scale = math.sqrt((sig / fjd) * 1.05)
            new_w = max(old_w + 40.0, _ceil_step(old_w * scale, 20.0))
            new_l = max(old_l + 40.0, _ceil_step(old_l * scale, 20.0))
            updates["plate_width_mm"] = new_w
            updates["plate_length_mm"] = new_l
            updates["pedestal_width_mm"] = max(float(params.get("pedestal_width_mm", 480.0)), new_w + 120.0)
            updates["pedestal_length_mm"] = max(float(params.get("pedestal_length_mm", 480.0)), new_l + 120.0)
            applied.append(f"{rid}: plate={new_w}x{new_l} mm")
            _record(
                rid,
                "plate_width_mm, plate_length_mm, pedestal_width_mm, pedestal_length_mm",
                f"{old_w:.0f} x {old_l:.0f} mm",
                f"{new_w:.0f} x {new_l:.0f} mm",
                f"sigma_jd = {sig:.2f} MPa > f_jd = {fjd:.2f} MPa",
                f"Grout/pedestal bearing stress ({sig:.2f} MPa) exceeds design bearing strength f_jd ({fjd:.2f} MPa); enlarged base plate and pedestal.",
            )
        elif rid == "R-STR-05" and recipe_name == "rc_slab":
            old_spc = float(params.get("b1_spacing_mm", 200.0))
            new_spc = max(100.0, old_spc - 25.0)
            updates["b1_spacing_mm"] = new_spc
            applied.append(f"{rid}: b1_spacing_mm={new_spc}")
            _record(rid, "b1_spacing_mm", f"{old_spc:.0f} mm", f"{new_spc:.0f} mm", detail, f"Tightened slab main bar spacing to {new_spc:.0f} mm to satisfy minimum steel A_s,min.")
        elif rid == "R-GEO-02" and recipe_name == "retaining_wall":
            cur_dk = float(params.get("shear_key_depth_mm", 0.0))
            old_heel = float(params.get("heel_width_mm", 950.0))
            updates["shear_key_width_mm"] = max(300.0, float(params.get("shear_key_width_mm", 0.0)))
            updates["shear_key_depth_mm"] = max(300.0, cur_dk + 100.0)
            updates["heel_width_mm"] = old_heel + 200.0
            updates["mu_base_friction"] = max(
                float(params.get("mu_base_friction", 0.45)),
                math.tan(math.radians(float(params.get("phi_deg", 30.0)))),
            )
            applied.append(f"{rid}: added/deepened shear key & widened heel")
            _record(
                rid,
                "shear_key_depth_mm, heel_width_mm",
                f"key={cur_dk:.0f} mm, heel={old_heel:.0f} mm",
                f"key={updates['shear_key_depth_mm']:.0f} mm, heel={updates['heel_width_mm']:.0f} mm",
                detail or "FoS_SL < 1.50",
                "Sliding safety factor below 1.50; added/deepened base shear key for passive resistance and widened heel to increase stabilizing soil weight.",
            )
        elif rid == "R-GEO-01" and recipe_name == "retaining_wall":
            old_heel = float(updates.get("heel_width_mm", params.get("heel_width_mm", 950.0)))
            updates["heel_width_mm"] = old_heel + 200.0
            applied.append(f"{rid}: heel_width_mm={updates['heel_width_mm']}")
            _record(rid, "heel_width_mm", f"{old_heel:.0f} mm", f"{updates['heel_width_mm']:.0f} mm", detail, "Widened heel by 200 mm to increase restoring moment and bring resultant within middle third (e <= B/6).")
        elif rid == "R-GEO-03" and recipe_name == "retaining_wall":
            old_toe = float(params.get("toe_width_mm", 400.0))
            old_heel = float(updates.get("heel_width_mm", params.get("heel_width_mm", 950.0)))
            updates["toe_width_mm"] = old_toe + 100.0
            updates["heel_width_mm"] = old_heel + 100.0
            applied.append(f"{rid}: widened toe and heel +100 mm")
            _record(rid, "toe_width_mm, heel_width_mm", f"{old_toe:.0f} / {old_heel:.0f} mm", f"{updates['toe_width_mm']:.0f} / {updates['heel_width_mm']:.0f} mm", detail, "Widened toe and heel by 100 mm each to reduce peak base pressure below q_allow and eliminate base tension.")

    return updates, applied, explanations


def _make_workspace_build_script(recipe_name: str) -> str:
    return f'''"""Auto-generated Midusa repair-loop build script for {recipe_name}."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(r"{REPO_ROOT}")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recipes.{recipe_name}.build import build


def main() -> None:
    ws = Path(__file__).resolve().parent
    params = json.loads((ws / "params.json").read_text(encoding="utf-8"))
    build(params, ws, render_3d=False)


if __name__ == "__main__":
    main()
'''


def run_bounded_repair(
    recipe_name: str,
    initial_params: dict[str, Any],
    workspace_root: str | Path | None = None,
    max_retries: int = 3,
    strict_warnings: bool = False,
    sketch_ir: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run bounded self-repair loop over a recipe with WorkspaceManager checkpoints and provenance."""
    retries = max(1, min(5, int(max_retries)))
    if not (RECIPES_DIR / recipe_name / "build.py").is_file():
        raise ValueError(f"Unknown recipe: {recipe_name}")

    if workspace_root is None:
        ws_path = Path(tempfile.mkdtemp(prefix=f"midusa_repair_{recipe_name}_"))
    else:
        ws_path = Path(workspace_root)

    wm = WorkspaceManager(ws_path)
    current_params = dict(initial_params)
    wm.init_workspace(current_params, _make_workspace_build_script(recipe_name))

    history: list[dict[str, Any]] = []
    best_checkpoint = 1
    best_score: tuple[int, int] | None = None
    final_status = "FAIL"
    last_outputs: dict[str, Any] = {}

    for attempt_idx in range(retries + 1):
        res = wm.run_build()
        ver = int(res["version"])
        summary = json.loads((wm.root / "summary.json").read_text(encoding="utf-8"))
        compliance = summary.get("compliance", {"status": "PASS", "errors": [], "warnings": []})
        metrics = summary.get("metrics", {})
        last_outputs = summary.get("outputs", {})

        n_err = len(compliance.get("errors", []))
        n_warn = len(compliance.get("warnings", []))
        score = (n_err, n_warn if strict_warnings else 0)
        if best_score is None or score < best_score:
            best_score = score
            best_checkpoint = ver

        is_passing = (compliance.get("status") == "PASS") and (not strict_warnings or n_warn == 0)
        history.append(
            {
                "attempt": attempt_idx,
                "checkpoint": ver,
                "params": dict(current_params),
                "status": compliance.get("status", "PASS"),
                "errors": compliance.get("errors", []),
                "warnings": compliance.get("warnings", []),
                "applied_repairs": [],
                "correction_explanations": [],
            }
        )

        if is_passing:
            final_status = "PASS"
            break

        if attempt_idx >= retries:
            final_status = "FAIL"
            break

        updates, applied, explanations = _propose_repairs(
            recipe_name, current_params, compliance, metrics, strict_warnings
        )
        if not updates:
            final_status = "FAIL"
            break

        history[-1]["applied_repairs"] = applied
        history[-1]["correction_explanations"] = explanations
        current_params = wm.update_params(updates)

    restored_checkpoint = history[-1]["checkpoint"]
    if final_status != "PASS":
        wm.restore_checkpoint(best_checkpoint)
        restored_checkpoint = best_checkpoint

    provenance = {
        "recipe_name": recipe_name,
        "workspace_dir": str(wm.root),
        "max_retries": retries,
        "attempts_used": len(history) - 1,
        "final_status": final_status,
        "best_checkpoint": best_checkpoint,
        "restored_checkpoint": restored_checkpoint,
        "code_provenance": get_kenya_code_status(),
        "sketch_ir": sketch_ir,
        "history": history,
        "outputs": last_outputs,
    }
    prov_path = wm.root / "repair_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    provenance["provenance_path"] = str(prov_path)
    return provenance
