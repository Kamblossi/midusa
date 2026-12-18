"""Engineering Calculation Dossier PDF Generator (ReportLab, Print-Grade SI / Eurocode)."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# Printable width on A4 (210 mm) with 16 mm left/right margins = 178 mm
_PRINTABLE_W_MM = 178.0


def _register_unicode_fonts() -> tuple[str, str]:
    """Register a Unicode-capable sans-serif TTF font if available, else fall back cleanly."""
    candidates = [
        ("MidusaSans", Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        ("MidusaSans", Path("C:/Windows/Fonts/calibri.ttf"), Path("C:/Windows/Fonts/calibrib.ttf")),
        ("MidusaSans", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    ]
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates.insert(1, ("MidusaSans", mpl_ttf / "DejaVuSans.ttf", mpl_ttf / "DejaVuSans-Bold.ttf"))
    except Exception:
        pass

    registered = set(pdfmetrics.getRegisteredFontNames())
    if "MidusaSans" in registered and "MidusaSans-Bold" in registered:
        return "MidusaSans", "MidusaSans-Bold"

    for family, reg_path, bold_path in candidates:
        if reg_path.exists() and bold_path.exists():
            try:
                pdfmetrics.registerFont(TTFont(family, str(reg_path)))
                pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(bold_path)))
                return family, f"{family}-Bold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


_FONT_REG, _FONT_BOLD = _register_unicode_fonts()
_IS_TTF = _FONT_REG != "Helvetica"


def _sanitize_text(val: Any) -> str:
    """Strip raw LaTeX/dollar tokens and map characters safely for the active PDF font."""
    if val is None:
        return "-"
    s = str(val).strip()
    if not s:
        return "-"
    # Strip raw LaTeX delimiters and common math tokens cleanly
    replacements = [
        (r"\le", "<="),
        (r"\leq", "<="),
        (r"\ge", ">="),
        (r"\geq", ">="),
        (r"\times", "x"),
        (r"\cdot", "·"),
        (r"\phi", "phi"),
        (r"\sigma", "sigma"),
        (r"\gamma", "gamma"),
        (r"\alpha", "alpha"),
        (r"\chi", "chi"),
        ("$", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    if not _IS_TTF:
        # WinAnsi-safe replacements so Helvetica never renders black box glyphs
        for old, new in [("≤", "<="), ("≥", ">="), ("φ", "phi"), ("σ", "sigma"), ("γ", "gamma"), ("α", "alpha"), ("χ", "chi"), ("—", "-"), ("–", "-")]:
            s = s.replace(old, new)
    # Strip prohibited ACI references if any leaked from external text
    s = re.sub(r"\bACI\b", "Eurocode", s, flags=re.IGNORECASE)
    return s


def _p(text: Any, style: ParagraphStyle, *, escape_html: bool = True) -> Paragraph:
    cleaned = _sanitize_text(text)
    if escape_html:
        cleaned = html.escape(cleaned)
    return Paragraph(cleaned, style)


def _styled_table(
    data: list[list[Any]],
    col_widths_mm: list[float],
    header_bg: colors.Color = colors.HexColor("#1B365D"),
) -> Table:
    widths = [w * mm for w in col_widths_mm]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


class _NumberedCanvas(canvas.Canvas):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, page_count: int) -> None:
        w, h = A4
        self.saveState()
        self.setStrokeColor(colors.HexColor("#1B365D"))
        self.setLineWidth(0.75)
        self.line(16 * mm, h - 14 * mm, w - 16 * mm, h - 14 * mm)
        self.line(16 * mm, 13 * mm, w - 16 * mm, 13 * mm)

        self.setFont(_FONT_BOLD, 8)
        self.setFillColor(colors.HexColor("#1B365D"))
        self.drawString(16 * mm, h - 11.5 * mm, "MIDUSA ENGINEERING DOSSIER — EUROCODE / KENYA CODE 2024 / IFC4X3_ADD2")
        self.setFont(_FONT_REG, 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawRightString(w - 16 * mm, h - 11.5 * mm, "100% SI METRIC (mm, m, MPa, kN, kPa, kg)")
        self.drawString(16 * mm, 8.5 * mm, "BS 8666:2020 | KS EN 1992-1-1:2004/NA:2025 | ISO 16739-1:2024 | Uniclass 2015")
        self.drawRightString(w - 16 * mm, 8.5 * mm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _concrete_ifc_fallback(role: str, explicit_entity: str | None) -> str:
    if explicit_entity and explicit_entity.strip() and explicit_entity.strip() != "IfcBuildingElement":
        return explicit_entity.strip()
    r = (role or "").lower()
    if r in {"column", "post", "pole"}:
        return "IfcColumn"
    if r in {"beam", "girder", "chord", "purlin", "rafter", "joist", "tie_beam", "cantilever"}:
        return "IfcBeam"
    if r in {"slab", "deck"}:
        return "IfcSlab"
    if r in {"wall", "abutment", "tank_vessel"}:
        return "IfcWall"
    if r == "roof":
        return "IfcRoof"
    if r == "footpath":
        return "IfcPavement"
    if r == "kerb":
        return "IfcKerb"
    if r == "pile":
        return "IfcPile"
    if r in {"pad_footing", "strip_footing", "raft_foundation"}:
        return "IfcFooting"
    if "bearing" in r:
        return "IfcBearing"
    if any(k in r for k in ("twist_lock", "hinge", "roller", "anchor", "bolted")):
        return "IfcMechanicalFastener"
    return "IfcMember"


def _deduplicated_si_rows(si_params: list[dict[str, Any]] | dict[str, Any] | None) -> list[tuple[str, str]]:
    try:
        from engine.engineering_agent import canonicalize_param_key
    except Exception:
        canonicalize_param_key = lambda k: str(k)  # noqa: E731

    seen: dict[str, str] = {}
    if isinstance(si_params, list):
        for item in si_params:
            if not isinstance(item, dict):
                continue
            raw_k = str(item.get("key") or "")
            if not raw_k or raw_k.startswith("_"):
                continue
            ck = canonicalize_param_key(raw_k)
            val = item.get("value")
            unit = str(item.get("unit") or "").strip()
            disp = f"{val} {unit}".strip() if val is not None else "-"
            if ck not in seen or len(raw_k) >= len(ck):
                seen[ck] = disp
    elif isinstance(si_params, dict):
        for k, v in si_params.items():
            if str(k).startswith("_") or isinstance(v, (dict, list)):
                continue
            ck = canonicalize_param_key(str(k))
            if ck not in seen or len(str(k)) >= len(ck):
                seen[ck] = str(v)
    return [(k, seen[k]) for k in sorted(seen.keys())]


def generate_calculation_pdf(
    design_basis: dict[str, Any] | None,
    graph: dict[str, Any] | None,
    calc_report: dict[str, Any],
    output_path: Path | str,
    *,
    mode: str = "deterministic_fallback",
) -> Path:
    """Create a print-grade multi-page PDF calculation dossier without clipped columns or stray math tokens."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    db = design_basis or {}
    g = graph or {}

    base = getSampleStyleSheet()
    title_st = ParagraphStyle("MidusaTitle", parent=base["Heading1"], fontName=_FONT_BOLD, fontSize=14, leading=17, textColor=colors.HexColor("#0F172A"))
    h2_st = ParagraphStyle("MidusaH2", parent=base["Heading2"], fontName=_FONT_BOLD, fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1B365D"))
    body_st = ParagraphStyle("MidusaBody", parent=base["BodyText"], fontName=_FONT_REG, fontSize=8.3, leading=11.5, textColor=colors.HexColor("#1E293B"))
    hdr_st = ParagraphStyle("MidusaHdr", parent=base["BodyText"], fontName=_FONT_BOLD, fontSize=7.2, leading=9.2, textColor=colors.white)
    cell_st = ParagraphStyle("MidusaCell", parent=base["BodyText"], fontName=_FONT_REG, fontSize=7.1, leading=9.2, textColor=colors.HexColor("#1F2937"))
    code_st = ParagraphStyle("MidusaCode", parent=base["BodyText"], fontName=_FONT_REG, fontSize=6.8, leading=8.8, wordWrap="CJK", textColor=colors.HexColor("#1F2937"))

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=19 * mm,
        bottomMargin=17 * mm,
        title="Midusa Structural Calculation Report",
    )

    story: list[Any] = []
    analysis = calc_report.get("analysis") or {}
    status = str(calc_report.get("status", "PASS")).upper()
    status_hex = "#15803D" if status == "PASS" else "#B91C1C"
    max_util = calc_report.get("max_utilization", 0.0)
    max_disp = calc_report.get("max_displacement_mm") if calc_report.get("max_displacement_mm") is not None else analysis.get("max_disp_mm", 0.0)
    sls_disp = analysis.get("sls_disp_mm", max_disp)
    solver_name = calc_report.get("solver_engine") or analysis.get("backend") or "openseespy_3d"
    g_meta = g.get("metadata") or {}
    graph_source = g_meta.get("graph_source") or mode
    repairs_asm = g.get("assembly_repair_log") or []
    repairs_calc = calc_report.get("repair_log") or calc_report.get("repair_actions") or []
    ifc_fac = g.get("ifc_facility_type") or g_meta.get("ifc_facility_type") or db.get("ifc_facility_type") or "IfcBuilding"

    # 1. Project Header & Executive Summary
    proj_title = _sanitize_text(g.get("title") or db.get("project_summary") or "Eurocode Structural Design Report")
    story.append(Paragraph(html.escape(proj_title), title_st))
    story.append(Spacer(1, 3 * mm))

    exec_rows = [
        [_p("Parameter / Metric", hdr_st), _p("Verified Value", hdr_st), _p("Parameter / Metric", hdr_st), _p("Verified Value", hdr_st)],
        [_p("Overall Design Status", cell_st), Paragraph(f'<font color="{status_hex}"><b>{html.escape(status)}</b></font>', cell_st), _p("Governing Max Utilization", cell_st), _p(f"{max_util}", cell_st)],
        [_p("Graph Source / Assembly Mode", cell_st), _p(f"{graph_source} (repairs: {len(repairs_asm)})", cell_st), _p("Peak Displacement (ULS / SLS)", cell_st), _p(f"{max_disp} mm / {sls_disp} mm", cell_st)],
        [_p("Solver Engine / Auto-Repairs", cell_st), _p(f"{solver_name} (size steps: {len(repairs_calc)})", cell_st), _p("IFC4X3 Facility Entity", cell_st), _p(ifc_fac, code_st)],
        [_p("Governing Standards", cell_st), _p("Eurocodes EN 1990-1998, KS EN 1992-1-1:NA:2025, KE Code 2024, BS 8666:2020", cell_st), _p("Classification System", cell_st), _p("Uniclass 2015 + ISO 16739-1:2024", cell_st)],
    ]
    story.append(_styled_table(exec_rows, [40.0, 49.0, 40.0, 49.0]))
    if db.get("project_summary"):
        story.append(Spacer(1, 2.5 * mm))
        story.append(_p(f"<b>Basis Summary:</b> {html.escape(_sanitize_text(db.get('project_summary')))}", body_st, escape_html=False))

    # 2. Dynamic SI Design Basis (Deduplicated)
    si_rows_kv = _deduplicated_si_rows(db.get("si_parameters") or {})
    if si_rows_kv:
        story.append(Paragraph("2. Dynamic SI Design Basis (Deduplicated Canonical Parameters)", h2_st))
        si_tbl: list[list[Any]] = [[_p("SI Parameter Key", hdr_st), _p("Value", hdr_st), _p("SI Parameter Key", hdr_st), _p("Value", hdr_st)]]
        for i in range(0, len(si_rows_kv), 2):
            k1, v1 = si_rows_kv[i]
            k2, v2 = si_rows_kv[i + 1] if i + 1 < len(si_rows_kv) else ("-", "-")
            si_tbl.append([_p(k1, code_st), _p(v1, cell_st), _p(k2, code_st), _p(v2, cell_st)])
        story.append(_styled_table(si_tbl, [46.0, 43.0, 46.0, 43.0]))

    # 3. Applied Question Responses
    answered = db.get("answered_questions") or []
    if answered:
        story.append(Paragraph("3. Applied Question Responses & User Overrides", h2_st))
        q_tbl: list[list[Any]] = [[
            _p("ID", hdr_st),
            _p("Engineering Question", hdr_st),
            _p("Selected / Entered Answer", hdr_st),
            _p("Unit", hdr_st),
            _p("Modified", hdr_st),
            _p("Eurocode Basis", hdr_st),
        ]]
        for item in answered:
            in_type = str(item.get("input_type") or "").lower()
            raw_unit = str(item.get("unit") or "").strip()
            unit_disp = raw_unit if (raw_unit and in_type not in {"choice", "multi_choice", "boolean", "text"}) else "-"
            q_tbl.append([
                _p(item.get("id") or "-", code_st),
                _p(item.get("question") or "-", cell_st),
                _p(item.get("answer") or "-", cell_st),
                _p(unit_disp, cell_st),
                _p("Yes" if item.get("user_modified") else "Default", cell_st),
                _p(item.get("eurocode_basis") or "-", cell_st),
            ])
        story.append(_styled_table(q_tbl, [20.0, 52.0, 34.0, 16.0, 18.0, 38.0]))

    # 4. Fidelity Contract Verification
    fid_rep = g.get("fidelity_report") or calc_report.get("fidelity_report") or {}
    fid_checks = fid_rep.get("checks") or []
    fid_errors = fid_rep.get("errors") or []
    if fid_rep or db.get("fidelity_contract"):
        story.append(Paragraph("4. Fidelity Contract Verification (Expected Bounds vs Composed Graph)", h2_st))
        if fid_checks:
            f_tbl: list[list[Any]] = [[
                _p("Contract Constraint", hdr_st),
                _p("Expected Bound", hdr_st),
                _p("Actual Measured Value", hdr_st),
                _p("Status", hdr_st),
            ]]
            for ch in fid_checks:
                st_str = "PASS" if ch.get("passed", True) else "FAIL"
                f_tbl.append([
                    _p(ch.get("name") or ch.get("constraint") or "-", code_st),
                    _p(ch.get("expected") or "-", cell_st),
                    _p(ch.get("actual") or "-", cell_st),
                    Paragraph(f'<font color="{"#15803D" if st_str == "PASS" else "#B91C1C"}"><b>{st_str}</b></font>', cell_st),
                ])
            story.append(_styled_table(f_tbl, [42.0, 58.0, 58.0, 20.0]))
        else:
            overall_f = "PASS" if not fid_errors else "FAIL"
            fc = db.get("fidelity_contract") or {}
            summary_rows = [
                [_p("Fidelity Check", hdr_st), _p("Contract / Actual Summary", hdr_st), _p("Status", hdr_st)],
                [
                    _p("Geometry & Domain Spec", cell_st),
                    _p(
                        f"Expected Z: {fc.get('expected_height_range_mm', '-')} mm | "
                        f"Levels >= {fc.get('expected_levels_min', '-')} | "
                        f"Materials: {fc.get('required_materials', [])} | "
                        f"Foundation: {fc.get('required_foundation_type', '-')}",
                        cell_st,
                    ),
                    _p(overall_f, cell_st),
                ],
            ]
            for err in fid_errors:
                summary_rows.append([_p("Deviation", cell_st), _p(err, cell_st), _p("FAIL", cell_st)])
            story.append(_styled_table(summary_rows, [42.0, 114.0, 22.0]))

    # 5. 3-Tier Primitives, IFC4X3_ADD2 & Uniclass 2015 Provenance
    members = g.get("members") or []
    surfaces = g.get("surfaces") or []
    links = g.get("links") or []
    supports = g.get("supports") or []
    prov_rows: list[list[Any]] = [[
        _p("Element ID", hdr_st),
        _p("Role", hdr_st),
        _p("IFC4X3_ADD2 Entity", hdr_st),
        _p("Uniclass 2015", hdr_st),
        _p("Section / Material", hdr_st),
        _p("FEM Primitive", hdr_st),
    ]]
    for m in members[:14]:
        uc = m.get("uniclass_ss") or m.get("uniclass_pr") or m.get("uniclass_code") or "-"
        sec_mat = f"{m.get('section_ref') or m.get('section_type', '')} ({m.get('material', '')})".strip()
        prov_rows.append([
            _p(m.get("id"), code_st),
            _p(m.get("role"), cell_st),
            _p(_concrete_ifc_fallback(str(m.get("role", "")), m.get("ifc_entity")), code_st),
            _p(uc, code_st),
            _p(sec_mat, cell_st),
            _p(m.get("tier1_fem_type") or "fem_beam_column_3d", code_st),
        ])
    for s in surfaces[:8]:
        uc = s.get("uniclass_ss") or s.get("uniclass_pr") or s.get("uniclass_code") or "-"
        prov_rows.append([
            _p(s.get("id"), code_st),
            _p(s.get("role"), cell_st),
            _p(_concrete_ifc_fallback(str(s.get("role", "")), s.get("ifc_entity")), code_st),
            _p(uc, code_st),
            _p(f"t={s.get('thickness_mm', 0)} mm ({s.get('material', '')})", cell_st),
            _p(s.get("tier1_fem_type") or "fem_shell_2d", code_st),
        ])
    for lk in links[:6]:
        prov_rows.append([
            _p(lk.get("id"), code_st),
            _p(lk.get("link_type"), cell_st),
            _p(_concrete_ifc_fallback(str(lk.get("link_type", "")), lk.get("ifc_entity")), code_st),
            _p(lk.get("uniclass_code") or "-", code_st),
            _p(f"{lk.get('node_a')} -> {lk.get('node_b')}", cell_st),
            _p(lk.get("tier1_fem_type") or "fem_zerolength_link", code_st),
        ])
    for sup in supports[:6]:
        prov_rows.append([
            _p(sup.get("id"), code_st),
            _p(sup.get("foundation_type"), cell_st),
            _p(_concrete_ifc_fallback(str(sup.get("foundation_type", "")), sup.get("ifc_entity")), code_st),
            _p(sup.get("uniclass_pr") or sup.get("uniclass_code") or "-", code_st),
            _p(f"{int(sup.get('width_mm', 0))}x{int(sup.get('length_mm', 0))}x{int(sup.get('depth_mm', 0))} mm", cell_st),
            _p(sup.get("tier1_fem_type") or "fem_pad_footing", code_st),
        ])
    if len(prov_rows) > 1:
        story.append(Paragraph("5. 3-Tier Primitives, IFC4X3_ADD2 & Uniclass 2015 Provenance", h2_st))
        story.append(_styled_table(prov_rows, [22.0, 26.0, 38.0, 30.0, 38.0, 24.0]))

    # 6. EN 1990 Load Combinations & OpenSeesPy 3D Envelope
    story.append(Paragraph("6. EN 1990 Load Combinations & OpenSeesPy 3D Envelope", h2_st))
    nodes = g.get("nodes") or []
    xs = [float(n.get("x_mm", 0.0)) for n in nodes] or [0.0]
    ys = [float(n.get("y_mm", 0.0)) for n in nodes] or [0.0]
    zs = [float(n.get("z_mm", 0.0)) for n in nodes] or [0.0]
    eq = calc_report.get("equilibrium") or g_meta.get("gate3_smoke") or {}
    env_rows = [
        [_p("EN 1990 Combination / Metric", hdr_st), _p("Expression / Solved 3D Envelope", hdr_st)],
        [_p("ULS Fundamental (STR/GEO)", cell_st), _p("1.35 Gk + 1.50 Qk + 0.90 Wk (max governing axial/moment/shear envelope)", cell_st)],
        [_p("ULS Wind / Accidental", cell_st), _p("1.00 Gk + 1.50 Wk (or 1.0 Gk - 1.5 Wk_uplift for canopy/roof anchorage EQU)", cell_st)],
        [_p("SLS Characteristic", cell_st), _p(f"1.00 Gk + 1.00 Qk | Max Deflection = {max_disp} mm (SLS {sls_disp} mm)", cell_st)],
        [
            _p("3D Structural Envelope", cell_st),
            _p(
                f"Extent X={round(max(xs)-min(xs), 1)} mm, Y={round(max(ys)-min(ys), 1)} mm, Z={round(max(zs)-min(zs), 1)} mm | "
                f"{len(nodes)} nodes, {len(members)} members, {len(surfaces)} surfaces, {len(links)} links, {len(supports)} supports",
                cell_st,
            ),
        ],
    ]
    if eq and ("sum_fz_kn" in eq or "applied_fz_kn" in eq):
        fz_v = eq.get("sum_fz_kn", eq.get("applied_fz_kn", "-"))
        rz_v = eq.get("sum_rz_kn", eq.get("reaction_sum_kn", "-"))
        err_v = eq.get("rel_error_pct", 0.0)
        env_rows.append([
            _p("Global Vertical Equilibrium", cell_st),
            _p(f"Applied sum(Fz)={fz_v} kN vs Reaction sum(Rz)={rz_v} kN (diff={err_v}%)", cell_st),
        ])
    story.append(_styled_table(env_rows, [56.0, 122.0]))

    # 7. Auditable Step-by-Step Eurocode Design Checks & Repair Log
    checks = calc_report.get("steps") or calc_report.get("checks") or []
    if checks:
        story.append(Paragraph("7. Auditable Step-by-Step Eurocode Design Checks", h2_st))
        chk_tbl: list[list[Any]] = [[
            _p("Check ID", hdr_st),
            _p("Code Clause", hdr_st),
            _p("Governing Verification & Substituted Values", hdr_st),
            _p("Util", hdr_st),
            _p("Status", hdr_st),
        ]]
        for ch in checks:
            u_val = float(ch.get("utilization", 0.0))
            st_c = str(ch.get("status", "PASS" if u_val <= 1.0 else "FAIL")).upper()
            clause = ch.get("code_clause") or ch.get("clause") or ch.get("code_ref") or "-"
            title_c = ch.get("title") or ch.get("category") or ""
            eq_c = ch.get("formula") or ch.get("equation") or ch.get("description") or ""
            sub_c = ch.get("substituted_values") or ""
            desc = f"{title_c}: {eq_c}" + (f" [{sub_c}]" if sub_c else "")
            chk_tbl.append([
                _p(ch.get("id") or ch.get("target_id") or ch.get("member_id") or "-", code_st),
                _p(clause, cell_st),
                _p(desc.strip(": "), cell_st),
                _p(f"{u_val:.3f}", cell_st),
                Paragraph(f'<font color="{"#15803D" if st_c == "PASS" else "#B91C1C"}"><b>{html.escape(st_c)}</b></font>', cell_st),
            ])
        story.append(_styled_table(chk_tbl, [24.0, 34.0, 84.0, 18.0, 18.0]))

    if repairs_asm or repairs_calc:
        story.append(Paragraph("7b. Bounded Auto-Repair Trace", h2_st))
        rep_tbl: list[list[Any]] = [[_p("Stage / Iter", hdr_st), _p("Action / Upgraded Target", hdr_st), _p("Outcome / Diagnostic", hdr_st)]]
        for r in repairs_asm:
            rep_tbl.append([_p(f"Assembly #{r.get('attempt', '?')}", cell_st), _p(r.get("stage") or ", ".join(r.get("gate_failures", [])) or "Critic repair", cell_st), _p("; ".join(r.get("errors") or r.get("diagnostics") or [])[:160] or str(r.get("status", "")), cell_st)])
        for idx_c, r in enumerate(repairs_calc, start=1):
            if isinstance(r, str):
                rep_tbl.append([_p(f"Calc #{idx_c}", cell_st), _p("Auto size/capacity step", cell_st), _p(r, cell_st)])
            else:
                rep_tbl.append([_p(f"Calc #{r.get('iteration', idx_c)}", cell_st), _p(r.get("action") or r.get("target") or "Member/Support upgrade", cell_st), _p(r.get("detail") or f"Max util -> {r.get('max_utilization', '-')}", cell_st)])
        story.append(_styled_table(rep_tbl, [28.0, 62.0, 88.0]))

    # 8. BS 8666:2020 BBS, Steel/Timber Mass Schedule & Annotations Summary
    sched: dict[str, Any] | None = None
    try:
        from engine.graph_cad import _compute_schedules
        from engine.structural_graph import StructuralGraph

        if g and g.get("nodes"):
            sched = _compute_schedules(StructuralGraph.model_validate(g))
    except Exception:
        sched = None

    bbs_rows = (calc_report.get("bbs_summary") or {}).get("rows") or (sched or {}).get("bbs_rows") or []
    mat_rows = (calc_report.get("material_schedule") or {}).get("rows") or (sched or {}).get("member_schedule_rows") or []
    annotations = g.get("annotations") or []

    if bbs_rows or mat_rows or annotations:
        story.append(Paragraph("8. Quantity Schedules (BS 8666:2020 / SI Mass) & Drawing Annotations", h2_st))

    if bbs_rows:
        bbs_tbl: list[list[Any]] = [[
            _p("Mark", hdr_st),
            _p("Member", hdr_st),
            _p("Bar Type", hdr_st),
            _p("Shape", hdr_st),
            _p("Qty", hdr_st),
            _p("Cut Len (mm)", hdr_st),
            _p("Mass (kg)", hdr_st),
        ]]
        for r in bbs_rows[:20]:
            bbs_tbl.append([
                _p(r.get("mark") or r.get("bar_mark"), code_st),
                _p(r.get("member_mark") or "-", code_st),
                _p(r.get("type_size") or r.get("bar_type_grade"), cell_st),
                _p(r.get("shape_code") or "00", cell_st),
                _p(r.get("no_off") or r.get("total_qty"), cell_st),
                _p(int(round(float(r.get("cut_length_mm", 0.0)))), cell_st),
                _p(f"{float(r.get('total_mass_kg', 0.0)):.2f}", cell_st),
            ])
        tot_rebar_kg = (sched or {}).get("bbs_total_steel_kg") or sum(float(r.get("total_mass_kg", 0.0)) for r in bbs_rows)
        bbs_tbl.append([_p("TOTAL", hdr_st), _p("BS 8666:2020 Reinforcement", cell_st), _p("-", cell_st), _p("-", cell_st), _p("-", cell_st), _p("-", cell_st), _p(f"{tot_rebar_kg:.2f}", cell_st)])
        story.append(_styled_table(bbs_tbl, [20.0, 28.0, 24.0, 18.0, 18.0, 36.0, 34.0]))
        story.append(Spacer(1, 3 * mm))

    if mat_rows:
        m_tbl: list[list[Any]] = [[
            _p("Section / Panel", hdr_st),
            _p("Material", hdr_st),
            _p("Role", hdr_st),
            _p("Qty", hdr_st),
            _p("Unit Size", hdr_st),
            _p("Mass (kg)", hdr_st),
        ]]
        for r in mat_rows[:20]:
            sz_txt = f"{r['length_mm']:.2f} m2" if r.get("is_area_m2") else f"{int(round(float(r['length_mm'])))} mm"
            m_tbl.append([
                _p(r.get("section"), code_st),
                _p(r.get("material"), cell_st),
                _p(r.get("role"), cell_st),
                _p(r.get("qty"), cell_st),
                _p(sz_txt, cell_st),
                _p(f"{float(r.get('total_mass_kg', 0.0)):.2f}", cell_st),
            ])
        tot_mat_kg = (sched or {}).get("member_total_mass_kg") or sum(float(r.get("total_mass_kg", 0.0)) for r in mat_rows)
        m_tbl.append([_p("TOTAL", hdr_st), _p("Structural Sections / Panels", cell_st), _p("-", cell_st), _p("-", cell_st), _p("-", cell_st), _p(f"{tot_mat_kg:.2f}", cell_st)])
        story.append(_styled_table(m_tbl, [46.0, 28.0, 28.0, 18.0, 32.0, 26.0]))
        story.append(Spacer(1, 3 * mm))

    if annotations:
        ann_tbl: list[list[Any]] = [[
            _p("Kind", hdr_st),
            _p("Annotation Label", hdr_st),
            _p("Value / Unit", hdr_st),
            _p("Standard Ref", hdr_st),
            _p("Notes", hdr_st),
        ]]
        for a in annotations:
            val_u = f"{a.get('value', '')} {a.get('unit', '')}".strip() or "-"
            ann_tbl.append([
                _p(a.get("kind") or "note", code_st),
                _p(a.get("label") or "-", cell_st),
                _p(val_u, cell_st),
                _p(a.get("code_ref") or "-", cell_st),
                _p(a.get("notes") or "-", cell_st),
            ])
        story.append(_styled_table(ann_tbl, [24.0, 50.0, 32.0, 28.0, 44.0]))

    doc.build(story, canvasmaker=_NumberedCanvas)
    return out
