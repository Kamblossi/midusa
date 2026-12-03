"""Consulting-Grade A4 Eurocode PDF Calculation Report Generator (ReportLab, 100% SI Metric)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


class _NumberedCanvas(canvas.Canvas):
    """Canvas that adds running header and 'Page X of Y' footer to every A4 page."""

    def __init__(self, *args: Any, project_title: str = "Midusa Calculation Report", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._project_title = project_title

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, page_count: int) -> None:
        w, h = A4
        self.saveState()
        self.setStrokeColor(colors.HexColor("#d4d4d8"))
        self.setLineWidth(0.5)
        self.line(16 * mm, h - 14 * mm, w - 16 * mm, h - 14 * mm)
        self.line(16 * mm, 14 * mm, w - 16 * mm, 14 * mm)

        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#0a0a0a"))
        self.drawString(16 * mm, h - 11 * mm, "MIDUSA ENGINEERING — EUROCODE / KENYA SI CALCULATION REPORT")
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#52525b"))
        self.drawRightString(w - 16 * mm, h - 11 * mm, self._project_title[:52])

        self.drawString(16 * mm, 9 * mm, "Units: 100% SI Metric (mm, m, MPa, kN, kPa, kg, m³) | EN 1990–1998 · KS EN 1992-1-1:NA:2025 · KE Code 2024")
        self.drawRightString(w - 16 * mm, 9 * mm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    safe = str(text if text is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(safe, style)


def _styled_table(data: list[list[Any]], col_widths: list[float]) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0a0a0a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d4d4d8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafafa")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_calculation_pdf(
    design_basis: dict[str, Any] | None,
    graph: dict[str, Any] | None,
    calc_report: dict[str, Any],
    output_path: Path | str,
    *,
    mode: str = "deterministic_fallback",
) -> Path:
    """Generate a consulting-grade A4 Eurocode PDF calculation report at output_path."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    basis = design_basis or {}
    g = graph or calc_report.get("repaired_graph") or {}
    title = str(calc_report.get("title") or g.get("title") or "Structural Engineering Calculation Report")
    status = str(calc_report.get("status", "PASS"))
    max_util = calc_report.get("max_utilization", 0.0)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("MidH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceAfter=4, textColor=colors.HexColor("#0a0a0a"))
    h2 = ParagraphStyle("MidH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#0a0a0a"))
    body = ParagraphStyle("MidBody", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#18181b"))
    cell = ParagraphStyle("MidCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=9.5, textColor=colors.HexColor("#18181b"))
    cell_b = ParagraphStyle("MidCellB", parent=cell, fontName="Helvetica-Bold")

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=title,
    )

    story: list[Any] = []

    # Cover / Header Block
    story.append(_p("EUROCODE STRUCTURAL CALCULATION REPORT", h1))
    story.append(_p(title, ParagraphStyle("Sub", parent=body, fontName="Helvetica-Bold", fontSize=10.5, spaceAfter=6)))

    gov_codes = calc_report.get("governing_codes") or basis.get("governing_codes") or [
        "Kenya National Building Code 2024 (LN 47)",
        "EN 1990–EN 1998 (Eurocodes)",
        "KS EN 1992-1-1:2004/NA:2025",
        "BS 8666:2020",
    ]
    cover_rows = [
        [_p("Field", cell_b), _p("Value", cell_b)],
        [_p("Project Summary", cell_b), _p(basis.get("project_summary") or title, cell)],
        [_p("Governing Codes", cell_b), _p("; ".join(str(c) for c in gov_codes), cell)],
        [_p("SI Unit System", cell_b), _p("100% SI Metric (mm, m, MPa, kN, kPa, kg, m³, deg)", cell)],
        [_p("Provenance / Date", cell_b), _p(f"Mode: {mode} | Generated: {now_utc}", cell)],
        [_p("Overall Verification", cell_b), _p(f"{status} (Max Utilization Ratio = {max_util})", cell_b)],
    ]
    story.append(_styled_table(cover_rows, [42 * mm, 136 * mm]))
    story.append(Spacer(1, 5 * mm))

    # Section 1: Design Basis & SI Parameters
    story.append(_p("1. Design Basis & SI Parameters", h2))
    si_params = basis.get("si_parameters") or []
    if isinstance(si_params, list) and si_params:
        p_rows = [[_p("Key", cell_b), _p("Parameter", cell_b), _p("Value", cell_b), _p("Unit", cell_b), _p("Eurocode Rationale", cell_b)]]
        for p in si_params:
            if not isinstance(p, dict):
                continue
            p_rows.append([
                _p(p.get("key", ""), cell),
                _p(p.get("label", ""), cell),
                _p(p.get("value", ""), cell_b),
                _p(p.get("unit", ""), cell),
                _p(p.get("rationale", ""), cell),
            ])
        story.append(_styled_table(p_rows, [32 * mm, 36 * mm, 20 * mm, 16 * mm, 74 * mm]))
    else:
        story.append(_p("Parameters synthesized directly from structural brief and Eurocode defaults.", body))

    # Section 1b: Applied Question Responses (User-Confirmed & Eurocode Defaults)
    ans_qs = basis.get("answered_questions") or []
    if isinstance(ans_qs, list) and ans_qs:
        story.append(_p("Applied Question Responses", h2))
        aq_rows = [[
            _p("Question ID", cell_b),
            _p("Engineering Question", cell_b),
            _p("Answer", cell_b),
            _p("Default", cell_b),
            _p("Modified", cell_b),
            _p("Eurocode Basis", cell_b),
        ]]
        for aq in ans_qs:
            if not isinstance(aq, dict):
                continue
            aq_rows.append([
                _p(aq.get("id", ""), cell_b),
                _p(aq.get("question", ""), cell),
                _p(f"{aq.get('answer', '')} {aq.get('unit', '')}".strip(), cell_b),
                _p(f"{aq.get('default_value', '')}", cell),
                _p("Yes" if aq.get("user_modified") else "No", cell),
                _p(aq.get("eurocode_basis", ""), cell),
            ])
        if len(aq_rows) > 1:
            story.append(_styled_table(aq_rows, [26 * mm, 52 * mm, 24 * mm, 20 * mm, 16 * mm, 40 * mm]))

    # Section 2: Structural Model & EN 1990 Load Combinations
    story.append(_p("2. Structural Model & EN 1990 Load Combinations", h2))
    nodes = g.get("nodes") or []
    members = g.get("members") or []
    surfaces = g.get("surfaces") or []
    supports = g.get("supports") or []
    loads = g.get("loads") or []
    story.append(
        _p(
            f"3D StructuralGraph Topology: {len(nodes)} nodes, {len(members)} members, "
            f"{len(surfaces)} surfaces, {len(supports)} foundation supports, and {len(loads)} load entries.",
            body,
        )
    )
    story.append(Spacer(1, 2 * mm))
    combos = (calc_report.get("analysis") or {}).get("combinations") or {}
    c_rows = [[_p("Combination", cell_b), _p("EN 1990 Basis", cell_b), _p("Peak Nodal Disp (mm)", cell_b)]]
    combo_desc = {
        "ULS_GRAVITY": "Eq. 6.10: 1.35 Gk + 1.50 Qk",
        "ULS_6_10a": "Eq. 6.10a: 1.35 Gk + 1.05 Qk",
        "ULS_6_10b": "Eq. 6.10b: 1.15 Gk + 1.50 Qk",
        "ULS_WIND_FULL": "1.35 Gk + 1.05 Qk + 1.50 Wk",
        "ULS_WIND_UPLIFT": "1.00 Gk + 1.50 Wk",
        "SLS_CHAR": "Characteristic: 1.00 Gk + 1.00 Qk",
        "SLS_FREQ": "Frequent: 1.00 Gk + 0.50 Qk",
    }
    for cname, cdata in combos.items():
        disp = cdata.get("max_disp_mm", "—") if isinstance(cdata, dict) else "—"
        c_rows.append([_p(cname, cell_b), _p(combo_desc.get(cname, cname), cell), _p(f"{disp} mm", cell)])
    if len(c_rows) > 1:
        story.append(_styled_table(c_rows, [45 * mm, 88 * mm, 45 * mm]))

    # Section 3: OpenSeesPy 3D Structural Analysis Envelope
    story.append(_p("3. OpenSeesPy 3D Structural Analysis Envelope", h2))
    an = calc_report.get("analysis") or {}
    story.append(
        _p(
            f"Solver Backend: {an.get('backend', 'openseespy_3d')} | "
            f"Max ULS Displacement: {an.get('max_disp_mm', '—')} mm | "
            f"Max SLS Displacement: {an.get('sls_disp_mm', '—')} mm",
            body,
        )
    )
    story.append(Spacer(1, 2 * mm))
    reacts = an.get("support_reactions") or {}
    if reacts:
        r_rows = [[_p("Support Node", cell_b), _p("Rx (kN)", cell_b), _p("Ry (kN)", cell_b), _p("Rz (kN)", cell_b), _p("Moment M (kN·m)", cell_b)]]
        for nid, r in list(reacts.items())[:12]:
            r_rows.append([
                _p(nid, cell_b),
                _p(r.get("Rx_kn", 0.0), cell),
                _p(r.get("Ry_kn", 0.0), cell),
                _p(r.get("Rz_kn", 0.0), cell),
                _p(r.get("M_knm", 0.0), cell),
            ])
        story.append(_styled_table(r_rows, [38 * mm, 32 * mm, 32 * mm, 32 * mm, 44 * mm]))

    # Section 4: Step-by-Step Auditable Eurocode Design Checks
    story.append(_p("4. Step-by-Step Auditable Eurocode Design Checks", h2))
    s_rows = [[
        _p("Step", cell_b),
        _p("Clause", cell_b),
        _p("Equation & Substituted Values", cell_b),
        _p("Factors", cell_b),
        _p("Ed / Rd", cell_b),
        _p("Util", cell_b),
        _p("Status", cell_b),
    ]]
    for st in calc_report.get("steps") or []:
        pf = ", ".join(f"{k}={v}" for k, v in (st.get("partial_factors") or {}).items())
        eq_txt = f"{st.get('equation', '')}\n{st.get('substituted_values', '')}"
        ed_rd = f"{st.get('result_si', '')} / {st.get('limit_si', '')}"
        s_rows.append([
            _p(f"{st.get('step_id', st.get('id', ''))}\n{st.get('title', '')}", cell_b),
            _p(st.get("code_clause", st.get("clause", "")), cell),
            _p(eq_txt, cell),
            _p(pf, cell),
            _p(ed_rd, cell),
            _p(st.get("utilization", ""), cell_b),
            _p(st.get("status", ""), cell_b),
        ])
    story.append(_styled_table(s_rows, [28 * mm, 26 * mm, 56 * mm, 22 * mm, 22 * mm, 12 * mm, 12 * mm]))

    repairs = calc_report.get("repair_actions") or []
    if repairs:
        story.append(Spacer(1, 3 * mm))
        story.append(_p("Auto-Repair Sizing Log: " + "; ".join(str(r) for r in repairs), body))

    # Section 5: Quantity & Member Schedule
    story.append(_p("5. Quantity & Member Schedule (SI Metric)", h2))
    node_map = {n.get("id"): n for n in nodes if isinstance(n, dict)}
    grp_stats: dict[str, dict[str, Any]] = {}
    for m in members:
        if not isinstance(m, dict):
            continue
        n1 = node_map.get(m.get("start_node"))
        n2 = node_map.get(m.get("end_node"))
        L_m = 0.0
        if n1 and n2:
            L_m = math.dist(
                (float(n1["x_mm"]), float(n1["y_mm"]), float(n1["z_mm"])),
                (float(n2["x_mm"]), float(n2["y_mm"]), float(n2["z_mm"])),
            ) / 1000.0
        grp = str(m.get("group", "G1"))
        entry = grp_stats.setdefault(grp, {
            "role": m.get("role", "beam"),
            "mat": m.get("material", "S275"),
            "sec": f"{m.get('section_type', 'rhs').upper()} {int(float(m.get('width_mm', 0)))}x{int(float(m.get('depth_mm', 0)))} mm",
            "qty": 0,
            "len_m": 0.0,
        })
        entry["qty"] += 1
        entry["len_m"] += L_m

    q_rows = [[_p("Group", cell_b), _p("Role", cell_b), _p("Material", cell_b), _p("Section (mm)", cell_b), _p("Qty", cell_b), _p("Total Length (m)", cell_b)]]
    for grp, info in sorted(grp_stats.items()):
        q_rows.append([
            _p(grp, cell_b),
            _p(info["role"], cell),
            _p(info["mat"], cell),
            _p(info["sec"], cell),
            _p(info["qty"], cell),
            _p(round(info["len_m"], 2), cell),
        ])
    for sup in supports[:8]:
        if isinstance(sup, dict):
            q_rows.append([
                _p(sup.get("id", "SUP"), cell_b),
                _p(sup.get("foundation_type", "pad_footing"), cell),
                _p("C25/30", cell),
                _p(f"{int(float(sup.get('width_mm', 1200)))}x{int(float(sup.get('length_mm', 1200)))}x{int(float(sup.get('depth_mm', 400)))} mm", cell),
                _p(1, cell),
                _p("—", cell),
            ])
    story.append(_styled_table(q_rows, [22 * mm, 28 * mm, 24 * mm, 56 * mm, 16 * mm, 32 * mm]))

    # Section 6: 3-Tier Primitives Provenance & Uniclass 2015 Schedule
    story.append(_p("6. 3-Tier Primitives Provenance & IFC4X3_ADD2 / Uniclass 2015", h2))
    p_rows = [[_p("Element / Group", cell_b), _p("Tier 1 FEM", cell_b), _p("IFC4X3_ADD2 Entity", cell_b), _p("Uniclass 2015", cell_b)]]
    seen_prov: set[str] = set()
    for item in members + surfaces + supports:
        if not isinstance(item, dict):
            continue
        key = str(item.get("primitive_id") or item.get("group") or item.get("role") or item.get("id"))
        if key in seen_prov:
            continue
        seen_prov.add(key)
        p_rows.append([
            _p(key, cell_b),
            _p(item.get("tier1_fem_type") or ("fem_shell_2d" if item in surfaces else "fem_beam_column_1d"), cell),
            _p(item.get("ifc_entity") or "IfcBuildingElement", cell),
            _p(item.get("uniclass_code") or g.get("metadata", {}).get("uniclass_entity", "EF_20"), cell),
        ])
    if len(p_rows) > 1:
        story.append(_styled_table(p_rows, [52 * mm, 44 * mm, 46 * mm, 36 * mm]))

    # Section 7: BS 8666:2020 Bar Bending / Steel Member Schedule
    story.append(_p("7. BS 8666:2020 Bar Bending & Steel Fabrication Schedule", h2))
    bbs_rows = [[_p("Mark", cell_b), _p("Member / Surface", cell_b), _p("Type & Size", cell_b), _p("Shape / Grade", cell_b), _p("Est. Mass (kg)", cell_b)]]
    mark_idx = 1
    for m in members[:10]:
        if not isinstance(m, dict):
            continue
        mat = str(m.get("material", "S275")).upper()
        n1 = node_map.get(m.get("start_node"))
        n2 = node_map.get(m.get("end_node"))
        L_m = 1.0
        if n1 and n2:
            L_m = math.dist(
                (float(n1["x_mm"]), float(n1["y_mm"]), float(n1["z_mm"])),
                (float(n2["x_mm"]), float(n2["y_mm"]), float(n2["z_mm"])),
            ) / 1000.0
        if "C2" in mat or "C3" in mat or "RC" in mat or "CONC" in mat:
            # Estimate 1.2% longitudinal rebar (B500B Shape 00)
            area_m2 = (float(m.get("width_mm", 300)) / 1000.0) * (float(m.get("depth_mm", 300)) / 1000.0)
            mass_kg = round(0.012 * area_m2 * L_m * 7850.0, 1)
            bbs_rows.append([_p(f"0{mark_idx}", cell_b), _p(m.get("id", ""), cell), _p("H16 Main + H8 Links", cell), _p("BS 8666 Shape 00 / 51 (B500B)", cell), _p(mass_kg, cell)])
        else:
            w_m = float(m.get("width_mm", 120)) / 1000.0
            d_m = float(m.get("depth_mm", 120)) / 1000.0
            t_m = float(m.get("wall_thick_mm", 6)) / 1000.0
            area_m2 = max(1e-4, 2 * (w_m + d_m - 2 * t_m) * t_m)
            mass_kg = round(area_m2 * L_m * 7850.0, 1)
            bbs_rows.append([_p(f"S{mark_idx}", cell_b), _p(m.get("id", ""), cell), _p(f"{m.get('section_type', 'rhs').upper()} {int(w_m*1000)}x{int(d_m*1000)}", cell), _p(f"EN 10025 ({mat})", cell), _p(mass_kg, cell)])
        mark_idx += 1
    for s in surfaces[:4]:
        if isinstance(s, dict) and s.get("role") in {"slab", "deck", "footpath"}:
            t_m = float(s.get("thickness_mm", 150)) / 1000.0
            bbs_rows.append([_p(f"M{mark_idx}", cell_b), _p(s.get("id", ""), cell), _p("B500B T12@150 T&B", cell), _p("BS 8666 Shape 00 Mesh", cell), _p(round(t_m * 78.5 * 10.0, 1), cell)])
            mark_idx += 1
    story.append(_styled_table(bbs_rows, [16 * mm, 32 * mm, 44 * mm, 56 * mm, 30 * mm]))

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(*args, project_title=title, **kwargs),
    )
    return out_path
