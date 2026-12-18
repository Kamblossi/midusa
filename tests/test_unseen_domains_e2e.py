"""End-to-End Unseen-Domain Pipeline Verification (Wave 2).

Mocks ONLY the raw LLM JSON string responses via `http_post` and runs the REAL:
  run_eurocode_inquiry -> FidelityContract -> synthesize_structural_graph (assembler + Gates 1/2/3)
  -> run_graph_analysis_and_checks (OpenSeesPy 3D + Eurocodes + auto_repair)
  -> generate_cad_from_graph (ezdxf DXF + PNG + scene_3d.json + schedules)
  -> export_graph_to_ifc4x3 (IFC4X3_ADD2 + ifcopenshell.open)
  -> generate_calculation_pdf (ReportLab PDF + pypdf.PdfReader)

Covers 5 contrasting structures:
  1. 6-Storey RC Apartment Building (3x2 bays, C30/37, stairwell cutout, shear core wall, pile_group)
  2. 4000 x 2100 mm Sliding Steel Gate (RHS frame, repeat_linear SHS pickets @120 mm, roller_guide + pinned_hinge)
  3. Stacked 20 ft ISO 668 Container House (6058x2438x5182 mm, orthotropic corrugated panels w/ cutouts, twist_lock)
  4. 3000 x 3000 mm Pop-Up Gazebo Canopy (eave 2100 / apex 3200, scissor_x trusses, hip rafters, peak strut, 3 sidewalls, ballast_block)
  5. Nyaburu, Rongo 4.0 m Stream Road Bridge (1500 mm scour footings, elastomeric_bearing links, ShellMITC4 deck, kerbs, RAG check)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import ezdxf
import ifcopenshell
from pypdf import PdfReader

from engine.calc_engine import run_graph_analysis_and_checks
from engine.engineering_agent import run_eurocode_inquiry
from engine.eurocode_rag import retrieve_multi_facet
from engine.graph_cad import generate_cad_from_graph
from engine.ifc_exporter import export_graph_to_ifc4x3
from engine.pdf_report import generate_calculation_pdf
from engine.structural_graph import StructuralGraph, synthesize_structural_graph


class _MockHttpResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code = 200
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def _make_mock_http_post(json_obj: dict[str, Any]):
    def _post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockHttpResp:
        return _MockHttpResp(
            {"choices": [{"message": {"content": json.dumps(json_obj)}}]}
        )

    return _post


def _verify_full_pipeline(
    tmp_path: Path,
    *,
    slug: str,
    brief: str,
    inquiry_payload: dict[str, Any],
    answers: dict[str, Any],
    assembly_plan: dict[str, Any],
    expect_openings_min: int = 0,
    expect_links_min: int = 0,
    expect_facility: str = "IfcBuilding",
) -> dict[str, Any]:
    sub_dir = tmp_path / slug
    sub_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = Path("docs/Eurocodes") if Path("docs/Eurocodes").is_dir() else None

    # 1. Dynamic inquiry + FidelityContract
    inq_initial = run_eurocode_inquiry(
        brief=brief,
        provider="openai",
        api_key="sk-e2e-test",
        corpus_dir=corpus_dir,
        http_post=_make_mock_http_post(inquiry_payload),
    )
    assert len(inq_initial["questions"]) >= 4
    # No unit="mm" leaked onto choice/enum questions
    for q in inq_initial["questions"]:
        if q.get("input_type") in {"choice", "multi_choice", "boolean", "text"}:
            assert q.get("unit", "") == "", f"Non-number question {q['id']} should not have unit={q.get('unit')}"
        assert "4+ storeys mm" not in json.dumps(q)

    # Lock questions across Design Basis Update
    inq_locked = run_eurocode_inquiry(
        brief=brief,
        answers=answers,
        existing_questions=inq_initial["questions"],
        refresh_questions=False,
        provider="openai",
        api_key="sk-e2e-test",
        corpus_dir=corpus_dir,
        http_post=_make_mock_http_post(inquiry_payload),
    )
    assert [q["id"] for q in inq_locked["questions"]] == [q["id"] for q in inq_initial["questions"]]
    design_basis = inq_locked["design_basis"]
    fidelity_contract = inq_locked["fidelity_contract"]

    # Check deduplicated SI keys (never both q_allow and q_allow_kpa or fck and fc_mpa)
    si_keys = [p["key"] for p in design_basis["si_parameters"]]
    assert len(si_keys) == len(set(si_keys)), f"Duplicate SI keys in {slug}: {si_keys}"
    assert "q_allow" not in si_keys
    assert "fck" not in si_keys

    # 2. Assembly synthesis -> Gate 1 -> Gate 2 -> Gate 3 (real assembler + critics)
    synth = synthesize_structural_graph(
        brief=brief,
        design_basis=design_basis,
        fidelity_contract=fidelity_contract,
        allow_fallback=False,
        provider="openai",
        api_key="sk-e2e-test",
        http_post=_make_mock_http_post(assembly_plan),
    )
    assert synth["mode"] == "llm"
    assert synth["fallback_reason"] is None
    g_dict = synth["graph"]
    g_obj = StructuralGraph.model_validate(g_dict)
    assert synth["fidelity_report"]["checked"] is True
    assert synth["fidelity_report"]["passed"] is True, synth["fidelity_report"]
    assert g_dict["metadata"]["gate3_smoke"]["analyze_rc"] == 0
    assert g_dict["metadata"]["gate3_smoke"]["max_disp_mm"] < 5000.0
    assert len(g_obj.links) >= expect_links_min
    assert len(g_obj.openings) >= expect_openings_min

    # 3. OpenSeesPy 3D solver + Eurocodes + bounded auto-repair
    calc = run_graph_analysis_and_checks(g_obj, design_basis=design_basis, auto_repair=True)
    assert calc["analysis"]["backend"] == "openseespy_3d"
    assert calc["status"] == "PASS", f"{slug} failed calc: {[s for s in calc['steps'] if s['status'] != 'PASS']}"
    assert 0.0 < calc["max_utilization"] <= 1.0
    assert not re.search(r"\bACI\b", json.dumps(calc), re.IGNORECASE)

    repaired_graph = calc["repaired_graph"]

    # 4. Generic CAD output (.dxf, _2d.png, scene_3d.json)
    cad = generate_cad_from_graph(repaired_graph, calc, sub_dir / "cad")
    dxf_path = Path(cad["dxf_path"])
    png_path = Path(cad["png_2d_path"])
    scene_path = Path(cad["scene_3d_path"])
    assert dxf_path.is_file() and dxf_path.stat().st_size > 1000
    assert png_path.is_file() and png_path.stat().st_size > 5000
    assert scene_path.is_file()
    doc = ezdxf.readfile(str(dxf_path))
    assert not doc.audit().errors

    # 5. IFC4X3_ADD2 export & reload check
    ifc_res = export_graph_to_ifc4x3(repaired_graph, design_basis, calc, sub_dir / f"{slug}.ifc")
    ifc_path = Path(ifc_res["ifc_path"])
    assert ifc_path.is_file()
    assert ifc_res["facility_entity"] == expect_facility
    reloaded = ifcopenshell.open(str(ifc_path))
    assert reloaded.schema.startswith("IFC4X3")
    assert ifc_res["validation"]["legacy_IfcBuildingElement_count"] == 0
    assert len(reloaded.by_type("IfcProduct")) >= 4
    if expect_openings_min > 0:
        assert len(reloaded.by_type("IfcOpeningElement")) >= expect_openings_min
        assert len(reloaded.by_type("IfcRelVoidsElement")) >= expect_openings_min

    # 6. Print-grade PDF dossier
    pdf_path = generate_calculation_pdf(design_basis, repaired_graph, calc, sub_dir / f"{slug}_report.pdf", mode="llm")
    assert pdf_path.is_file()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 2
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert full_text.strip()
    assert "$" not in full_text, f"Stray '$' math delimiter leaked into PDF for {slug}"
    assert "4+ storeys mm" not in full_text
    assert "IfcBuildingElement" not in full_text
    assert "Fidelity Contract" in full_text
    assert not re.search(r"\bACI\b", full_text, re.IGNORECASE)

    return {
        "inquiry": inq_locked,
        "synth": synth,
        "calc": calc,
        "cad": cad,
        "ifc": ifc_res,
        "pdf_path": str(pdf_path),
        "pdf_pages": len(reader.pages),
    }


def test_unseen_structure_1_six_storey_rc_apartment(tmp_path: Path) -> None:
    brief = (
        "Design a 6-storey reinforced concrete residential apartment building, 3x2 bays "
        "(15000 x 9000 mm plan), C30/37 concrete and B500B rebar, central shear core wall, "
        "stairwell slab cutouts, pile_group foundations, q_allow_kpa 180."
    )
    inquiry_payload = {
        "project_summary": "6-storey RC apartment building (3x2 bays, 15000 x 9000 mm) on pile_group foundations.",
        "ifc_facility_type": "IfcBuilding",
        "governing_codes": ["EN 1990:2002", "EN 1991-1-1:2002", "KS EN 1992-1-1:2004/NA:2025", "EN 1997-1:2004", "EN 1998-1:2004"],
        "questions": [
            {"id": "num_storeys", "question": "Number of storeys?", "input_type": "choice", "unit": "mm", "options": ["3 storeys", "4+ storeys", "6 storeys"], "suggested_si_default": "6 storeys", "maps_to_param": "storeys", "eurocode_basis": "EN 1990"},
            {"id": "clear_height_mm", "question": "Typical floor-to-floor height (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 3000, "maps_to_param": "storey_height_mm", "eurocode_basis": "KNBC 2024"},
            {"id": "concrete_grade", "question": "Concrete strength class?", "input_type": "choice", "unit": "", "options": ["C25/30", "C30/37"], "suggested_si_default": "C30/37", "maps_to_param": "fck", "eurocode_basis": "KS EN 1992-1-1 §3.1"},
            {"id": "foundation_type", "question": "Foundation system?", "input_type": "choice", "unit": "", "options": ["pad_footing", "pile_group"], "suggested_si_default": "pile_group", "maps_to_param": "foundation_system", "eurocode_basis": "EN 1997-1 §7"},
            {"id": "q_allow", "question": "Allowable bearing pressure (kPa)?", "input_type": "number", "unit": "kPa", "suggested_si_default": 180, "maps_to_param": "q_allow", "eurocode_basis": "EN 1997-1 §6.5"},
        ],
        "si_parameters": [
            {"key": "q_allow", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": 180, "source": "user_answer", "rationale": "EN 1997-1"},
            {"key": "fck", "label": "Concrete fck", "unit": "MPa", "value": 30, "source": "derived_si", "rationale": "C30/37"},
        ],
    }

    levels = [{"id": f"L{i}", "label": f"Level {i}", "elevation_mm": i * 3000, "ifc_container_type": "IfcBuildingStorey"} for i in range(7)]
    ops: list[dict[str, Any]] = [
        {
            "op": "define_grid",
            "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 5000}, {"label": "C", "coord_mm": 10000}, {"label": "D", "coord_mm": 15000}],
            "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 4500}, {"label": "3", "coord_mm": 9000}],
            "levels": levels,
        },
        {
            "op": "populate_frame_grid",
            "column_section_ref": "RECT 450x450",
            "beam_x_section_ref": "RECT 300x550",
            "beam_y_section_ref": "RECT 300x550",
            "material_id": "CONC_MAIN",
            "include_slabs": False,
        },
    ]
    slab_ids: list[str] = []
    for k in range(1, 7):
        sid = f"SLAB_L{k}"
        slab_ids.append(sid)
        ops.append({
            "op": "surface_panel",
            "id": sid,
            "boundary_refs": [f"A:1:L{k}", f"D:1:L{k}", f"D:3:L{k}", f"A:3:L{k}"],
            "thickness_mm": 180,
            "material_id": "CONC_MAIN",
            "role": "slab",
            "behavior": "shell",
            "openings": [{"id": f"STAIR_L{k}", "u_mm": 6000, "v_mm": 1200, "width_mm": 2200, "height_mm": 2800, "label": f"Stairwell L{k}"}],
            "mesh_nx": 6,
            "mesh_ny": 4,
            "ifc_entity": "IfcSlab",
            "ifc_predefined_type": "FLOOR",
        })
        ops.append({
            "op": "surface_panel",
            "id": f"CORE_L{k}",
            "boundary_refs": [f"B:2:L{k-1}", f"C:2:L{k-1}", f"C:2:L{k}", f"B:2:L{k}"],
            "thickness_mm": 250,
            "material_id": "CONC_MAIN",
            "role": "wall",
            "behavior": "shell",
            "mesh_nx": 4,
            "mesh_ny": 3,
            "ifc_entity": "IfcWall",
            "ifc_predefined_type": "SHEAR",
        })

    ground_refs = [f"{ax}:{ay}:L0" for ax in ("A", "B", "C", "D") for ay in ("1", "2", "3")]
    ops.extend([
        {
            "op": "place_support",
            "id": "PILE_FND",
            "target_refs": ground_refs,
            "support_type": "pile_group",
            "allowable_bearing_kpa": 180,
            "dimensions_mm": [1800, 1800, 700],
            "pile_count": 4,
            "pile_diameter_mm": 450,
            "pile_length_mm": 10000,
            "ifc_entity": "IfcPile",
        },
        {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
        {"op": "apply_load", "id": "LD_Q_SLAB", "load_case": "Qk", "target_type": "surface", "target_refs": slab_ids, "pressure_surface_kpa": 2.5},
        {"op": "apply_load", "id": "LD_W_LAT", "load_case": "Wk", "target_type": "node", "target_refs": [f"A:2:L{i}" for i in range(1, 7)], "point_force_kn": [6.0, 0.0, 0.0]},
        {"op": "add_annotation", "kind": "fire", "label": "Fire Resistance", "value": "R90", "code_ref": "EN 1992-1-2"},
    ])

    plan = {
        "title": "6-Storey RC Apartment Building (15000 x 9000 x 18000 mm)",
        "summary": "6-storey 3x2 bay C30/37 RC frame with central shear core, stairwell slab voids, and pile groups.",
        "typology": "rc_multistorey_apartment",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"CONC_MAIN": {"grade": "C30/37"}},
        "operations": ops,
    }
    res = _verify_full_pipeline(
        tmp_path,
        slug="e2e_6storey_rc_apartment",
        brief=brief,
        inquiry_payload=inquiry_payload,
        answers={"num_storeys": "6 storeys", "clear_height_mm": 3000, "concrete_grade": "C30/37", "foundation_type": "pile_group", "q_allow": 180},
        assembly_plan=plan,
        expect_openings_min=6,
        expect_facility="IfcBuilding",
    )
    assert res["synth"]["fidelity_report"]["storey_count"] == 6
    assert abs(res["synth"]["fidelity_report"]["span_z_mm"] - 18000.0) < 10.0


def test_unseen_structure_2_sliding_steel_gate(tmp_path: Path) -> None:
    brief = (
        "Design a 4000 x 2100 mm sliding steel gate in S275 with RHS perimeter frame, "
        "SHS vertical pickets at 120 mm spacing, roller_guide carriage links, pinned_hinge top guides, "
        "and concrete pad plinths."
    )
    inquiry_payload = {
        "project_summary": "4000 x 2100 mm S275 sliding steel gate with SHS pickets @ 120 mm and roller carriage.",
        "ifc_facility_type": "IfcFacility",
        "governing_codes": ["EN 1990:2002", "EN 1991-1-4:2005", "EN 1993-1-1:2005", "EN 1997-1:2004"],
        "questions": [
            {"id": "clear_span_mm", "question": "Clear opening width (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 4000, "maps_to_param": "clear_span_mm", "eurocode_basis": "Design Brief"},
            {"id": "clear_height_mm", "question": "Gate height (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 2100, "maps_to_param": "clear_height_mm", "eurocode_basis": "EN 1991-1-4 §7.4"},
            {"id": "steel_grade", "question": "Steel grade?", "input_type": "choice", "unit": "", "options": ["S235", "S275", "S355"], "suggested_si_default": "S275", "maps_to_param": "fy_mpa", "eurocode_basis": "EN 10025"},
            {"id": "foundation_type", "question": "Plinth foundation?", "input_type": "choice", "unit": "", "options": ["pad_footing", "strip_footing"], "suggested_si_default": "pad_footing", "maps_to_param": "foundation_type", "eurocode_basis": "EN 1997-1"},
        ],
        "si_parameters": [{"key": "clear_span_mm", "label": "Clear Opening", "unit": "mm", "value": 4000, "source": "user_answer", "rationale": "Brief"}],
    }

    plan = {
        "title": "4000 x 2100 mm Sliding Steel Gate (S275)",
        "summary": "RHS 100x50x4 perimeter leaf, SHS 25x25x1.5 pickets @ 120 mm, roller_guide bottom carriages and braced guide posts.",
        "typology": "sliding_steel_gate",
        "ifc_facility_type": "IfcFacility",
        "material_defs": {"STEEL": {"grade": "S275"}},
        "operations": [
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "GL_B0", "x_mm": 0, "y_mm": 0, "z_mm": 120, "port_type": "ROLLER_TRACK"},
                    {"id": "GL_B1", "x_mm": 4000, "y_mm": 0, "z_mm": 120, "port_type": "ROLLER_TRACK"},
                    {"id": "GL_T0", "x_mm": 0, "y_mm": 0, "z_mm": 2100, "port_type": "HINGE_PIN"},
                    {"id": "GL_T1", "x_mm": 4000, "y_mm": 0, "z_mm": 2100, "port_type": "HINGE_PIN"},
                    {"id": "TK_0", "x_mm": 0, "y_mm": 0, "z_mm": 120, "restraint": "fixed", "port_type": "BASE_BEARING"},
                    {"id": "TK_1", "x_mm": 4000, "y_mm": 0, "z_mm": 120, "restraint": "fixed", "port_type": "BASE_BEARING"},
                    {"id": "GP_B0", "x_mm": 0, "y_mm": 250, "z_mm": 0, "restraint": "fixed"},
                    {"id": "GP_B1", "x_mm": 4000, "y_mm": 250, "z_mm": 0, "restraint": "fixed"},
                    {"id": "GP_T0", "x_mm": 0, "y_mm": 250, "z_mm": 2100},
                    {"id": "GP_T1", "x_mm": 4000, "y_mm": 250, "z_mm": 2100},
                ],
            },
            # Gate leaf perimeter + diagonal brace
            {"op": "span_member", "id": "RAIL_BOT", "group": "GATE_RAIL", "start_ref": "GL_B0", "end_ref": "GL_B1", "section_ref": "RHS 100x50x4.0", "material_id": "STEEL", "role": "rail", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "RAIL_TOP", "group": "GATE_RAIL", "start_ref": "GL_T0", "end_ref": "GL_T1", "section_ref": "RHS 80x40x4.0", "material_id": "STEEL", "role": "rail", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "STILE_L", "group": "STILE", "start_ref": "GL_B0", "end_ref": "GL_T0", "section_ref": "RHS 80x40x4.0", "material_id": "STEEL", "role": "post", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "STILE_R", "group": "STILE", "start_ref": "GL_B1", "end_ref": "GL_T1", "section_ref": "RHS 80x40x4.0", "material_id": "STEEL", "role": "post", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "DIAG_1", "group": "BRACE", "start_ref": "GL_B0", "end_ref": "GL_T1", "section_ref": "SHS 40x40x2.5", "material_id": "STEEL", "role": "bracing", "end_release": "pinned", "ifc_entity": "IfcMember"},
            # Repeat linear pickets every 120 mm along gate leaf
            {"op": "repeat_linear", "id_prefix": "PICKET", "start_ref": [120, 0, 120], "end_ref": [120, 0, 2100], "total_vec_mm": [3760, 0, 0], "max_spacing_mm": 120, "section_ref": "SHS 25x25x1.5", "material_id": "STEEL", "role": "picket", "group": "PICKETS", "ifc_entity": "IfcMember"},
            # Fixed guide portal posts braced to track nodes
            {"op": "span_member", "id": "GPOST_0", "group": "GUIDE_POST", "start_ref": "GP_B0", "end_ref": "GP_T0", "section_ref": "SHS 100x100x5.0", "material_id": "STEEL", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "GPOST_1", "group": "GUIDE_POST", "start_ref": "GP_B1", "end_ref": "GP_T1", "section_ref": "SHS 100x100x5.0", "material_id": "STEEL", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "STRUT_L", "group": "GUIDE_STRUT", "start_ref": "GP_T0", "end_ref": "TK_0", "section_ref": "SHS 60x60x3.0", "material_id": "STEEL", "role": "bracing", "ifc_entity": "IfcMember"},
            {"op": "span_member", "id": "STRUT_R", "group": "GUIDE_STRUT", "start_ref": "GP_T1", "end_ref": "TK_1", "section_ref": "SHS 60x60x3.0", "material_id": "STEEL", "role": "bracing", "ifc_entity": "IfcMember"},
            # Roller guide carriages & top pinned guide links (note: axial lock stiffness kx=12 kN/mm on drive stop RL_0)
            {"op": "connection_link", "id": "RL_0", "node_a": "GL_B0", "node_b": "TK_0", "link_type": "roller_guide", "port_a": "ROLLER_TRACK", "port_b": "BASE_BEARING", "axis": "x", "kx_kn_mm": 15.0, "ky_kn_mm": 250.0, "kz_kn_mm": 600.0},
            {"op": "connection_link", "id": "RL_1", "node_a": "GL_B1", "node_b": "TK_1", "link_type": "roller_guide", "port_a": "ROLLER_TRACK", "port_b": "BASE_BEARING", "axis": "x", "kx_kn_mm": 2.0, "ky_kn_mm": 250.0, "kz_kn_mm": 600.0},
            {"op": "connection_link", "id": "GUIDE_H0", "node_a": "GL_T0", "node_b": "GP_T0", "link_type": "pinned_hinge", "kx_kn_mm": 1.0, "ky_kn_mm": 200.0, "kz_kn_mm": 50.0},
            {"op": "connection_link", "id": "GUIDE_H1", "node_a": "GL_T1", "node_b": "GP_T1", "link_type": "pinned_hinge", "kx_kn_mm": 1.0, "ky_kn_mm": 200.0, "kz_kn_mm": 50.0},
            {"op": "place_support", "id": "PLINTH", "target_refs": ["TK_0", "TK_1", "GP_B0", "GP_B1"], "support_type": "pad_footing", "allowable_bearing_kpa": 150, "dimensions_mm": [700, 700, 500], "ifc_entity": "IfcFooting"},
            {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
            {"op": "apply_load", "id": "LD_W", "load_case": "Wk", "target_type": "member", "target_refs": ["STILE_L", "STILE_R", "RAIL_TOP"], "udl_member_kn_m": [0.0, 0.35, 0.0]},
            {"op": "add_annotation", "kind": "wind", "label": "Net Gate Solidity / Porosity Ratio", "value": "0.22 solid (78% open)", "code_ref": "EN 1991-1-4 §7.4", "anchor_refs": ["GL_T0"]},
        ],
    }
    res = _verify_full_pipeline(
        tmp_path,
        slug="e2e_sliding_steel_gate",
        brief=brief,
        inquiry_payload=inquiry_payload,
        answers={"clear_span_mm": 4000, "clear_height_mm": 2100, "steel_grade": "S275", "foundation_type": "pad_footing"},
        assembly_plan=plan,
        expect_links_min=4,
        expect_facility="IfcFacility",
    )
    pickets = [m for m in res["calc"]["repaired_graph"]["members"] if m["role"] == "picket"]
    assert len(pickets) >= 30


def test_unseen_structure_3_stacked_iso_container_house(tmp_path: Path) -> None:
    brief = (
        "Design a 2-storey stacked 20 ft ISO 668 shipping container house (6058 x 2438 x 5182 mm), "
        "S355 corner posts and rails, orthotropic corrugated wall and roof panels with door and window cutouts, "
        "twist_lock corner connections, and concrete pad pedestals."
    )
    inquiry_payload = {
        "project_summary": "2-storey stacked 20 ft ISO 668 modular container residence (6058 x 2438 x 5182 mm, S355).",
        "ifc_facility_type": "IfcBuilding",
        "governing_codes": ["EN 1990:2002", "EN 1991-1-1:2002", "EN 1993-1-1:2005", "EN 1997-1:2004"],
        "questions": [
            {"id": "num_storeys", "question": "Number of stacked container storeys?", "input_type": "choice", "unit": "", "options": ["1 storey", "2 storeys"], "suggested_si_default": "2 storeys", "maps_to_param": "num_storeys", "eurocode_basis": "ISO 668"},
            {"id": "steel_grade", "question": "Container frame steel grade?", "input_type": "choice", "unit": "", "options": ["S275", "S355"], "suggested_si_default": "S355", "maps_to_param": "fy_mpa", "eurocode_basis": "ISO 1496 / EN 10025"},
            {"id": "foundation_type", "question": "Pedestal foundation?", "input_type": "choice", "unit": "", "options": ["pad_footing", "strip_footing"], "suggested_si_default": "pad_footing", "maps_to_param": "foundation_type", "eurocode_basis": "EN 1997-1"},
            {"id": "live_load_kpa", "question": "Floor imposed load (kPa)?", "input_type": "number", "unit": "kPa", "suggested_si_default": 2.0, "maps_to_param": "live_load_kpa", "eurocode_basis": "EN 1991-1-1"},
        ],
        "si_parameters": [{"key": "fy_mpa", "label": "Yield Strength", "unit": "MPa", "value": 355, "source": "user_answer", "rationale": "S355 Corten"}],
    }

    Lx, Ly, Hz = 6058, 2438, 2591
    plan = {
        "title": "2-Storey Stacked 20ft ISO 668 Container House",
        "summary": "Two stacked 20 ft ISO 668 modules joined via 4 corner twist_lock links, corrugated orthotropic walls with window/door cutouts, and concrete pedestals.",
        "typology": "iso668_stacked_container_house",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"CORTEN": {"grade": "S355"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "X0", "coord_mm": 0}, {"label": "X1", "coord_mm": Lx}],
                "y_axes": [{"label": "Y0", "coord_mm": 0}, {"label": "Y1", "coord_mm": Ly}],
                "levels": [
                    {"id": "L0", "elevation_mm": 0, "ifc_container_type": "IfcBuildingStorey"},
                    {"id": "L1", "elevation_mm": Hz, "ifc_container_type": "IfcBuildingStorey"},
                    {"id": "L2", "elevation_mm": Hz * 2, "ifc_container_type": "IfcBuildingStorey"},
                ],
            },
            # Separate upper-container bottom corner nodes at z=2591 for twist-lock connection_links
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "U00", "x_mm": 0, "y_mm": 0, "z_mm": Hz, "port_type": "CORNER_TWIST_LOCK"},
                    {"id": "U10", "x_mm": Lx, "y_mm": 0, "z_mm": Hz, "port_type": "CORNER_TWIST_LOCK"},
                    {"id": "U11", "x_mm": Lx, "y_mm": Ly, "z_mm": Hz, "port_type": "CORNER_TWIST_LOCK"},
                    {"id": "U01", "x_mm": 0, "y_mm": Ly, "z_mm": Hz, "port_type": "CORNER_TWIST_LOCK"},
                ],
            },
            # Lower container (L0 -> L1)
            {"op": "span_member", "id": "LC00", "group": "ISO_POST", "start_ref": "X0:Y0:L0", "end_ref": "X0:Y0:L1", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "LC10", "group": "ISO_POST", "start_ref": "X1:Y0:L0", "end_ref": "X1:Y0:L1", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "LC11", "group": "ISO_POST", "start_ref": "X1:Y1:L0", "end_ref": "X1:Y1:L1", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "LC01", "group": "ISO_POST", "start_ref": "X0:Y1:L0", "end_ref": "X0:Y1:L1", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "LB_S", "group": "ISO_RAIL", "start_ref": "X0:Y0:L0", "end_ref": "X1:Y0:L0", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LB_N", "group": "ISO_RAIL", "start_ref": "X0:Y1:L0", "end_ref": "X1:Y1:L0", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LB_W", "group": "ISO_RAIL", "start_ref": "X0:Y0:L0", "end_ref": "X0:Y1:L0", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LB_E", "group": "ISO_RAIL", "start_ref": "X1:Y0:L0", "end_ref": "X1:Y1:L0", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LT_S", "group": "ISO_RAIL", "start_ref": "X0:Y0:L1", "end_ref": "X1:Y0:L1", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LT_N", "group": "ISO_RAIL", "start_ref": "X0:Y1:L1", "end_ref": "X1:Y1:L1", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LT_W", "group": "ISO_RAIL", "start_ref": "X0:Y0:L1", "end_ref": "X0:Y1:L1", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "LT_E", "group": "ISO_RAIL", "start_ref": "X1:Y0:L1", "end_ref": "X1:Y1:L1", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            # Upper container (Uxx @ L1 -> L2)
            {"op": "span_member", "id": "UC00", "group": "ISO_POST", "start_ref": "U00", "end_ref": "X0:Y0:L2", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "UC10", "group": "ISO_POST", "start_ref": "U10", "end_ref": "X1:Y0:L2", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "UC11", "group": "ISO_POST", "start_ref": "U11", "end_ref": "X1:Y1:L2", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "UC01", "group": "ISO_POST", "start_ref": "U01", "end_ref": "X0:Y1:L2", "section_ref": "SHS 150x150x6.3", "material_id": "CORTEN", "role": "column", "ifc_entity": "IfcColumn"},
            {"op": "span_member", "id": "UB_S", "group": "ISO_RAIL", "start_ref": "U00", "end_ref": "U10", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UB_N", "group": "ISO_RAIL", "start_ref": "U01", "end_ref": "U11", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UB_W", "group": "ISO_RAIL", "start_ref": "U00", "end_ref": "U01", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UB_E", "group": "ISO_RAIL", "start_ref": "U10", "end_ref": "U11", "section_ref": "RHS 140x70x5.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UT_S", "group": "ISO_RAIL", "start_ref": "X0:Y0:L2", "end_ref": "X1:Y0:L2", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UT_N", "group": "ISO_RAIL", "start_ref": "X0:Y1:L2", "end_ref": "X1:Y1:L2", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UT_W", "group": "ISO_RAIL", "start_ref": "X0:Y0:L2", "end_ref": "X0:Y1:L2", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            {"op": "span_member", "id": "UT_E", "group": "ISO_RAIL", "start_ref": "X1:Y0:L2", "end_ref": "X1:Y1:L2", "section_ref": "RHS 120x60x4.0", "material_id": "CORTEN", "role": "beam"},
            # Cross-bearers repeated linearly along floor L0 & L1
            {"op": "repeat_linear", "id_prefix": "XBEAR_L0", "start_ref": [600, 0, 0], "end_ref": [600, Ly, 0], "total_vec_mm": [4858, 0, 0], "max_spacing_mm": 610, "section_ref": "PFC 150x75", "material_id": "CORTEN", "role": "joist", "group": "CROSS_BEARER"},
            # Corrugated orthotropic wall & roof panels with door/window cutouts
            {
                "op": "surface_panel",
                "id": "WALL_FRONT_L0",
                "boundary_refs": ["X0:Y0:L0", "X1:Y0:L0", "X1:Y0:L1", "X0:Y0:L1"],
                "thickness_mm": 2.0,
                "material_id": "CORTEN",
                "role": "wall",
                "behavior": "orthotropic_shell",
                "orthotropic_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
                "openings": [{"id": "DOOR_1", "u_mm": 800, "v_mm": 100, "width_mm": 1000, "height_mm": 2100, "label": "Entry Door"}],
                "mesh_nx": 6,
                "mesh_ny": 4,
                "ifc_entity": "IfcWall",
            },
            {
                "op": "surface_panel",
                "id": "WALL_FRONT_L1",
                "boundary_refs": ["U00", "U10", "X1:Y0:L2", "X0:Y0:L2"],
                "thickness_mm": 2.0,
                "material_id": "CORTEN",
                "role": "wall",
                "behavior": "orthotropic_shell",
                "orthotropic_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
                "openings": [{"id": "WIN_1", "u_mm": 1600, "v_mm": 900, "width_mm": 1800, "height_mm": 1100, "label": "Living Window"}],
                "mesh_nx": 6,
                "mesh_ny": 4,
                "ifc_entity": "IfcWall",
            },
            {
                "op": "surface_panel",
                "id": "ROOF_L2",
                "boundary_refs": ["X0:Y0:L2", "X1:Y0:L2", "X1:Y1:L2", "X0:Y1:L2"],
                "thickness_mm": 2.0,
                "material_id": "CORTEN",
                "role": "roof",
                "behavior": "orthotropic_shell",
                "mesh_nx": 6,
                "mesh_ny": 3,
                "ifc_entity": "IfcRoof",
            },
            # 4 ISO 1161 corner twist-locks joining L1 to Uxx
            {"op": "connection_link", "id": "TL00", "node_a": "X0:Y0:L1", "node_b": "U00", "link_type": "twist_lock", "port_a": "CORNER_TWIST_LOCK", "port_b": "CORNER_TWIST_LOCK", "kx_kn_mm": 120, "ky_kn_mm": 120, "kz_kn_mm": 800, "cap_tension_kn": 150, "cap_compression_kn": 800, "cap_shear_kn": 120},
            {"op": "connection_link", "id": "TL10", "node_a": "X1:Y0:L1", "node_b": "U10", "link_type": "twist_lock", "port_a": "CORNER_TWIST_LOCK", "port_b": "CORNER_TWIST_LOCK", "kx_kn_mm": 120, "ky_kn_mm": 120, "kz_kn_mm": 800, "cap_tension_kn": 150, "cap_compression_kn": 800, "cap_shear_kn": 120},
            {"op": "connection_link", "id": "TL11", "node_a": "X1:Y1:L1", "node_b": "U11", "link_type": "twist_lock", "port_a": "CORNER_TWIST_LOCK", "port_b": "CORNER_TWIST_LOCK", "kx_kn_mm": 120, "ky_kn_mm": 120, "kz_kn_mm": 800, "cap_tension_kn": 150, "cap_compression_kn": 800, "cap_shear_kn": 120},
            {"op": "connection_link", "id": "TL01", "node_a": "X0:Y1:L1", "node_b": "U01", "link_type": "twist_lock", "port_a": "CORNER_TWIST_LOCK", "port_b": "CORNER_TWIST_LOCK", "kx_kn_mm": 120, "ky_kn_mm": 120, "kz_kn_mm": 800, "cap_tension_kn": 150, "cap_compression_kn": 800, "cap_shear_kn": 120},
            {"op": "place_support", "id": "PED", "target_refs": ["X0:Y0:L0", "X1:Y0:L0", "X1:Y1:L0", "X0:Y1:L0"], "support_type": "pad_footing", "allowable_bearing_kpa": 150, "dimensions_mm": [800, 800, 450]},
            {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
            {"op": "apply_load", "id": "LD_Q_ROOF", "load_case": "Qk", "target_type": "surface", "target_refs": ["ROOF_L2"], "pressure_surface_kpa": 0.75},
            {"op": "apply_load", "id": "LD_Q_FLOOR", "load_case": "Qk", "target_type": "member", "target_refs": ["UB_S", "UB_N"], "udl_member_kn_m": [0.0, 0.0, -3.5]},
            {"op": "add_annotation", "kind": "modular", "label": "ISO 668 / ISO 1161 Corner Twist-Lock", "value": "Tension 150 kN / Shear 120 kN", "code_ref": "EN 1993-1-8", "anchor_refs": ["U00"]},
        ],
    }
    res = _verify_full_pipeline(
        tmp_path,
        slug="e2e_stacked_container_house",
        brief=brief,
        inquiry_payload=inquiry_payload,
        answers={"num_storeys": "2 storeys", "steel_grade": "S355", "foundation_type": "pad_footing"},
        assembly_plan=plan,
        expect_openings_min=2,
        expect_links_min=4,
        expect_facility="IfcBuilding",
    )
    assert any(s.behavior == "orthotropic_shell" for s in StructuralGraph.model_validate(res["calc"]["repaired_graph"]).surfaces)


def test_unseen_structure_4_popup_gazebo_canopy(tmp_path: Path) -> None:
    brief = (
        "Design a 3000 x 3000 mm pop-up gazebo canopy with eave height 2100 mm, apex height 3200 mm, "
        "scissor_x perimeter eaves trusses, 4 diagonal hip rafters meeting at central peak strut, "
        "3 closed sidewalls with open front, wind uplift load, and concrete ballast_block anchorage."
    )
    inquiry_payload = {
        "project_summary": "3000 x 3000 mm folding pop-up gazebo canopy (eave 2100 mm, apex 3200 mm) on ballast blocks.",
        "ifc_facility_type": "IfcBuilding",
        "governing_codes": ["EN 1990:2002", "EN 1991-1-4:2005", "EN 1993-1-1:2005", "EN 1997-1:2004"],
        "questions": [
            {"id": "canopy_width_mm", "question": "Gazebo footprint width (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 3000, "maps_to_param": "canopy_width_mm", "eurocode_basis": "EN 1991-1-4 §7.3"},
            {"id": "eaves_height_mm", "question": "Eave height (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 2100, "maps_to_param": "eaves_height_mm", "eurocode_basis": "Clearance"},
            {"id": "apex_height_mm", "question": "Apex peak height (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 3200, "maps_to_param": "apex_height_mm", "eurocode_basis": "Pitch"},
            {"id": "foundation_type", "question": "Ballast / anchorage system?", "input_type": "choice", "unit": "", "options": ["ballast_block", "anchor_peg"], "suggested_si_default": "ballast_block", "maps_to_param": "foundation_type", "eurocode_basis": "EN 1990 EQU"},
        ],
        "si_parameters": [{"key": "apex_height_mm", "label": "Apex Height", "unit": "mm", "value": 3200, "source": "user_answer", "rationale": "Pitch"}],
    }

    plan = {
        "title": "3000 x 3000 mm Pop-Up Gazebo Canopy (Apex 3200 mm)",
        "summary": "SHS 40x40x2.5 corner legs, scissor_x eaves trusses, diagonal hip rafters to apex 3200 mm, 3 fabric sidewalls + open front, ballast_block uplift anchorage.",
        "typology": "popup_gazebo_canopy",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"STEEL": {"grade": "S275"}, "FABRIC": {"grade": "S235"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "X0", "coord_mm": 0}, {"label": "X1", "coord_mm": 3000}],
                "y_axes": [{"label": "Y0", "coord_mm": 0}, {"label": "Y1", "coord_mm": 3000}],
                "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 1700}, {"id": "L2", "elevation_mm": 2100}],
            },
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "PEAK_BOT", "x_mm": 1500, "y_mm": 1500, "z_mm": 2350},
                    {"id": "APEX", "x_mm": 1500, "y_mm": 1500, "z_mm": 3200},
                ],
            },
            # 4 corner legs
            {"op": "span_member", "id": "LEG_00", "group": "LEG", "start_ref": "X0:Y0:L0", "end_ref": "X0:Y0:L2", "section_ref": "SHS 40x40x2.5", "material_id": "STEEL", "role": "column"},
            {"op": "span_member", "id": "LEG_10", "group": "LEG", "start_ref": "X1:Y0:L0", "end_ref": "X1:Y0:L2", "section_ref": "SHS 40x40x2.5", "material_id": "STEEL", "role": "column"},
            {"op": "span_member", "id": "LEG_11", "group": "LEG", "start_ref": "X1:Y1:L0", "end_ref": "X1:Y1:L2", "section_ref": "SHS 40x40x2.5", "material_id": "STEEL", "role": "column"},
            {"op": "span_member", "id": "LEG_01", "group": "LEG", "start_ref": "X0:Y1:L0", "end_ref": "X0:Y1:L2", "section_ref": "SHS 40x40x2.5", "material_id": "STEEL", "role": "column"},
            # 4 perimeter scissor_x eaves trusses between L1 (1700 mm) and L2 (2100 mm)
            {"op": "generate_truss", "id_prefix": "EAVE_S", "start_a": "X0:Y0:L1", "end_a": "X1:Y0:L1", "start_b": "X0:Y0:L2", "end_b": "X1:Y0:L2", "panel_count": 3, "topology": "scissor_x", "chord_section_ref": "RHS 30x20x2.0", "web_section_ref": "RHS 30x20x2.0", "material_id": "STEEL"},
            {"op": "generate_truss", "id_prefix": "EAVE_N", "start_a": "X0:Y1:L1", "end_a": "X1:Y1:L1", "start_b": "X0:Y1:L2", "end_b": "X1:Y1:L2", "panel_count": 3, "topology": "scissor_x", "chord_section_ref": "RHS 30x20x2.0", "web_section_ref": "RHS 30x20x2.0", "material_id": "STEEL"},
            {"op": "generate_truss", "id_prefix": "EAVE_W", "start_a": "X0:Y0:L1", "end_a": "X0:Y1:L1", "start_b": "X0:Y0:L2", "end_b": "X0:Y1:L2", "panel_count": 3, "topology": "scissor_x", "chord_section_ref": "RHS 30x20x2.0", "web_section_ref": "RHS 30x20x2.0", "material_id": "STEEL"},
            {"op": "generate_truss", "id_prefix": "EAVE_E", "start_a": "X1:Y0:L1", "end_a": "X1:Y1:L1", "start_b": "X1:Y0:L2", "end_b": "X1:Y1:L2", "panel_count": 3, "topology": "scissor_x", "chord_section_ref": "RHS 30x20x2.0", "web_section_ref": "RHS 30x20x2.0", "material_id": "STEEL"},
            # 4 diagonal hip rafters + peak strut + bottom tie rafters
            {"op": "span_member", "id": "HIP_00", "group": "HIP", "start_ref": "X0:Y0:L2", "end_ref": "APEX", "section_ref": "SHS 30x30x2.0", "material_id": "STEEL", "role": "rafter"},
            {"op": "span_member", "id": "HIP_10", "group": "HIP", "start_ref": "X1:Y0:L2", "end_ref": "APEX", "section_ref": "SHS 30x30x2.0", "material_id": "STEEL", "role": "rafter"},
            {"op": "span_member", "id": "HIP_11", "group": "HIP", "start_ref": "X1:Y1:L2", "end_ref": "APEX", "section_ref": "SHS 30x30x2.0", "material_id": "STEEL", "role": "rafter"},
            {"op": "span_member", "id": "HIP_01", "group": "HIP", "start_ref": "X0:Y1:L2", "end_ref": "APEX", "section_ref": "SHS 30x30x2.0", "material_id": "STEEL", "role": "rafter"},
            {"op": "span_member", "id": "TIE_00", "group": "TIE", "start_ref": "X0:Y0:L2", "end_ref": "PEAK_BOT", "section_ref": "SHS 25x25x1.5", "material_id": "STEEL", "role": "tie_beam"},
            {"op": "span_member", "id": "TIE_10", "group": "TIE", "start_ref": "X1:Y0:L2", "end_ref": "PEAK_BOT", "section_ref": "SHS 25x25x1.5", "material_id": "STEEL", "role": "tie_beam"},
            {"op": "span_member", "id": "TIE_11", "group": "TIE", "start_ref": "X1:Y1:L2", "end_ref": "PEAK_BOT", "section_ref": "SHS 25x25x1.5", "material_id": "STEEL", "role": "tie_beam"},
            {"op": "span_member", "id": "TIE_01", "group": "TIE", "start_ref": "X0:Y1:L2", "end_ref": "PEAK_BOT", "section_ref": "SHS 25x25x1.5", "material_id": "STEEL", "role": "tie_beam"},
            {"op": "span_member", "id": "PEAK_STRUT", "group": "STRUT", "start_ref": "PEAK_BOT", "end_ref": "APEX", "section_ref": "SHS 30x30x2.0", "material_id": "STEEL", "role": "post"},
            # 3 sidewalls + roof membrane (front y=0 left open)
            {"op": "surface_panel", "id": "SIDE_BACK", "boundary_refs": ["X0:Y1:L0", "X1:Y1:L0", "X1:Y1:L2", "X0:Y1:L2"], "thickness_mm": 4.0, "material_id": "FABRIC", "role": "wall", "behavior": "membrane", "ifc_entity": "IfcWall"},
            {"op": "surface_panel", "id": "SIDE_WEST", "boundary_refs": ["X0:Y0:L0", "X0:Y1:L0", "X0:Y1:L2", "X0:Y0:L2"], "thickness_mm": 4.0, "material_id": "FABRIC", "role": "wall", "behavior": "membrane", "ifc_entity": "IfcWall"},
            {"op": "surface_panel", "id": "SIDE_EAST", "boundary_refs": ["X1:Y0:L0", "X1:Y1:L0", "X1:Y1:L2", "X1:Y0:L2"], "thickness_mm": 4.0, "material_id": "FABRIC", "role": "wall", "behavior": "membrane", "ifc_entity": "IfcWall"},
            {"op": "surface_panel", "id": "CANOPY_ROOF_S", "boundary_refs": ["X0:Y0:L2", "X1:Y0:L2", "APEX"], "thickness_mm": 4.0, "material_id": "FABRIC", "role": "roof", "behavior": "membrane", "ifc_entity": "IfcRoof"},
            # Ballast blocks at all 4 legs for wind uplift EQU
            {"op": "place_support", "id": "BALLAST", "target_refs": ["X0:Y0:L0", "X1:Y0:L0", "X1:Y1:L0", "X0:Y1:L0"], "support_type": "ballast_block", "dimensions_mm": [600, 600, 350], "uplift_capacity_kn": 8.0, "sliding_friction_mu": 0.45, "ifc_entity": "IfcFooting"},
            {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
            {"op": "apply_load", "id": "LD_W_UP", "load_case": "Wk", "target_type": "surface", "target_refs": ["CANOPY_ROOF_S"], "pressure_surface_kpa": -0.45},
            {"op": "apply_load", "id": "LD_W_LAT", "load_case": "Wk", "target_type": "node", "target_refs": ["X0:Y1:L2", "X1:Y1:L2"], "point_force_kn": [0.0, -1.2, 0.5]},
            {"op": "add_annotation", "kind": "anchorage", "label": "Open Front Wind Uplift & Ballast Block Check", "value": "Cpe=-0.9 uplift + ballast EQU", "code_ref": "EN 1991-1-4 §7.3", "anchor_refs": ["APEX"]},
        ],
    }
    res = _verify_full_pipeline(
        tmp_path,
        slug="e2e_popup_gazebo",
        brief=brief,
        inquiry_payload=inquiry_payload,
        answers={"canopy_width_mm": 3000, "eaves_height_mm": 2100, "apex_height_mm": 3200, "foundation_type": "ballast_block"},
        assembly_plan=plan,
        expect_facility="IfcBuilding",
    )
    assert any("EQU" in s["code_clause"] or "ballast" in s["title"].lower() for s in res["calc"]["steps"])


def test_unseen_structure_5_nyaburu_stream_bridge_and_rag_cleanliness(tmp_path: Path) -> None:
    brief = (
        "Design a 4.0 m span single-span reinforced concrete and steel composite stream road bridge "
        "crossing Nyaburu Stream in Rongo for local road traffic, footings below 1500 mm scour depth, "
        "elastomeric_bearing links, RC deck slab, kerbs, and flood freeboard annotations."
    )
    # First verify multi-facet RAG avoids EN 1991-4 / EN 1998-4 silo contamination when live corpus is present
    corpus_dir = Path("docs/Eurocodes")
    if corpus_dir.is_dir():
        hits = retrieve_multi_facet(brief, corpus_dir=corpus_dir, top_k_total=6)
        assert hits, "Expected Eurocode RAG hits on live corpus for Nyaburu bridge"
        sources_txt = " ".join(str(h.get("doc_name") or h.get("source_file") or "") for h in hits)
        assert "1991-4" not in sources_txt and "1998-4" not in sources_txt, f"Silo/tank docs leaked into bridge RAG: {sources_txt}"
        assert any(tag in sources_txt for tag in ("1990", "1991-2", "1992-2", "1993-2", "1997")), f"Expected bridge/action Eurocodes, got {sources_txt}"

    inquiry_payload = {
        "project_summary": "4.0 m clear-span stream road bridge in Nyaburu, Rongo with 1500 mm scour footings and elastomeric bearings.",
        "ifc_facility_type": "IfcBridge",
        "governing_codes": ["EN 1990:2002", "EN 1991-2:2003", "EN 1992-2:2005", "EN 1993-2:2006", "EN 1997-1:2004", "Kenya Roads Design Manual"],
        "questions": [
            {"id": "clear_span_mm", "question": "Bridge clear span (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 4000, "maps_to_param": "clear_span_mm", "eurocode_basis": "Kenya RDM"},
            {"id": "carriageway_width_mm", "question": "Deck carriageway width (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 4200, "maps_to_param": "carriageway_width_mm", "eurocode_basis": "EN 1991-2"},
            {"id": "scour_depth_mm", "question": "Hydraulic scour embedment below bed (mm)?", "input_type": "number", "unit": "mm", "suggested_si_default": 1500, "maps_to_param": "scour_depth_mm", "eurocode_basis": "Kenya RDM Hydrology"},
            {"id": "bearing_type", "question": "Abutment bearing link type?", "input_type": "choice", "unit": "", "options": ["elastomeric_bearing", "pot_bearing"], "suggested_si_default": "elastomeric_bearing", "maps_to_param": "bearing_type", "eurocode_basis": "EN 1337"},
        ],
        "si_parameters": [
            {"key": "clear_span_mm", "label": "Clear Span", "unit": "mm", "value": 4000, "source": "user_answer", "rationale": "Site survey"},
            {"key": "scour_depth_mm", "label": "Scour Depth", "unit": "mm", "value": 1500, "source": "user_answer", "rationale": "Hydrology"},
        ],
    }

    plan = {
        "title": "Nyaburu Rongo 4.0 m Stream Road Bridge",
        "summary": "4.0 m composite deck bridge on RC abutments founded 1500 mm below stream bed with elastomeric_bearing seats and kerbs.",
        "typology": "stream_road_bridge",
        "ifc_facility_type": "IfcBridge",
        "material_defs": {"CONC": {"grade": "C30/37"}, "STEEL": {"grade": "S355"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "W", "coord_mm": 0}, {"label": "E", "coord_mm": 4400}],
                "y_axes": [{"label": "S", "coord_mm": 0}, {"label": "N", "coord_mm": 4200}],
                "levels": [
                    {"id": "FND", "label": "Below Scour Foundation", "elevation_mm": 0, "ifc_container_type": "IfcBridgePart"},
                    {"id": "SEAT", "label": "Abutment Bearing Seat", "elevation_mm": 2700, "ifc_container_type": "IfcBridgePart"},
                    {"id": "DECK", "label": "Road Deck Level", "elevation_mm": 2950, "ifc_container_type": "IfcBridgePart"},
                ],
            },
            # Separate superstructure bearing nodes at z=2700 joined to substructure SEAT via elastomeric_bearing
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "DK_WS", "x_mm": 0, "y_mm": 0, "z_mm": 2700, "port_type": "TOP_SEAT"},
                    {"id": "DK_WN", "x_mm": 0, "y_mm": 4200, "z_mm": 2700, "port_type": "TOP_SEAT"},
                    {"id": "DK_ES", "x_mm": 4400, "y_mm": 0, "z_mm": 2700, "port_type": "TOP_SEAT"},
                    {"id": "DK_EN", "x_mm": 4400, "y_mm": 4200, "z_mm": 2700, "port_type": "TOP_SEAT"},
                ],
            },
            # Substructure: RC abutments & capping beams
            {"op": "span_member", "id": "ABUT_WS", "group": "ABUTMENT", "start_ref": "W:S:FND", "end_ref": "W:S:SEAT", "section_ref": "RECT 450x450", "material_id": "CONC", "role": "abutment", "ifc_entity": "IfcWall"},
            {"op": "span_member", "id": "ABUT_WN", "group": "ABUTMENT", "start_ref": "W:N:FND", "end_ref": "W:N:SEAT", "section_ref": "RECT 450x450", "material_id": "CONC", "role": "abutment", "ifc_entity": "IfcWall"},
            {"op": "span_member", "id": "ABUT_ES", "group": "ABUTMENT", "start_ref": "E:S:FND", "end_ref": "E:S:SEAT", "section_ref": "RECT 450x450", "material_id": "CONC", "role": "abutment", "ifc_entity": "IfcWall"},
            {"op": "span_member", "id": "ABUT_EN", "group": "ABUTMENT", "start_ref": "E:N:FND", "end_ref": "E:N:SEAT", "section_ref": "RECT 450x450", "material_id": "CONC", "role": "abutment", "ifc_entity": "IfcWall"},
            {"op": "span_member", "id": "CAP_W", "group": "CAP_BEAM", "start_ref": "W:S:SEAT", "end_ref": "W:N:SEAT", "section_ref": "RECT 450x550", "material_id": "CONC", "role": "beam", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "CAP_E", "group": "CAP_BEAM", "start_ref": "E:S:SEAT", "end_ref": "E:N:SEAT", "section_ref": "RECT 450x550", "material_id": "CONC", "role": "beam", "ifc_entity": "IfcBeam"},
            # Superstructure girders, end diaphragms, ShellMITC4 deck, and kerbs
            {"op": "span_member", "id": "GIRD_S", "group": "GIRDER", "start_ref": "DK_WS", "end_ref": "DK_ES", "section_ref": "IPE 400", "material_id": "STEEL", "role": "girder", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "GIRD_N", "group": "GIRDER", "start_ref": "DK_WN", "end_ref": "DK_EN", "section_ref": "IPE 400", "material_id": "STEEL", "role": "girder", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "DIA_W", "group": "DIAPHRAGM", "start_ref": "DK_WS", "end_ref": "DK_WN", "section_ref": "IPE 300", "material_id": "STEEL", "role": "beam", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "DIA_E", "group": "DIAPHRAGM", "start_ref": "DK_ES", "end_ref": "DK_EN", "section_ref": "IPE 300", "material_id": "STEEL", "role": "beam", "ifc_entity": "IfcBeam"},
            {"op": "span_member", "id": "KERB_S", "group": "KERB", "start_ref": "DK_WS", "end_ref": "DK_ES", "section_ref": "RECT 250x300", "material_id": "CONC", "role": "kerb", "ifc_entity": "IfcKerb"},
            {"op": "span_member", "id": "KERB_N", "group": "KERB", "start_ref": "DK_WN", "end_ref": "DK_EN", "section_ref": "RECT 250x300", "material_id": "CONC", "role": "kerb", "ifc_entity": "IfcKerb"},
            {
                "op": "surface_panel",
                "id": "DECK_SLAB",
                "boundary_refs": ["DK_WS", "DK_ES", "DK_EN", "DK_WN"],
                "thickness_mm": 250,
                "material_id": "CONC",
                "role": "deck",
                "behavior": "shell",
                "mesh_nx": 6,
                "mesh_ny": 5,
                "ifc_entity": "IfcSlab",
            },
            # Elastomeric bearings
            {"op": "connection_link", "id": "BRG_WS", "node_a": "DK_WS", "node_b": "W:S:SEAT", "link_type": "elastomeric_bearing", "port_a": "TOP_SEAT", "port_b": "BASE_BEARING", "kx_kn_mm": 25, "ky_kn_mm": 25, "kz_kn_mm": 900},
            {"op": "connection_link", "id": "BRG_WN", "node_a": "DK_WN", "node_b": "W:N:SEAT", "link_type": "elastomeric_bearing", "port_a": "TOP_SEAT", "port_b": "BASE_BEARING", "kx_kn_mm": 25, "ky_kn_mm": 25, "kz_kn_mm": 900},
            {"op": "connection_link", "id": "BRG_ES", "node_a": "DK_ES", "node_b": "E:S:SEAT", "link_type": "elastomeric_bearing", "port_a": "TOP_SEAT", "port_b": "BASE_BEARING", "kx_kn_mm": 15, "ky_kn_mm": 25, "kz_kn_mm": 900},
            {"op": "connection_link", "id": "BRG_EN", "node_a": "DK_EN", "node_b": "E:N:SEAT", "link_type": "elastomeric_bearing", "port_a": "TOP_SEAT", "port_b": "BASE_BEARING", "kx_kn_mm": 15, "ky_kn_mm": 25, "kz_kn_mm": 900},
            {"op": "place_support", "id": "ABUT_FND", "target_refs": ["W:S:FND", "W:N:FND", "E:S:FND", "E:N:FND"], "support_type": "pad_footing", "allowable_bearing_kpa": 200, "embedment_mm": 1500, "dimensions_mm": [1600, 1600, 600], "ifc_entity": "IfcFooting"},
            {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
            {"op": "apply_load", "id": "LD_LM1", "load_case": "Qk", "target_type": "surface", "target_refs": ["DECK_SLAB"], "pressure_surface_kpa": 9.0},
            {"op": "add_annotation", "kind": "hydraulic", "label": "Nyaburu Stream Bed & Scour Embedment", "value": 1500, "unit": "mm", "code_ref": "Kenya RDM", "coords_mm": [2200, 2100, 800]},
            {"op": "add_annotation", "kind": "hydraulic", "label": "High Flood Level (1200 mm Freeboard)", "value": 1500, "unit": "mm", "code_ref": "Kenya RDM", "coords_mm": [2200, 2100, 1500]},
        ],
    }
    res = _verify_full_pipeline(
        tmp_path,
        slug="e2e_nyaburu_stream_bridge",
        brief=brief,
        inquiry_payload=inquiry_payload,
        answers={"clear_span_mm": 4000, "carriageway_width_mm": 4200, "scour_depth_mm": 1500, "bearing_type": "elastomeric_bearing"},
        assembly_plan=plan,
        expect_links_min=4,
        expect_facility="IfcBridge",
    )
    reloaded = ifcopenshell.open(res["ifc"]["ifc_path"])
    assert len(reloaded.by_type("IfcBridge")) == 1
    assert len(reloaded.by_type("IfcBridgePart")) == 3
    assert len(reloaded.by_type("IfcBearing")) == 4
