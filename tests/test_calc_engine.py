"""Tests for Phase 3: Eurocode Calculation Engine, OpenSeesPy Analysis Foundation, and LLM Timeouts."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.calc_engine import (
    generate_en1990_combinations,
    run_eurocode_calculations,
    run_graph_analysis_and_checks,
)
from engine.llm_provider import (
    DEFAULT_LLM_TIMEOUT_S,
    DEFAULT_TEST_TIMEOUT_S,
    LLMConfig,
    get_configured_llm_timeout_s,
)


def test_llm_timeout_defaults_are_increased() -> None:
    assert LLMConfig().timeout_s is None
    assert DEFAULT_LLM_TIMEOUT_S is None
    assert get_configured_llm_timeout_s() is None
    assert DEFAULT_TEST_TIMEOUT_S is None


def test_calc_engine_water_tank_tower_composite_breakdown_and_steps() -> None:
    basis = {
        "project_summary": "Elevated 3.0 m3 water tank tower in Isinya",
        "si_parameters": [
            {"key": "tank_volume_m3", "value": 3.0, "unit": "m³"},
            {"key": "tower_height_mm", "value": 6000, "unit": "mm"},
            {"key": "q_allow_kpa", "value": 150, "unit": "kPa"},
            {"key": "vb0_m_s", "value": 24, "unit": "m/s"},
            {"key": "fc_mpa", "value": 25, "unit": "MPa"},
            {"key": "tower_frame_material", "value": "Braced Structural Steel (S275)", "unit": "enum"},
        ],
    }
    res = run_eurocode_calculations(design_basis=basis, brief="water tank tower in Isinya")
    assert res["typology"] == "water_tank_tower"
    assert res["status"] in {"PASS", "FAIL"}
    assert len(res["subsystems"]) == 3
    assert len(res["steps"]) == 6

    for step in res["steps"]:
        for field in ("id", "subsystem", "title", "equation", "inputs_si", "partial_factors", "result_si", "limit_si", "utilization", "clause", "status"):
            assert field in step
        assert step["status"] in {"PASS", "FAIL"}

    assert res["actions_si"]["Q_k_kn"] == 29.43
    assert res["analysis"]["backend"] in {"openseespy", "analytical_eurocode_fallback"}
    assert "top_lateral_mm" in res["analysis"]["nodal_displacements_mm"]
    assert not re.search(r"\bACI\b", json.dumps(res), re.IGNORECASE)


def test_calc_engine_uses_openseespy_when_available() -> None:
    class _FakeOps:
        def wipe(self) -> None:
            pass

        def model(self, *args) -> None:
            pass

        def node(self, *args) -> None:
            pass

        def fix(self, *args) -> None:
            pass

        def geomTransf(self, *args) -> None:
            pass

        def element(self, *args) -> None:
            pass

        def timeSeries(self, *args) -> None:
            pass

        def pattern(self, *args) -> None:
            pass

        def load(self, *args) -> None:
            pass

        def system(self, *args) -> None:
            pass

        def numberer(self, *args) -> None:
            pass

        def constraints(self, *args) -> None:
            pass

        def integrator(self, *args) -> None:
            pass

        def algorithm(self, *args) -> None:
            pass

        def analysis(self, *args) -> None:
            pass

        def analyze(self, n: int) -> int:
            return 0

        def nodeDisp(self, node_id: int, dof: int) -> float:
            return 0.0085 if dof == 1 else -0.0012

        def reactions(self) -> None:
            pass

        def nodeReaction(self, node_id: int, dof: int) -> float:
            return {1: -12.4, 2: 95.0, 3: -74.4}[dof]

    res = run_eurocode_calculations(
        si_parameters={"tank_volume_m3": 3.0, "tower_height_mm": 6000, "q_allow_kpa": 150},
        brief="elevated water tank tower",
        ops_module=_FakeOps(),
    )
    assert res["analysis"]["backend"] == "openseespy"
    assert res["analysis"]["openseespy_installed"] is True
    assert res["analysis"]["nodal_displacements_mm"]["top_lateral_mm"] == 8.5
    assert res["analysis"]["base_reactions_si"]["axial_Ry_kn"] == 95.0


def test_en1990_combinations_planar_frame_member_loads_and_calc_sheet() -> None:
    combos = generate_en1990_combinations()
    assert {"ULS_GRAVITY", "ULS_6_10a", "ULS_6_10b", "ULS_WIND_FULL", "ULS_WIND_UPLIFT", "SLS_CHAR", "SLS_FREQ"}.issubset(combos.keys())

    # Planar XZ portal frame with integer IDs, member uniform load, and surface load
    planar_graph = {
        "title": "Planar Portal Frame",
        "typology": "portal_frame",
        "nodes": [
            {"id": 1, "x_mm": 0, "y_mm": 0, "z_mm": 0, "restraint": "fixed"},
            {"id": 2, "x_mm": 6000, "y_mm": 0, "z_mm": 0, "restraint": "fixed"},
            {"id": 3, "x_mm": 0, "y_mm": 0, "z_mm": 4000, "restraint": "free"},
            {"id": 4, "x_mm": 6000, "y_mm": 0, "z_mm": 4000, "restraint": "free"},
        ],
        "members": [
            {"id": 10, "group": "COL", "start_node": 1, "end_node": 3, "material": "S275", "section_type": "i_section", "width_mm": 200, "depth_mm": 200, "role": "column"},
            {"id": 11, "group": "COL", "start_node": 2, "end_node": 4, "material": "S275", "section_type": "i_section", "width_mm": 200, "depth_mm": 200, "role": "column"},
            {"id": 12, "group": "BEAM", "start_node": 3, "end_node": 4, "material": "S275", "section_type": "i_section", "width_mm": 180, "depth_mm": 300, "role": "beam"},
        ],
        "supports": [
            {"id": 100, "node_id": 1, "foundation_type": "pad_footing", "width_mm": 1200, "length_mm": 1200, "depth_mm": 400, "q_allow_kpa": 150},
            {"id": 101, "node_id": 2, "foundation_type": "pad_footing", "width_mm": 1200, "length_mm": 1200, "depth_mm": 400, "q_allow_kpa": 150},
        ],
        "loads": [
            {"id": 200, "load_case": "Q_k", "target_type": "member", "target_id": 12, "qz_kn_m": -10.0, "description": "Uniform roof load"},
        ],
    }

    report = run_graph_analysis_and_checks(planar_graph, auto_repair=True)
    assert report["status"] == "PASS"
    assert report["analysis"]["backend"] == "openseespy_3d"
    assert len(report["analysis"]["combinations"]) == 7
    assert report["analysis"]["member_forces"]["12"]["M_knm"] > 0
    for st in report["steps"]:
        for key in ("step_id", "category", "code_clause", "substituted_values", "design_effect_ed", "design_resistance_rd", "unit"):
            assert key in st
    assert "Eurocode Calculation Sheet" in report["calc_sheet_markdown"]
    assert "<table class='calc-sheet-table'>" in report["calc_sheet_html"]


def test_utilization_stays_realistic_and_pdf_report_generates(tmp_path: Path) -> None:
    from pypdf import PdfReader
    from engine.pdf_report import generate_calculation_pdf
    from engine.structural_graph import synthesize_structural_graph

    for brief in (
        "Design an elevated water tank tower for a 10-person bungalow in Thome, Nairobi",
        "Design a small road bridge to cross a 3 m-wide stream in Rongo for local road traffic",
    ):
        synth = synthesize_structural_graph(brief=brief, allow_fallback=True)
        calc = run_graph_analysis_and_checks(synth["graph"], auto_repair=True)
        assert calc["status"] == "PASS"
        assert 0.0 < calc["max_utilization"] <= 1.0

    pdf_path = generate_calculation_pdf(
        design_basis={"project_summary": "10-person water tank tower in Thome, Nairobi", "si_parameters": [{"key": "tank_volume_m3", "label": "Tank Volume", "value": 5.0, "unit": "m³", "rationale": "EN 1991-4"}]},
        graph=calc["repaired_graph"],
        calc_report=calc,
        output_path=tmp_path / "calculation_report.pdf",
    )
    assert pdf_path.is_file()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 1
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Design Basis" in full_text
    assert "OpenSeesPy" in full_text
    assert "Eurocode" in full_text
    assert "Utilization" in full_text or "Util" in full_text
    assert not re.search(r"\bACI\b", full_text, re.IGNORECASE)
