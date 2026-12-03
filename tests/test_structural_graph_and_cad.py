"""Tests for Universal StructuralGraph, OpenSeesPy 3D Solver, and Generic Graph-Driven 2D/3D CAD."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine  # noqa: F401
from engine.calc_engine import run_graph_analysis_and_checks
from engine.graph_cad import generate_cad_from_graph
from engine.structural_graph import StructuralGraph, synthesize_structural_graph
from ui.app import WORKSPACES_ROOT, app

client = TestClient(app)


def test_water_tank_tower_thome_nairobi_full_pipeline(tmp_path: Path) -> None:
    brief = "Design an elevated 10-person water tank tower in Thome, Nairobi"
    basis = {
        "project_summary": "Elevated 5.0 m3 water tank tower in Thome, Nairobi",
        "si_parameters": [
            {"key": "tank_volume_m3", "value": 5.0, "unit": "m³"},
            {"key": "tower_height_mm", "value": 6000, "unit": "mm"},
            {"key": "q_allow_kpa", "value": 150, "unit": "kPa"},
            {"key": "vb0_m_s", "value": 24, "unit": "m/s"},
            {"key": "tower_frame_material", "value": "Braced Structural Steel (S275)", "unit": "enum"},
        ],
    }

    synth = synthesize_structural_graph(brief=brief, design_basis=basis)
    graph = StructuralGraph.model_validate(synth["graph"])
    assert graph.typology == "water_tank_tower"
    assert len(graph.nodes) >= 12
    assert len(graph.members) >= 16
    assert len(graph.supports) == 4
    assert any(s.role == "tank_vessel" for s in graph.surfaces)

    calc = run_graph_analysis_and_checks(graph, design_basis=basis, auto_repair=True)
    assert calc["status"] == "PASS"
    assert calc["analysis"]["backend"] == "openseespy_3d"
    assert calc["analysis"]["openseespy_installed"] is True
    assert {
        "ULS_GRAVITY",
        "ULS_6_10a",
        "ULS_6_10b",
        "ULS_WIND_FULL",
        "ULS_WIND_UPLIFT",
        "SLS_CHAR",
        "SLS_FREQ",
    }.issubset(calc["analysis"]["combinations"].keys())
    assert len(calc["steps"]) >= 3
    assert not re.search(r"\bACI\b", json.dumps(calc), re.IGNORECASE)

    cad = generate_cad_from_graph(calc["repaired_graph"], calc, tmp_path / "tower_cad")
    assert Path(cad["dxf_path"]).is_file()
    assert Path(cad["png_2d_path"]).is_file()
    assert Path(cad["scene_3d_path"]).is_file()
    assert cad["scene_3d"]["prim_count"] >= len(graph.members) + len(graph.supports)


def test_contrasting_structures_footbridge_and_container_house_generic_pipeline(tmp_path: Path) -> None:
    for idx, (brief, expected_topo, min_nodes) in enumerate([
        ("Design a 12m pedestrian steel truss footbridge over a stream", "pedestrian_footbridge", 10),
        ("Design a two-container house on pad footings in Kikuyu", "container_house", 8),
    ]):
        synth = synthesize_structural_graph(brief=brief, design_basis={})
        graph = StructuralGraph.model_validate(synth["graph"])
        assert graph.typology == expected_topo
        assert len(graph.nodes) >= min_nodes
        assert len(graph.members) >= 8
        assert len(graph.supports) >= 4

        calc = run_graph_analysis_and_checks(graph, auto_repair=True)
        assert calc["status"] == "PASS"
        assert calc["analysis"]["backend"] == "openseespy_3d"
        assert not re.search(r"\bACI\b", json.dumps(calc), re.IGNORECASE)

        cad = generate_cad_from_graph(calc["repaired_graph"], calc, tmp_path / f"case_{idx}")
        assert Path(cad["dxf_path"]).is_file()
        assert Path(cad["png_2d_path"]).is_file()
        assert cad["scene_3d"]["prim_count"] >= len(graph.members)


def test_ui_synthesize_and_run_endpoint_and_collapsed_templates() -> None:
    html_res = client.get("/")
    assert html_res.status_code == 200
    html = html_res.text
    assert '<details id="templates-presets-details" class="card">' in html
    assert '<details id="templates-presets-details" class="card" open' not in html
    assert "Optional single-member shortcut only" in html
    assert "Generate Design, Calculations &amp; CAD" in html

    ws_id = "pytest_graph_thome_tower"
    ws_dir = WORKSPACES_ROOT / ws_id
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    try:
        res = client.post(
            "/api/design/synthesize-and-run",
            json={
                "brief": "Elevated 10-person water tank tower in Thome, Nairobi",
                "design_basis": {
                    "si_parameters": [
                        {"key": "tank_volume_m3", "value": 5.0},
                        {"key": "tower_height_mm", "value": 6000},
                        {"key": "q_allow_kpa", "value": 150},
                    ]
                },
                "workspace_id": ws_id,
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["calc"]["status"] == "PASS"
        assert data["calc"]["analysis"]["backend"] == "openseespy_3d"
        assert data["scene_3d"]["prim_count"] >= 20
        assert data["files"].get("dxf")
        assert data["files"].get("png_2d")

        mesh_res = client.get(data["mesh_url"])
        assert mesh_res.status_code == 200
        assert mesh_res.json()["prim_count"] == data["scene_3d"]["prim_count"]

        assert data["report_pdf_url"]
        pdf_res = client.get(data["report_pdf_url"])
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"].startswith("application/pdf")
        assert pdf_res.content.startswith(b"%PDF-")
    finally:
        if ws_dir.exists():
            shutil.rmtree(ws_dir, ignore_errors=True)


def test_rongo_3m_stream_bridge_dynamic_si_and_graph_pipeline(tmp_path: Path) -> None:
    from engine.engineering_agent import run_eurocode_inquiry

    brief = "Design a 3 m stream road bridge in Rongo"
    inq = run_eurocode_inquiry(brief=brief, answers={"carriageway_width_mm": 4500, "q_allow_kpa": 180})
    si_map = {p["key"]: p for p in inq["design_basis"]["si_parameters"]}
    assert si_map["clear_span_mm"]["value"] == 3000
    assert si_map["carriageway_width_mm"]["value"] == 4500
    assert "traffic_load_model" in si_map

    synth = synthesize_structural_graph(brief=brief, design_basis=inq["design_basis"])
    graph = StructuralGraph.model_validate(synth["graph"])
    assert graph.metadata["clear_span_mm"] == 3000.0
    assert graph.metadata["width_mm"] == 4500.0

    calc = run_graph_analysis_and_checks(graph, design_basis=inq["design_basis"], auto_repair=True)
    assert calc["status"] == "PASS"
    assert calc["analysis"]["backend"] == "openseespy_3d"

    cad = generate_cad_from_graph(calc["repaired_graph"], calc, tmp_path / "rongo_bridge")
    assert Path(cad["dxf_path"]).is_file()
    assert Path(cad["png_2d_path"]).is_file()


def test_surface_load_transfer_and_zero_length_member_filtering() -> None:
    from engine.structural_graph import normalize_and_validate_graph

    raw = StructuralGraph.model_validate(
        {
            "title": "Surface Load Bridge Deck",
            "nodes": [
                {"id": 1, "x_mm": 0, "y_mm": 0, "z_mm": 0, "restraint": "pinned"},
                {"id": 2, "x_mm": 3000, "y_mm": 0, "z_mm": 0, "restraint": "roller"},
                {"id": 3, "x_mm": 3000, "y_mm": 4500, "z_mm": 0, "restraint": "roller"},
                {"id": 4, "x_mm": 0, "y_mm": 4500, "z_mm": 0, "restraint": "pinned"},
            ],
            "members": [
                {"id": 10, "start_node": 1, "end_node": 2, "role": "girder"},
                {"id": 11, "start_node": 1, "end_node": 1, "role": "beam"},  # zero-length -> filtered
            ],
            "surfaces": [
                {"id": "DECK", "role": "bridge_deck", "node_ids": [1, 2, 3, 4], "thickness_mm": 200},
            ],
            "loads": [
                {"id": "L1", "load_case": "Q_k", "target_type": "surface", "target_id": "DECK", "pressure_kpa": 5.0},
            ],
        }
    )
    norm = normalize_and_validate_graph(raw)
    assert len(norm.members) == 1
    assert len(norm.supports) == 4
    assert all(ld.target_type == "node" and ld.fz_kn < 0 for ld in norm.loads)
