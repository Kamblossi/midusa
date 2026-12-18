"""End-to-End Tests for Midusa 3-Tier Primitives, Uniclass 2015, IFC4X3_ADD2, and 4 Contrasting Domains."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import ifcopenshell
import pytest

from engine.calc_engine import run_graph_analysis_and_checks
from engine.eurocode_rag import query_eurocodes
from engine.ifc_exporter import export_graph_to_ifc4x3
from engine.primitives import (
    TIER1_FEM_REGISTRY,
    build_uniclass_index,
    get_ifc4x3_structural_map,
    kn_to_n,
    knm_to_nmm,
    kpa_to_mpa,
    load_domain_catalog,
    mesh_surface_to_quads,
    n_to_kn,
    nmm_to_knm,
)
from engine.structural_graph import synthesize_structural_graph
from ui.app import app


def test_primitives_3tier_registry_and_unit_guards():
    assert "fem_shell_2d" in TIER1_FEM_REGISTRY
    assert "fem_zerolength_link" in TIER1_FEM_REGISTRY
    assert kn_to_n(12.5) == pytest.approx(12500.0)
    assert n_to_kn(12500.0) == pytest.approx(12.5)
    assert knm_to_nmm(10.0) == pytest.approx(10_000_000.0)
    assert nmm_to_knm(10_000_000.0) == pytest.approx(10.0)
    assert kpa_to_mpa(150.0) == pytest.approx(0.15)


def test_uniclass_and_ifc4x3_introspection():
    idx = build_uniclass_index()
    assert idx["total_codes"] > 100
    assert "EF_20_50_10" in idx["codes"]
    assert "Ss_20_50_10_70" in idx["codes"]

    ifc_map = get_ifc4x3_structural_map()
    assert ifc_map["schema"] == "IFC4X3_ADD2"
    assert "IfcBridge" in ifc_map["spatial"]
    assert "IfcBeam" in ifc_map["physical"]
    assert "IfcPavement" in ifc_map["physical"]
    assert "IfcStructuralSurfaceMember" in ifc_map["analytical"]

    catalog_all = load_domain_catalog()
    assert len(catalog_all) >= 8
    for dom in ("bridge", "water_tower", "building", "footpath_civil"):
        assert len(load_domain_catalog(dom)) >= 2


def test_shell_mitc4_mesher_and_winkler_springs():
    corners = [(0.0, 0.0, 0.0), (4000.0, 0.0, 0.0), (4000.0, 2000.0, 0.0), (0.0, 2000.0, 0.0)]
    bundle = mesh_surface_to_quads(
        surface_id="S_TEST",
        corner_nodes=corners,
        thickness_mm=150.0,
        material="C25/30",
        nx=4,
        ny=4,
        pressure_kpa=8.75,
        subgrade_ks_kn_m3=20000.0,
    )
    assert len(bundle.shell_elements) == 16
    assert len(bundle.winkler_springs) == 25
    assert sum(sp.kz_n_mm for sp in bundle.winkler_springs) > 0.0


def test_eurocode_rag_suppresses_foreword_boilerplate():
    res = query_eurocodes("EN 1991-2 traffic loads on single-span stream road bridge", top_k=5)
    assert isinstance(res, list)
    for item in res:
        ex_low = item.get("excerpt", "").lower()
        assert "this european standard shall be given the status of a national standard" not in ex_low


@pytest.mark.parametrize(
    ("brief", "expected_typology", "expected_ifc_facility"),
    [
        (
            "Single-lane stream road bridge in Nyaburu, Rongo, Migori County, 6000 mm clear span, 4200 mm carriageway, 1200 mm freeboard, 1200 mm scour depth.",
            "stream_road_bridge",
            "IfcBridge",
        ),
        (
            "10-person elevated steel water tank tower in Thome, Nairobi, 5 m height, 10 m3 tank.",
            "water_tank_tower",
            "IfcBuilding",
        ),
        (
            "Concrete pedestrian footpath slab-on-grade 12000 mm long x 2000 mm wide x 150 mm thick on Winkler clay subgrade ks=20000 kN/m3.",
            "footpath_civil",
            "IfcRoad",
        ),
        (
            "Single-storey 6 m x 4 m residential concrete frame building house in Kiambu.",
            "multistorey_rc",
            "IfcBuilding",
        ),
    ],
)
def test_four_contrasting_domains_e2e_and_ifc_export(tmp_path: Path, brief: str, expected_typology: str, expected_ifc_facility: str):
    synth = synthesize_structural_graph(brief=brief, allow_fallback=True)
    graph = synth["graph"]
    assert graph["typology"] == expected_typology

    calc = run_graph_analysis_and_checks(graph, auto_repair=True)
    assert calc["status"] == "PASS", f"Expected PASS for {expected_typology}, got {calc['status']} (max_util={calc['max_utilization']})"
    assert calc["max_utilization"] <= 1.0

    if expected_typology in {"stream_road_bridge", "footpath_civil"}:
        assert calc["analysis"].get("surface_results"), f"Expected ShellMITC4 surface_results for {expected_typology}"

    ifc_path = tmp_path / f"{expected_typology}.ifc"
    ifc_res = export_graph_to_ifc4x3(calc["repaired_graph"], calc_report=calc, output_path=ifc_path)
    assert ifc_res["status"] == "ok"
    assert ifc_res["facility_entity"] == expected_ifc_facility
    assert ifc_path.is_file() and ifc_path.stat().st_size > 500

    loaded = ifcopenshell.open(str(ifc_path))
    assert loaded.schema.startswith("IFC4X3")
    assert len(loaded.by_type(expected_ifc_facility)) == 1
    assert len(loaded.by_type("IfcStructuralAnalysisModel")) == 1


def test_api_synthesize_and_run_returns_ifc_and_pdf():
    client = TestClient(app)
    strict_resp = client.post(
        "/api/design/synthesize-and-run",
        json={
            "brief": "Concrete pedestrian footpath 10000 mm long x 2000 mm wide on Winkler clay subgrade ks=20000 kN/m3.",
        },
    )
    assert strict_resp.status_code == 422
    assert strict_resp.json()["fallback_used"] is False

    resp = client.post(
        "/api/design/synthesize-and-run",
        json={
            "brief": "Concrete pedestrian footpath 10000 mm long x 2000 mm wide on Winkler clay subgrade ks=20000 kN/m3.",
            "allow_fallback": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["calc"]["status"] == "PASS"
    assert data["model_ifc_url"].endswith("/model.ifc")
    assert data["report_pdf_url"].endswith("/report.pdf")

    ifc_resp = client.get(data["model_ifc_url"])
    assert ifc_resp.status_code == 200
    assert "IFC4X3_ADD2" in ifc_resp.text

    pdf_resp = client.get(data["report_pdf_url"])
    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:4] == b"%PDF"


def test_llm_parametric_spec_builds_canopy_without_tank_fallback():
    import json
    from unittest.mock import MagicMock
    from engine.structural_graph import synthesize_structural_graph

    plan_payload = {
        "title": "Petrol Station Steel Forecourt Canopy (3x12m bays)",
        "summary": "3-bay S355 steel canopy (36000 x 9000 mm) on pad footings.",
        "typology": "steel_canopy",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"STEEL": {"grade": "S355"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 12000}, {"label": "C", "coord_mm": 24000}, {"label": "D", "coord_mm": 36000}],
                "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 9000}],
                "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 5500}],
            },
            {
                "op": "populate_frame_grid",
                "column_section_ref": "HEB 240",
                "beam_x_section_ref": "IPE 360",
                "beam_y_section_ref": "IPE 360",
                "material_id": "STEEL",
            },
            {"op": "span_member", "id": "BR_X", "group": "BRACE", "start_ref": "A:1:L0", "end_ref": "B:1:L1", "section_ref": "CHS 88.9x4.0", "material_id": "STEEL", "role": "bracing"},
            {"op": "span_member", "id": "BR_Y", "group": "BRACE", "start_ref": "A:1:L0", "end_ref": "A:2:L1", "section_ref": "CHS 88.9x4.0", "material_id": "STEEL", "role": "bracing"},
            {"op": "surface_panel", "id": "ROOF_SHEET", "boundary_refs": ["A:1:L1", "D:1:L1", "D:2:L1", "A:2:L1"], "thickness_mm": 1.6, "material_id": "STEEL", "role": "roof", "behavior": "orthotropic_shell", "mesh_nx": 6, "mesh_ny": 2},
            {"op": "place_support", "id": "PAD", "target_refs": ["A:1:L0", "B:1:L0", "C:1:L0", "D:1:L0", "A:2:L0", "B:2:L0", "C:2:L0", "D:2:L0"], "support_type": "pad_footing", "allowable_bearing_kpa": 300, "dimensions_mm": [1600, 1600, 500]},
            {"op": "apply_load", "id": "LD_G", "load_case": "Gk", "target_type": "self_weight_auto"},
            {"op": "apply_load", "id": "LD_W", "load_case": "Wk", "target_type": "surface", "target_refs": ["ROOF_SHEET"], "pressure_surface_kpa": -0.55},
            {"op": "add_annotation", "kind": "fire", "label": "Fire Rating", "value": "R60", "code_ref": "EN 1993-1-2"},
        ],
    }

    def _fake_post(url, headers, payload, timeout):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(plan_payload)}}]
        }
        resp.text = json.dumps(resp.json.return_value)
        return resp

    res = synthesize_structural_graph(
        brief="Petrol station canopy 3 bays x 12000 mm",
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_fake_post,
    )
    assert res["mode"] == "llm"
    assert res["graph_source"] == "llm"
    assert res["graph"]["typology"] == "steel_canopy"
    assert len(res["graph"]["members"]) >= 12

