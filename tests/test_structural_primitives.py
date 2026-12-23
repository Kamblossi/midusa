"""Deterministic SI metric acceptance test suite enforcing Section 4 gates."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import ezdxf
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine  # noqa: F401 — loads usd_brep before pxr
from engine.member_profiles import (
    solve_flanged_profile,
    solve_pad_footing_profile,
    solve_rect_profile,
    solve_retaining_wall_profile,
    solve_slab_profile,
)
from engine.rebar_detailing import distribute_multi_zone
from recipes.layout_roof_spec.build import build as build_layout_roof
from recipes.rc_beam.build import build as build_beam
from recipes.rc_column.build import build as build_column
from recipes.rc_combined_footing.build import build as build_combined_footing
from recipes.rc_pad_footing.build import build as build_pad_footing
from recipes.rc_slab.build import build as build_slab
from recipes.rc_staircase.build import build as build_staircase
from recipes.rc_strip_footing.build import build as build_strip_footing
from recipes.retaining_wall.build import build as build_retaining_wall
from recipes.steel_base_plate.build import build as build_steel_base_plate
from rules.validator import load_rules

RECIPES_DIR = REPO_ROOT / "recipes"


def _load_params(template: str, version: str) -> dict:
    return json.loads((RECIPES_DIR / template / f"{version}_params.json").read_text(encoding="utf-8"))


def _bbs_map(summary: dict) -> dict[str, dict]:
    return {row["bar_mark"]: row for row in summary["bar_bending_schedule"]}


def _assert_dxf_valid(dxf_path: str | Path) -> None:
    doc = ezdxf.readfile(str(dxf_path))
    assert doc.header["$INSUNITS"] == 4
    auditor = doc.audit()
    assert len(auditor.errors) == 0


# ---------------------------------------------------------------------------
# Gate 1: Kernel, Rule Catalog, and Format Invariants
# ---------------------------------------------------------------------------


def test_gate_1_rule_catalog_and_profiles() -> None:
    rules = load_rules()
    assert len(rules) == 34

    p_rect = solve_rect_profile(250, 500, 5400, clear_span_mm=4800)
    assert p_rect["dof"] == 0 and p_rect["volume_m3"] == pytest.approx(0.675, abs=1e-4)

    p_t = solve_flanged_profile("T_BEAM", 250, 500, 800, 120, 5000)
    assert p_t["dof"] == 0 and len(p_t["vertices"]) == 8

    p_l = solve_flanged_profile("L_BEAM", 250, 500, 600, 120, 5000)
    assert p_l["dof"] == 0 and len(p_l["vertices"]) == 6

    p_slab = solve_slab_profile(4500, 3600, 150)
    assert p_slab["dof"] == 0 and p_slab["volume_m3"] == pytest.approx(2.430, abs=1e-4)

    p_pad = solve_pad_footing_profile(2400, 2400, 600, step_w_mm=400, step_l_mm=400, step_h_mm=600)
    assert p_pad["dof"] == 0 and p_pad["volume_m3"] == pytest.approx(3.552, abs=1e-4)

    p_rw = solve_retaining_wall_profile(2400, 250, 250, 400, 950, 350)
    assert p_rw["dof"] == 0 and p_rw["volume_m3"] == pytest.approx(5.800, abs=1e-4)


# ---------------------------------------------------------------------------
# Gate 2: Template 1 (rc_pad_footing)
# ---------------------------------------------------------------------------


def test_gate_2_rc_pad_footing_v1_and_v2(tmp_path: Path) -> None:
    s1 = build_pad_footing(_load_params("rc_pad_footing", "v1"), tmp_path / "pf_v1", render_3d=False)
    _assert_dxf_valid(s1["outputs"]["dxf"])
    assert s1["sketch_dof"] == 0
    assert s1["takeoff"]["structural_concrete_m3"] == pytest.approx(3.552, abs=0.001)
    assert s1["takeoff"]["blinding_concrete_m3"] == pytest.approx(0.3125, abs=0.001)
    bbs1 = _bbs_map(s1)
    assert bbs1["B1"]["total_qty"] == 16 and bbs1["B2"]["total_qty"] == 16
    assert bbs1["B1"]["cut_length_mm"] == 2690
    assert bbs1["D1"]["cut_length_mm"] == 2085
    assert bbs1["L1"]["total_qty"] == 5
    assert s1["total_steel_mass_kg"] == pytest.approx(160.82, abs=0.05)
    assert s1["metrics"]["q_gross_kpa"] == pytest.approx(188.41, abs=0.2)
    assert s1["metrics"]["v_u_punch_mpa"] == pytest.approx(0.620, abs=0.005)
    assert s1["metrics"]["rebar_to_rebar_overlap_vol"] == 0.0
    assert s1["metrics"]["min_cover_brep"] >= 40.0 - 0.5
    assert s1["compliance"]["status"] == "PASS"

    s2 = build_pad_footing(_load_params("rc_pad_footing", "v2"), tmp_path / "pf_v2", render_3d=False)
    _assert_dxf_valid(s2["outputs"]["dxf"])
    assert s2["takeoff"]["structural_concrete_m3"] == pytest.approx(5.2175, abs=0.001)
    assert s2["takeoff"]["blinding_concrete_m3"] == pytest.approx(0.4205, abs=0.001)
    bbs2 = _bbs_map(s2)
    assert bbs2["B1"]["total_qty"] == 19 and bbs2["B2"]["total_qty"] == 19
    assert bbs2["B1"]["cut_length_mm"] == 3190
    assert bbs2["D1"]["cut_length_mm"] == 2125
    assert s2["total_steel_mass_kg"] == pytest.approx(345.87, abs=0.05)
    assert s2["compliance"]["status"] == "PASS"
    assert len(s2["compliance"]["errors"]) == 0


# ---------------------------------------------------------------------------
# Gate 3: Template 2 (rc_beam)
# ---------------------------------------------------------------------------


def test_gate_3_rc_beam_v1_and_v2(tmp_path: Path) -> None:
    s1 = build_beam(_load_params("rc_beam", "v1"), tmp_path / "bm_v1", render_3d=False)
    _assert_dxf_valid(s1["outputs"]["dxf"])
    assert s1["takeoff"]["structural_concrete_m3"] == pytest.approx(0.675, abs=0.001)
    bbs1 = _bbs_map(s1)
    assert bbs1["B1"]["cut_length_mm"] == 5760
    assert bbs1["T1"]["cut_length_mm"] == 5650
    assert bbs1["L1"]["total_qty"] == 28
    assert s1["total_steel_mass_kg"] == pytest.approx(60.18, abs=0.05)
    warn_ids1 = {w["rule_id"] for w in s1["compliance"]["warnings"]}
    assert "R-DEV-02" in warn_ids1
    assert s1["metrics"]["l_dh_avail_mm"] == pytest.approx(260.0, abs=0.5)
    assert s1["metrics"]["l_dh_req_mm"] == pytest.approx(353.3, abs=0.5)

    # Verify zero duplicate bars at zone boundaries x=1100 and x=4300
    mz = distribute_multi_zone(5400.0, 1100.0, 125.0, 200.0, 10.0, c_end_mm=50.0)
    assert len(set(mz["end_positions_mm"]) & set(mz["mid_positions_mm"])) == 0
    assert 1100.0 not in mz["mid_positions_mm"] and 4300.0 not in mz["mid_positions_mm"]

    s2 = build_beam(_load_params("rc_beam", "v2"), tmp_path / "bm_v2", render_3d=False)
    _assert_dxf_valid(s2["outputs"]["dxf"])
    assert s2["takeoff"]["structural_concrete_m3"] == pytest.approx(0.825, abs=0.001)
    bbs2 = _bbs_map(s2)
    assert bbs2["B1"]["cut_length_mm"] == 6460
    assert bbs2["L1"]["total_qty"] == 20
    assert bbs2["L2"]["total_qty"] == 15
    assert s2["total_steel_mass_kg"] == pytest.approx(98.62, abs=0.05)
    assert s2["metrics"]["s_1_act_mm"] == pytest.approx(116.11, abs=0.05)
    assert s2["metrics"]["s_1_act_mm"] <= 122.5


# ---------------------------------------------------------------------------
# Gate 4: Template 3 (rc_column)
# ---------------------------------------------------------------------------


def test_gate_4_rc_column_v1_and_v2(tmp_path: Path) -> None:
    s1 = build_column(_load_params("rc_column", "v1"), tmp_path / "col_v1", render_3d=False)
    _assert_dxf_valid(s1["outputs"]["dxf"])
    assert s1["takeoff"]["structural_concrete_m3"] == pytest.approx(0.288, abs=0.001)
    assert s1["total_steel_mass_kg"] == pytest.approx(34.99, abs=0.05)
    err_ids1 = {e["rule_id"] for e in s1["compliance"]["errors"]}
    assert "R-STR-04" in err_ids1
    assert "R-SPC-04" in err_ids1
    assert s1["metrics"]["rho_g"] == pytest.approx(0.0089, abs=0.0005)
    assert s1["metrics"]["s_clr_face_mm"] == pytest.approx(168.0, abs=0.5)

    s2 = build_column(_load_params("rc_column", "v2"), tmp_path / "col_v2", render_3d=False)
    _assert_dxf_valid(s2["outputs"]["dxf"])
    assert s2["takeoff"]["structural_concrete_m3"] == pytest.approx(0.576, abs=0.001)
    bbs2 = _bbs_map(s2)
    assert bbs2["L1"]["total_qty"] == 23
    assert bbs2["L2"]["total_qty"] == 46
    assert s2["total_steel_mass_kg"] == pytest.approx(122.04, abs=0.05)
    assert s2["metrics"]["rho_g"] == pytest.approx(0.0157, abs=0.0005)
    assert s2["metrics"]["s_clr_face_mm"] == pytest.approx(120.0, abs=0.5)
    assert s2["compliance"]["status"] == "PASS"


# ---------------------------------------------------------------------------
# Gate 5: Template 4 (rc_slab)
# ---------------------------------------------------------------------------


def test_gate_5_rc_slab_v1_and_v2(tmp_path: Path) -> None:
    s1 = build_slab(_load_params("rc_slab", "v1"), tmp_path / "sl_v1", render_3d=False)
    _assert_dxf_valid(s1["outputs"]["dxf"])
    assert s1["takeoff"]["structural_concrete_m3"] == pytest.approx(2.430, abs=0.001)
    bbs1 = _bbs_map(s1)
    assert bbs1["B1"]["total_qty"] == 27 and bbs1["B1"]["cut_length_mm"] == 3550
    assert bbs1["B2"]["total_qty"] == 19 and bbs1["B2"]["cut_length_mm"] == 4450
    assert s1["total_steel_mass_kg"] == pytest.approx(137.22, abs=0.05)

    s2 = build_slab(_load_params("rc_slab", "v2"), tmp_path / "sl_v2", render_3d=False)
    _assert_dxf_valid(s2["outputs"]["dxf"])
    assert s2["takeoff"]["structural_concrete_m3"] == pytest.approx(3.500, abs=0.001)
    bbs2 = _bbs_map(s2)
    assert bbs2["B1"]["total_qty"] == 34
    assert bbs2["B2"]["total_qty"] == 24
    assert bbs2["T1a"]["total_qty"] == 52
    assert bbs2["T1b"]["total_qty"] == 42
    assert s2["metrics"]["n_t1"] == 94
    assert s2["total_steel_mass_kg"] == pytest.approx(287.00, abs=0.05)


# ---------------------------------------------------------------------------
# Gate 6: Template 5A (retaining_wall) & Template 5B (layout_roof_spec)
# ---------------------------------------------------------------------------


def test_gate_6_retaining_wall_and_layout_roof(tmp_path: Path) -> None:
    rw1 = build_retaining_wall(_load_params("retaining_wall", "v1"), tmp_path / "rw_v1", render_3d=False)
    _assert_dxf_valid(rw1["outputs"]["dxf"])
    assert rw1["takeoff"]["structural_concrete_m3"] == pytest.approx(5.800, abs=0.001)
    assert rw1["total_steel_mass_kg"] == pytest.approx(571.25, abs=0.05)
    assert rw1["metrics"]["FoS_OT"] == pytest.approx(2.38, abs=0.02)
    assert rw1["metrics"]["FoS_SL"] == pytest.approx(1.13, abs=0.02)
    assert "R-GEO-02" in {e["rule_id"] for e in rw1["compliance"]["errors"]}

    rw2 = build_retaining_wall(_load_params("retaining_wall", "v2"), tmp_path / "rw_v2", render_3d=False)
    _assert_dxf_valid(rw2["outputs"]["dxf"])
    assert rw2["takeoff"]["structural_concrete_m3"] == pytest.approx(8.950, abs=0.001)
    assert rw2["total_steel_mass_kg"] == pytest.approx(977.41, abs=0.05)
    assert rw2["metrics"]["FoS_OT"] == pytest.approx(2.56, abs=0.02)
    assert rw2["metrics"]["q_max_kpa"] == pytest.approx(102.34, abs=0.1)
    assert rw2["metrics"]["FoS_SL"] == pytest.approx(1.75, abs=0.02)
    assert rw2["compliance"]["status"] == "PASS"

    lr1 = build_layout_roof(_load_params("layout_roof_spec", "v1"), tmp_path / "lr_v1", render_3d=False)
    _assert_dxf_valid(lr1["outputs"]["dxf"])
    assert lr1["concrete_volumes_m3"]["total_frame_structural"] == pytest.approx(20.213, abs=0.005)
    assert lr1["roof"]["H_ridge_mm"] == pytest.approx(1242.6, abs=0.5)
    assert lr1["roof"]["L_rafter_mm"] == pytest.approx(3896.6, abs=0.5)
    assert lr1["roof"]["n_truss_assemblies"] == 11
    assert lr1["roof"]["n_purlin_lines"] == 10
    assert lr1["roof"]["total_purlin_run_m"] == pytest.approx(84.00, abs=0.05)

    lr2 = build_layout_roof(_load_params("layout_roof_spec", "v2"), tmp_path / "lr_v2", render_3d=False)
    _assert_dxf_valid(lr2["outputs"]["dxf"])
    # Exact geometric sum: 14.580 + 2.592 + 2.2275 + 1.8225 + 0.3645 (9*0.3*0.3*0.45) + 5.346 = 26.933 m3
    assert lr2["concrete_volumes_m3"]["total_frame_structural"] == pytest.approx(26.933, abs=0.005)


@pytest.mark.parametrize(
    ("recipe_name", "builder_fn"),
    [
        ("rc_strip_footing", build_strip_footing),
        ("rc_combined_footing", build_combined_footing),
        ("rc_staircase", build_staircase),
        ("steel_base_plate", build_steel_base_plate),
    ],
)
def test_gate_7_new_recipes_v1_and_v2(tmp_path: Path, recipe_name: str, builder_fn) -> None:
    s1 = builder_fn(_load_params(recipe_name, "v1"), tmp_path / f"{recipe_name}_v1", render_3d=False)
    _assert_dxf_valid(s1["outputs"]["dxf"])
    assert Path(s1["outputs"]["usd"]).is_file()
    assert s1["sketch_dof"] == 0
    assert s1["compliance"]["status"] == "FAIL"

    s2 = builder_fn(_load_params(recipe_name, "v2"), tmp_path / f"{recipe_name}_v2", render_3d=False)
    _assert_dxf_valid(s2["outputs"]["dxf"])
    assert Path(s2["outputs"]["usd"]).is_file()
    assert Path(s2["outputs"]["png_2d"]).is_file()
    assert s2["sketch_dof"] == 0
    assert s2["takeoff"]["structural_concrete_m3"] > 0
    assert len(s2["bar_bending_schedule"]) >= 1
    assert s2["compliance"]["status"] == "PASS"


# ---------------------------------------------------------------------------
# Wave 1: Schema-Driven Primitives, 11-Op Compositional Assembler & 3-Gate Critic
# ---------------------------------------------------------------------------


def test_wave1_ifc4x3_manifest_and_validation() -> None:
    from engine.primitives.ifc_schema import (
        DEFAULT_MANIFEST_PATH,
        get_analytical_counterpart,
        get_prompt_ifc_manifest,
        load_ifc_manifest,
        validate_ifc_entity,
    )

    manifest = load_ifc_manifest(force=True)
    assert manifest["schema"] == "IFC4X3_ADD2"
    assert DEFAULT_MANIFEST_PATH.is_file()
    assert "IfcBridge" in manifest["entities"]
    assert "IfcStructuralCurveMember" in manifest["entities"]
    assert manifest["entities"]["IfcBeam"]["pset_names"]

    # Reject legacy/abstract entities and invalid PredefinedType
    ok_be, msg_be = validate_ifc_entity("IfcBuildingElement")
    assert not ok_be and "IfcBuildingElement" in msg_be

    ok_fp, _ = validate_ifc_entity("IfcFacilityPart")
    assert not ok_fp

    ok_bad_pt, _ = validate_ifc_entity("IfcBeam", "NOT_A_REAL_TYPE")
    assert not ok_bad_pt

    ok_good, _ = validate_ifc_entity("IfcBeam", "BEAM")
    assert ok_good
    ok_bear, _ = validate_ifc_entity("IfcBearing", "ELASTOMERIC")
    assert ok_bear

    assert get_analytical_counterpart("IfcSlab") == "IfcStructuralSurfaceMember"
    assert get_analytical_counterpart("IfcBeam") == "IfcStructuralCurveMember"
    assert get_analytical_counterpart("IfcBearing") == "IfcBoundaryNodeCondition"

    prompt_txt = get_prompt_ifc_manifest(keywords=["bridge", "bearing"], max_chars=2500)
    assert "IfcBridge" in prompt_txt and len(prompt_txt) <= 2500


def test_wave1_uniclass_index_and_dynamic_catalog() -> None:
    from engine.primitives.domain_catalog import get_prompt_catalog_context, resolve_domain_component
    from engine.primitives.uniclass_index import (
        build_uniclass_index,
        resolve_codes_for_component,
        search_uniclass,
        validate_uniclass_code,
    )

    idx = build_uniclass_index()
    assert idx["total_codes"] > 10000
    assert set(["EF", "Ss", "Pr", "SL", "En"]).issubset(idx["table_versions"].keys())
    assert validate_uniclass_code("EF_20_50_10")
    assert not validate_uniclass_code("XX_99_99_99")

    hits = search_uniclass("bridge bearing elastomeric", tables=("Ss", "Pr"), top_k=5)
    assert len(hits) >= 1

    resolved = resolve_codes_for_component("corrugated steel container wall", "wall", "S355")
    assert validate_uniclass_code(resolved["uniclass_ef"])
    assert validate_uniclass_code(resolved["uniclass_ss"])
    assert validate_uniclass_code(resolved["uniclass_pr"])

    comp = resolve_domain_component("cantilever canopy rafter", role="rafter", material="S355")
    assert comp["ifc_physical_entity"] == "IfcBeam"
    assert comp["ifc_analytical_entity"] == "IfcStructuralCurveMember"

    ctx = get_prompt_catalog_context("5-storey concrete apartment frame with lift core", max_chars=2400)
    assert "ACTIVE UNICLASS 2015 CANDIDATES" in ctx and len(ctx) <= 2400


def test_wave1_section_library_and_orthotropic_panels() -> None:
    from engine.primitives.section_library import (
        ISO668_CONTAINER_SPECS,
        compute_orthotropic_panel_properties,
        list_section_families_summary,
        next_larger_section,
        resolve_section,
    )

    ipe = resolve_section("IPE 300", material="S355")
    assert ipe.section_type == "i_section"
    assert ipe.area_mm2 == pytest.approx(5381.0, abs=1.0)
    assert ipe.iy_mm4 == pytest.approx(83560000.0, abs=10.0)
    assert ipe.e_mpa == pytest.approx(210000.0)
    assert ipe.fy_mpa == pytest.approx(355.0)
    assert next_larger_section("IPE 300") == "IPE 330"

    shs = resolve_section("SHS 30x30x1.5")
    assert shs.section_type == "rhs"
    assert shs.width_mm == 30.0 and shs.wall_thick_mm == 1.5
    assert shs.area_mm2 == pytest.approx(171.0, abs=0.5)
    assert next_larger_section("SHS 30x30x1.5") == "SHS 40x40x2"

    rect = resolve_section("RECT 300x500", material="C30/37")
    assert rect.section_type == "rect"
    assert rect.area_mm2 == pytest.approx(150000.0)
    assert rect.e_mpa == pytest.approx(33000.0)
    assert next_larger_section("RECT 300x500") == "RECT 300x550"

    ortho = compute_orthotropic_panel_properties(
        **ISO668_CONTAINER_SPECS["20ft_standard"]["wall_corrugated_profile"],
        material="S355",
    )
    assert ortho["t_eq_mm"] > 10.0
    assert ortho["Ex_mpa"] > ortho["Ey_mpa"]
    assert ortho["self_weight_kpa"] > 0.1
    assert "SHS 30x30x1.5" in list_section_families_summary()


def test_wave1_port_contracts_compatibility() -> None:
    from engine.primitives.port_contracts import (
        PortType,
        resolve_end_release,
        validate_link_port_compatibility,
        validate_member_release_for_role,
    )

    assert validate_link_port_compatibility("twist_lock", PortType.CORNER_TWIST_LOCK, PortType.CORNER_TWIST_LOCK)[0]
    assert not validate_link_port_compatibility("twist_lock", PortType.TOP_SEAT, PortType.BASE_BEARING)[0]
    assert not validate_link_port_compatibility("roller_guide", PortType.ROLLER_TRACK, PortType.TOP_SEAT)[0]
    assert validate_link_port_compatibility("roller_guide", PortType.ROLLER_TRACK, PortType.TOP_SEAT, axis="x")[0]
    assert validate_link_port_compatibility("elastomeric_bearing", "TOP_SEAT", "BASE_BEARING")[0]

    assert not validate_member_release_for_role("truss_web", "rigid")[0]
    assert validate_member_release_for_role("truss_web", "axial_only")[0]
    assert resolve_end_release("pinned").dof_mask == (1, 1, 1, 0, 0, 0)


def test_wave1_assembler_all_11_operators_and_tjunction_split() -> None:
    from engine.primitives.assembler import AssemblyPlan, assemble_plan_to_graph
    from engine.primitives.critics import (
        critic_gate1_topology_ports,
        critic_gate3_opensees_smoke,
    )
    from engine.primitives.mesher import mesh_surface_to_quads

    plan = AssemblyPlan.model_validate(
        {
            "title": "Composite Gate, Truss, Orthotropic Panel & Links Test",
            "typology": "composite_test_assembly",
            "ifc_facility_type": "IfcFacility",
            "material_defs": {"ST": {"grade": "S355"}, "RC": {"grade": "C30/37"}},
            "operations": [
                {
                    "op": "define_grid",
                    "x_axes": [{"label": "A", "coord_mm": 0.0}, {"label": "B", "coord_mm": 3000.0}],
                    "y_axes": [{"label": "1", "coord_mm": 0.0}, {"label": "2", "coord_mm": 2400.0}],
                    "levels": [{"id": "L0", "elevation_mm": 0.0}, {"id": "L1", "elevation_mm": 2000.0}],
                },
                {
                    "op": "place_nodes",
                    "nodes": [
                        {"id": "G_BOT", "coords_mm": [0.0, 0.0, 200.0], "port_type": "ROLLER_TRACK"},
                        {"id": "C_T1", "coords_mm": [0.0, 2400.0, 2000.0], "port_type": "CORNER_TWIST_LOCK"},
                    ],
                },
                {
                    "op": "populate_frame_grid",
                    "column_section_ref": "SHS 100x100x5.0",
                    "beam_x_section_ref": "IPE 200",
                    "beam_y_section_ref": "IPE 200",
                    "material_id": "ST",
                    "cantilevers": [
                        {"id": "CANT_1", "base_ref": "B:1:L1", "offset_mm": [1000.0, 0.0, 0.0], "section_ref": "IPE 180"}
                    ],
                },
                # Continuous horizontal rail that pickets will hit -> must auto-split at T-junctions!
                {
                    "op": "span_member",
                    "id": "GATE_BOT_RAIL",
                    "start_ref": "A:1:L0",
                    "end_ref": "B:1:L0",
                    "section_ref": "RHS 60x40x3.0",
                    "material_id": "ST",
                    "role": "rail",
                    "ifc_entity": "IfcMember",
                },
                {
                    "op": "span_member",
                    "id": "GATE_TOP_RAIL",
                    "start_ref": "A:1:L1",
                    "end_ref": "B:1:L1",
                    "section_ref": "RHS 60x40x3.0",
                    "material_id": "ST",
                    "role": "rail",
                },
                # Vertical pickets repeated along X -> lands inside GATE_BOT_RAIL & GATE_TOP_RAIL
                {
                    "op": "repeat_linear",
                    "id_prefix": "PICKET",
                    "total_vec_mm": [3000.0, 0.0, 0.0],
                    "max_spacing_mm": 600.0,
                    "include_ends": False,
                    "start_ref": "A:1:L0",
                    "end_ref": "A:1:L1",
                    "section_ref": "SHS 30x30x1.5",
                    "material_id": "ST",
                    "role": "picket",
                },
                # Scissor-X and Warren trusses
                {
                    "op": "generate_truss",
                    "id_prefix": "TR_SCIS",
                    "start_a": [0.0, 0.0, 2000.0],
                    "end_a": [3000.0, 0.0, 2000.0],
                    "start_b": [0.0, 0.0, 2800.0],
                    "end_b": [3000.0, 0.0, 2800.0],
                    "panel_count": 3,
                    "topology": "scissor_x",
                    "chord_section_ref": "SHS 80x80x4.0",
                    "web_section_ref": "CHS 48.3x3.2",
                    "material_id": "ST",
                },
                {
                    "op": "generate_truss",
                    "id_prefix": "TR_WAR",
                    "start_a": [0.0, 2400.0, 2000.0],
                    "end_a": [3000.0, 2400.0, 2000.0],
                    "start_b": [0.0, 2400.0, 2800.0],
                    "end_b": [3000.0, 2400.0, 2800.0],
                    "panel_count": 4,
                    "topology": "warren",
                    "chord_section_ref": "SHS 80x80x4.0",
                    "web_section_ref": "CHS 48.3x3.2",
                    "material_id": "ST",
                },
                # Transverse roof purlins tying TR_SCIS and TR_WAR top chords in 3D + end gable ties
                {
                    "op": "repeat_linear",
                    "id_prefix": "ROOF_PURLIN",
                    "total_vec_mm": [3000.0, 0.0, 0.0],
                    "max_spacing_mm": 1500.0,
                    "include_ends": True,
                    "start_ref": [0.0, 0.0, 2800.0],
                    "end_ref": [0.0, 2400.0, 2800.0],
                    "section_ref": "PFC 125x65",
                    "material_id": "ST",
                    "role": "purlin",
                },
                {
                    "op": "span_member",
                    "id": "ROOF_BRACE_1",
                    "start_ref": [0.0, 0.0, 2800.0],
                    "end_ref": [3000.0, 2400.0, 2800.0],
                    "section_ref": "CHS 48.3x3.2",
                    "material_id": "ST",
                    "role": "bracing",
                    "end_release": "axial_only",
                },
                {
                    "op": "span_member",
                    "id": "GABLE_BRACE_Y",
                    "start_ref": "A:1:L1",
                    "end_ref": [0.0, 2400.0, 2800.0],
                    "section_ref": "CHS 48.3x3.2",
                    "material_id": "ST",
                    "role": "bracing",
                    "end_release": "axial_only",
                },
                # Orthotropic corrugated panel with opening cutout
                {
                    "op": "surface_panel",
                    "id": "WALL_CORR",
                    "boundary_refs": ["A:2:L0", "B:2:L0", "B:2:L1", "A:2:L1"],
                    "thickness_mm": 1.6,
                    "material_id": "ST",
                    "role": "wall",
                    "behavior": "orthotropic_shell",
                    "orthotropic_profile": {"sheet_thick_mm": 1.6, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
                    "openings": [{"id": "WIN_1", "u_mm": 1000.0, "v_mm": 500.0, "width_mm": 1000.0, "height_mm": 1000.0}],
                    "mesh_nx": 6,
                    "mesh_ny": 4,
                    "ifc_entity": "IfcWall",
                    "ifc_predefined_type": "STANDARD",
                },
                # Connection links: twist_lock + roller_guide (coincident auto-slave)
                {
                    "op": "connection_link",
                    "id": "TL_1",
                    "node_a": "C_T1",
                    "node_b": "A:2:L1",
                    "link_type": "twist_lock",
                    "port_a": "CORNER_TWIST_LOCK",
                    "port_b": "CORNER_TWIST_LOCK",
                },
                {
                    "op": "connection_link",
                    "id": "RG_1",
                    "node_a": "G_BOT",
                    "link_type": "roller_guide",
                    "port_a": "ROLLER_TRACK",
                    "port_b": "TOP_SEAT",
                    "axis": "x",
                    "slave_restraint": "fixed",
                },
                # Supports: pile_group & ballast_block
                {
                    "op": "place_support",
                    "id": "PILES_A",
                    "target_refs": ["A:1:L0", "B:1:L0"],
                    "support_type": "pile_group",
                    "pile_count": 2,
                    "pile_diameter_mm": 450.0,
                    "pile_length_mm": 9000.0,
                    "allowable_bearing_kpa": 220.0,
                },
                {
                    "op": "place_support",
                    "id": "BAL_B",
                    "target_refs": ["A:2:L0", "B:2:L0"],
                    "support_type": "ballast_block",
                    "dimensions_mm": [1000.0, 1000.0, 600.0],
                    "sliding_friction_mu": 0.5,
                },
                {"op": "apply_load", "id": "SW", "load_case": "Gk", "target_type": "self_weight_auto"},
                {
                    "op": "add_annotation",
                    "kind": "geotech",
                    "label": "Pile Founding Stratum",
                    "value": 9000,
                    "unit": "mm",
                    "code_ref": "EN 1997-1 §7",
                },
            ],
        }
    )

    graph = assemble_plan_to_graph(plan)
    # T-junction splitting must split GATE_BOT_RAIL at the 4 interior picket nodes -> 5 segments
    rail_segs = [m for m in graph.members if m.id.startswith("GATE_BOT_RAIL_TJ")]
    assert len(rail_segs) == 5

    # Openings recorded and mesher omits voided quads cleanly
    assert len(graph.openings) == 1
    wall_surf = next(s for s in graph.surfaces if s.id == "WALL_CORR")
    assert wall_surf.orthotropic_props is not None
    assert wall_surf.thickness_mm > 10.0
    n_lookup = {n.id: n for n in graph.nodes}
    corners = [{"id": nid, "x_mm": n_lookup[nid].x_mm, "y_mm": n_lookup[nid].y_mm, "z_mm": n_lookup[nid].z_mm} for nid in wall_surf.node_ids]
    meshed = mesh_surface_to_quads("WALL_CORR", corners, wall_surf.thickness_mm, wall_surf.material, nx=6, ny=4, openings=wall_surf.openings)
    assert meshed.omitted_opening_quads >= 2
    assert len(meshed.shell_elements) < 24

    # Links & supports & annotations populated
    assert any(lnk.link_type == "twist_lock" for lnk in graph.links)
    assert any(lnk.link_type == "roller_guide" for lnk in graph.links)
    assert any(s.foundation_type == "pile_group" for s in graph.supports)
    assert any(s.foundation_type == "ballast_block" for s in graph.supports)
    assert len(graph.annotations) == 1

    ok1, errs1 = critic_gate1_topology_ports(graph)
    assert ok1, f"Gate 1 failed unexpectedly: {errs1}"

    ok3, errs3, diag3 = critic_gate3_opensees_smoke(graph)
    assert ok3, f"Gate 3 failed unexpectedly: {errs3} | diag={diag3}"
    assert diag3["analyze_rc"] == 0
    assert diag3["max_disp_mm"] < 5000.0


def test_wave1_critic_gates_and_bounded_repair_loop() -> None:
    from engine.primitives.assembler import AssemblyPlan, assemble_plan_to_graph
    from engine.primitives.critics import (
        critic_gate1_topology_ports,
        critic_gate2_fidelity,
        critic_gate3_opensees_smoke,
    )
    from engine.structural_graph import AssemblySynthesisError, synthesize_structural_graph
    from unittest.mock import MagicMock

    # 1. Gate 1 rejects floating/disconnected member
    floating_plan = AssemblyPlan.model_validate(
        {
            "title": "Floating Member Test",
            "operations": [
                {
                    "op": "place_nodes",
                    "nodes": [
                        {"id": "B1", "coords_mm": [0, 0, 0], "restraint": "fixed"},
                        {"id": "T1", "coords_mm": [0, 0, 3000]},
                        {"id": "F1", "coords_mm": [5000, 5000, 3000]},
                        {"id": "F2", "coords_mm": [8000, 5000, 3000]},
                    ],
                },
                {"op": "span_member", "id": "COL1", "start_ref": "B1", "end_ref": "T1", "section_ref": "SHS 150x150x6.3", "role": "column"},
                {"op": "span_member", "id": "FLOAT_BEAM", "start_ref": "F1", "end_ref": "F2", "section_ref": "IPE 200", "role": "beam"},
            ],
        }
    )
    g_float = assemble_plan_to_graph(floating_plan)
    ok1, errs1 = critic_gate1_topology_ports(g_float)
    assert not ok1 and any("floating/disconnected" in e.lower() for e in errs1)

    # 2. Gate 2 rejects 1-storey 3200 mm graph against 6-storey fidelity_contract
    small_plan = AssemblyPlan.model_validate(
        {
            "title": "Tiny 1-Storey Box",
            "operations": [
                {
                    "op": "define_grid",
                    "x_axes": [0, 5000],
                    "y_axes": [0, 4500],
                    "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 3200}],
                },
                {"op": "populate_frame_grid", "material_id": "C25/30"},
                {"op": "place_support", "target_refs": ["A:1:L0", "B:1:L0", "A:2:L0", "B:2:L0"], "support_type": "pad_footing"},
            ],
        }
    )
    g_small = assemble_plan_to_graph(small_plan)
    ok2, errs2, _ = critic_gate2_fidelity(
        g_small,
        {"z_bounds_mm": [17400, 19500], "expected_storeys": 6, "required_foundation_types": ["pile_group"]},
    )
    assert not ok2
    assert any("Z height" in e for e in errs2)
    assert any("storeys" in e for e in errs2)
    assert any("pile_group" in e for e in errs2)

    # 3. Gate 3 rejects an unbraced mechanism (pinned bases + pinned beams, no bracing)
    mech_plan = AssemblyPlan.model_validate(
        {
            "title": "Unbraced Mechanism",
            "operations": [
                {
                    "op": "place_nodes",
                    "nodes": [
                        {"id": "B1", "coords_mm": [0, 0, 0], "restraint": "pinned"},
                        {"id": "B2", "coords_mm": [4000, 0, 0], "restraint": "pinned"},
                        {"id": "B3", "coords_mm": [4000, 4000, 0], "restraint": "pinned"},
                        {"id": "B4", "coords_mm": [0, 4000, 0], "restraint": "pinned"},
                        {"id": "T1", "coords_mm": [0, 0, 3000]},
                        {"id": "T2", "coords_mm": [4000, 0, 3000]},
                        {"id": "T3", "coords_mm": [4000, 4000, 3000]},
                        {"id": "T4", "coords_mm": [0, 4000, 3000]},
                    ],
                },
                {"op": "span_member", "id": "C1", "start_ref": "B1", "end_ref": "T1", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "axial_only"},
                {"op": "span_member", "id": "C2", "start_ref": "B2", "end_ref": "T2", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "axial_only"},
                {"op": "span_member", "id": "C3", "start_ref": "B3", "end_ref": "T3", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "axial_only"},
                {"op": "span_member", "id": "C4", "start_ref": "B4", "end_ref": "T4", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "axial_only"},
                {"op": "span_member", "id": "R1", "start_ref": "T1", "end_ref": "T2", "section_ref": "SHS 100x100x5.0", "role": "beam", "end_release": "pinned"},
                {"op": "span_member", "id": "R2", "start_ref": "T2", "end_ref": "T3", "section_ref": "SHS 100x100x5.0", "role": "beam", "end_release": "pinned"},
                {"op": "span_member", "id": "R3", "start_ref": "T3", "end_ref": "T4", "section_ref": "SHS 100x100x5.0", "role": "beam", "end_release": "pinned"},
                {"op": "span_member", "id": "R4", "start_ref": "T4", "end_ref": "T1", "section_ref": "SHS 100x100x5.0", "role": "beam", "end_release": "pinned"},
                {"op": "place_support", "target_refs": ["B1", "B2", "B3", "B4"], "support_type": "pinned"},
            ],
        }
    )
    # Note: axial_only column is also caught by port release check, so test pure pinned-base + pinned-beams mechanism via valid column release="rigid" + pinned bases + pinned-end beams
    mech_plan_2 = AssemblyPlan.model_validate(
        {
            "title": "Unbraced Pinned Frame Mechanism",
            "operations": [
                {
                    "op": "place_nodes",
                    "nodes": [
                        {"id": "B1", "coords_mm": [0, 0, 0], "restraint": "pinned"},
                        {"id": "B2", "coords_mm": [4000, 0, 0], "restraint": "pinned"},
                        {"id": "T1", "coords_mm": [0, 0, 3000]},
                        {"id": "T2", "coords_mm": [4000, 0, 3000]},
                    ],
                },
                {"op": "span_member", "id": "C1", "start_ref": "B1", "end_ref": "T1", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "pinned"},
                {"op": "span_member", "id": "C2", "start_ref": "B2", "end_ref": "T2", "section_ref": "SHS 100x100x5.0", "role": "column", "end_release": "pinned"},
                {"op": "span_member", "id": "B_TOP", "start_ref": "T1", "end_ref": "T2", "section_ref": "SHS 100x100x5.0", "role": "beam", "end_release": "pinned"},
                {"op": "place_support", "target_refs": ["B1", "B2"], "support_type": "pinned"},
            ],
        }
    )
    g_mech = assemble_plan_to_graph(mech_plan_2)
    ok3, errs3, _ = critic_gate3_opensees_smoke(g_mech)
    assert not ok3 and any("Gate 3" in e for e in errs3)

    # 4. Multi-turn mock LLM repair loop: fails attempt 1 (Gate 2 height/storeys), succeeds on attempt 2
    bad_plan_dict = small_plan.model_dump()
    good_plan_dict = {
        "title": "6-Storey RC Frame on Piles",
        "typology": "multistorey_rc_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"RC": {"grade": "C30/37"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [0, 6000],
                "y_axes": [0, 5000],
                "levels": [
                    {"id": "L0", "elevation_mm": 0},
                    {"id": "L1", "elevation_mm": 3000},
                    {"id": "L2", "elevation_mm": 6000},
                    {"id": "L3", "elevation_mm": 9000},
                    {"id": "L4", "elevation_mm": 12000},
                    {"id": "L5", "elevation_mm": 15000},
                    {"id": "L6", "elevation_mm": 18000},
                ],
            },
            {"op": "populate_frame_grid", "material_id": "RC", "column_section_ref": "RECT 400x400", "beam_x_section_ref": "RECT 300x500", "beam_y_section_ref": "RECT 300x500"},
            {"op": "place_support", "target_refs": ["A:1:L0", "B:1:L0", "A:2:L0", "B:2:L0"], "support_type": "pile_group", "pile_count": 4, "pile_diameter_mm": 600, "pile_length_mm": 12000},
            {"op": "apply_load", "load_case": "Gk", "target_type": "self_weight_auto"},
        ],
    }

    calls = {"n": 0}

    def _multi_turn_post(url, headers, payload, timeout):
        calls["n"] += 1
        body_data = bad_plan_dict if calls["n"] == 1 else good_plan_dict
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(body_data)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    contract = {"z_bounds_mm": [17400, 19500], "expected_storeys": 6, "required_foundation_types": ["pile_group"]}
    synth = synthesize_structural_graph(
        brief="6-storey RC frame apartment on piles",
        fidelity_contract=contract,
        max_assembly_repairs=3,
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_multi_turn_post,
    )
    assert calls["n"] == 2
    assert synth["mode"] == "llm"
    assert len(synth["assembly_repair_log"]) == 2
    assert synth["assembly_repair_log"][0]["status"] == "failed"
    assert synth["assembly_repair_log"][1]["status"] == "passed"
    assert synth["fidelity_report"]["storey_count"] == 6

    # 5. Exhausted retries raise AssemblySynthesisError with fallback_used=False (never a water tank tower!)
    def _always_bad_post(url, headers, payload, timeout):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(bad_plan_dict)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    with pytest.raises(AssemblySynthesisError) as exc_info:
        synthesize_structural_graph(
            brief="6-storey RC frame apartment on piles",
            fidelity_contract=contract,
            max_assembly_repairs=2,
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            http_post=_always_bad_post,
        )
    err = exc_info.value
    assert err.fallback_used is False
    assert err.stage == "gate2"
    assert len(err.repair_log) == 3
    assert err.critic_errors

    # 6. Missing API key in live mode raises AssemblySynthesisError (fallback_used=False)
    with pytest.raises(AssemblySynthesisError) as no_key_exc:
        synthesize_structural_graph(brief="Elevated water tank tower", api_key="")
    assert no_key_exc.value.fallback_used is False
    assert no_key_exc.value.stage == "llm_call"


def test_apply_load_target_type_normalization_and_plan_parse_repair_retry() -> None:
    import json
    from unittest.mock import MagicMock

    from engine.primitives.assembler import ApplyLoadOp, get_compact_assembly_schema_prompt
    from engine.structural_graph import (
        AssemblySynthesisError,
        GRAPH_SYSTEM_PROMPT,
        synthesize_structural_graph,
    )

    schema_prompt = get_compact_assembly_schema_prompt()
    for lit in ("node", "member", "surface", "self_weight_auto"):
        assert lit in schema_prompt
    assert "node | member | surface | self_weight_auto" not in GRAPH_SYSTEM_PROMPT

    for raw, expected in [
        ("point", "node"),
        ("nodal", "node"),
        ("joint", "node"),
        ("point_load", "node"),
        ("line", "member"),
        ("beam", "member"),
        ("column", "member"),
        ("bar", "member"),
        ("udl", "member"),
        ("area", "surface"),
        ("panel", "surface"),
        ("slab", "surface"),
        ("shell", "surface"),
        ("pressure", "surface"),
        ("distributed", "surface"),
        ("self_weight", "self_weight_auto"),
        ("gravity_auto", "self_weight_auto"),
        ("dead_auto", "self_weight_auto"),
    ]:
        op = ApplyLoadOp(op="apply_load", target_type=raw)
        assert op.target_type == expected

    bad_schema_plan = {
        "title": "Simple Frame",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 4000}],
                "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 4000}],
                "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 3000}],
            },
            {
                "op": "apply_load",
                "id": "LD_BAD",
                "load_case": "Qk",
                "target_type": "invalid_typo_target",
                "target_refs": ["A:1:L1"],
                "point_force_kn": [0, 0, -10.0],
            },
        ],
    }

    valid_plan = {
        "title": "Simple Frame",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 4000}],
                "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 4000}],
                "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 3000}],
            },
            {
                "op": "populate_frame_grid",
                "column_section_ref": "SHS 200x200x8.0",
                "beam_x_section_ref": "IPE 240",
                "beam_y_section_ref": "IPE 240",
                "material_id": "ST",
                "include_slabs": False,
            },
            {
                "op": "span_member",
                "id": "BR1",
                "group": "BRACE",
                "start_ref": "A:1:L0",
                "end_ref": "B:1:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pinned",
                "ifc_entity": "IfcMember",
                "ifc_predefined_type": "BRACE",
            },
            {
                "op": "span_member",
                "id": "BR2",
                "group": "BRACE",
                "start_ref": "A:1:L0",
                "end_ref": "A:2:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pinned",
                "ifc_entity": "IfcMember",
                "ifc_predefined_type": "BRACE",
            },
            {
                "op": "place_support",
                "id": "FND",
                "target_refs": ["A:1:L0", "B:1:L0", "B:2:L0", "A:2:L0"],
                "support_type": "pad_footing",
                "allowable_bearing_kpa": 150,
                "dimensions_mm": [1200, 1200, 400],
                "ifc_entity": "IfcFooting",
                "ifc_predefined_type": "PAD_FOOTING",
            },
            {
                "op": "apply_load",
                "id": "LD_PT",
                "load_case": "Qk",
                "target_type": "point",
                "target_refs": ["A:1:L1"],
                "point_force_kn": [0, 0, -15.0],
            },
        ],
    }

    seen_prompts: list[str] = []

    def _retry_post(url, headers, payload, timeout):
        user_msg = payload["messages"][-1]["content"]
        seen_prompts.append(user_msg)
        resp = MagicMock()
        resp.status_code = 200
        chosen = bad_schema_plan if len(seen_prompts) == 1 else valid_plan
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(chosen)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    res = synthesize_structural_graph(
        brief="Single-bay 4m x 4m x 3m steel frame",
        max_assembly_repairs=2,
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_retry_post,
    )
    assert len(seen_prompts) == 2
    assert "REPAIR FEEDBACK (Attempt 1 failed AssemblyPlan validation)" in seen_prompts[1]
    assert res["mode"] == "llm"
    assert res["assembly_repair_log"][0]["stage"] == "plan_parse"
    assert res["assembly_repair_log"][0]["status"] == "failed"
    assert res["assembly_repair_log"][1]["status"] == "passed"

    # Exhausted plan_parse retries raise AssemblySynthesisError(stage="plan_parse")
    def _always_bad_schema_post(url, headers, payload, timeout):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(bad_schema_plan)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    with pytest.raises(AssemblySynthesisError) as exc_info:
        synthesize_structural_graph(
            brief="Single-bay 4m x 4m x 3m steel frame",
            max_assembly_repairs=1,
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            http_post=_always_bad_schema_post,
        )
    assert exc_info.value.stage == "plan_parse"
    assert len(exc_info.value.repair_log) == 2


def test_schema_prompt_sync_and_plan_normalizer_and_unified_repair_loop() -> None:
    import json
    from unittest.mock import MagicMock

    from engine.llm_provider import call_llm_json
    from engine.primitives.assembler import AssemblyPlan, get_compact_assembly_schema_prompt
    from engine.primitives.plan_normalizer import normalize_assembly_plan_dict
    from engine.structural_graph import synthesize_structural_graph

    # 1. get_compact_assembly_schema_prompt stays in sync with AssemblyPlan literals & all 11 operators
    schema_prompt = get_compact_assembly_schema_prompt()
    for op_name in (
        "define_grid",
        "place_nodes",
        "span_member",
        "populate_frame_grid",
        "repeat_linear",
        "generate_truss",
        "surface_panel",
        "connection_link",
        "place_support",
        "apply_load",
        "add_annotation",
    ):
        assert f'op="{op_name}"' in schema_prompt
    for token in (
        "node",
        "member",
        "surface",
        "self_weight_auto",
        "scissor_x",
        "pad_footing",
        "elastomeric_bearing",
        "orthotropic_shell",
    ):
        assert token in schema_prompt

    # 2. normalize_assembly_plan_dict normalizes aliases across operators + numeric strings + accurate log
    raw_plan = {
        "title": "Normalized Multi-Operator Assembly",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": "0 mm"}, {"label": "B", "coord_mm": "5200 mm"}],
                "y_axes": [{"label": "1", "coord_mm": "0 mm"}, {"label": "2", "coord_mm": "4000 mm"}],
                "levels": [{"id": "L0", "elevation_mm": "0 mm"}, {"id": "L1", "elevation_mm": "3200 mm"}],
            },
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "N_TOP", "coords_mm": ["0 mm", "0 mm", "3200 mm"], "restraint": "Fixed Support"},
                ],
            },
            {
                "op": "span_member",
                "id": "BR1",
                "start": "A:1:L0",
                "end": "B:1:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pin",
            },
            {
                "op": "generate_truss",
                "id_prefix": "TR1",
                "start_a": ["0 mm", "0 mm", "3200 mm"],
                "end_a": ["5200 mm", "0 mm", "3200 mm"],
                "start_b": ["0 mm", "0 mm", "4000 mm"],
                "end_b": ["5200 mm", "0 mm", "4000 mm"],
                "panel_count": 4,
                "topology": "Scissor-X",
                "web_release": "truss",
            },
            {
                "op": "surface_panel",
                "id": "DECK",
                "boundary_refs": ["A:1:L1", "B:1:L1", "B:2:L1", "A:2:L1"],
                "thickness_mm": "150 mm",
                "behavior": "plate",
            },
            {
                "op": "connection_link",
                "id": "LNK1",
                "node_a": "A:1:L1",
                "link_type": "Rubber Bearing",
            },
            {
                "op": "place_support",
                "id": "FND1",
                "target_refs": ["A:1:L0", "B:1:L0"],
                "support_type": "isolated_footing",
                "allowable_bearing_kpa": "200 kPa",
                "dimensions_mm": ["1500 mm", "1500 mm", "450 mm"],
            },
            {
                "op": "apply_load",
                "id": "LD1",
                "load_case": "Qk",
                "target_type": "point_load",
                "target_refs": ["A:1:L1"],
                "point_force_kn": ["0 kN", "0 kN", "-25.0 kN"],
            },
        ],
    }

    normalized, norm_log = normalize_assembly_plan_dict(raw_plan)
    # Input dict must not be mutated
    assert raw_plan["operations"][0]["x_axes"][1]["coord_mm"] == "5200 mm"
    assert raw_plan["operations"][7]["target_type"] == "point_load"

    # Verify normalized values across all operators
    assert normalized["operations"][0]["x_axes"][1]["coord_mm"] == 5200.0
    assert normalized["operations"][1]["nodes"][0]["restraint"] == "fixed"
    assert normalized["operations"][2]["start_ref"] == "A:1:L0"
    assert normalized["operations"][2]["end_ref"] == "B:1:L1"
    assert normalized["operations"][2]["end_release"] == "pinned"
    assert normalized["operations"][3]["topology"] == "scissor_x"
    assert normalized["operations"][3]["web_release"] == "axial_only"
    assert normalized["operations"][4]["behavior"] == "shell"
    assert normalized["operations"][4]["thickness_mm"] == 150.0
    assert normalized["operations"][5]["link_type"] == "elastomeric_bearing"
    assert normalized["operations"][6]["support_type"] == "pad_footing"
    assert normalized["operations"][6]["allowable_bearing_kpa"] == 200.0
    assert normalized["operations"][6]["dimensions_mm"] == [1500.0, 1500.0, 450.0]
    assert normalized["operations"][7]["target_type"] == "node"
    assert normalized["operations"][7]["point_force_kn"] == [0.0, 0.0, -25.0]

    # Verify accurate normalization_log entries
    log_joined = "\n".join(norm_log)
    for expected_sub in (
        "'5200 mm' -> 5200.0",
        "'Fixed Support' -> 'fixed'",
        "operations[2].start -> operations[2].start_ref",
        "'pin' -> 'pinned'",
        "'Scissor-X' -> 'scissor_x'",
        "'plate' -> 'shell'",
        "'Rubber Bearing' -> 'elastomeric_bearing'",
        "'isolated_footing' -> 'pad_footing'",
        "'point_load' -> 'node'",
    ):
        assert expected_sub in log_joined
    assert len(norm_log) >= 20
    # Normalized dict must validate cleanly against AssemblyPlan
    validated = AssemblyPlan.model_validate(normalized)
    assert len(validated.operations) == 8

    # 3. Unified repair loop recovers cleanly from invalid plan_parse on attempt 1 -> valid on attempt 2
    bad_plan = {
        "title": "Portal Frame",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "place_support",
                "id": "SUP1",
                "target_refs": ["A:1:L0"],
                "support_type": "sky_hook_invalid",
            },
        ],
    }
    recoverable_plan = {
        "title": "Portal Frame",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": "0 mm"}, {"label": "B", "coord_mm": "5200 mm"}],
                "y_axes": [{"label": "1", "coord_mm": "0 mm"}, {"label": "2", "coord_mm": "4000 mm"}],
                "levels": [{"id": "L0", "elevation_mm": "0 mm"}, {"id": "L1", "elevation_mm": "3200 mm"}],
            },
            {
                "op": "populate_frame_grid",
                "column_section_ref": "SHS 200x200x8.0",
                "beam_x_section_ref": "IPE 240",
                "beam_y_section_ref": "IPE 240",
                "material_id": "ST",
                "include_slabs": False,
            },
            {
                "op": "span_member",
                "id": "BR1",
                "group": "BRACE",
                "start": "A:1:L0",
                "end": "B:1:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pin",
            },
            {
                "op": "span_member",
                "id": "BR2",
                "group": "BRACE",
                "start": "A:1:L0",
                "end": "A:2:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pin",
            },
            {
                "op": "place_support",
                "id": "FND",
                "target_refs": ["A:1:L0", "B:1:L0", "B:2:L0", "A:2:L0"],
                "support_type": "isolated_footing",
                "allowable_bearing_kpa": "180 kPa",
                "dimensions_mm": ["1200 mm", "1200 mm", "400 mm"],
            },
            {
                "op": "apply_load",
                "id": "LD_PT",
                "load_case": "Qk",
                "target_type": "point_load",
                "target_refs": ["A:1:L1"],
                "point_force_kn": ["0 kN", "0 kN", "-15.0 kN"],
            },
        ],
    }

    seen: list[dict] = []

    def _recovering_post(url, headers, payload, timeout):
        seen.append(payload)
        resp = MagicMock()
        resp.status_code = 200
        body_obj = bad_plan if len(seen) == 1 else recoverable_plan
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(body_obj)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    res = synthesize_structural_graph(
        brief="Single-bay 5.2m x 4.0m steel frame",
        max_assembly_repairs=2,
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_recovering_post,
    )
    assert len(seen) == 2
    assert seen[0]["response_format"] == {"type": "json_object"}
    assert seen[0]["stream"] is True
    retry_prompt = seen[1]["messages"][-1]["content"]
    assert "sky_hook_invalid" in retry_prompt
    assert "pad_footing" in retry_prompt
    assert res["mode"] == "llm"
    assert res["assembly_repair_log"][0]["stage"] == "plan_parse"
    assert res["assembly_repair_log"][0]["status"] == "failed"
    assert res["assembly_repair_log"][1]["status"] == "passed"
    assert res["graph"]["metadata"]["normalization_log"]

    # 4. Structured json_mode fallback test in call_llm_json (json_schema -> json_object -> plain)
    rf_modes: list[Any] = []

    def _rf_fallback_post(url, headers, payload, timeout):
        rf_modes.append(payload.get("response_format"))
        resp = MagicMock()
        if payload.get("response_format") is not None:
            resp.status_code = 400
            resp.json.return_value = {"error": {"message": "response_format rejected"}}
            resp.text = "response_format rejected"
            return resp
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": '{"ok": true}'}}]}
        resp.text = '{"ok": true}'
        return resp

    llm_out = call_llm_json(
        "sys",
        "usr",
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        json_mode=True,
        json_schema={"type": "object"},
        http_post=_rf_fallback_post,
    )
    assert llm_out["ok"] is True
    assert rf_modes == [{"type": "json_schema", "json_schema": {"name": "assembly_plan", "schema": {"type": "object"}}}, {"type": "json_object"}, None]

    # 5. Unified repair loop also recovers from json_extract failure on attempt 1
    json_err_calls = {"n": 0}

    def _json_extract_retry_post(url, headers, payload, timeout):
        json_err_calls["n"] += 1
        resp = MagicMock()
        resp.status_code = 200
        if json_err_calls["n"] == 1:
            resp.json.return_value = {"choices": [{"message": {"content": "Not valid JSON prose output"}}]}
        else:
            resp.json.return_value = {"choices": [{"message": {"content": json.dumps(recoverable_plan)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    res_json_recover = synthesize_structural_graph(
        brief="Single-bay 5.2m x 4.0m steel frame",
        max_assembly_repairs=1,
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_json_extract_retry_post,
    )
    assert res_json_recover["mode"] == "llm"
    assert res_json_recover["assembly_repair_log"][0]["stage"] == "json_extract"
    assert res_json_recover["assembly_repair_log"][1]["status"] == "passed"


def test_vector3d_schema_dict_coercion_and_bare_scalar_repair_loop() -> None:
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from engine.primitives.assembler import AssemblyPlan, get_compact_assembly_schema_prompt
    from engine.primitives.plan_normalizer import normalize_assembly_plan_dict
    from engine.structural_graph import (
        AssemblySynthesisError,
        GRAPH_SYSTEM_PROMPT,
        synthesize_structural_graph,
    )
    from ui.app import app

    # 1. Schema prompt reflects global +Z convention and [x, y, z] 3-vector shapes for all vector fields
    schema_prompt = get_compact_assembly_schema_prompt()
    assert "+Z" in schema_prompt and "-Z" in schema_prompt
    for vec_field in (
        "point_force_kn",
        "point_moment_knm",
        "udl_member_kn_m",
        "coords_mm",
        "offset_mm",
        "step_vec_mm",
        "total_vec_mm",
    ):
        assert f"{vec_field}: [x, y, z]" in schema_prompt
    assert " | " not in GRAPH_SYSTEM_PROMPT

    # 2. Dict-to-vector coercion works across x/y/z, fx/fy/fz, wx/wy/wz, while bare scalars are NOT guessed
    raw_dict_vecs = {
        "title": "Vector Normalization Test",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "operations": [
            {
                "op": "place_nodes",
                "nodes": [
                    {"id": "N1", "coords_mm": {"x": "0 mm", "y": "0 mm", "z": "3000 mm"}, "offset_mm": {"x": 100, "y": 0, "z": 0}},
                ],
            },
            {
                "op": "repeat_linear",
                "id_prefix": "R",
                "count": 2,
                "step_vec_mm": {"x": 1000, "y": 0, "z": 0},
                "node_ref": "N1",
            },
            {
                "op": "apply_load",
                "id": "L_PT",
                "load_case": "Wk",
                "target_type": "node",
                "target_refs": ["N1"],
                "point_force_kn": {"fx": "0.5 kN", "fy": 0.0, "fz": 0.0},
            },
            {
                "op": "apply_load",
                "id": "L_UDL",
                "load_case": "Wk",
                "target_type": "member",
                "target_refs": ["M1"],
                "udl_member_kn_m": {"wx": 0.0, "wy": 0.35, "wz": 0.0},
            },
        ],
    }
    norm_vecs, vec_log = normalize_assembly_plan_dict(raw_dict_vecs)
    assert norm_vecs["operations"][0]["nodes"][0]["coords_mm"] == [0.0, 0.0, 3000.0]
    assert norm_vecs["operations"][0]["nodes"][0]["offset_mm"] == [100.0, 0.0, 0.0]
    assert norm_vecs["operations"][1]["step_vec_mm"] == [1000.0, 0.0, 0.0]
    assert norm_vecs["operations"][2]["point_force_kn"] == [0.5, 0.0, 0.0]
    assert norm_vecs["operations"][3]["udl_member_kn_m"] == [0.0, 0.35, 0.0]
    assert len(vec_log) == 5
    AssemblyPlan.model_validate(norm_vecs)

    # Strict safety rule: bare scalars on force/moment/UDL vector fields are NOT normalized to a guessed axis
    bare_scalar_plan = {
        "title": "Bare Scalar Reject Test",
        "typology": "steel_frame",
        "ifc_facility_type": "IfcBuilding",
        "material_defs": {"ST": {"grade": "S275"}},
        "operations": [
            {
                "op": "define_grid",
                "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 4000}],
                "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 4000}],
                "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 3000}],
            },
            {
                "op": "populate_frame_grid",
                "column_section_ref": "SHS 200x200x8.0",
                "beam_x_section_ref": "IPE 240",
                "beam_y_section_ref": "IPE 240",
                "material_id": "ST",
                "include_slabs": False,
            },
            {
                "op": "span_member",
                "id": "BR1",
                "start_ref": "A:1:L0",
                "end_ref": "B:1:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pinned",
            },
            {
                "op": "span_member",
                "id": "BR2",
                "start_ref": "A:1:L0",
                "end_ref": "A:2:L1",
                "section_ref": "CHS 76.1x4.0",
                "material_id": "ST",
                "role": "bracing",
                "end_release": "pinned",
            },
            {
                "op": "place_support",
                "id": "FND",
                "target_refs": ["A:1:L0", "B:1:L0", "B:2:L0", "A:2:L0"],
                "support_type": "pad_footing",
            },
            {
                "op": "apply_load",
                "id": "LD_SCALAR",
                "load_case": "Wk",
                "target_type": "node",
                "target_refs": ["A:1:L1"],
                "point_force_kn": 0.5,
            },
        ],
    }
    untouched, untouched_log = normalize_assembly_plan_dict(bare_scalar_plan)
    assert untouched["operations"][-1]["point_force_kn"] == 0.5
    assert untouched_log == []

    # 3. Bare scalar fails plan_parse with [x, y, z] hint and recovers cleanly on attempt 2
    fixed_vector_plan = json.loads(json.dumps(bare_scalar_plan))
    fixed_vector_plan["operations"][-1]["point_force_kn"] = [0.0, 0.5, 0.0]

    prompts_seen: list[str] = []

    def _scalar_then_vector_post(url, headers, payload, timeout):
        prompts_seen.append(payload["messages"][-1]["content"])
        resp = MagicMock()
        resp.status_code = 200
        chosen = bare_scalar_plan if len(prompts_seen) == 1 else fixed_vector_plan
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(chosen)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    res = synthesize_structural_graph(
        brief="Single-bay 4m x 4m x 3m steel frame with 0.5 kN lateral push",
        max_assembly_repairs=2,
        provider="openai",
        model="gpt-4o-mini",
        api_key="test-key",
        http_post=_scalar_then_vector_post,
    )
    assert len(prompts_seen) == 2
    assert "Expected a 3-element [x, y, z] list in kN" in prompts_seen[1]
    assert res["mode"] == "llm"
    assert res["assembly_repair_log"][0]["stage"] == "plan_parse"
    assert res["assembly_repair_log"][0]["status"] == "failed"
    assert "Expected a 3-element [x, y, z] list" in res["assembly_repair_log"][0]["errors"][0]
    assert res["assembly_repair_log"][1]["status"] == "passed"

    # Exhausted plan_parse retries expose assembly_repair_log in HTTP 422 JSON payload
    client = TestClient(app)

    def _always_scalar_post(url, headers, payload, timeout):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"choices": [{"message": {"content": json.dumps(bare_scalar_plan)}}]}
        resp.text = json.dumps(resp.json.return_value)
        return resp

    import engine.structural_graph as sg_mod
    orig_call = sg_mod.call_llm_json
    try:
        sg_mod.call_llm_json = lambda *a, **kw: orig_call(*a, **{**kw, "http_post": _always_scalar_post})
        r422 = client.post(
            "/api/design/synthesize-and-run",
            json={
                "brief": "4m steel frame",
                "provider": "openai",
                "api_key": "test-key",
                "allow_fallback": False,
            },
        )
    finally:
        sg_mod.call_llm_json = orig_call

    assert r422.status_code == 422
    body422 = r422.json()
    assert body422["fallback_used"] is False
    assert body422["stage"] == "plan_parse"
    assert len(body422["assembly_repair_log"]) == 4
    assert body422["assembly_repair_log"] == body422["repair_log"]


def test_gate2_tightened_surface_actions_openings_and_planar_guards() -> None:
    from engine.engineering_agent import build_fidelity_contract
    from engine.primitives.assembler import AssemblyPlan, assemble_plan_to_graph
    from engine.primitives.critics import critic_gate2_fidelity

    # 1. Contract extraction checks (shear core, openings, seismic/wind, strip footing vs bearing pad, tight track bounds)
    fc_apt = build_fidelity_contract(
        "5-storey RC apartment building (16500x10000 mm plan), ShellMITC4 slabs + RC shear core walls + stairwell opening cutout, DCM seismic EN 1998-1, wind vb=22 m/s, pile_group",
        ifc_facility_type="IfcBuilding",
    ).model_dump()
    assert "shear_wall" in fc_apt["required_surface_roles"]
    assert "slab" in fc_apt["required_surface_roles"]
    assert fc_apt["min_openings"] == 1
    assert "seismic" in fc_apt["required_actions"]
    assert "wind" in fc_apt["required_actions"]
    assert fc_apt["require_3d_extents"] is True

    fc_br = build_fidelity_contract(
        "Single-span stream road bridge, clear span 4000 mm, deck width 6000 mm, strip footings, elastomeric bearings",
        answered_questions=[
            {"id": "bearing_type", "answer": "Plain pad (unrestrained)", "maps_to_param": "bearing_type", "answered": True},
            {"id": "strip_footing_width", "answer": 1500, "maps_to_param": "strip_footing_width_mm", "answered": True},
        ],
        ifc_facility_type="IfcBridge",
    ).model_dump()
    assert fc_br["required_foundation_type"] == "strip_footing"
    assert "deck" in fc_br["required_surface_roles"]

    fc_gate = build_fidelity_contract(
        "Steel sliding gate, straight ground track 9700 mm, wind vb=22 m/s, 0.5 kN horizontal push",
        ifc_facility_type="IfcFacility",
    ).model_dump()
    assert fc_gate["x_bounds_mm"][0] <= 9700.0 <= fc_gate["x_bounds_mm"][1]
    assert fc_gate["x_bounds_mm"][1] < 9900.0
    assert "wind" in fc_gate["required_actions"]
    assert "lateral_push" in fc_gate["required_actions"]

    # 2. Multi-storey frame with slabs only (missing shear_wall, missing seismic/wind, missing opening) -> Gate 2 FAIL
    base_ops = [
        {
            "op": "define_grid",
            "x_axes": [{"label": "A", "coord_mm": 0}, {"label": "B", "coord_mm": 5500}],
            "y_axes": [{"label": "1", "coord_mm": 0}, {"label": "2", "coord_mm": 5000}],
            "levels": [{"id": "L0", "elevation_mm": 0}, {"id": "L1", "elevation_mm": 3000}, {"id": "L2", "elevation_mm": 6000}],
        },
        {
            "op": "populate_frame_grid",
            "material_id": "RC",
            "column_section_ref": "RECT 400x400",
            "beam_x_section_ref": "RECT 300x500",
            "beam_y_section_ref": "RECT 300x500",
            "include_slabs": True,
            "slab_thickness_mm": 200.0,
        },
        {"op": "place_support", "id": "PILES", "target_refs": ["A:1:L0", "B:1:L0", "B:2:L0", "A:2:L0"], "support_type": "pile_group", "pile_count": 4},
        {"op": "apply_load", "id": "SW", "load_case": "Gk", "target_type": "self_weight_auto"},
    ]
    g_missing = assemble_plan_to_graph(
        AssemblyPlan.model_validate(
            {
                "title": "Apartment Missing Core/Actions",
                "typology": "rc_apartment",
                "ifc_facility_type": "IfcBuilding",
                "material_defs": {"RC": {"grade": "C30/37"}},
                "operations": base_ops,
            }
        )
    )
    apt_contract = {
        "required_surface_roles": ["slab", "shear_wall"],
        "min_openings": 1,
        "required_actions": ["seismic", "wind"],
        "require_3d_extents": True,
    }
    ok_m, errs_m, _ = critic_gate2_fidelity(g_missing, apt_contract)
    assert not ok_m
    joined_m = " | ".join(errs_m)
    assert "shear_wall" in joined_m
    assert "opening" in joined_m.lower()
    assert "seismic" in joined_m.lower()
    assert "wind" in joined_m.lower()

    # 3. Vertical-only seismic load fails horizontal axis plausibility check
    g_vert_eq = assemble_plan_to_graph(
        AssemblyPlan.model_validate(
            {
                "title": "Apartment Vertical EQ",
                "typology": "rc_apartment",
                "ifc_facility_type": "IfcBuilding",
                "material_defs": {"RC": {"grade": "C30/37"}},
                "operations": base_ops + [
                    {"op": "apply_load", "id": "EQ_BAD", "load_case": "Ek", "target_type": "node", "target_refs": ["A:1:L2"], "point_force_kn": [0.0, 0.0, -50.0]},
                    {"op": "apply_load", "id": "W_BAD", "load_case": "Wk", "target_type": "node", "target_refs": ["A:1:L2"], "point_force_kn": [0.0, 0.0, -10.0]},
                ],
            }
        )
    )
    ok_v, errs_v, _ = critic_gate2_fidelity(g_vert_eq, {"required_actions": ["seismic", "wind"]})
    assert not ok_v
    assert any("horizontal" in e.lower() for e in errs_v)

    # 4. Complete graph with shear_wall, opening cutout, horizontal seismic & wind -> PASS
    full_ops = list(base_ops) + [
        {
            "op": "surface_panel",
            "id": "CORE_WALL_1",
            "boundary_refs": ["A:1:L0", "B:1:L0", "B:1:L2", "A:1:L2"],
            "thickness_mm": 250.0,
            "material_id": "RC",
            "role": "shear_wall",
            "behavior": "shell",
            "openings": [{"id": "CORE_DOOR", "u_mm": 2000.0, "v_mm": 0.0, "width_mm": 1000.0, "height_mm": 2100.0}],
            "ifc_entity": "IfcWall",
            "ifc_predefined_type": "SHEAR",
        },
        {"op": "apply_load", "id": "EQ_X", "load_case": "Ek", "target_type": "node", "target_refs": ["A:1:L2"], "point_force_kn": [60.0, 0.0, 0.0]},
        {"op": "apply_load", "id": "W_Y", "load_case": "Wk", "target_type": "node", "target_refs": ["A:2:L2"], "point_force_kn": [0.0, 25.0, 0.0]},
    ]
    g_ok = assemble_plan_to_graph(
        AssemblyPlan.model_validate(
            {
                "title": "Apartment Complete",
                "typology": "rc_apartment",
                "ifc_facility_type": "IfcBuilding",
                "material_defs": {"RC": {"grade": "C30/37"}},
                "operations": full_ops,
            }
        )
    )
    ok_full, errs_full, rep_full = critic_gate2_fidelity(g_ok, apt_contract)
    assert ok_full, errs_full
    assert "wall" in rep_full["surface_roles_present"]
    assert rep_full["openings_count"] >= 1
    assert "seismic" in rep_full["actions_present"]
    assert "wind" in rep_full["actions_present"]


def test_gate1_opening_bounds_and_shallow_footing_depth_sanity() -> None:
    """Gate 1 must reject openings exceeding host panel dimensions and swapped length/depth shallow footings."""
    from engine.primitives.assembler import AssemblyPlan, assemble_plan_to_graph
    from engine.primitives.critics import critic_gate1_topology_ports

    bad_ops = [
        {"op": "place_nodes", "nodes": [
            {"id": "N1", "coords_mm": [0.0, 0.0, 0.0]},
            {"id": "N2", "coords_mm": [2438.0, 0.0, 0.0]},
            {"id": "N3", "coords_mm": [2438.0, 0.0, 200.0]},
            {"id": "N4", "coords_mm": [0.0, 0.0, 200.0]},
        ]},
        {"op": "span_member", "id": "C1", "start_ref": "N1", "end_ref": "N4", "section_ref": "SHS 100x100x5", "material_id": "S275", "role": "column"},
        {"op": "span_member", "id": "C2", "start_ref": "N2", "end_ref": "N3", "section_ref": "SHS 100x100x5", "material_id": "S275", "role": "column"},
        {"op": "span_member", "id": "B1", "start_ref": "N4", "end_ref": "N3", "section_ref": "RHS 100x50x4", "material_id": "S275", "role": "beam"},
        {
            "op": "surface_panel",
            "id": "WALL_SHORT",
            "boundary_refs": ["N1", "N2", "N3", "N4"],
            "thickness_mm": 120.0,
            "material_id": "S275",
            "role": "wall",
            "behavior": "shell",
            "openings": [{"id": "WIN_OOB", "u_mm": 2100.0, "v_mm": 900.0, "width_mm": 1800.0, "height_mm": 1200.0}],
            "ifc_entity": "IfcWall",
        },
        {"op": "place_support", "id": "F1", "target_ref": "N1", "support_type": "strip_footing", "dimensions_mm": [600.0, 600.0, 9700.0]},
        {"op": "place_support", "id": "F2", "target_ref": "N2", "support_type": "pad_footing", "dimensions_mm": [800.0, 800.0, 450.0]},
        {"op": "apply_load", "id": "L1", "load_case": "Gk", "target_type": "node", "target_refs": ["N4"], "point_force_kn": [0.0, 0.0, -5.0]},
    ]
    g_bad = assemble_plan_to_graph(
        AssemblyPlan.model_validate(
            {"title": "Bad Opening and Footing", "typology": "steel_frame", "ifc_facility_type": "IfcBuilding", "material_defs": {"S275": {"grade": "S275"}}, "operations": bad_ops}
        )
    )
    ok_bad, errs_bad = critic_gate1_topology_ports(g_bad)
    assert not ok_bad
    assert any("WIN_OOB" in e and "exceed host surface dimensions" in e for e in errs_bad)
    assert any("F1" in e and "depth_mm=9700" in e for e in errs_bad)

    good_ops = [
        {"op": "place_nodes", "nodes": [
            {"id": "N1", "coords_mm": [0.0, 0.0, 0.0]},
            {"id": "N2", "coords_mm": [3000.0, 0.0, 0.0]},
            {"id": "N3", "coords_mm": [3000.0, 0.0, 2600.0]},
            {"id": "N4", "coords_mm": [0.0, 0.0, 2600.0]},
        ]},
        {"op": "span_member", "id": "C1", "start_ref": "N1", "end_ref": "N4", "section_ref": "SHS 100x100x5", "material_id": "S275", "role": "column"},
        {"op": "span_member", "id": "C2", "start_ref": "N2", "end_ref": "N3", "section_ref": "SHS 100x100x5", "material_id": "S275", "role": "column"},
        {"op": "span_member", "id": "B1", "start_ref": "N4", "end_ref": "N3", "section_ref": "RHS 100x50x4", "material_id": "S275", "role": "beam"},
        {
            "op": "surface_panel",
            "id": "WALL_OK",
            "boundary_refs": ["N1", "N2", "N3", "N4"],
            "thickness_mm": 120.0,
            "material_id": "S275",
            "role": "wall",
            "behavior": "shell",
            "openings": [{"id": "WIN_OK", "u_mm": 600.0, "v_mm": 900.0, "width_mm": 1500.0, "height_mm": 1200.0}],
            "ifc_entity": "IfcWall",
        },
        {"op": "place_support", "id": "F1", "target_ref": "N1", "support_type": "strip_footing", "dimensions_mm": [600.0, 3000.0, 450.0]},
        {"op": "place_support", "id": "F2", "target_ref": "N2", "support_type": "pad_footing", "dimensions_mm": [800.0, 800.0, 450.0]},
        {"op": "apply_load", "id": "L1", "load_case": "Gk", "target_type": "node", "target_refs": ["N4"], "point_force_kn": [0.0, 0.0, -5.0]},
    ]
    g_good = assemble_plan_to_graph(
        AssemblyPlan.model_validate(
            {"title": "Good Opening and Footing", "typology": "steel_frame", "ifc_facility_type": "IfcBuilding", "material_defs": {"S275": {"grade": "S275"}}, "operations": good_ops}
        )
    )
    ok_good, errs_good = critic_gate1_topology_ports(g_good)
    assert ok_good, errs_good





