"""Tests for Sketch-to-IR and Bounded Self-Repair & Provenance Loop."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine  # noqa: F401
from engine.code_registry import verify_kenya_codes_online
from engine.repair_loop import run_bounded_repair
from engine.sketch_ir import compile_ir_to_params, make_env_vision_extractor, parse_sketch_brief
import server

RECIPES_DIR = REPO_ROOT / "recipes"


def test_sketch_to_ir_extraction_and_confirmation_gate() -> None:
    brief = "Pad footing 2.4m x 2.4m x 600mm, f'c 25 MPa, T16@150"
    ir = parse_sketch_brief(brief)
    assert ir["target_template"] == "rc_pad_footing"
    assert ir["explicit_dimensions_mm"]["pad_width_mm"] == pytest.approx(2400.0)
    assert ir["explicit_dimensions_mm"]["pad_length_mm"] == pytest.approx(2400.0)
    assert ir["explicit_dimensions_mm"]["pad_depth_mm"] == pytest.approx(600.0)
    assert ir["explicit_dimensions_mm"]["mat_bar_dia_mm"] == pytest.approx(16.0)
    assert ir["explicit_dimensions_mm"]["mat_spacing_mm"] == pytest.approx(150.0)
    assert "col_width_mm" in ir["missing_params"]
    assert ir["needs_confirmation"] is True
    assert len(ir["confirmation_questions"]) >= 1

    compiled = compile_ir_to_params(
        ir,
        confirmed_updates={"col_width_mm": 400.0, "col_length_mm": 400.0},
        fill_defaults=True,
    )
    assert compiled["pad_width_mm"] == 2400.0
    assert compiled["col_width_mm"] == 400.0
    assert compiled["mat_bar_dia_mm"] == 16


def test_sketch_to_ir_flags_non_si_units() -> None:
    ir = parse_sketch_brief("Beam 12 ft span, 12 in x 24 in")
    assert ir["target_template"] == "rc_beam"
    assert ir["needs_confirmation"] is True
    assert len(ir["ambiguities"]) >= 1


def test_bounded_repair_fixes_rc_column_v1(tmp_path: Path) -> None:
    v1_params = json.loads((RECIPES_DIR / "rc_column" / "v1_params.json").read_text(encoding="utf-8"))
    prov = run_bounded_repair(
        recipe_name="rc_column",
        initial_params=v1_params,
        workspace_root=tmp_path / "col_repair",
        max_retries=3,
    )
    assert prov["final_status"] == "PASS"
    assert 1 <= prov["attempts_used"] <= 3
    assert Path(prov["provenance_path"]).is_file()
    final_attempt = prov["history"][-1]
    assert final_attempt["status"] == "PASS"
    assert final_attempt["params"]["vert_bar_count"] == 8
    assert final_attempt["params"]["has_crossties"] is True


def test_bounded_repair_enforces_retry_cap_and_restores_best(tmp_path: Path) -> None:
    # Impossible bearing limit (q_allow=10 kPa) cannot be satisfied in 2 +100mm steps
    v1_params = json.loads((RECIPES_DIR / "rc_pad_footing" / "v1_params.json").read_text(encoding="utf-8"))
    v1_params["q_allow_kpa"] = 10.0
    prov = run_bounded_repair(
        recipe_name="rc_pad_footing",
        initial_params=v1_params,
        workspace_root=tmp_path / "pf_cap",
        max_retries=2,
    )
    assert prov["max_retries"] == 2
    assert prov["attempts_used"] == 2
    assert prov["final_status"] == "FAIL"
    assert prov["restored_checkpoint"] == prov["best_checkpoint"]
    assert Path(prov["provenance_path"]).is_file()


def test_mcp_server_registers_ir_and_repair_tools() -> None:
    assert hasattr(server, "parse_sketch_to_ir")
    assert hasattr(server, "build_with_repair")
    assert hasattr(server, "inspect_provenance")


def test_sketch_to_ir_with_image_and_mock_vision_extractor(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "column_sketch.png"
    Image.new("RGB", (120, 80), color=(20, 40, 30)).save(img_path)

    def _mock_vision(**kwargs):
        assert Path(kwargs["image_path"]) == img_path
        return {
            "target_template": "rc_column",
            "explicit_dimensions_mm": {
                "width_mm": "0.35m",
                "depth_mm": 350,
                "clear_height_mm": "3.2m",
            },
            "inferred_constraints": [
                {"constraint": "rect_column_section", "reason": "sketch", "confidence": 0.92}
            ],
        }

    ir = parse_sketch_brief(
        text_or_notes="Rough column sketch",
        image_path=img_path,
        vision_extractor=_mock_vision,
    )
    assert ir["target_template"] == "rc_column"
    assert ir["source_image"] is not None
    assert ir["source_image"]["path"] == str(img_path)
    assert ir["source_image"]["mime_type"] == "image/png"
    assert ir["source_image"]["width_px"] == 120
    assert ir["source_image"]["height_px"] == 80
    assert ir["explicit_dimensions_mm"]["width_mm"] == pytest.approx(350.0)
    assert ir["explicit_dimensions_mm"]["clear_height_mm"] == pytest.approx(3200.0)
    assert "cover_mm" in ir["missing_params"]
    assert ir["needs_confirmation"] is True


def test_sketch_to_ir_missing_image_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_sketch_brief("Column 300x300mm", image_path=tmp_path / "does_not_exist.png")


def test_make_env_vision_extractor_returns_none_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("MIDUSA_VISION_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert make_env_vision_extractor() is None


def test_pf10_full_brief_extracts_all_stated_parameters() -> None:
    brief = (
        "PF-10: 1400 mm x 1400 mm plan by 400 mm deep with 50 mm blinding, "
        "bottom reinforcement T16 at 150 mm spacing both ways, column 300 x 300 mm, "
        "axial load 420 kN, allowable bearing pressure 150 kPa, fc 25 MPa, fy 460 MPa"
    )
    ir = parse_sketch_brief(brief)
    assert ir["target_template"] == "rc_pad_footing"
    assert ir["explicit_params"]["member_mark"] == "PF-10"
    dims = ir["explicit_dimensions_mm"]
    assert dims["pad_width_mm"] == pytest.approx(1400.0)
    assert dims["pad_length_mm"] == pytest.approx(1400.0)
    assert dims["pad_depth_mm"] == pytest.approx(400.0)
    assert dims["blinding_thickness_mm"] == pytest.approx(50.0)
    assert dims["mat_bar_dia_mm"] == pytest.approx(16.0)
    assert dims["mat_spacing_mm"] == pytest.approx(150.0)
    assert dims["col_width_mm"] == pytest.approx(300.0)
    assert dims["col_length_mm"] == pytest.approx(300.0)
    assert dims["P_dead_kn"] == pytest.approx(420.0)
    assert dims["P_live_kn"] == pytest.approx(0.0)
    assert dims["q_allow_kpa"] == pytest.approx(150.0)
    assert dims["fc_pad_mpa"] == pytest.approx(25.0)
    assert dims["fy_mpa"] == pytest.approx(460.0)

    for key in ("pad_depth_mm", "col_width_mm", "col_length_mm", "mat_bar_dia_mm", "mat_spacing_mm"):
        assert key not in ir["missing_params"]

    compiled = compile_ir_to_params(ir, fill_defaults=True)
    assert compiled["member_mark"] == "PF-10"
    assert compiled["pad_width_mm"] == 1400.0
    assert compiled["pad_depth_mm"] == 400.0
    assert compiled["P_dead_kn"] == 420.0


def test_verify_kenya_codes_online_and_offline_cache_fallback(tmp_path: Path) -> None:
    cache_file = tmp_path / "kenya_eurocode_cache.json"

    class _OkResp:
        status_code = 200

    online = verify_kenya_codes_online(
        timeout_s=2.0,
        http_get=lambda url, timeout: _OkResp(),
        cache_path=cache_file,
    )
    assert online["jurisdiction"] == "Kenya"
    assert online["source_status"] == "verified_online"
    assert online["verified_at_utc"] is not None
    assert online["ndp_values"]["gamma_c"] == 1.50
    assert online["ndp_values"]["gamma_s"] == 1.15
    assert cache_file.is_file()

    def _fail_get(url: str, timeout: float):
        raise ConnectionError("offline")

    offline = verify_kenya_codes_online(
        timeout_s=2.0,
        http_get=_fail_get,
        cache_path=cache_file,
    )
    assert offline["source_status"] == "cached_offline"
    assert offline["verified_at_utc"] == online["verified_at_utc"]
    assert offline["jurisdiction"] == "Kenya"


def test_pf10_brief_self_repairs_to_pass_with_code_reasoning(tmp_path: Path) -> None:
    brief = (
        "PF-10: 1400 mm x 1400 mm plan by 400 mm deep with 50 mm blinding, "
        "bottom reinforcement T16 at 150 mm spacing both ways, column 300 x 300 mm, "
        "axial load 420 kN, allowable bearing pressure 150 kPa, fc 25 MPa, fy 460 MPa"
    )
    ir = parse_sketch_brief(brief)
    params = compile_ir_to_params(ir, fill_defaults=True)

    prov = run_bounded_repair(
        recipe_name="rc_pad_footing",
        initial_params=params,
        workspace_root=tmp_path / "pf10_repair",
        max_retries=3,
        sketch_ir=ir,
    )
    assert prov["final_status"] == "PASS"
    assert prov["attempts_used"] >= 1
    first_step = prov["history"][0]
    assert first_step["status"] == "FAIL"
    explanations = first_step["correction_explanations"]
    assert len(explanations) >= 1
    for ex in explanations:
        assert ex["rule_id"]
        assert "Kenya" in ex["code_reference"] or "EN " in ex["code_reference"]
        assert ex["before_value"]
        assert ex["after_value"]
        assert ex["reasoning"]


def test_rc_beam_b04_brief_extracts_all_stated_parameters() -> None:
    brief = (
        "an RC beam B-04, 230 mm wide by 500 mm deep, clear span 4200 mm, "
        "3xT16 bottom bars, 2xT12 top bars, R8 shear links at 150 mm spacing, "
        "fc 30 MPa, fy 460 MPa."
    )
    ir = parse_sketch_brief(brief)
    assert ir["target_template"] == "rc_beam"
    assert ir["explicit_params"]["member_mark"] == "B-04"
    dims = ir["explicit_dimensions_mm"]
    assert dims["width_mm"] == pytest.approx(230.0)
    assert dims["depth_mm"] == pytest.approx(500.0)
    assert dims["clear_span_mm"] == pytest.approx(4200.0)
    assert dims["bot_bar_count"] == pytest.approx(3.0)
    assert dims["bot_bar_dia_mm"] == pytest.approx(16.0)
    assert dims["top_bar_count"] == pytest.approx(2.0)
    assert dims["top_bar_dia_mm"] == pytest.approx(12.0)
    assert dims["link_dia_mm"] == pytest.approx(8.0)
    assert dims["link_mid_spacing_mm"] == pytest.approx(150.0)
    assert dims["fc_mpa"] == pytest.approx(30.0)
    assert dims["fy_mpa"] == pytest.approx(460.0)
    assert ir["missing_params"] == ["cover_mm"]

    compiled = compile_ir_to_params(ir, fill_defaults=True)
    assert compiled["member_mark"] == "B-04"
    assert compiled["width_mm"] == 230.0
    assert compiled["depth_mm"] == 500.0
    assert compiled["clear_span_mm"] == 4200.0
    assert compiled["bot_bar_count"] == 3
    assert compiled["bot_bar_dia_mm"] == 16
    assert compiled["top_bar_count"] == 2
    assert compiled["top_bar_dia_mm"] == 12
    assert compiled["link_dia_mm"] == 8
    assert compiled["link_mid_spacing_mm"] == 150.0
    assert compiled["fc_mpa"] == 30.0
    assert compiled["fy_mpa"] == 460.0


@pytest.mark.parametrize(
    ("expected_recipe", "brief"),
    [
        ("rc_strip_footing", "RC strip footing SF-02, 1200 mm wide by 350 mm deep, line load 120 kN/m, T12 at 150 mm"),
        ("rc_combined_footing", "Combined footing CF-02, 1800 mm x 4200 mm x 600 mm, T16 at 150 mm"),
        ("rc_staircase", "RC staircase flight ST-02, going 275 mm, riser 165 mm, 10 risers, waist 175 mm, T12 at 150 mm"),
        ("steel_base_plate", "Steel base plate BP-02, 400 mm x 400 mm x 22 mm, M20 anchor bolts, axial load 850 kN"),
    ],
)
def test_new_recipe_briefs_route_and_extract(expected_recipe: str, brief: str) -> None:
    ir = parse_sketch_brief(brief)
    assert ir["target_template"] == expected_recipe


@pytest.mark.parametrize("recipe_name", ["rc_strip_footing", "rc_combined_footing", "rc_staircase", "steel_base_plate"])
def test_new_recipes_bounded_repair_to_pass(tmp_path: Path, recipe_name: str) -> None:
    v1_params = json.loads((RECIPES_DIR / recipe_name / "v1_params.json").read_text(encoding="utf-8"))
    prov = run_bounded_repair(
        recipe_name=recipe_name,
        initial_params=v1_params,
        workspace_root=tmp_path / f"repair_{recipe_name}",
        max_retries=4,
    )
    assert prov["final_status"] == "PASS"
    assert prov["attempts_used"] >= 1
    assert len(prov["history"][0]["correction_explanations"]) >= 1
