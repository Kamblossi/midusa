"""Tests for the Buerligons-style Local Browser CAD Workbench (ui/app.py)."""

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

import engine  # noqa: F401 — loads usd_brep before pxr
from engine.dwg_bridge import find_oda_converter
from ui.app import WORKSPACES_ROOT, app

client = TestClient(app)


def test_ui_index_returns_workbench_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "MIDUSA CAD WORKBENCH" in res.text
    assert "Engineering Brief &amp; Optional Sketch" in res.text
    assert "Ask Midusa" in res.text
    assert "Refresh Questions" in res.text
    assert "Generate Design, Calculations &amp; CAD" in res.text
    assert "Provenance &amp; Fidelity Contract Verification" in res.text
    assert "Assembly Synthesis Diagnostic" in res.text
    assert "Promote SI Params" not in res.text
    assert "Build &amp; Self-Repair" not in res.text


def test_ui_human_labels_and_tooltips_preserve_raw_keys() -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    assert "PARAM_META" in html
    assert "humanizeParamKey" in html
    assert 'role="tooltip"' in html
    assert "dataset.paramKey" in html
    for label in (
        "Stem Base Thickness",
        "Toe Width",
        "Heel Width",
        "Base Slab Thickness",
        "Primary Stem Bar Dia (S1)",
        "Concrete Characteristic Strength (fck)",
        "Allowable Soil Bearing Pressure",
        "Shear Link Spacing",
    ):
        assert label in html


def test_ui_two_pane_and_studio_broadcast_channel() -> None:
    res = client.get("/?mode=studio")
    assert res.status_code == 200
    html = res.text
    assert "Full-Screen CAD" in html
    assert "Pop-Out CAD Studio" in html
    assert 'BroadcastChannel("midusa_cad_studio")' in html
    assert "studio-fullscreen" in html
    assert "MIDUSA CAD STUDIO" in html
    assert 'addEventListener("storage"' in html


def test_ui_recipes_lists_all_six_metric_presets() -> None:
    res = client.get("/api/recipes")
    assert res.status_code == 200
    data = res.json()
    names = [r["name"] for r in data["recipes"]]
    assert names == [
        "rc_pad_footing",
        "rc_strip_footing",
        "rc_combined_footing",
        "retaining_wall",
        "rc_beam",
        "rc_column",
        "rc_slab",
        "rc_staircase",
        "steel_base_plate",
        "layout_roof_spec",
    ]
    for r in data["recipes"]:
        assert r.get("category")
        assert isinstance(r["params"], dict) and r["params"]
        assert isinstance(r["v1_params"], dict) and r["v1_params"]
        assert isinstance(r["v2_params"], dict) and r["v2_params"]


def test_ui_parse_ir_flags_partial_brief_for_confirmation() -> None:
    res = client.post(
        "/api/parse-ir",
        json={"text_or_notes": "Pad footing 2.4m x 2.4m x 600mm, f'c 25 MPa, T16@150"},
    )
    assert res.status_code == 200
    ir = res.json()
    assert ir["target_template"] == "rc_pad_footing"
    assert ir["needs_confirmation"] is True
    assert "col_width_mm" in ir["missing_params"]


def test_ui_parse_ir_multipart_image_upload(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "sketch_upload.png"
    Image.new("RGB", (64, 48), color=(30, 60, 45)).save(img_path)

    res = client.post(
        "/api/parse-ir",
        data={"text_or_notes": "Column 300x300mm, height 3.2m"},
        files={"image": ("sketch_upload.png", img_path.read_bytes(), "image/png")},
    )
    assert res.status_code == 200, res.text
    ir = res.json()
    assert ir["target_template"] == "rc_column"
    assert ir["source_image"] is not None
    assert ir["source_image"]["mime_type"] == "image/png"
    assert ir["source_image"]["width_px"] == 64
    assert ir["source_image"]["height_px"] == 48
    saved_path = Path(ir["source_image"]["path"])
    assert saved_path.is_file()
    saved_path.unlink(missing_ok=True)


def test_ui_build_repairs_rc_column_v1_and_serves_mesh_and_files() -> None:
    recipes = {r["name"]: r for r in client.get("/api/recipes").json()["recipes"]}
    v1_params = recipes["rc_column"]["v1_params"]
    ws_id = "pytest_ui_rc_column_v1"
    ws_dir = WORKSPACES_ROOT / ws_id
    if ws_dir.exists():
        shutil.rmtree(ws_dir)

    try:
        build_res = client.post(
            "/api/build",
            json={
                "recipe_name": "rc_column",
                "params": v1_params,
                "max_retries": 3,
                "strict_warnings": False,
                "workspace_id": ws_id,
            },
        )
        assert build_res.status_code == 200, build_res.text
        payload = build_res.json()
        assert payload["final_status"] == "PASS"
        assert payload["attempts_used"] >= 1
        assert len(payload["history"]) >= 2
        assert payload["bbs"]
        assert payload["takeoff"]["structural_concrete_m3"] > 0
        assert payload["code_provenance"]["jurisdiction"] == "Kenya"

        # Validate 3D tessellated mesh endpoint (concrete + rebar primitives)
        mesh_res = client.get(payload["mesh_url"])
        assert mesh_res.status_code == 200, mesh_res.text
        mesh_data = mesh_res.json()
        assert mesh_data["prim_count"] >= 2
        categories = {p["category"] for p in mesh_data["prims"]}
        assert "concrete" in categories
        assert "rebar_main" in categories
        for p in mesh_data["prims"]:
            assert len(p["vertices"]) > 0
            assert len(p["indices"]) > 0
            assert len(p["bounds_mm"]["size"]) == 3

        # Validate 2D PNG and provenance JSON file serving
        png_res = client.get(payload["png_2d_url"])
        assert png_res.status_code == 200
        assert png_res.content[:4] == b"\x89PNG"

        prov_res = client.get(payload["files"]["provenance"])
        assert prov_res.status_code == 200
        prov_json = json.loads(prov_res.content.decode("utf-8"))
        assert prov_json["final_status"] == "PASS"
        assert prov_json["code_provenance"]["jurisdiction"] == "Kenya"

        # Validate DWG export endpoint and download URL
        dwg_res = client.post(f"/api/workspace/{ws_id}/export-dwg")
        assert dwg_res.status_code == 200, dwg_res.text
        dwg_data = dwg_res.json()
        if find_oda_converter() is not None:
            assert dwg_data["status"] == "ok"
            assert dwg_data["version"] == "R2018"
            assert dwg_data["dwg_filename"] == "rc_column.dwg"
            assert dwg_data["size_bytes"] > 0
            dl_res = client.get(dwg_data["download_url"])
            assert dl_res.status_code == 200
            assert len(dl_res.content) == dwg_data["size_bytes"]
        else:
            assert dwg_data["status"] == "unavailable"
    finally:
        if ws_dir.exists():
            shutil.rmtree(ws_dir, ignore_errors=True)


def test_ui_brief_to_build_switches_across_multiple_recipes() -> None:
    cases = [
        ("rc_pad_footing", "Pad footing 2.4m x 2.4m x 600mm, bearing 200 kPa, T16@150"),
        ("rc_beam", "RC beam 250x500mm, clear span 4.8m, stirrups R10@175"),
        ("retaining_wall", "Cantilever retaining wall stem height 2.4m, toe 400mm, heel 1100mm"),
        ("layout_roof_spec", "Building layout with gable roof, pitch 22.5 deg, clear span 6.0m"),
    ]
    seen_dxf_names: set[str] = set()
    created_dirs: list[Path] = []

    try:
        for expected_recipe, brief in cases:
            ir_res = client.post("/api/parse-ir", json={"text_or_notes": brief})
            assert ir_res.status_code == 200, ir_res.text
            ir = ir_res.json()
            assert ir["target_template"] == expected_recipe

            comp_res = client.post(
                "/api/compile-ir",
                json={"ir_payload": ir, "confirmed_updates": {}, "fill_defaults": True},
            )
            assert comp_res.status_code == 200, comp_res.text
            comp = comp_res.json()
            assert comp["target_template"] == expected_recipe

            ws_id = f"pytest_ui_multi_{expected_recipe}"
            ws_dir = WORKSPACES_ROOT / ws_id
            if ws_dir.exists():
                shutil.rmtree(ws_dir)
            created_dirs.append(ws_dir)

            build_res = client.post(
                "/api/build",
                json={
                    "recipe_name": comp["target_template"],
                    "params": comp["params"],
                    "max_retries": 3,
                    "strict_warnings": False,
                    "sketch_ir": ir,
                    "workspace_id": ws_id,
                },
            )
            assert build_res.status_code == 200, build_res.text
            payload = build_res.json()
            assert payload["recipe_name"] == expected_recipe
            dxf_name = payload["files"]["dxf"].split("/")[-1]
            assert dxf_name not in seen_dxf_names
            seen_dxf_names.add(dxf_name)

            png_res = client.get(payload["png_2d_url"])
            assert png_res.status_code == 200
            assert png_res.content[:4] == b"\x89PNG"

            mesh_res = client.get(payload["mesh_url"])
            assert mesh_res.status_code == 200
            assert mesh_res.json()["prim_count"] >= 1
    finally:
        for d in created_dirs:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


def test_ui_codes_status_and_verify_endpoints() -> None:
    st_res = client.get("/api/codes/status")
    assert st_res.status_code == 200
    st = st_res.json()
    assert st["jurisdiction"] == "Kenya"
    assert st["ndp_values"]["gamma_c"] == 1.50
    assert any("Kenya National Building Code 2024" in c for c in st["active_codes"])

    ver_res = client.post("/api/codes/verify")
    assert ver_res.status_code == 200
    ver = ver_res.json()
    assert ver["jurisdiction"] == "Kenya"
    assert ver["source_status"] in {"verified_online", "cached_offline"}


def test_ui_pf10_brief_build_returns_correction_explanations() -> None:
    brief = (
        "PF-10: 1400 mm x 1400 mm plan by 400 mm deep with 50 mm blinding, "
        "bottom reinforcement T16 at 150 mm spacing both ways, column 300 x 300 mm, "
        "axial load 420 kN, allowable bearing pressure 150 kPa, fc 25 MPa, fy 460 MPa"
    )
    ir = client.post("/api/parse-ir", json={"text_or_notes": brief}).json()
    comp = client.post(
        "/api/compile-ir",
        json={"ir_payload": ir, "confirmed_updates": {}, "fill_defaults": True},
    ).json()

    ws_id = "pytest_ui_pf10_autocorrect"
    ws_dir = WORKSPACES_ROOT / ws_id
    if ws_dir.exists():
        shutil.rmtree(ws_dir)

    try:
        res = client.post(
            "/api/build",
            json={
                "recipe_name": comp["target_template"],
                "params": comp["params"],
                "max_retries": 3,
                "strict_warnings": False,
                "sketch_ir": ir,
                "workspace_id": ws_id,
            },
        )
        assert res.status_code == 200, res.text
        payload = res.json()
        assert payload["final_status"] == "PASS"
        explanations = payload["history"][0]["correction_explanations"]
        assert len(explanations) >= 1
        assert any(ex["rule_id"] in {"R-BRG-01", "R-DEV-03"} for ex in explanations)
        assert all(ex["code_reference"] and ex["reasoning"] for ex in explanations)
    finally:
        if ws_dir.exists():
            shutil.rmtree(ws_dir, ignore_errors=True)


def test_ui_has_byok_provider_and_dynamic_inquiry_controls() -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    for marker in (
        "LLM &amp; Eurocodes",
        "llm-provider",
        "llm-api-key",
        "Save &amp; Confirm Settings",
        "Index Eurocodes",
        "Ask Midusa",
        "Dynamic Eurocode Inquiry &amp; Design Basis",
        "Generate Design, Calculations &amp; CAD",
        "Download PDF Calculation Report",
        "dl-report-pdf",
        "dl-model-ifc",
        "calc-sheet-card",
        "applied-responses-card",
        "scheduleLiveInquiryFeedback",
        "BUTTON_EXPLAINERS",
    ):
        assert marker in html
    assert 'id="btn-run-calc"' not in html
    assert 'id="templates-presets-details"' not in html
    assert 'id="recipe-select"' not in html
    assert "RC Pad Footing" not in html
    assert "recipe: rc_column" not in html
    for clutter in ('id="hdr-recipe"', 'id="hdr-ws"', 'id="hdr-ckpt"', 'id="hdr-status"', 'class="brand-sub"'):
        assert clutter not in html


def test_ui_llm_test_endpoint_keyless_and_mocked(monkeypatch) -> None:
    res = client.post("/api/llm/test", json={"provider": "qwen", "api_key": ""})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is False
    assert data["mode"] == "deterministic_fallback"
    assert "No API key" in data["message"]

    import ui.app as ui_app

    monkeypatch.setattr(
        ui_app,
        "test_llm_connection",
        lambda **kw: {
            "ok": True,
            "mode": "llm",
            "provider": "qwen",
            "model": kw.get("model") or "qwen3.8-flash",
            "endpoint_url": "https://ap-southeast-1.qwencloudapi.com/v1/chat/completions",
            "status_code": 200,
            "latency_ms": 42,
            "message": "Confirmed: Live LLM Ready (qwen · qwen3.8-flash, 42 ms)",
            "detail": "Connected",
        },
    )
    ok_res = client.post(
        "/api/llm/test",
        json={
            "provider": "qwen",
            "model": "qwen3.8-flash",
            "api_key": "sk-test",
            "base_url": "https://ap-southeast-1.qwencloudapi.com",
        },
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["ok"] is True
    assert "Confirmed: Live LLM Ready" in ok_res.json()["message"]


def test_ui_calc_run_endpoint_returns_step_by_step_eurocode_sheet() -> None:
    res = client.post(
        "/api/calc/run",
        json={
            "brief": "design a water tank tower for our six-person house in Isinya",
            "si_parameters": {
                "tank_volume_m3": 3.0,
                "tower_height_mm": 6000,
                "q_allow_kpa": 150,
                "vb0_m_s": 24,
            },
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["typology"] == "water_tank_tower"
    assert len(data["subsystems"]) == 3
    assert len(data["steps"]) == 6
    assert data["actions_si"]["Q_k_kn"] == 29.43
    assert not re.search(r"\bACI\b", json.dumps(data), re.IGNORECASE)


def test_ui_cold_and_warm_calc_and_synthesize_flows() -> None:
    html = client.get("/").text
    assert "formatApiError" in html

    for brief in (
        "Design a small road bridge to cross a 3 m-wide stream in Rongo for local road traffic",
        "Design an elevated water tank tower for a 10-person bungalow in Thome, Nairobi",
    ):
        cold_calc = client.post("/api/calc/run", json={"brief": brief})
        assert cold_calc.status_code == 200, cold_calc.text
        assert cold_calc.json()["status"] in {"PASS", "FAIL"}

        ws_id = f"pytest_cold_{abs(hash(brief)) % 100000}"
        strict_synth = client.post("/api/design/synthesize-and-run", json={"brief": brief, "workspace_id": ws_id})
        assert strict_synth.status_code == 422
        assert strict_synth.json()["fallback_used"] is False

        cold_synth = client.post(
            "/api/design/synthesize-and-run",
            json={"brief": brief, "workspace_id": ws_id, "allow_fallback": True},
        )
        try:
            assert cold_synth.status_code == 200, cold_synth.text
            sdata = cold_synth.json()
            assert sdata["design_basis"] is not None
            assert sdata["calc"]["status"] == "PASS"
            assert sdata["calc"]["analysis"]["backend"] == "openseespy_3d"
            assert sdata["scene_3d"]["prim_count"] >= 8
        finally:
            ws_dir = WORKSPACES_ROOT / ws_id
            if ws_dir.exists():
                shutil.rmtree(ws_dir, ignore_errors=True)


def test_ui_eurocode_corpus_status_index_and_inquire_endpoints(tmp_path: Path, monkeypatch) -> None:
    import engine.eurocode_rag as rag

    cdir = tmp_path / "Eurocodes"
    idir = tmp_path / ".eurocode_index"
    cdir.mkdir()
    (cdir / "EN 1991-4 Silos and tanks.md").write_text(
        "# EN 1991-4\nClause 2.1: Elevated water tank towers require hydrostatic and wind checks.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(rag, "DEFAULT_CORPUS_DIR", cdir)
    monkeypatch.setattr(rag, "DEFAULT_INDEX_DIR", idir)

    st = client.get("/api/codes/corpus-status")
    assert st.status_code == 200
    assert st.json()["corpus_file_count"] == 1

    idx = client.post("/api/codes/index")
    assert idx.status_code == 200
    idx_data = idx.json()
    assert idx_data["status"] == "ok"
    assert idx_data["indexed_files"] == 1
    assert idx_data["total_chunks"] >= 1

    inq = client.post(
        "/api/agent/inquire",
        json={
            "brief": "design a water tank tower for our six-person house in Isinya",
            "answers": {"q_allow_kpa": 160},
            "provider": "openai",
            "api_key": "",
        },
    )
    assert inq.status_code == 200, inq.text
    data = inq.json()
    assert data["mode"] == "deterministic_fallback"
    assert len(data["questions"]) >= 4
    assert data["design_basis"]["governing_codes"]
    assert data["citations"]
    assert not re.search(r"\bACI\b", json.dumps(data), re.IGNORECASE)


def test_ui_question_preservation_and_applied_responses_in_pdf() -> None:
    brief = "Design a petrol station steel canopy with 12000 mm spacing, 5500 mm clear height, S355 steel, 300 kPa bearing, 30 m/s wind, R60 fire rating."
    inq1 = client.post("/api/agent/inquire", json={"brief": brief})
    assert inq1.status_code == 200
    d1 = inq1.json()
    assert 6 <= len(d1["questions"]) <= 9
    q_ids_1 = [q["id"] for q in d1["questions"]]

    # Refine with user answers while preserving question list
    inq2 = client.post(
        "/api/agent/inquire",
        json={
            "brief": brief,
            "answers": {"column_spacing_mm": 13500, "fire_rating": "R90"},
            "existing_questions": d1["questions"],
            "refresh_questions": False,
        },
    )
    assert inq2.status_code == 200
    d2 = inq2.json()
    assert [q["id"] for q in d2["questions"]] == q_ids_1
    si_map = {p["key"]: p["value"] for p in d2["design_basis"]["si_parameters"]}
    assert si_map["column_spacing_mm"] == 13500
    assert si_map["fire_rating"] == "R90"
    ans_map = {aq["id"]: aq for aq in d2["answered_questions"]}
    assert ans_map["column_spacing_mm"]["answer"] == 13500
    assert ans_map["column_spacing_mm"]["user_modified"] is True

    synth = client.post(
        "/api/design/synthesize-and-run",
        json={
            "brief": brief,
            "design_basis": d2["design_basis"],
            "answered_questions": d2["answered_questions"],
            "answers": {"column_spacing_mm": 13500, "fire_rating": "R90"},
            "allow_fallback": True,
        },
    )
    assert synth.status_code == 200, synth.text
    sdata = synth.json()
    assert sdata["graph"]["typology"] == "steel_canopy"
    assert sdata["graph"]["metadata"]["column_spacing_mm"] == 13500.0
    assert sdata["graph"]["metadata"]["fire_rating"] == "R90"
    assert sdata["answered_questions"]

    pdf_res = client.get(sdata["report_pdf_url"])
    assert pdf_res.status_code == 200
    from pypdf import PdfReader
    import io
    pdf_txt = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_res.content)).pages)
    assert "Applied Question Responses" in pdf_txt
    assert "column_spacing_mm" in pdf_txt
    assert "13500" in pdf_txt


def test_ui_wave3_upload_sketch_and_strict_422_diagnostics(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "gate_sketch.png"
    Image.new("RGB", (120, 80), color=(240, 240, 240)).save(img_path)
    with img_path.open("rb") as fh:
        up = client.post("/api/agent/upload-sketch", files={"image": ("gate_sketch.png", fh, "image/png")})
    assert up.status_code == 200, up.text
    up_data = up.json()
    assert up_data["width_px"] == 120
    assert up_data["height_px"] == 80
    assert up_data["image_path"]

    # Clean up uploaded temp image cleanly
    Path(up_data["image_path"]).unlink(missing_ok=True)

    # Strict default allow_fallback=False returns structured 422 JSON without substituting another domain
    fail_res = client.post(
        "/api/design/synthesize-and-run",
        json={"brief": "4000 x 2100 mm sliding steel gate in S275"},
    )
    assert fail_res.status_code == 422
    err = fail_res.json()
    assert err["fallback_used"] is False
    assert err["stage"] == "llm_call"
    assert isinstance(err["repair_log"], list)
    assert isinstance(err["critic_errors"], list)


