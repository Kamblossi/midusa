"""Midusa Buerligons-style Local Browser CAD Workbench (FastAPI + Three.js)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Critical kernel invariant: usd_brep (via engine) MUST load before any pxr/OpenUSD usage.
import engine  # noqa: F401
import usd_brep
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from engine.calc_engine import run_eurocode_calculations, run_graph_analysis_and_checks
from engine.code_registry import get_kenya_code_status, verify_kenya_codes_online
from engine.dwg_bridge import DwgBridge
from engine.engineering_agent import run_eurocode_inquiry
from engine.eurocode_rag import get_corpus_status, index_eurocodes
from engine.graph_cad import generate_cad_from_graph
from engine.ifc_exporter import export_graph_to_ifc4x3
from engine.llm_provider import test_llm_connection
from engine.pdf_report import generate_calculation_pdf
from engine.repair_loop import run_bounded_repair
from engine.sketch_ir import (
    TEMPLATE_REQUIRED_PARAMS,
    compile_ir_to_params,
    make_env_vision_extractor,
    parse_sketch_brief,
)
from engine.structural_graph import (
    AssemblySynthesisError,
    StructuralGraph,
    synthesize_structural_graph,
)
from engine.workspace import WorkspaceManager

RECIPES_DIR = REPO_ROOT / "recipes"
WORKSPACES_ROOT = REPO_ROOT / "workspaces"
SKETCH_UPLOADS_DIR = WORKSPACES_ROOT / "_sketch_uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"

RECIPE_ORDER = [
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

RECIPE_LABELS: dict[str, str] = {
    "rc_pad_footing": "RC Pad Footing (PF-01)",
    "rc_strip_footing": "RC Strip Footing (SF-01)",
    "rc_combined_footing": "RC Combined Footing (CF-01)",
    "retaining_wall": "Cantilever Retaining Wall (RW-01)",
    "rc_beam": "RC Beam (B-01)",
    "rc_column": "RC Column (C-01)",
    "rc_slab": "RC Slab (S-01)",
    "rc_staircase": "RC Staircase Flight (ST-01)",
    "steel_base_plate": "Steel Column Base Plate (BP-01)",
    "layout_roof_spec": "Building Layout & Roof Spec",
}

RECIPE_CATEGORIES: dict[str, str] = {
    "rc_pad_footing": "Foundations & Retaining Walls",
    "rc_strip_footing": "Foundations & Retaining Walls",
    "rc_combined_footing": "Foundations & Retaining Walls",
    "retaining_wall": "Foundations & Retaining Walls",
    "rc_beam": "RC Superstructure",
    "rc_column": "RC Superstructure",
    "rc_slab": "RC Superstructure",
    "rc_staircase": "RC Superstructure",
    "steel_base_plate": "Steel & Connections",
    "layout_roof_spec": "Building Envelope & Site",
}

ALLOWED_FILE_SUFFIXES = {".png", ".dxf", ".usd", ".usda", ".dwg", ".json", ".pdf", ".ifc"}

app = FastAPI(
    title="Midusa CAD Workbench",
    description="Buerligons-style SI Metric Structural & Civil CAD Workbench",
    version="0.1.0",
)


class ParseIRRequest(BaseModel):
    text_or_notes: str = ""
    template_hint: str | None = None
    metadata: dict[str, Any] | None = None
    image_path: str | None = None


class CompileIRRequest(BaseModel):
    ir_payload: dict[str, Any]
    confirmed_updates: dict[str, Any] | None = None
    fill_defaults: bool = True


class BuildRequest(BaseModel):
    recipe_name: str
    params: dict[str, Any]
    max_retries: int = Field(default=3, ge=1, le=5)
    strict_warnings: bool = False
    sketch_ir: dict[str, Any] | None = None
    workspace_id: str | None = None


class IndexCodesRequest(BaseModel):
    force: bool = False


class AgentInquireRequest(BaseModel):
    brief: str = ""
    answers: dict[str, Any] = Field(default_factory=dict)
    existing_questions: list[dict[str, Any]] | None = None
    refresh_questions: bool = False
    image_path: str | None = None
    sketch_notes: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class LLMTestRequest(BaseModel):
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class CalcRunRequest(BaseModel):
    design_basis: dict[str, Any] | None = None
    si_parameters: dict[str, Any] | list[dict[str, Any]] | None = None
    answers: dict[str, Any] = Field(default_factory=dict)
    structural_graph: dict[str, Any] | None = None
    brief: str = ""
    typology: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class SynthesizeAndRunRequest(BaseModel):
    brief: str = ""
    design_basis: dict[str, Any] | None = None
    fidelity_contract: dict[str, Any] | None = None
    si_parameters: dict[str, Any] | list[dict[str, Any]] | None = None
    answers: dict[str, Any] = Field(default_factory=dict)
    answered_questions: list[dict[str, Any]] | None = None
    structural_graph: dict[str, Any] | None = None
    allow_fallback: bool = False
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    workspace_id: str | None = None


def _resolve_workspace_dir(workspace_id: str) -> Path:
    if not workspace_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", workspace_id):
        raise HTTPException(status_code=400, detail="Invalid workspace_id")
    WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
    ws_dir = (WORKSPACES_ROOT / workspace_id).resolve()
    if not ws_dir.is_relative_to(WORKSPACES_ROOT.resolve()):
        raise HTTPException(status_code=403, detail="Workspace path outside workspaces root")
    if not ws_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
    return ws_dir


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _collect_workspace_files(ws_dir: Path, workspace_id: str) -> dict[str, str]:
    files: dict[str, str] = {}
    for item in sorted(ws_dir.iterdir()):
        if item.is_file() and item.suffix.lower() in ALLOWED_FILE_SUFFIXES:
            url = f"/api/workspace/{workspace_id}/files/{item.name}"
            if item.name.endswith("_2d.png"):
                files["png_2d"] = url
            elif item.suffix.lower() == ".dxf":
                files["dxf"] = url
            elif item.suffix.lower() in {".usd", ".usda"}:
                files["usd"] = url
            elif item.suffix.lower() == ".dwg":
                files["dwg"] = url
            elif item.name == "repair_provenance.json":
                files["provenance"] = url
            elif item.name == "summary.json":
                files["summary"] = url
            elif item.name == "params.json":
                files["params"] = url
    return files


def _classify_prim(prim_path: str) -> str:
    low = prim_path.lower()
    leaf = prim_path.strip("/").split("/")[-1].lower()
    if "blinding" in low or "grout" in low:
        return "blinding"
    if "steel" in low or "baseplate" in low or "anchorbolt" in low:
        return "roof"
    if "roof" in low or "truss" in low or "purlin" in low or "rafter" in low:
        return "roof"
    if "rebar" in low:
        if leaf.startswith("l") or "link" in low or "tie" in low or "stirrup" in low:
            return "rebar_links"
        if leaf.startswith("d") or "dowel" in low:
            return "rebar_dowels"
        return "rebar_main"
    return "concrete"


def _vtk_faces_to_triangle_indices(faces_arr: Any) -> list[int]:
    """Convert VTK face array [k, i0, ..., ik-1, ...] into flat triangle indices."""
    raw = faces_arr.tolist()
    indices: list[int] = []
    idx = 0
    n = len(raw)
    while idx < n:
        count = int(raw[idx])
        idx += 1
        if count < 3 or idx + count > n:
            break
        v0 = int(raw[idx])
        for k in range(1, count - 1):
            indices.append(v0)
            indices.append(int(raw[idx + k]))
            indices.append(int(raw[idx + k + 1]))
        idx += count
    return indices


def _load_usd_breps_safe(usd_path: Path) -> Any:
    try:
        return usd_brep.usd.import_breps(str(usd_path), allow_partial=True)
    except RuntimeError:
        # Fallback for legacy USD files containing hyphens in Xform names (e.g. "C-01")
        raw = usd_path.read_text(encoding="utf-8")
        fixed = re.sub(
            r'(def\s+(?:Xform|BrepArray)\s+")([^"]+)(")',
            lambda m: m.group(1) + re.sub(r"[^A-Za-z0-9_]", "_", m.group(2)) + m.group(3),
            raw,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_usd = Path(tmpdir) / usd_path.name
            tmp_usd.write_text(fixed, encoding="utf-8")
            return usd_brep.usd.import_breps(str(tmp_usd), allow_partial=True)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Workbench UI index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/codes/status")
def api_codes_status() -> dict[str, Any]:
    return get_kenya_code_status()


@app.post("/api/codes/verify")
def api_codes_verify() -> dict[str, Any]:
    return verify_kenya_codes_online()


@app.get("/api/codes/corpus-status")
def api_codes_corpus_status() -> dict[str, Any]:
    return get_corpus_status()


@app.post("/api/codes/index")
async def api_codes_index(request: Request) -> dict[str, Any]:
    force = False
    try:
        raw = await request.body()
        if raw.strip():
            payload = IndexCodesRequest(**json.loads(raw))
            force = payload.force
    except Exception:
        force = False
    return index_eurocodes(force=force)


@app.post("/api/agent/upload-sketch")
async def api_agent_upload_sketch(request: Request) -> dict[str, Any]:
    """Upload a sketch image for open-ended Ask Midusa inquiry (no recipes/ coupling)."""
    form = await request.form()
    upload = form.get("image")
    if upload is None or not hasattr(upload, "read") or not getattr(upload, "filename", ""):
        raise HTTPException(status_code=400, detail="Missing sketch image upload ('image').")

    SKETCH_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    orig_name = Path(str(upload.filename)).name
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(orig_name).stem) or "sketch"
    suffix = Path(orig_name).suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
        suffix = ".png"
    dest = (SKETCH_UPLOADS_DIR / f"{uuid.uuid4().hex[:10]}_{safe_stem}{suffix}").resolve()
    if not dest.is_relative_to(SKETCH_UPLOADS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid upload filename")
    dest.write_bytes(await upload.read())

    width_px: int | None = None
    height_px: int | None = None
    try:
        from PIL import Image

        with Image.open(dest) as img:
            width_px, height_px = img.size
    except Exception:
        pass

    sketch_notes = ""
    try:
        vision_fn = make_env_vision_extractor()
        if vision_fn is not None:
            v_out = vision_fn(dest)
            if isinstance(v_out, dict):
                sketch_notes = str(v_out.get("extracted_notes") or v_out.get("summary") or v_out.get("text") or "").strip()
            elif isinstance(v_out, str):
                sketch_notes = v_out.strip()
    except Exception:
        sketch_notes = ""

    return {
        "status": "ok",
        "filename": orig_name,
        "image_path": str(dest),
        "width_px": width_px,
        "height_px": height_px,
        "sketch_notes": sketch_notes,
    }


@app.post("/api/agent/inquire")
def api_agent_inquire(req: AgentInquireRequest) -> dict[str, Any]:
    brief_text = req.brief
    if req.sketch_notes and str(req.sketch_notes).strip():
        brief_text = f"{brief_text}\nSketch notes: {str(req.sketch_notes).strip()}".strip()
    if req.image_path:
        try:
            img_p = Path(req.image_path).resolve()
            if img_p.is_file():
                vision_fn = make_env_vision_extractor()
                if vision_fn is not None:
                    v_out = vision_fn(img_p)
                    note = ""
                    if isinstance(v_out, dict):
                        note = str(v_out.get("extracted_notes") or v_out.get("summary") or v_out.get("text") or "").strip()
                    elif isinstance(v_out, str):
                        note = v_out.strip()
                    if note:
                        brief_text = f"{brief_text}\nSketch notes: {note}".strip()
        except Exception:
            pass
    return run_eurocode_inquiry(
        brief=brief_text,
        answers=req.answers,
        existing_questions=req.existing_questions,
        refresh_questions=req.refresh_questions,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        base_url=req.base_url,
    )


@app.post("/api/llm/test")
def api_llm_test(req: LLMTestRequest) -> dict[str, Any]:
    return test_llm_connection(
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        base_url=req.base_url,
    )


@app.post("/api/calc/run")
def api_calc_run(req: CalcRunRequest) -> dict[str, Any]:
    design_basis = req.design_basis
    if design_basis is None and req.brief.strip():
        inq = run_eurocode_inquiry(
            brief=req.brief,
            answers=req.answers,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
        )
        design_basis = inq.get("design_basis")

    if req.structural_graph is not None:
        return run_graph_analysis_and_checks(
            req.structural_graph,
            design_basis=design_basis,
            auto_repair=True,
        )
    return run_eurocode_calculations(
        design_basis=design_basis,
        si_parameters=req.si_parameters,
        brief=req.brief,
        typology=req.typology,
    )


@app.post("/api/design/synthesize-and-run", response_model=None)
def api_design_synthesize_and_run(req: SynthesizeAndRunRequest) -> dict[str, Any] | JSONResponse:
    WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
    if req.workspace_id:
        workspace_id = req.workspace_id
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", workspace_id):
            raise HTTPException(status_code=400, detail="Invalid workspace_id")
    else:
        workspace_id = f"graph_{uuid.uuid4().hex[:8]}"
    ws_dir = (WORKSPACES_ROOT / workspace_id).resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)

    design_basis = req.design_basis
    if design_basis is None and req.brief.strip():
        inq = run_eurocode_inquiry(
            brief=req.brief,
            answers=req.answers,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
        )
        design_basis = inq.get("design_basis")

    fidelity_contract = req.fidelity_contract or ((design_basis or {}).get("fidelity_contract") if isinstance(design_basis, dict) else None)

    if req.structural_graph is not None:
        synth = {
            "graph": req.structural_graph,
            "mode": "user_graph",
            "graph_source": "user_graph",
            "archetype": req.structural_graph.get("typology", "general"),
            "provider": req.provider or "local",
            "model": req.model or "graph",
            "fallback_reason": None,
            "assembly_repair_log": req.structural_graph.get("assembly_repair_log", []),
            "fidelity_report": req.structural_graph.get("fidelity_report"),
        }
    else:
        try:
            synth = synthesize_structural_graph(
                brief=req.brief,
                design_basis=design_basis,
                answers=req.answers,
                answered_questions=req.answered_questions,
                si_parameters=req.si_parameters,
                fidelity_contract=fidelity_contract,
                allow_fallback=bool(req.allow_fallback),
                provider=req.provider,
                model=req.model,
                api_key=req.api_key,
                base_url=req.base_url,
            )
        except AssemblySynthesisError as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": str(exc),
                    "error": str(exc),
                    "fallback_used": exc.fallback_used,
                    "stage": exc.stage,
                    "llm_error": exc.llm_error,
                    "critic_errors": exc.critic_errors,
                    "repair_log": exc.repair_log,
                    "assembly_repair_log": exc.repair_log,
                    "assembly_repair_count": len([r for r in exc.repair_log if r.get("status") != "passed"]),
                    "last_plan": exc.last_plan,
                },
            )

    if design_basis is not None and req.answered_questions:
        design_basis = dict(design_basis)
        design_basis["answered_questions"] = req.answered_questions
    calc = run_graph_analysis_and_checks(
        synth["graph"],
        design_basis=design_basis,
        auto_repair=True,
    )
    cad = generate_cad_from_graph(calc["repaired_graph"], calc, ws_dir)
    if isinstance(cad.get("bbs_summary"), dict):
        calc["bbs_summary"] = cad["bbs_summary"]
    if isinstance(cad.get("material_schedule"), dict):
        calc["material_schedule"] = cad["material_schedule"]
    g_model = (
        calc["repaired_graph"]
        if isinstance(calc["repaired_graph"], StructuralGraph)
        else StructuralGraph.model_validate(calc["repaired_graph"])
    )
    ifc_info = export_graph_to_ifc4x3(
        g_model,
        design_basis=design_basis,
        calc_report=calc,
        output_path=ws_dir / "model.ifc",
    )
    pdf_path = generate_calculation_pdf(
        design_basis=design_basis,
        graph=calc["repaired_graph"],
        calc_report=calc,
        output_path=ws_dir / "calculation_report.pdf",
        mode=synth["mode"],
    )
    (ws_dir / "design_basis.json").write_text(
        json.dumps(design_basis or {}, indent=2), encoding="utf-8"
    )
    (ws_dir / "structural_graph.json").write_text(
        json.dumps(calc["repaired_graph"], indent=2), encoding="utf-8"
    )
    (ws_dir / "calc_report.json").write_text(
        json.dumps(calc, indent=2), encoding="utf-8"
    )
    files = _collect_workspace_files(ws_dir, workspace_id)
    report_pdf_url = f"/api/workspace/{workspace_id}/report.pdf"
    model_ifc_url = f"/api/workspace/{workspace_id}/model.ifc"
    scene_3d_url = f"/api/workspace/{workspace_id}/scene_3d.json"
    files["report_pdf"] = report_pdf_url
    files["model_ifc"] = model_ifc_url
    files["scene_3d"] = scene_3d_url
    asm_log = synth.get("assembly_repair_log") or calc["repaired_graph"].get("assembly_repair_log") or []
    fid_report = synth.get("fidelity_report") or calc["repaired_graph"].get("fidelity_report")
    return {
        "workspace_id": workspace_id,
        "mode": synth["mode"],
        "graph_source": synth.get("graph_source", synth["mode"]),
        "archetype": synth.get("archetype", calc["repaired_graph"].get("typology")),
        "ifc_facility_type": calc["repaired_graph"].get("ifc_facility_type") or (design_basis or {}).get("ifc_facility_type") or "IfcBuilding",
        "provider": synth["provider"],
        "model": synth["model"],
        "fallback_reason": synth["fallback_reason"],
        "assembly_repair_log": asm_log,
        "assembly_repair_count": len([r for r in asm_log if r.get("status") != "passed"]),
        "fidelity_report": fid_report,
        "design_basis": design_basis,
        "answered_questions": (design_basis or {}).get("answered_questions", []),
        "graph": calc["repaired_graph"],
        "calc": calc,
        "scene_3d": cad["scene_3d"],
        "scene_3d_url": scene_3d_url,
        "mesh_url": f"/api/workspace/{workspace_id}/mesh",
        "png_2d_url": files.get("png_2d"),
        "report_pdf_url": report_pdf_url,
        "report_pdf_path": str(pdf_path),
        "model_ifc_url": model_ifc_url,
        "ifc_info": ifc_info,
        "bbs_summary": cad.get("bbs_summary"),
        "material_schedule": cad.get("material_schedule"),
        "files": files,
    }


@app.get("/api/workspace/{workspace_id}")
def api_workspace_load(workspace_id: str) -> dict[str, Any]:
    """Load a previously generated workspace (StructuralGraph or legacy recipe) for UI inspection."""
    ws_dir = _resolve_workspace_dir(workspace_id)
    files = _collect_workspace_files(ws_dir, workspace_id)
    graph_data = _read_json_if_exists(ws_dir / "structural_graph.json")
    calc_data = _read_json_if_exists(ws_dir / "calc_report.json")
    design_basis = _read_json_if_exists(ws_dir / "design_basis.json") or {}
    scene_3d = _read_json_if_exists(ws_dir / "scene_3d.json") or {}

    if graph_data is not None and calc_data is not None:
        if (ws_dir / "calculation_report.pdf").is_file():
            files["report_pdf"] = f"/api/workspace/{workspace_id}/report.pdf"
        if (ws_dir / "model.ifc").is_file():
            files["model_ifc"] = f"/api/workspace/{workspace_id}/model.ifc"
        if (ws_dir / "scene_3d.json").is_file():
            files["scene_3d"] = f"/api/workspace/{workspace_id}/scene_3d.json"

        meta = graph_data.get("metadata") or {}
        asm_log = meta.get("assembly_repair_log") or graph_data.get("assembly_repair_log") or []
        fid_report = meta.get("fidelity_report") or graph_data.get("fidelity_report")
        if not fid_report:
            from engine.primitives.critics import critic_gate2_fidelity
            fc = design_basis.get("fidelity_contract") if isinstance(design_basis, dict) else None
            if fc:
                _, _, fid_report = critic_gate2_fidelity(StructuralGraph.model_validate(graph_data), fc)
        return {
            "workspace_id": workspace_id,
            "mode": "llm",
            "graph_source": meta.get("graph_source") or "llm",
            "archetype": graph_data.get("typology") or "general",
            "ifc_facility_type": graph_data.get("ifc_facility_type") or design_basis.get("ifc_facility_type") or "IfcBuilding",
            "provider": meta.get("llm_provider") or "qwen",
            "model": meta.get("llm_model") or "loaded",
            "fallback_reason": None,
            "assembly_repair_log": asm_log,
            "assembly_repair_count": len([r for r in asm_log if isinstance(r, dict) and r.get("status") != "passed"]),
            "fidelity_report": fid_report,
            "design_basis": design_basis,
            "answered_questions": design_basis.get("answered_questions", []),
            "graph": graph_data,
            "calc": calc_data,
            "scene_3d": scene_3d,
            "scene_3d_url": files.get("scene_3d"),
            "mesh_url": f"/api/workspace/{workspace_id}/mesh",
            "png_2d_url": files.get("png_2d"),
            "report_pdf_url": files.get("report_pdf"),
            "model_ifc_url": files.get("model_ifc"),
            "bbs_summary": calc_data.get("bbs_summary"),
            "material_schedule": calc_data.get("material_schedule"),
            "files": files,
        }

    summary = _read_json_if_exists(ws_dir / "summary.json") or {}
    params = _read_json_if_exists(ws_dir / "params.json") or {}
    if not summary and not params:
        raise HTTPException(status_code=404, detail=f"No loadable design state in workspace '{workspace_id}'")
    return {
        "workspace_id": workspace_id,
        "recipe_name": summary.get("recipe_name") or workspace_id,
        "final_status": summary.get("compliance", {}).get("status", "PASS"),
        "params": params,
        "bbs": summary.get("bar_bending_schedule", []),
        "takeoff": summary.get("takeoff", {}),
        "rules": summary.get("compliance", {"status": "PASS", "errors": [], "warnings": []}),
        "metrics": summary.get("metrics", {}),
        "png_2d_url": files.get("png_2d"),
        "mesh_url": f"/api/workspace/{workspace_id}/mesh",
        "files": files,
    }


@app.get("/api/workspace/{workspace_id}/scene_3d.json")
def api_workspace_scene_3d(workspace_id: str) -> FileResponse:
    ws_dir = _resolve_workspace_dir(workspace_id)
    scene_path = ws_dir / "scene_3d.json"
    if not scene_path.is_file():
        raise HTTPException(status_code=404, detail="scene_3d.json not found in workspace")
    return FileResponse(path=scene_path, media_type="application/json", filename="scene_3d.json")


@app.get("/api/workspace/{workspace_id}/model.ifc")
def api_workspace_model_ifc(workspace_id: str) -> FileResponse:
    ws_dir = _resolve_workspace_dir(workspace_id)
    ifc_path = ws_dir / "model.ifc"
    if not ifc_path.is_file():
        raise HTTPException(status_code=404, detail="IFC4X3_ADD2 model.ifc not found in workspace")
    return FileResponse(
        path=ifc_path,
        media_type="application/x-step",
        filename=f"midusa_{workspace_id}.ifc",
    )


# LEGACY_SINGLE_MEMBER_RECIPES_ONLY: isolated compatibility endpoints (never invoked by open-ended synthesis).
@app.get("/api/recipes")
def list_recipes() -> dict[str, Any]:
    recipes: list[dict[str, Any]] = []
    for name in RECIPE_ORDER:
        rdir = RECIPES_DIR / name
        if not (rdir / "build.py").is_file():
            continue
        params = _read_json_if_exists(rdir / "params.json") or {}
        v1_params = _read_json_if_exists(rdir / "v1_params.json") or dict(params)
        v2_params = _read_json_if_exists(rdir / "v2_params.json") or dict(params)
        recipes.append(
            {
                "name": name,
                "label": RECIPE_LABELS.get(name, name),
                "category": RECIPE_CATEGORIES.get(name, "Other"),
                "required_params": TEMPLATE_REQUIRED_PARAMS.get(name, []),
                "params": params,
                "v1_params": v1_params,
                "v2_params": v2_params,
            }
        )
    return {"recipes": recipes}


@app.post("/api/parse-ir")
async def api_parse_ir(request: Request) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    text_or_notes = ""
    template_hint: str | None = None
    metadata: dict[str, Any] | None = None
    resolved_image_path: str | Path | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        text_or_notes = str(form.get("text_or_notes") or "")
        hint_raw = form.get("template_hint")
        template_hint = str(hint_raw).strip() or None if hint_raw else None
        meta_raw = form.get("metadata")
        if meta_raw:
            try:
                parsed_meta = json.loads(str(meta_raw))
                if isinstance(parsed_meta, dict):
                    metadata = parsed_meta
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid metadata JSON: {exc}") from exc

        upload = form.get("image")
        if upload is not None and hasattr(upload, "read") and getattr(upload, "filename", ""):
            SKETCH_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            orig_name = Path(str(upload.filename)).name
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(orig_name).stem) or "sketch"
            suffix = Path(orig_name).suffix.lower() or ".png"
            dest = (SKETCH_UPLOADS_DIR / f"{uuid.uuid4().hex[:10]}_{safe_stem}{suffix}").resolve()
            if not dest.is_relative_to(SKETCH_UPLOADS_DIR.resolve()):
                raise HTTPException(status_code=400, detail="Invalid upload filename")
            dest.write_bytes(await upload.read())
            resolved_image_path = dest
    else:
        body = await request.json()
        req = ParseIRRequest(**(body if isinstance(body, dict) else {}))
        text_or_notes = req.text_or_notes
        template_hint = req.template_hint
        metadata = req.metadata
        resolved_image_path = req.image_path

    try:
        return parse_sketch_brief(
            text_or_notes,
            template_hint=template_hint,
            metadata=metadata,
            image_path=resolved_image_path,
            vision_extractor=make_env_vision_extractor() if resolved_image_path else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/compile-ir")
def api_compile_ir(req: CompileIRRequest) -> dict[str, Any]:
    params = compile_ir_to_params(
        req.ir_payload,
        confirmed_updates=req.confirmed_updates,
        fill_defaults=req.fill_defaults,
    )
    return {
        "target_template": req.ir_payload.get("target_template"),
        "params": params,
    }


@app.post("/api/build")
def api_build(req: BuildRequest) -> dict[str, Any]:
    if req.recipe_name not in RECIPE_ORDER or not (RECIPES_DIR / req.recipe_name / "build.py").is_file():
        raise HTTPException(status_code=404, detail=f"Unknown recipe '{req.recipe_name}'")

    WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
    if req.workspace_id:
        workspace_id = req.workspace_id
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", workspace_id):
            raise HTTPException(status_code=400, detail="Invalid workspace_id")
        ws_dir = (WORKSPACES_ROOT / workspace_id).resolve()
    else:
        workspace_id = f"ui_{req.recipe_name}_{uuid.uuid4().hex[:8]}"
        ws_dir = (WORKSPACES_ROOT / workspace_id).resolve()

    try:
        provenance = run_bounded_repair(
            recipe_name=req.recipe_name,
            initial_params=req.params,
            workspace_root=ws_dir,
            max_retries=req.max_retries,
            strict_warnings=req.strict_warnings,
            sketch_ir=req.sketch_ir,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Build failed: {exc}") from exc

    summary = _read_json_if_exists(ws_dir / "summary.json") or {}
    active_params = _read_json_if_exists(ws_dir / "params.json") or req.params
    files = _collect_workspace_files(ws_dir, workspace_id)

    return {
        "workspace_id": workspace_id,
        "recipe_name": req.recipe_name,
        "final_status": provenance["final_status"],
        "best_checkpoint": provenance["best_checkpoint"],
        "restored_checkpoint": provenance["restored_checkpoint"],
        "attempts_used": provenance["attempts_used"],
        "max_retries": provenance["max_retries"],
        "history": provenance["history"],
        "code_provenance": provenance.get("code_provenance"),
        "sketch_ir": provenance.get("sketch_ir"),
        "params": active_params,
        "bbs": summary.get("bar_bending_schedule", []),
        "takeoff": summary.get("takeoff", {}),
        "rules": summary.get("compliance", {"status": provenance["final_status"], "errors": [], "warnings": []}),
        "metrics": summary.get("metrics", {}),
        "png_2d_url": files.get("png_2d"),
        "mesh_url": f"/api/workspace/{workspace_id}/mesh",
        "files": files,
        "outputs": provenance.get("outputs", {}),
        "provenance_path": provenance.get("provenance_path"),
    }


@app.get("/api/workspace/{workspace_id}/mesh")
def api_workspace_mesh(workspace_id: str) -> dict[str, Any]:
    ws_dir = _resolve_workspace_dir(workspace_id)
    scene_json = ws_dir / "scene_3d.json"
    summary = _read_json_if_exists(ws_dir / "summary.json") or {}
    usd_candidate = summary.get("outputs", {}).get("usd")
    usd_path = Path(usd_candidate) if usd_candidate else None
    if (usd_path is None or not usd_path.is_file()) and scene_json.is_file():
        return json.loads(scene_json.read_text(encoding="utf-8"))
    if usd_path is None or not usd_path.is_file():
        usd_files = sorted(ws_dir.glob("*.usd")) + sorted(ws_dir.glob("*.usda"))
        if not usd_files:
            raise HTTPException(status_code=404, detail="No .usd assembly found in workspace")
        usd_path = usd_files[0]

    report = _load_usd_breps_safe(usd_path)
    prims: list[dict[str, Any]] = []
    min_pt = [float("inf"), float("inf"), float("inf")]
    max_pt = [float("-inf"), float("-inf"), float("-inf")]

    for item in report.items:
        if not item.ok or item.brep is None:
            continue
        brep = item.brep
        poly = usd_brep.tessellate(brep, chord_height_tolerance=0.25)
        arr = poly.to_numpy_arrays()
        points = arr["points"]
        normals = arr["normals"]
        indices = _vtk_faces_to_triangle_indices(arr["faces"])

        (bx0, by0, bz0), (bx1, by1, bz1) = usd_brep.brep_bounding_box(brep, tight=True)
        size = [round(bx1 - bx0, 2), round(by1 - by0, 2), round(bz1 - bz0, 2)]
        min_pt = [min(min_pt[0], bx0), min(min_pt[1], by0), min(min_pt[2], bz0)]
        max_pt = [max(max_pt[0], bx1), max(max_pt[1], by1), max(max_pt[2], bz1)]

        category = _classify_prim(item.prim_path)
        vol_mm3 = float(usd_brep.compute_volume(brep)) if usd_brep.is_manifold_solid(brep) else 0.0
        if category in {"concrete", "blinding", "roof"}:
            measure = round(vol_mm3 * 1e-9, 5)
            measure_unit = "m3"
        else:
            measure = round(max(size), 1)
            measure_unit = "mm"

        prims.append(
            {
                "prim_path": item.prim_path,
                "category": category,
                "vertices": [round(float(v), 3) for v in points.reshape(-1).tolist()],
                "normals": [round(float(n), 4) for n in normals.reshape(-1).tolist()],
                "indices": indices,
                "bounds_mm": {
                    "min": [round(bx0, 2), round(by0, 2), round(bz0, 2)],
                    "max": [round(bx1, 2), round(by1, 2), round(bz1, 2)],
                    "size": size,
                },
                "volume_m3_or_length_mm": measure,
                "measure_unit": measure_unit,
            }
        )

    if not prims:
        raise HTTPException(status_code=404, detail="No tessellatable B-Rep prims found in USD assembly")

    center = [round((min_pt[i] + max_pt[i]) / 2.0, 2) for i in range(3)]
    span = [round(max_pt[i] - min_pt[i], 2) for i in range(3)]
    return {
        "workspace_id": workspace_id,
        "usd_file": usd_path.name,
        "prim_count": len(prims),
        "bounds_mm": {"min": min_pt, "max": max_pt, "center": center, "size": span},
        "prims": prims,
    }


@app.get("/api/workspace/{workspace_id}/report.pdf")
def api_workspace_report_pdf(workspace_id: str) -> FileResponse:
    ws_dir = _resolve_workspace_dir(workspace_id)
    pdf_path = ws_dir / "calculation_report.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="calculation_report.pdf not found in workspace")
    return FileResponse(path=str(pdf_path), media_type="application/pdf", filename="calculation_report.pdf")


@app.get("/api/workspace/{workspace_id}/files/{filename}")
def api_workspace_file(workspace_id: str, filename: str) -> FileResponse:
    ws_dir = _resolve_workspace_dir(workspace_id)
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    target = (ws_dir / filename).resolve()
    if not target.is_relative_to(ws_dir):
        raise HTTPException(status_code=403, detail="Access denied")
    if target.suffix.lower() not in ALLOWED_FILE_SUFFIXES:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found")
    return FileResponse(path=str(target), filename=target.name)


@app.post("/api/workspace/{workspace_id}/restore/{checkpoint_id}")
def api_restore_checkpoint(workspace_id: str, checkpoint_id: str) -> dict[str, Any]:
    ws_dir = _resolve_workspace_dir(workspace_id)
    cleaned = checkpoint_id.strip().lower().lstrip("v")
    if not cleaned.isdigit():
        raise HTTPException(status_code=400, detail=f"Invalid checkpoint_id '{checkpoint_id}'")
    version = int(cleaned)

    wm = WorkspaceManager(ws_dir)
    try:
        res = wm.restore_checkpoint(version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    summary = _read_json_if_exists(ws_dir / "summary.json") or {}
    params = _read_json_if_exists(ws_dir / "params.json") or {}
    files = _collect_workspace_files(ws_dir, workspace_id)
    return {
        "workspace_id": workspace_id,
        "restored_version": res["restored_version"],
        "params": params,
        "bbs": summary.get("bar_bending_schedule", []),
        "takeoff": summary.get("takeoff", {}),
        "rules": summary.get("compliance", {}),
        "metrics": summary.get("metrics", {}),
        "png_2d_url": files.get("png_2d"),
        "mesh_url": f"/api/workspace/{workspace_id}/mesh",
        "files": files,
    }


@app.post("/api/workspace/{workspace_id}/export-dwg")
def api_export_dwg(workspace_id: str) -> JSONResponse:
    ws_dir = _resolve_workspace_dir(workspace_id)
    dxf_files = sorted(ws_dir.glob("*.dxf"))
    if not dxf_files:
        ckpt_dir = ws_dir / "checkpoints"
        if ckpt_dir.is_dir():
            dxf_files = sorted(ckpt_dir.glob("v*/*.dxf"), reverse=True)
    if not dxf_files:
        raise HTTPException(status_code=404, detail="No .dxf file found in workspace to export")
    dxf_path = dxf_files[0]
    target_dwg = ws_dir / f"{dxf_path.stem}.dwg"
    try:
        res = DwgBridge.dxf_to_dwg(dxf_path, dwg_path=target_dwg)
        dwg_name = Path(res["dwg_path"]).name
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "dwg_path": res["dwg_path"],
                "dwg_filename": dwg_name,
                "filename": dwg_name,
                "download_url": f"/api/workspace/{workspace_id}/files/{dwg_name}",
                "version": res["version"],
                "size_bytes": res["size_bytes"],
                "layer_count": res["layer_count"],
            },
        )
    except RuntimeError as exc:
        msg = str(exc)
        status = "unavailable" if "ODAFileConverter.exe not found" in msg else "error"
        return JSONResponse(
            status_code=200 if status == "unavailable" else 500,
            content={
                "status": status,
                "message": msg,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Midusa Buerligons-style Local Browser CAD Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
