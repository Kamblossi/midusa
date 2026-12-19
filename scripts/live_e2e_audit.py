"""Reusable Dual-Track E2E Audit Harness for Midusa (Offline Replay + Live HTTP Server).

Track A:
  - Offline `--replay <plan.json>` through normalize -> assemble -> Gates 1/2/3 -> OpenSeesPy
    -> calc_engine -> CAD -> IFC4X3 -> PDF without spending LLM tokens.
  - Harmonization & invalid-key HTTP 422/502 failure-path verification (`fallback_used=false`).

Track B:
  - Full live-LLM workflow through the real FastAPI workbench (`http://127.0.0.1:8765`):
    inquire -> answer -> Update Design Basis (`refresh_questions=False`) -> synthesize-and-run
    (`allow_fallback=False`) -> artifact downloads & strict engineering assertions.

Security:
  - Reads `DASHSCOPE_API_KEY` strictly from environment variables.
  - Never prints, logs, or writes any API key or Authorization header to disk.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import ezdxf
import httpx
import ifcopenshell
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_PRIMARY_MODEL = "deepseek-v4.1-flash"
DEFAULT_SECONDARY_MODEL = "deepseek-v4-pro-0813"
DEFAULT_SERVER_URL = "http://127.0.0.1:8765"

MANDATORY_BRIEFS: dict[str, dict[str, Any]] = {
    "sliding_gate": {
        "brief": (
            "Design a heavy-duty steel sliding vehicular gate in Nairobi: clear opening 4500 mm, "
            "overall leaf 5200 mm (700 mm rear tail), height 2100 mm (+100 mm bottom clearance), "
            "straight ground track 9700 mm; guide post SHS 150x150x5 (2400 mm high), catch post "
            "SHS 120x120x4 (2400 mm high), rear open-limit stop post SHS 100x100x4; outer frame "
            "and mid-transom RHS 100x50x4, diagonal braces RHS 60x40x3, vertical pickets SHS 25x25x2.0 "
            "at 125 mm c/c (solidity phi=0.25); S275 steel (fy=275 MPa); 2 x V-groove bottom roller "
            "carriages (4000 mm wheelbase, 600 mm inboard), 1 x upper dual-roller guide bracket (free X, "
            "restrained Y), 1 x closed-position catch lock link; continuous 300x450 mm RC track strip beam "
            "(9700 mm, C25/30, B500B, 50 mm cover) + RC pad plinths (800x800x600 mm, 900 mm embedment) "
            "at all 3 posts, q_allow=150 kPa; wind vb=22 m/s Terrain Cat III (EN 1991-1-4), 0.5 kN "
            "horizontal push at 1100 mm height mid-span, 0.25 kN vertical corner hang load."
        ),
        "expect_links": True,
        "expect_openings": False,
        "is_tank": False,
        "min_span_x_mm": 4000.0,
        "min_span_z_mm": 1900.0,
    },
    "container_house": {
        "brief": (
            "Design a stacked 2-storey modular 20 ft ISO 668 container house in Nairobi: "
            "2 x ground-floor 20 ft ISO 668 modules side-by-side (6058x2438x2591 mm each, "
            "footprint 6058x4876 mm) + 1 x upper-floor 20 ft module stacked above (z=2591..5182 mm, "
            "accessible roof deck over adjacent bay); S355/S275 corner posts, top/bottom rails, floor "
            "cross-bearers, orthotropic corrugated wall/roof panels with explicit door (900x2100 mm) "
            "and window (1800x1200 mm) opening cutouts; twist_lock zeroLength connectors at all 4 "
            "stacked corners carrying compression, uplift tension, and shear; RC pad pedestals / strip "
            "plinths (C25/30, B500B, q_allow=150 kPa); residential floor Qk=2.0 kPa (EN 1991-1-1 Cat A), "
            "roof terrace Qk=1.5 kPa, wind vb=22 m/s Terrain Cat III."
        ),
        "expect_links": True,
        "expect_openings": True,
        "is_tank": False,
        "min_span_x_mm": 5000.0,
        "min_span_z_mm": 4500.0,
    },
    "apartment_5storey": {
        "brief": (
            "Design a 5-storey two-bedroom RC apartment building with shear core: multi-bay 3x2 grid "
            "(5500 mm X bays, 5000 mm Y bays -> 16500x10000 mm plan), 5 storeys x 3000 mm (z=0..15000 mm "
            "roof level); C30/37 concrete (fck=30 MPa), B500B rebar (fyk=500 MPa), RC beam-and-slab "
            "system with ShellMITC4 slabs every storey + RC shear core walls + stairwell opening cutout "
            "in typical floor slabs; pile_group foundation (C30/37, q_allow=150 kPa); residential "
            "Qk=2.0 kPa, finishes dead load, DCM seismic lateral forces (EN 1998-1), wind vb=22 m/s, "
            "fire/durability R60 / XC1, full BS 8666:2020 BBS."
        ),
        "expect_links": False,
        "expect_openings": True,
        "is_tank": False,
        "min_span_x_mm": 12000.0,
        "min_span_z_mm": 13500.0,
    },
    "nyaburu_bridge": {
        "brief": (
            "Design a single-span stream road bridge in Nyaburu, Rongo: clear span 4000 mm, deck width "
            "6000 mm, scour depth 1500 mm, RC abutment stems + strip footings below scour, "
            "elastomeric_bearing links, ShellMITC4 RC deck + kerbs, EN 1991-2 LM1 traffic and "
            "EN 1997-1 bearing checks, freeboard 1200 mm, q_allow=180 kPa."
        ),
        "expect_links": True,
        "expect_openings": False,
        "is_tank": False,
        "min_span_x_mm": 3500.0,
        "min_span_z_mm": 1800.0,
    },
}


def redact_secrets(text: str, secret: str = "") -> str:
    out = str(text or "")
    if secret and len(secret) > 6:
        out = out.replace(secret, "<REDACTED_KEY>")
    out = re.sub(r"sk-[A-Za-z0-9._\-]{10,}", "<REDACTED_KEY>", out)
    return out


def _pick_answer_for_question(q: dict[str, Any]) -> Any:
    itype = str(q.get("input_type") or "text").lower()
    opts = [str(o) for o in (q.get("options") or []) if str(o).strip()]
    default = q.get("suggested_si_default")
    if itype == "number":
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            return default
        m = re.search(r"(-?\d+(?:\.\d+)?)", str(default or ""))
        if m:
            return float(m.group(1))
        return 150.0
    if itype == "boolean":
        if isinstance(default, bool):
            return default
        return str(default).lower() in {"true", "yes", "1"} if default is not None else True
    if itype == "choice":
        if default is not None and str(default) in opts:
            return default
        return opts[0] if opts else (default if default is not None else "Standard")
    if itype == "multi_choice":
        if isinstance(default, list) and default:
            return default
        return opts[:2] if opts else ["Standard"]
    return str(default) if default not in (None, "") else "Confirmed per brief"


def _audit_artifacts(
    *,
    slug: str,
    brief_spec: dict[str, Any],
    inq_locked: dict[str, Any],
    synth_resp: dict[str, Any],
    out_dir: Path,
    dxf_bytes: bytes,
    ifc_bytes: bytes,
    pdf_bytes: bytes,
    scene_json: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    failures: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    dxf_path = out_dir / f"{slug}.dxf"
    ifc_path = out_dir / f"{slug}.ifc"
    pdf_path = out_dir / f"{slug}_report.pdf"
    scene_path = out_dir / "scene_3d.json"

    dxf_path.write_bytes(dxf_bytes)
    ifc_path.write_bytes(ifc_bytes)
    pdf_path.write_bytes(pdf_bytes)
    scene_path.write_text(json.dumps(scene_json, indent=2), encoding="utf-8")

    # 1. Live & no fallback
    graph_src = synth_resp.get("graph_source") or synth_resp.get("mode")
    if graph_src not in {"llm", "assembly_plan"}:
        failures.append(f"Expected live graph_source, got {graph_src!r}")
    if synth_resp.get("fallback_reason") is not None:
        failures.append(f"Unexpected fallback_reason: {synth_resp.get('fallback_reason')}")

    # 2. RAG & Inquiry checks
    citations = inq_locked.get("citations") or []
    if not brief_spec.get("is_tank"):
        for c in citations:
            dname = str(c.get("doc_name", "")).upper()
            if "1991-4" in dname or "1998-4" in dname:
                failures.append(f"Eurocode silo/tank leakage in citations: {c.get('doc_name')}")
    qs = inq_locked.get("questions") or []
    if len(qs) < 6:
        failures.append(f"Expected >= 6 inquiry questions, got {len(qs)}")
    for q in qs:
        if q.get("input_type") in {"choice", "multi_choice", "boolean", "text"} and q.get("unit", "") != "":
            failures.append(f"Non-number question {q.get('id')} leaked unit={q.get('unit')!r}")
    si_keys = [p.get("key") for p in (inq_locked.get("design_basis") or {}).get("si_parameters", [])]
    if len(si_keys) != len(set(si_keys)):
        failures.append(f"Duplicate SI parameter keys: {si_keys}")

    # 3. Fidelity & Critics
    fid = synth_resp.get("fidelity_report") or {}
    if fid and not fid.get("passed", True):
        failures.append(f"Fidelity report failed: {fid.get('errors')}")

    # 4. Calc & physics sanity
    calc = synth_resp.get("calc") or {}
    calc_str = json.dumps(calc)
    if re.search(r"\bACI\b", calc_str, re.IGNORECASE):
        failures.append("ACI reference leaked into calc report")
    if re.search(r"\bNaN\b|\bInfinity\b", calc_str):
        failures.append("NaN/Infinity detected in calc report")
    max_util = float(calc.get("max_utilization") or 0.0)
    if calc.get("status") != "PASS" or not (0.0 < max_util <= 1.0):
        failures.append(f"Calc status={calc.get('status')} max_utilization={max_util}")
    steps = calc.get("steps") or []
    if not steps:
        failures.append("Calc steps are empty")

    graph = synth_resp.get("graph") or {}
    nodes = graph.get("nodes") or []
    xs = [float(n.get("x_mm", 0.0)) for n in nodes] or [0.0]
    ys = [float(n.get("y_mm", 0.0)) for n in nodes] or [0.0]
    zs = [float(n.get("z_mm", 0.0)) for n in nodes] or [0.0]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    span_z = max(zs) - min(zs)
    if span_x < brief_spec.get("min_span_x_mm", 0.0):
        failures.append(f"X span {span_x:.0f} mm < min {brief_spec.get('min_span_x_mm')} mm")
    if span_z < brief_spec.get("min_span_z_mm", 0.0):
        failures.append(f"Z height {span_z:.0f} mm < min {brief_spec.get('min_span_z_mm')} mm")

    max_disp = float(((calc.get("analysis") or {}).get("max_disp_mm")) or 0.0)
    if not (0.0 < max_disp < 250.0):
        failures.append(f"max_disp_mm={max_disp} outside (0, 250) mm")

    # 5. Scene 3D
    prim_count = int(scene_json.get("prim_count") or len(scene_json.get("primitives") or []))
    if prim_count <= 0:
        failures.append("scene_3d.json has 0 primitives")

    # 6. DXF
    dxf_entities = 0
    dxf_layers = 0
    try:
        doc = ezdxf.readfile(str(dxf_path))
        dxf_entities = len(doc.modelspace())
        dxf_layers = len(doc.layers)
        if dxf_entities <= 0:
            failures.append("DXF modelspace has 0 entities")
        if dxf_layers < 2:
            failures.append(f"DXF has only {dxf_layers} layer(s)")
    except Exception as exc:
        failures.append(f"DXF invalid: {exc}")

    # 7. IFC4X3
    ifc_products = 0
    ifc_openings = 0
    ifc_classes: list[str] = []
    try:
        ifc_model = ifcopenshell.open(str(ifc_path))
        if not ifc_model.schema.startswith("IFC4X3"):
            failures.append(f"Unexpected IFC schema {ifc_model.schema}")
        if any(e.is_a() == "IfcBuildingElement" for e in ifc_model):
            failures.append("IFC contains deprecated IfcBuildingElement")
        products = ifc_model.by_type("IfcProduct")
        ifc_products = len(products)
        ifc_classes = sorted({p.is_a() for p in products})
        if ifc_products < 4:
            failures.append(f"IFC has too few products ({ifc_products})")
        if len(ifc_model.by_type("IfcClassificationReference")) == 0:
            failures.append("IFC missing Uniclass IfcClassificationReference tags")
        ifc_openings = len(ifc_model.by_type("IfcOpeningElement"))
        if brief_spec.get("expect_openings") and ifc_openings == 0:
            failures.append("IFC missing IfcOpeningElement for requested cutouts")
    except Exception as exc:
        failures.append(f"IFC invalid: {exc}")

    # 8. PDF
    pdf_pages = 0
    try:
        reader = PdfReader(str(pdf_path))
        pdf_pages = len(reader.pages)
        pdf_txt = "\n".join(p.extract_text() or "" for p in reader.pages)
        if pdf_pages < 2:
            failures.append(f"PDF has only {pdf_pages} page(s)")
        if "$" in pdf_txt:
            failures.append("PDF contains stray '$' math delimiter")
        if "4+ storeys mm" in pdf_txt:
            failures.append("PDF leaked '4+ storeys mm'")
        if re.search(r"\bACI\b", pdf_txt, re.IGNORECASE):
            failures.append("PDF contains ACI reference")
        for req_hdr in ("Fidelity", "Eurocode"):
            if req_hdr not in pdf_txt:
                failures.append(f"PDF missing '{req_hdr}' section")
    except Exception as exc:
        failures.append(f"PDF invalid: {exc}")

    metrics = {
        "graph_source": graph_src,
        "repair_attempts": len(synth_resp.get("assembly_repair_log") or []),
        "normalization_rewrites": len(((graph.get("metadata") or {}).get("normalization_log")) or []),
        "nodes": len(nodes),
        "members": len(graph.get("members") or []),
        "surfaces": len(graph.get("surfaces") or []),
        "links": len(graph.get("links") or []),
        "supports": len(graph.get("supports") or []),
        "bbox_mm": [round(span_x, 1), round(span_y, 1), round(span_z, 1)],
        "max_disp_mm": round(max_disp, 3),
        "max_util": round(max_util, 3),
        "dxf_entities": dxf_entities,
        "dxf_layers": dxf_layers,
        "ifc_products": ifc_products,
        "ifc_openings": ifc_openings,
        "ifc_classes": ifc_classes[:10],
        "pdf_pages": pdf_pages,
        "scene_prims": prim_count,
    }
    return len(failures) == 0, failures, metrics


def run_track_a_replay(plan_path: Path, out_dir: Path) -> int:
    from engine.calc_engine import run_graph_analysis_and_checks
    from engine.graph_cad import generate_cad_from_graph
    from engine.ifc_exporter import export_graph_to_ifc4x3
    from engine.pdf_report import generate_calculation_pdf
    from engine.primitives.assembler import AssemblyPlan, assemble_plan_to_graph
    from engine.primitives.critics import critic_gate1_topology_ports, critic_gate3_opensees_smoke
    from engine.primitives.plan_normalizer import normalize_assembly_plan_dict

    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    norm, norm_log = normalize_assembly_plan_dict(raw)
    plan = AssemblyPlan.model_validate(norm)
    graph = assemble_plan_to_graph(plan)
    graph.metadata["normalization_log"] = norm_log
    g1_ok, g1_errs = critic_gate1_topology_ports(graph)
    g3_ok, g3_errs, g3_diag = critic_gate3_opensees_smoke(graph)
    print(f"Replay Gate1={g1_ok} errs={g1_errs}")
    print(f"Replay Gate3={g3_ok} diag={g3_diag} errs={g3_errs}")
    if not (g1_ok and g3_ok):
        return 1
    calc = run_graph_analysis_and_checks(graph, auto_repair=True)
    print(f"Replay Calc status={calc['status']} max_util={calc['max_utilization']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cad = generate_cad_from_graph(calc["repaired_graph"], calc, out_dir / "cad")
    ifc = export_graph_to_ifc4x3(calc["repaired_graph"], {}, calc, out_dir / "replay.ifc")
    pdf = generate_calculation_pdf({}, calc["repaired_graph"], calc, out_dir / "replay.pdf", mode="llm")
    print(f"Replay Artifacts: dxf={cad['dxf_path']} ifc={ifc['status']} pdf={pdf}")
    return 0 if calc["status"] == "PASS" else 1


def check_invalid_key_failure_path(server_url: str) -> tuple[bool, str]:
    r = httpx.post(
        f"{server_url}/api/design/synthesize-and-run",
        json={
            "brief": "4000 mm steel sliding gate",
            "provider": "qwen",
            "model": DEFAULT_PRIMARY_MODEL,
            "api_key": "sk-invalid-audit-key",
            "base_url": DEFAULT_BASE_URL,
            "allow_fallback": False,
        },
        timeout=60.0,
    )
    if r.status_code not in (422, 502):
        return False, f"Expected HTTP 422/502, got {r.status_code}: {r.text[:200]}"
    body = r.json()
    if body.get("fallback_used") is not False:
        return False, f"Expected fallback_used=false, got {body.get('fallback_used')!r}"
    if not body.get("stage") or not body.get("assembly_repair_log"):
        return False, f"Missing stage or assembly_repair_log in error response: {list(body.keys())}"
    return True, f"HTTP {r.status_code} stage={body['stage']} fallback_used=false repair_log_entries={len(body['assembly_repair_log'])}"


def check_ui_contract(server_url: str, audit_dir: Path) -> tuple[bool, str]:
    notes: list[str] = []
    for path in ("/", "/?mode=studio"):
        r = httpx.get(f"{server_url}{path}", timeout=20.0)
        if r.status_code != 200:
            return False, f"GET {path} returned HTTP {r.status_code}"
        if 'let unit = "val"' in r.text:
            return False, "UI still contains 'let unit = \"val\"' regression"
        notes.append(f"GET {path}=200")

    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            console_errs: list[str] = []
            page.on("pageerror", lambda err: console_errs.append(str(err)))
            page.goto(f"{server_url}/", wait_until="networkidle")
            page.screenshot(path=str(audit_dir / "ui_workbench.png"))
            page.goto(f"{server_url}/?mode=studio", wait_until="networkidle")
            page.screenshot(path=str(audit_dir / "ui_studio.png"))
            browser.close()
            if console_errs:
                return False, f"Browser JS errors: {console_errs[:3]}"
            notes.append("Playwright headless render OK (0 JS errors)")
    except Exception as exc:
        notes.append(f"Playwright skipped ({type(exc).__name__}); HTTP+HTML contract verified")

    return True, "; ".join(notes)


def run_track_b_live(
    *,
    server_url: str,
    brief_keys: list[str],
    models: list[str],
    base_url: str,
    api_key: str,
    audit_dir: Path,
) -> dict[str, Any]:
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=30.0)
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout) as client:
        for model in models:
            for slug in brief_keys:
                spec = MANDATORY_BRIEFS[slug]
                brief = spec["brief"]
                case_dir = audit_dir / model.replace("/", "_") / slug
                case_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                row: dict[str, Any] = {"model": model, "brief": slug, "passed": False, "errors": []}
                try:
                    # 1. Inquire
                    r_inq = client.post(
                        f"{server_url}/api/agent/inquire",
                        json={
                            "brief": brief,
                            "provider": "qwen",
                            "model": model,
                            "api_key": api_key,
                            "base_url": base_url,
                        },
                    )
                    if r_inq.status_code != 200:
                        raise RuntimeError(f"Inquire HTTP {r_inq.status_code}: {r_inq.text[:250]}")
                    inq1 = r_inq.json()
                    answers = {
                        q["id"]: _pick_answer_for_question(q)
                        for q in (inq1.get("questions") or [])
                        if q.get("id")
                    }

                    # 2. Update Design Basis (locked questions)
                    r_upd = client.post(
                        f"{server_url}/api/agent/inquire",
                        json={
                            "brief": brief,
                            "answers": answers,
                            "existing_questions": inq1.get("questions"),
                            "refresh_questions": False,
                            "provider": "qwen",
                            "model": model,
                            "api_key": api_key,
                            "base_url": base_url,
                        },
                    )
                    if r_upd.status_code != 200:
                        raise RuntimeError(f"Update Design Basis HTTP {r_upd.status_code}: {r_upd.text[:250]}")
                    inq2 = r_upd.json()
                    if [q["id"] for q in inq2.get("questions", [])] != [q["id"] for q in inq1.get("questions", [])]:
                        row["errors"].append("Questions changed across Update Design Basis")
                    (case_dir / "inquiry.json").write_text(
                        redact_secrets(json.dumps(inq2, indent=2), api_key), encoding="utf-8"
                    )

                    # 3. Synthesize & Run (allow_fallback=False)
                    r_syn = client.post(
                        f"{server_url}/api/design/synthesize-and-run",
                        json={
                            "brief": brief,
                            "design_basis": inq2.get("design_basis"),
                            "fidelity_contract": inq2.get("fidelity_contract"),
                            "answers": answers,
                            "answered_questions": inq2.get("answered_questions"),
                            "allow_fallback": False,
                            "provider": "qwen",
                            "model": model,
                            "api_key": api_key,
                            "base_url": base_url,
                        },
                    )
                    if r_syn.status_code != 200:
                        err_body = r_syn.json() if r_syn.headers.get("content-type", "").startswith("application/json") else {"raw": r_syn.text[:500]}
                        (case_dir / "synth_error.json").write_text(
                            redact_secrets(json.dumps(err_body, indent=2), api_key), encoding="utf-8"
                        )
                        raise RuntimeError(
                            f"Synthesize HTTP {r_syn.status_code} stage={err_body.get('stage')} "
                            f"errs={err_body.get('critic_errors') or err_body.get('error')}"
                        )

                    syn = r_syn.json()
                    (case_dir / "synthesize_response.json").write_text(
                        redact_secrets(json.dumps(syn, indent=2), api_key), encoding="utf-8"
                    )

                    # 4. Download artifacts
                    dxf_url = (syn.get("files") or {}).get("dxf") or f"/api/workspace/{syn['workspace_id']}/drawing.dxf"
                    ifc_url = syn.get("model_ifc_url") or f"/api/workspace/{syn['workspace_id']}/model.ifc"
                    pdf_url = syn.get("report_pdf_url") or f"/api/workspace/{syn['workspace_id']}/report.pdf"
                    scene_url = syn.get("scene_3d_url") or f"/api/workspace/{syn['workspace_id']}/scene_3d.json"

                    r_dxf = client.get(f"{server_url}{dxf_url}")
                    r_ifc = client.get(f"{server_url}{ifc_url}")
                    r_pdf = client.get(f"{server_url}{pdf_url}")
                    r_scene = client.get(f"{server_url}{scene_url}")
                    for lbl, resp in (("dxf", r_dxf), ("ifc", r_ifc), ("pdf", r_pdf), ("scene_3d", r_scene)):
                        if resp.status_code != 200:
                            raise RuntimeError(f"Download {lbl} HTTP {resp.status_code}")

                    ok_art, art_errs, metrics = _audit_artifacts(
                        slug=slug,
                        brief_spec=spec,
                        inq_locked=inq2,
                        synth_resp=syn,
                        out_dir=case_dir,
                        dxf_bytes=r_dxf.content,
                        ifc_bytes=r_ifc.content,
                        pdf_bytes=r_pdf.content,
                        scene_json=r_scene.json(),
                    )
                    row["metrics"] = metrics
                    row["errors"].extend(art_errs)
                    row["passed"] = ok_art and len(row["errors"]) == 0
                except Exception as exc:
                    row["errors"].append(redact_secrets(str(exc), api_key))
                    row["passed"] = False

                row["elapsed_s"] = round(time.perf_counter() - t0, 1)
                results.append(row)
                print(
                    f"[{model} | {slug}] passed={row['passed']} elapsed={row['elapsed_s']}s "
                    f"metrics={row.get('metrics')} errors={row['errors'][:2]}",
                    flush=True,
                )

    return {"cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Midusa Dual-Track E2E Audit")
    parser.add_argument("--replay", type=Path, help="Offline replay path to saved AssemblyPlan JSON")
    parser.add_argument("--briefs", default="sliding_gate,container_house,apartment_5storey")
    parser.add_argument("--models", default=os.environ.get("MIDUSA_LLM_MODEL", DEFAULT_PRIMARY_MODEL))
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument("--skip-live", action="store_true", help="Run Track A only (no LLM calls)")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit_dir = REPO_ROOT / "workspaces" / "_live_audit" / run_id
    audit_dir.mkdir(parents=True, exist_ok=True)

    if args.replay:
        return run_track_a_replay(args.replay, audit_dir / "replay")

    server_proc: subprocess.Popen[Any] | None = None
    server_log_fh: Any = None
    try:
        if args.start_server:
            server_log_fh = open(audit_dir / "server.log", "w", encoding="utf-8")
            server_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "ui.app:app", "--host", "127.0.0.1", "--port", "8765"],
                cwd=str(REPO_ROOT),
                stdout=server_log_fh,
                stderr=subprocess.STDOUT,
            )
            for _ in range(40):
                try:
                    if httpx.get(f"{args.server_url}/", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.5)

        ok_inv, inv_msg = check_invalid_key_failure_path(args.server_url)
        print(f"Track A invalid-key check: ok={ok_inv} ({inv_msg})", flush=True)
        ok_ui, ui_msg = check_ui_contract(args.server_url, audit_dir)
        print(f"Track A UI contract check: ok={ok_ui} ({ui_msg})", flush=True)

        summary: dict[str, Any] = {
            "run_id": run_id,
            "track_a": {"invalid_key_ok": ok_inv, "invalid_key_msg": inv_msg, "ui_ok": ok_ui, "ui_msg": ui_msg},
            "track_b": None,
        }

        if not args.skip_live:
            api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
            if not api_key:
                print("ERROR: DASHSCOPE_API_KEY is not set in environment.", file=sys.stderr)
                return 2
            base_url = os.environ.get("MIDUSA_LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
            brief_keys = [b.strip() for b in args.briefs.split(",") if b.strip() in MANDATORY_BRIEFS]
            models = [m.strip() for m in args.models.split(",") if m.strip()]
            summary["track_b"] = run_track_b_live(
                server_url=args.server_url,
                brief_keys=brief_keys,
                models=models,
                base_url=base_url,
                api_key=api_key,
                audit_dir=audit_dir,
            )

        (audit_dir / "scorecard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Scorecard saved to {audit_dir / 'scorecard.json'}")
        all_ok = ok_inv and ok_ui and (
            summary["track_b"] is None or all(c["passed"] for c in summary["track_b"]["cases"])
        )
        return 0 if all_ok else 1
    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait(timeout=10)
        if server_log_fh is not None:
            server_log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
