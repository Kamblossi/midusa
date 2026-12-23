"""Reusable Playwright Chromium + WebGL Browser E2E Suite for Midusa CAD Workbench.

Runs Flows A, B, C, and D against the live FastAPI server (default http://127.0.0.1:8765):
  - Flow A: Initial Workbench & Responsive Layout (1440x900 & 1280x720)
  - Flow B: Load & Inspect All Saved Live Workspaces + Pop-Out CAD Studio (BroadcastChannel + WebGL)
  - Flow C: Full Live-LLM Click-Through Inside the Browser (sliding_gate + apartment_5storey)
  - Flow D: Intentional Failure-Path (HTTP 422 diagnostic, fallback_used=false)

Screenshots and JSON reports are written to `workspaces/_live_audit/browser_tests/<run_id>/`.
Credentials are read strictly from environment variables (`DASHSCOPE_API_KEY`, `MIDUSA_LLM_BASE_URL`,
`MIDUSA_LLM_MODEL`) and never logged, printed, or captured in reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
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
import numpy as np
from PIL import Image
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SERVER_URL = "http://127.0.0.1:8765"
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"

CHROMIUM_WEBGL_ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
]

SAVED_RUN_SPECS: list[tuple[str, str, str, str]] = [
    ("20261219T182406Z", "deepseek-v4.1-flash", "sliding_gate", "flash_sliding_gate"),
    ("20261219T183434Z", "deepseek-v4-pro-0813", "sliding_gate", "pro_sliding_gate"),
    ("20261219T182406Z", "deepseek-v4.1-flash", "container_house", "flash_container_house"),
    ("20261219T182406Z", "deepseek-v4.1-flash", "apartment_5storey", "flash_apartment_5storey"),
    ("20261219T182406Z", "deepseek-v4.1-flash", "nyaburu_bridge", "flash_nyaburu_bridge"),
]

LIVE_BROWSER_BRIEFS: dict[str, str] = {
    "sliding_gate": (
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
    "apartment_5storey": (
        "Design a 5-storey two-bedroom RC apartment building with shear core: multi-bay 3x2 grid "
        "(5500 mm X bays, 5000 mm Y bays -> 16500x10000 mm plan), 5 storeys x 3000 mm (z=0..15000 mm "
        "roof level); C30/37 concrete (fck=30 MPa), B500B rebar (fyk=500 MPa), RC beam-and-slab "
        "system with ShellMITC4 slabs every storey + RC shear core walls + stairwell opening cutout "
        "in typical floor slabs; pile_group foundation (C30/37, q_allow=150 kPa); residential "
        "Qk=2.0 kPa, finishes dead load, DCM seismic lateral forces (EN 1998-1), wind vb=22 m/s, "
        "fire/durability R60 / XC1, full BS 8666:2020 BBS."
    ),
}

STALE_LEGACY_STRINGS = [
    "Promote SI Params -> Workbench",
    "Build & Self-Repair",
    "recipe: rc_column",
    "recipe: water_tank_tower",
    "Steel Steel (fyk)",
    "4+ storeys mm",
]


def _redact(text: str, secret: str = "") -> str:
    out = str(text or "")
    if secret and len(secret) > 6:
        out = out.replace(secret, "<REDACTED_KEY>")
    out = re.sub(r"sk-[A-Za-z0-9._\-]{10,}", "<REDACTED_KEY>", out)
    return out


class PageObserver:
    def __init__(self, *, allow_422: bool = False) -> None:
        self.page_errors: list[str] = []
        self.console_errors: list[str] = []
        self.console_warnings: list[str] = []
        self.http_failures: list[str] = []
        self.allow_422 = allow_422

    def attach(self, page: Any) -> None:
        page.on("pageerror", lambda err: self.page_errors.append(str(err)))
        page.on("console", self._on_console)
        page.on("response", self._on_response)

    def _on_console(self, msg: Any) -> None:
        mtype = msg.type
        txt = msg.text
        if mtype == "error":
            if self.allow_422 and ("422" in txt or "Unprocessable" in txt):
                return
            self.console_errors.append(txt)
        elif mtype == "warning":
            self.console_warnings.append(txt)

    def _on_response(self, resp: Any) -> None:
        st = resp.status
        url = resp.url
        if st >= 400:
            if self.allow_422 and st == 422 and "/api/design/synthesize-and-run" in url:
                return
            self.http_failures.append(f"HTTP {st} {url}")

    def errors(self) -> list[str]:
        errs: list[str] = []
        if self.page_errors:
            errs.append(f"pageerror: {self.page_errors[:4]}")
        if self.console_errors:
            errs.append(f"console.error: {self.console_errors[:4]}")
        if self.http_failures:
            errs.append(f"http_failures: {self.http_failures[:4]}")
        return errs


def _check_dom_sanity(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const doc = document.documentElement;
            const bodyText = document.body ? document.body.innerText : "";
            const overflowX = doc.scrollWidth > doc.clientWidth;
            const clippedHeaders = [];
            document.querySelectorAll(".pane-header, .topbar").forEach((el) => {
                const r = el.getBoundingClientRect();
                if (r.width > 0 && el.scrollWidth > el.clientWidth + 4) {
                    clippedHeaders.push({ text: el.innerText.slice(0, 40), sw: el.scrollWidth, cw: el.clientWidth });
                }
            });
            const unitValPills = Array.from(document.querySelectorAll(".unit-pill")).filter((el) => el.textContent.trim() === "val").length;
            return {
                scrollWidth: doc.scrollWidth,
                clientWidth: doc.clientWidth,
                overflowX,
                clippedHeaders,
                unitValPills,
                bodyTextLen: bodyText.length,
                hasLatexDollar: /\\$[^0-9\\s][^$]*\\$/.test(bodyText),
            };
        }"""
    )


def _check_canvas_pixels(canvas_locator: Any) -> dict[str, Any]:
    box = canvas_locator.bounding_box()
    if not box or box["width"] < 200 or box["height"] < 200:
        return {"ok": False, "reason": f"Collapsed canvas bbox: {box}", "box": box}
    png_bytes = canvas_locator.screenshot()
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    std_rgb = float(np.std(arr))
    bg = arr[0, 0]
    diff = np.abs(arr - bg).max(axis=2)
    non_bg_frac = float(np.mean(diff > 10.0))
    ok = std_rgb > 2.0 and non_bg_frac > 0.004
    return {
        "ok": ok,
        "width": round(box["width"], 1),
        "height": round(box["height"], 1),
        "std_rgb": round(std_rgb, 2),
        "non_bg_frac": round(non_bg_frac, 4),
    }


def _check_webgl_support(browser: Any) -> dict[str, Any]:
    page = browser.new_page(viewport={"width": 640, "height": 480})
    try:
        page.set_content("<canvas id='c' width='300' height='200'></canvas>")
        info = page.evaluate(
            """() => {
                const c = document.getElementById('c');
                const gl = c.getContext('webgl2') || c.getContext('webgl');
                if (!gl) return { supported: false };
                const dbg = gl.getExtension('WEBGL_debug_renderer_info');
                return {
                    supported: true,
                    version: gl.getParameter(gl.VERSION),
                    renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
                };
            }"""
        )
        return info
    finally:
        page.close()


def _exercise_studio_popup(
    main_page: Any,
    pop_btn_selector: str,
    expected_ws_id: str,
    out_png: Path,
    *,
    allow_422: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    obs = PageObserver(allow_422=allow_422)
    errs: list[str] = []
    with main_page.expect_popup(timeout=20000) as pop_info:
        main_page.locator(pop_btn_selector).click()
    studio = pop_info.value
    obs.attach(studio)
    try:
        studio.set_viewport_size({"width": 1440, "height": 900})
        studio.wait_for_load_state("networkidle", timeout=20000)
        studio.wait_for_function(
            """(wsId) => {
                const hud = document.getElementById('selection-hud')?.textContent || '';
                const ws = document.getElementById('studio-ws')?.textContent || '';
                return hud.includes('Loaded ') && ws.includes(wsId);
            }""",
            arg=expected_ws_id,
            timeout=25000,
        )
        studio.wait_for_timeout(500)

        header_info = studio.evaluate(
            """() => ({
                recipePill: document.getElementById('studio-recipe')?.textContent || '',
                ifcBadge: document.getElementById('studio-ifc-badge')?.textContent || '',
                wsPill: document.getElementById('studio-ws')?.textContent || '',
                hud: document.getElementById('selection-hud')?.textContent || '',
            })"""
        )
        if not header_info["recipePill"].startswith("graph: "):
            errs.append(f"Unexpected studio-recipe pill: {header_info['recipePill']!r}")
        if "recipe:" in header_info["recipePill"].lower():
            errs.append(f"Legacy recipe pill leaked: {header_info['recipePill']!r}")
        if "IFC4X3" not in header_info["ifcBadge"]:
            errs.append(f"Studio header missing IFC4X3 badge: {header_info['ifcBadge']!r}")

        canvas = studio.locator("#three-container canvas")
        px = _check_canvas_pixels(canvas)
        if not px["ok"]:
            errs.append(f"Studio WebGL canvas check failed: {px}")

        # Exercise orbit drag, wheel zoom, camera presets, and split/3d/2d modes
        box = canvas.bounding_box()
        if box:
            cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
            studio.mouse.move(cx, cy)
            studio.mouse.down()
            studio.mouse.move(cx + 90, cy - 45, steps=6)
            studio.mouse.up()
            studio.mouse.wheel(0, -180)
        for cam in ("top", "front", "section", "iso"):
            studio.locator(f'[data-cam="{cam}"]').click()
            studio.wait_for_timeout(120)
        for mode in ("3d", "2d", "split"):
            studio.locator(f'[data-mode="{mode}"]').click()
            studio.wait_for_timeout(150)

        studio.screenshot(path=str(out_png), full_page=False)
        errs.extend(obs.errors())
        return len(errs) == 0, errs, {
            "header": header_info,
            "canvas": px,
            "warnings": obs.console_warnings[:5],
        }
    finally:
        studio.close()


def run_flow_a(browser: Any, server_url: str, out_dir: Path) -> dict[str, Any]:
    obs = PageObserver()
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    obs.attach(page)
    errs: list[str] = []
    shots: list[str] = []
    try:
        page.goto(f"{server_url}/", wait_until="networkidle", timeout=30000)
        if not page.locator("#btn-inquire-eurocode").is_visible():
            errs.append("Ask Midusa button not visible")
        if not page.locator("#btn-popout-cad").is_visible():
            errs.append("Pop-Out CAD Studio button not visible")
        if page.locator("#llm-api-key").get_attribute("type") != "password":
            errs.append("API key input is not masked type='password'")

        body_html = page.content()
        for stale in STALE_LEGACY_STRINGS:
            if stale in body_html:
                errs.append(f"Stale legacy string present in DOM: {stale!r}")

        dom1440 = _check_dom_sanity(page)
        if dom1440["overflowX"]:
            errs.append(f"Horizontal overflow at 1440x900: {dom1440['scrollWidth']} > {dom1440['clientWidth']}")
        if dom1440["unitValPills"] > 0:
            errs.append(f"Found {dom1440['unitValPills']} 'val' unit pills")
        p1 = out_dir / "01_workbench_initial.png"
        page.screenshot(path=str(p1), full_page=False)
        shots.append(str(p1))

        page.set_viewport_size({"width": 1280, "height": 720})
        page.wait_for_timeout(200)
        dom1280 = _check_dom_sanity(page)
        if dom1280["overflowX"]:
            errs.append(f"Horizontal overflow at 1280x720: {dom1280['scrollWidth']} > {dom1280['clientWidth']}")
        p2 = out_dir / "01b_workbench_1280x720.png"
        page.screenshot(path=str(p2), full_page=False)
        shots.append(str(p2))

        errs.extend(obs.errors())
        return {
            "flow": "A_initial_layout",
            "passed": len(errs) == 0,
            "errors": errs,
            "dom_1440": dom1440,
            "dom_1280": dom1280,
            "warnings": obs.console_warnings[:5],
            "screenshots": shots,
        }
    finally:
        context.close()


def run_flow_b(browser: Any, server_url: str, out_dir: Path) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for run_id, model, slug, tag in SAVED_RUN_SPECS:
        resp_path = REPO_ROOT / "workspaces" / "_live_audit" / run_id / model / slug / "synthesize_response.json"
        if not resp_path.is_file():
            cases.append({"tag": tag, "passed": False, "errors": [f"Missing saved response: {resp_path}"]})
            continue
        saved = json.loads(resp_path.read_text(encoding="utf-8"))
        ws_id = saved["workspace_id"]

        obs = PageObserver()
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        obs.attach(page)
        errs: list[str] = []
        shots: list[str] = []
        studio_info: dict[str, Any] = {}
        try:
            page.goto(f"{server_url}/?workspace={ws_id}", wait_until="networkidle", timeout=30000)
            page.wait_for_function(
                """() => {
                    const prov = document.getElementById('provenance-fidelity-card');
                    const calc = document.getElementById('calc-body');
                    const pdf = document.getElementById('dl-report-pdf');
                    return prov && prov.style.display !== 'none'
                        && calc && calc.style.display !== 'none'
                        && pdf && pdf.style.display !== 'none';
                }""",
                timeout=20000,
            )
            page.wait_for_timeout(300)

            dom = _check_dom_sanity(page)
            if dom["overflowX"]:
                errs.append(f"Horizontal overflow at 1440x900: {dom['scrollWidth']} > {dom['clientWidth']}")
            if dom["hasLatexDollar"]:
                errs.append("Raw '$...$' LaTeX string detected in visible page text")

            rp_check = page.evaluate(
                """() => {
                    const fidRows = Array.from(document.querySelectorAll('#fidelity-tbody tr')).map((tr) => tr.innerText);
                    const calcRows = document.querySelectorAll('#calc-steps-tbody tr').length;
                    const provPills = Array.from(document.querySelectorAll('#provenance-pills .pill')).map((p) => p.textContent);
                    const applied = document.querySelectorAll('#applied-responses-list > div').length;
                    const tkConc = document.getElementById('tk-conc')?.textContent || '';
                    const tkSteel = document.getElementById('tk-steel')?.textContent || '';
                    const pdfHref = document.getElementById('dl-report-pdf')?.getAttribute('href') || '';
                    const dxfHref = document.getElementById('dl-dxf-right')?.getAttribute('href') || '';
                    const ifcHref = document.getElementById('dl-model-ifc')?.getAttribute('href') || '';
                    return { fidRows, calcRows, provPills, applied, tkConc, tkSteel, pdfHref, dxfHref, ifcHref };
                }"""
            )
            if rp_check["calcRows"] == 0:
                errs.append("Eurocode check table has 0 rows")
            if not any("graph_source:" in p for p in rp_check["provPills"]):
                errs.append(f"Missing graph_source provenance pill: {rp_check['provPills']}")
            if not any("Surface Roles" in r for r in rp_check["fidRows"]):
                errs.append("Fidelity table missing Surface Roles row")
            if not any("Actions / Loads" in r for r in rp_check["fidRows"]):
                errs.append("Fidelity table missing Actions / Loads row")
            if "4+ storeys mm" in page.inner_text("body"):
                errs.append("Leaked '4+ storeys mm' in UI text")

            for label, href in (("pdf", rp_check["pdfHref"]), ("dxf", rp_check["dxfHref"]), ("ifc", rp_check["ifcHref"])):
                if not href or href == "#":
                    errs.append(f"Missing {label} download link")
                else:
                    r_dl = httpx.get(f"{server_url}{href}", timeout=15.0)
                    if r_dl.status_code != 200 or len(r_dl.content) < 200:
                        errs.append(f"Download {label} failed: HTTP {r_dl.status_code} size={len(r_dl.content)}")

            main_png = out_dir / f"ws_{tag}_main.png"
            page.screenshot(path=str(main_png), full_page=False)
            shots.append(str(main_png))

            studio_png = out_dir / f"ws_{tag}_studio.png"
            ok_st, st_errs, studio_info = _exercise_studio_popup(page, "#btn-popout-cad-right", ws_id, studio_png)
            shots.append(str(studio_png))
            if not ok_st:
                errs.extend(st_errs)

            errs.extend(obs.errors())
            cases.append({
                "tag": tag,
                "workspace_id": ws_id,
                "model": model,
                "passed": len(errs) == 0,
                "errors": errs,
                "dom": dom,
                "right_pane": {
                    "calcRows": rp_check["calcRows"],
                    "applied": rp_check["applied"],
                    "provPills": rp_check["provPills"],
                },
                "studio": studio_info,
                "screenshots": shots,
            })
        finally:
            context.close()

    return {
        "flow": "B_saved_workspaces",
        "passed": all(c["passed"] for c in cases),
        "cases": cases,
    }


def _configure_byok_in_ui(page: Any, *, api_key: str, base_url: str, model: str, verify_conn: bool = True) -> None:
    page.locator("#btn-toggle-byok").click()
    page.locator("#llm-provider").select_option("qwen")
    page.locator("#llm-model").fill(model)
    page.locator("#llm-api-key").fill(api_key)
    page.locator("#llm-base-url").fill(base_url)
    if verify_conn:
        page.locator("#btn-save-llm").click()
        page.wait_for_function(
            """() => {
                const txt = (document.getElementById('byok-status-line')?.textContent || '').toLowerCase();
                return txt.includes('confirmed') || txt.includes('ready') || txt.includes('failed') || txt.includes('error');
            }""",
            timeout=30000,
        )
    page.locator("#btn-close-byok").click()


def run_flow_c(
    browser: Any,
    server_url: str,
    out_dir: Path,
    *,
    api_key: str,
    base_url: str,
    model: str,
    briefs: list[str],
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for slug in briefs:
        brief = LIVE_BROWSER_BRIEFS[slug]
        obs = PageObserver()
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = context.new_page()
        obs.attach(page)
        errs: list[str] = []
        shots: list[str] = []
        dl_checks: dict[str, Any] = {}
        try:
            page.goto(f"{server_url}/", wait_until="networkidle", timeout=30000)
            if page.locator("#llm-api-key").get_attribute("type") != "password":
                errs.append("BYOK key input not masked")
            _configure_byok_in_ui(page, api_key=api_key, base_url=base_url, model=model, verify_conn=True)

            # 1. Enter brief and click Ask Midusa
            page.locator("#ir-brief").fill(brief)
            page.locator("#btn-inquire-eurocode").click()
            page.wait_for_function(
                """() => {
                    const body = document.getElementById('inquiry-body');
                    const qCount = document.querySelectorAll('#inquiry-questions .inquiry-q').length;
                    const inqBtn = document.getElementById('btn-inquire-eurocode');
                    return body && body.style.display !== 'none' && qCount >= 6 && inqBtn && !inqBtn.disabled;
                }""",
                timeout=180000,
            )

            q_ids_before = page.evaluate(
                "() => Array.from(document.querySelectorAll('[data-inquiry-q]')).map((el) => el.dataset.inquiryQ)"
            )
            if len(q_ids_before) < 6:
                errs.append(f"Expected >= 6 inquiry questions, got {len(q_ids_before)}")

            # Verify units only on numeric inputs & citations rendered
            unit_leaks = page.evaluate(
                """() => {
                    const bad = [];
                    document.querySelectorAll('#inquiry-questions .inquiry-q').forEach((card) => {
                        const inp = card.querySelector('[data-inquiry-q]');
                        const pill = card.querySelector('.unit-pill')?.textContent?.trim() || '';
                        if (inp && inp.type !== 'number' && pill === 'mm') bad.push(inp.dataset.inquiryQ);
                    });
                    return bad;
                }"""
            )
            if unit_leaks:
                errs.append(f"Unit 'mm' on non-numeric questions: {unit_leaks}")
            if page.locator("#inquiry-citations .citation-item").count() == 0:
                errs.append("No Eurocode citations rendered in inquiry card")

            # Edit 1 numeric input and click 1 choice chip (without mutating critical contract values incompatibly)
            num_inputs = page.locator('#inquiry-questions input[type="number"][data-inquiry-q]')
            if num_inputs.count() > 0:
                first_num = num_inputs.first
                old_v = first_num.input_value()
                try:
                    new_v = str(int(float(old_v or "150")))
                except Exception:
                    new_v = "150"
                first_num.fill(new_v)
            chip_btns = page.locator('#inquiry-questions .inquiry-q .chip-btn')
            if chip_btns.count() > 0:
                chip_btns.first.click()

            # Click Update Design Basis and verify locked questions & deduplicated SI params
            page.locator("#btn-reinquire").click()
            page.wait_for_function(
                "() => { const b = document.getElementById('btn-reinquire'); return b && !b.disabled; }",
                timeout=180000,
            )
            q_ids_after = page.evaluate(
                "() => Array.from(document.querySelectorAll('[data-inquiry-q]')).map((el) => el.dataset.inquiryQ)"
            )
            if q_ids_after != q_ids_before:
                errs.append(f"Question list changed across Update Design Basis: {q_ids_before} -> {q_ids_after}")

            inq_png = out_dir / f"live_{slug}_inquiry_and_basis.png"
            page.screenshot(path=str(inq_png), full_page=False)
            shots.append(str(inq_png))

            # 2. Click Generate Design, Calculations & CAD
            page.locator("#btn-synth-and-run").click()
            page.wait_for_timeout(1500)
            prog_txt = page.locator("#btn-synth-and-run").inner_text()
            if "Synthesizing" not in prog_txt:
                errs.append(f"Missing live synthesis progress indicator on button: {prog_txt!r}")

            page.wait_for_function(
                """() => {
                    const btn = document.getElementById('btn-synth-and-run');
                    return btn && !btn.disabled;
                }""",
                timeout=360000,
            )

            err_visible = page.locator("#synth-error-card").is_visible()
            if err_visible:
                diag_txt = page.locator("#synth-error-summary").inner_text()
                crit_txt = page.locator("#synth-error-critics").inner_text()
                errs.append(f"Live synthesis returned 422 diagnostic: {diag_txt} | {crit_txt}")
                main_png = out_dir / f"live_{slug}_main.png"
                page.screenshot(path=str(main_png), full_page=False)
                shots.append(str(main_png))
                cases.append({"brief": slug, "passed": False, "errors": errs, "screenshots": shots})
                continue

            page.wait_for_function(
                """() => {
                    const calc = document.getElementById('calc-body');
                    const prov = document.getElementById('provenance-fidelity-card');
                    return calc && calc.style.display !== 'none' && prov && prov.style.display !== 'none';
                }""",
                timeout=20000,
            )

            fid_pill = page.locator("#fidelity-status-pill").inner_text().strip()
            if fid_pill != "PASS":
                errs.append(f"Fidelity status pill expected PASS, got {fid_pill!r}")

            ws_pill = page.locator("#studio-ws").inner_text()
            ws_id = ws_pill.replace("workspace:", "").strip()

            main_png = out_dir / f"live_{slug}_main.png"
            page.screenshot(path=str(main_png), full_page=False)
            shots.append(str(main_png))

            # 3. Pop-Out CAD Studio via real button + BroadcastChannel sync
            studio_png = out_dir / f"live_{slug}_studio.png"
            ok_st, st_errs, studio_info = _exercise_studio_popup(page, "#btn-popout-cad-right", ws_id, studio_png)
            shots.append(str(studio_png))
            if not ok_st:
                errs.extend(st_errs)

            # 4. Real Playwright browser downloads (.pdf, .dxf, .ifc)
            dl_dir = out_dir / f"downloads_{slug}"
            dl_dir.mkdir(parents=True, exist_ok=True)
            for key, sel, ext in (
                ("pdf", "#dl-report-pdf", ".pdf"),
                ("dxf", "#dl-dxf-right", ".dxf"),
                ("ifc", "#dl-model-ifc", ".ifc"),
            ):
                with page.expect_download(timeout=20000) as dl_info:
                    page.locator(sel).click()
                dl = dl_info.value
                dest = dl_dir / (dl.suggested_filename or f"artifact{ext}")
                dl.save_as(str(dest))
                size = dest.stat().st_size
                if size < 200:
                    errs.append(f"Downloaded {key} too small ({size} bytes)")
                if key == "pdf":
                    pages = len(PdfReader(str(dest)).pages)
                    dl_checks["pdf_pages"] = pages
                    if pages < 2:
                        errs.append(f"Downloaded PDF has only {pages} pages")
                elif key == "dxf":
                    ents = len(ezdxf.readfile(str(dest)).modelspace())
                    dl_checks["dxf_entities"] = ents
                    if ents <= 0:
                        errs.append("Downloaded DXF has 0 entities")
                elif key == "ifc":
                    m = ifcopenshell.open(str(dest))
                    prods = len(m.by_type("IfcProduct"))
                    dl_checks["ifc_products"] = prods
                    if prods < 4:
                        errs.append(f"Downloaded IFC has only {prods} products")

            errs.extend(obs.errors())
            cases.append({
                "brief": slug,
                "workspace_id": ws_id,
                "passed": len(errs) == 0,
                "errors": errs,
                "fidelity_pill": fid_pill,
                "downloads": dl_checks,
                "studio": studio_info,
                "screenshots": shots,
            })
        finally:
            context.close()

    return {
        "flow": "C_live_browser_e2e",
        "passed": all(c["passed"] for c in cases),
        "cases": cases,
    }


def run_flow_d(browser: Any, server_url: str, out_dir: Path, *, base_url: str, model: str) -> dict[str, Any]:
    obs = PageObserver(allow_422=True)
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    obs.attach(page)
    errs: list[str] = []
    try:
        page.goto(f"{server_url}/", wait_until="networkidle", timeout=30000)
        _configure_byok_in_ui(page, api_key="sk-invalid-browser-audit-key", base_url=base_url, model=model, verify_conn=False)
        page.locator("#ir-brief").fill("4000 mm steel sliding gate")
        page.locator("#btn-inquire-eurocode").click()
        page.wait_for_function(
            """() => {
                const body = document.getElementById('inquiry-body');
                const btn = document.getElementById('btn-synth-and-run');
                return body && body.style.display !== 'none' && btn && !document.getElementById('btn-inquire-eurocode').disabled;
            }""",
            timeout=60000,
        )
        page.locator("#btn-synth-and-run").click()

        page.wait_for_function(
            """() => {
                const card = document.getElementById('synth-error-card');
                const btn = document.getElementById('btn-synth-and-run');
                return card && card.style.display !== 'none' && btn && !btn.disabled;
            }""",
            timeout=60000,
        )
        pill = page.locator("#synth-error-stage-pill").inner_text()
        summary = page.locator("#synth-error-summary").inner_text()
        retry_vis = page.locator("#btn-retry-assembly").is_visible()
        prog_hidden = not page.locator("#inquiry-progress-banner").is_visible()
        if "422" not in pill or "fallback_used=false" not in pill:
            errs.append(f"Expected HTTP 422 and fallback_used=false in pill, got {pill!r}")
        if not retry_vis:
            errs.append("Retry Assembly button not visible")
        if not prog_hidden:
            errs.append("Progress spinner/banner still visible after 422 error")
        if page.locator("#calc-body").is_visible():
            errs.append("Wrong-domain calc body rendered on failed synthesis")

        shot = out_dir / "04_error_state_422.png"
        page.screenshot(path=str(shot), full_page=False)
        errs.extend(obs.errors())
        return {
            "flow": "D_intentional_422_error",
            "passed": len(errs) == 0,
            "errors": errs,
            "stage_pill": pill,
            "summary": _redact(summary),
            "warnings": obs.console_warnings[:5],
            "screenshots": [str(shot)],
        }
    finally:
        context.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Midusa Playwright Browser E2E Audit")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--start-server", action="store_true")
    parser.add_argument("--flows", default="A,B,C,D", help="Comma-separated flows to run: A,B,C,D")
    parser.add_argument("--live-briefs", default="sliding_gate,apartment_5storey")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = REPO_ROOT / "workspaces" / "_live_audit" / "browser_tests" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    flows = {f.strip().upper() for f in args.flows.split(",") if f.strip()}

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    base_url = os.environ.get("MIDUSA_LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = os.environ.get("MIDUSA_LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if "C" in flows and not api_key:
        print("ERROR: DASHSCOPE_API_KEY must be exported to run live browser Flow C.", file=sys.stderr)
        return 2

    server_proc: subprocess.Popen[Any] | None = None
    server_log_fh: Any = None
    try:
        if args.start_server:
            server_log_fh = open(out_dir / "server.log", "w", encoding="utf-8")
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

        from playwright.sync_api import sync_playwright

        report: dict[str, Any] = {"run_id": run_id, "out_dir": str(out_dir), "flows": {}}
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=CHROMIUM_WEBGL_ARGS)
            try:
                webgl_info = _check_webgl_support(browser)
                report["webgl"] = webgl_info
                print(f"WebGL Check: {webgl_info}", flush=True)
                if not webgl_info.get("supported"):
                    raise RuntimeError("Headless Chromium WebGL context unavailable")

                if "A" in flows:
                    res_a = run_flow_a(browser, args.server_url, out_dir)
                    report["flows"]["A"] = res_a
                    print(f"[Flow A] passed={res_a['passed']} errs={res_a['errors']}", flush=True)

                if "B" in flows:
                    res_b = run_flow_b(browser, args.server_url, out_dir)
                    report["flows"]["B"] = res_b
                    for c in res_b["cases"]:
                        print(f"[Flow B | {c['tag']}] passed={c['passed']} errs={c['errors']}", flush=True)

                if "C" in flows:
                    live_list = [b.strip() for b in args.live_briefs.split(",") if b.strip() in LIVE_BROWSER_BRIEFS]
                    res_c = run_flow_c(browser, args.server_url, out_dir, api_key=api_key, base_url=base_url, model=model, briefs=live_list)
                    report["flows"]["C"] = res_c
                    for c in res_c["cases"]:
                        print(f"[Flow C | {c['brief']}] passed={c['passed']} errs={c['errors']}", flush=True)

                if "D" in flows:
                    res_d = run_flow_d(browser, args.server_url, out_dir, base_url=base_url, model=model)
                    report["flows"]["D"] = res_d
                    print(f"[Flow D] passed={res_d['passed']} errs={res_d['errors']}", flush=True)
            finally:
                browser.close()

        report_json = _redact(json.dumps(report, indent=2), api_key)
        (out_dir / "browser_scorecard.json").write_text(report_json, encoding="utf-8")
        print(f"Browser Scorecard saved to {out_dir / 'browser_scorecard.json'}", flush=True)
        all_ok = all(v.get("passed", False) for v in report["flows"].values())
        return 0 if all_ok else 1
    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait(timeout=10)
        if server_log_fh is not None:
            server_log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
