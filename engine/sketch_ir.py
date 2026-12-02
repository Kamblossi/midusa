"""Two-stage SI metric Rough Sketch-to-IR parser and compiler."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

RECIPES_DIR = Path(__file__).resolve().parent.parent / "recipes"

TEMPLATE_REQUIRED_PARAMS: dict[str, list[str]] = {
    "rc_pad_footing": [
        "pad_width_mm",
        "pad_length_mm",
        "pad_depth_mm",
        "col_width_mm",
        "col_length_mm",
        "pad_cover_mm",
        "mat_bar_dia_mm",
        "mat_spacing_mm",
    ],
    "rc_beam": [
        "clear_span_mm",
        "width_mm",
        "depth_mm",
        "cover_mm",
        "bot_bar_count",
        "bot_bar_dia_mm",
        "link_dia_mm",
        "link_mid_spacing_mm",
    ],
    "rc_column": [
        "width_mm",
        "depth_mm",
        "clear_height_mm",
        "cover_mm",
        "vert_bar_count",
        "vert_bar_dia_mm",
        "tie_dia_mm",
        "tie_mid_spacing_mm",
    ],
    "rc_slab": [
        "length_x_mm",
        "length_y_mm",
        "thickness_mm",
        "cover_bot_mm",
        "b1_dia_mm",
        "b1_spacing_mm",
        "b2_dia_mm",
        "b2_spacing_mm",
    ],
    "retaining_wall": [
        "stem_height_mm",
        "stem_base_thick_mm",
        "toe_width_mm",
        "heel_width_mm",
        "base_thick_mm",
        "s1_dia_mm",
        "s1_spacing_mm",
    ],
    "layout_roof_spec": [
        "x_bays_mm",
        "y_bays_mm",
        "story_height_mm",
        "pitch_deg",
        "clear_span_mm",
    ],
    "rc_strip_footing": [
        "run_length_mm",
        "footing_width_mm",
        "footing_depth_mm",
        "wall_thick_mm",
        "cover_mm",
        "trans_bar_dia_mm",
        "trans_bar_spacing_mm",
    ],
    "rc_combined_footing": [
        "pad_width_mm",
        "pad_length_mm",
        "pad_depth_mm",
        "col1_x_mm",
        "col2_x_mm",
        "cover_mm",
        "bot_bar_dia_mm",
        "bot_spacing_mm",
    ],
    "rc_staircase": [
        "going_mm",
        "riser_mm",
        "num_risers",
        "flight_width_mm",
        "waist_thick_mm",
        "landing_length_mm",
        "cover_mm",
        "main_bar_dia_mm",
        "main_spacing_mm",
    ],
    "steel_base_plate": [
        "plate_width_mm",
        "plate_length_mm",
        "plate_thick_mm",
        "col_depth_mm",
        "col_width_mm",
        "bolt_dia_mm",
        "axial_kn",
    ],
}


class SketchIR(BaseModel):
    """Structured SI metric Intermediate Representation extracted from rough sketch briefs."""

    target_template: str | None = None
    explicit_dimensions_mm: dict[str, float] = Field(default_factory=dict)
    explicit_params: dict[str, Any] = Field(default_factory=dict)
    inferred_constraints: list[dict[str, Any]] = Field(default_factory=list)
    missing_params: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    needs_confirmation: bool = False
    confirmation_questions: list[str] = Field(default_factory=list)
    source_image: dict[str, Any] | None = None


def _to_mm(value: float, unit: str) -> float:
    u = unit.lower().strip()
    if u == "m":
        return round(value * 1000.0, 3)
    return round(value, 3)


def _detect_template(text: str, template_hint: str | None) -> tuple[str | None, list[dict[str, Any]]]:
    inferred: list[dict[str, Any]] = []
    if template_hint and template_hint in TEMPLATE_REQUIRED_PARAMS:
        inferred.append({"constraint": f"template={template_hint}", "reason": "explicit template_hint", "confidence": 1.0})
        return template_hint, inferred

    low = text.lower()
    keyword_map = [
        ("retaining_wall", ["retaining wall", "cantilever wall", "shear key", "backfill", "heel", "toe"]),
        ("rc_strip_footing", ["strip footing", "strip foundation", "wall footing"]),
        ("rc_combined_footing", ["combined footing", "combined pad", "two-column footing"]),
        ("rc_staircase", ["staircase", "stair flight", "stairs", "waist slab", "riser", "going"]),
        ("steel_base_plate", ["base plate", "baseplate", "anchor bolt", "pedestal", "steel column"]),
        ("layout_roof_spec", ["layout_roof_spec", "roof framing", "gable roof", "building layout", "roof", "truss", "purlin", "gable", "bays", "pitch"]),
        ("rc_pad_footing", ["pad footing", "isolated footing", "stepped footing", "footing", "blinding", "starter dowel", "soil bearing"]),
        ("rc_beam", ["ring beam", "beam", "lintel", "spandrel", "stirrup", "clear span"]),
        ("rc_column", ["column", "pillar", "crosstie", "confinement"]),
        ("rc_slab", ["floor slab", "rc slab", "slab", "slab thickness", "shrinkage", "top strip", "panel"]),
    ]
    for tmpl, kws in keyword_map:
        for kw in kws:
            if kw in low:
                inferred.append({"constraint": f"template={tmpl}", "reason": f"matched keyword '{kw}'", "confidence": 0.9})
                return tmpl, inferred
    return None, inferred


def _inspect_source_image(image_path: str | Path) -> dict[str, Any]:
    """Verify sketch image exists and extract MIME type + pixel dimensions."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Sketch image not found: {p}")

    mime_type, _ = mimetypes.guess_type(str(p))
    width_px: int | None = None
    height_px: int | None = None
    try:
        from PIL import Image

        with Image.open(p) as im:
            width_px, height_px = im.size
            if not mime_type and im.format:
                mime_type = f"image/{im.format.lower()}"
    except Exception:
        pass

    return {
        "path": str(p),
        "mime_type": mime_type or "application/octet-stream",
        "width_px": width_px,
        "height_px": height_px,
    }


def _normalize_extracted_dim(value: Any) -> float | None:
    """Normalize numeric or '2.4m' / '600mm' extracted values into mm."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict) and "value" in value:
        return _to_mm(float(value["value"]), str(value.get("unit", "mm")))
    if isinstance(value, str):
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(mm|m)?\s*$", value, flags=re.I)
        if m:
            return _to_mm(float(m.group(1)), m.group(2) or "mm")
    return None


def make_env_vision_extractor() -> Callable[..., dict[str, Any]] | None:
    """Create an optional OpenAI-compatible vision extractor from env vars, or None if unconfigured."""
    api_key = (
        os.environ.get("MIDUSA_VISION_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or ""
    ).strip()
    if not api_key:
        return None

    base_url = os.environ.get("MIDUSA_VISION_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.environ.get("MIDUSA_VISION_MODEL", "gpt-4o-mini").strip()

    def _extract(
        *,
        image_path: str | Path | None = None,
        text_or_notes: str = "",
        template_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not image_path:
            return {}
        info = _inspect_source_image(image_path)
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        data_url = f"data:{info['mime_type']};base64,{b64}"
        prompt = (
            "Extract SI metric structural dimensions (in mm, MPa, kN, kPa, deg) from this sketch. "
            "Return JSON with keys: target_template, explicit_dimensions_mm, inferred_constraints, ambiguities. "
            f"Template hint: {template_hint or 'auto'}. Notes: {text_or_notes}"
        )
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "response_format": {"type": "json_object"},
        }
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return parsed if isinstance(parsed, dict) else {}
        except Exception as exc:
            return {"ambiguities": [f"Vision extractor fallback ({exc})"]}

    return _extract


def parse_sketch_brief(
    text_or_notes: str = "",
    template_hint: str | None = None,
    metadata: dict[str, Any] | None = None,
    image_path: str | Path | None = None,
    llm_extractor: Callable[[str, str | None, dict[str, Any] | None], dict[str, Any]] | None = None,
    vision_extractor: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse a rough engineering brief (and optional sketch image) into a validated SI metric SketchIR payload."""
    text = str(text_or_notes or "")
    meta = dict(metadata or {})

    source_image: dict[str, Any] | None = None
    if image_path is not None:
        source_image = _inspect_source_image(image_path)

    explicit_dims: dict[str, float] = {}
    explicit_params: dict[str, Any] = {}
    inferred: list[dict[str, Any]] = []
    ambiguities: list[str] = []

    ext_out: dict[str, Any] | None = None
    if vision_extractor is not None:
        ext_out = vision_extractor(
            image_path=image_path,
            text_or_notes=text,
            template_hint=template_hint,
            metadata=meta,
        )
    elif llm_extractor is not None:
        ext_out = llm_extractor(text, template_hint, meta)

    if isinstance(ext_out, dict):
        template_hint = ext_out.get("target_template") or template_hint
        for k, v in (ext_out.get("explicit_dimensions_mm") or {}).items():
            norm = _normalize_extracted_dim(v)
            if norm is not None:
                explicit_dims[str(k)] = norm
            else:
                ambiguities.append(f"Ambiguous dimension value for '{k}': {v!r}")
        inferred.extend(ext_out.get("inferred_constraints") or [])
        ambiguities.extend(ext_out.get("ambiguities") or [])

    target_template, tmpl_inferred = _detect_template(text, template_hint)
    inferred.extend(tmpl_inferred)

    # Extract member_mark (e.g. PF-10, SF-01, CF-01, ST-01, BP-01, B-04, C-01, S-01, RW-03, LR-01)
    mark_m = re.search(r"\b((?:PF|SF|CF|ST|BP|B|C|S|RW|LR)-\d+)\b", text, flags=re.I)
    if mark_m:
        explicit_params["member_mark"] = mark_m.group(1).upper()

    # Check for non-SI / ambiguous units
    non_si_matches = re.findall(r"\b\d+(?:\.\d+)?\s*(ft|feet|in|inch|inches|psi|ksi|psf|kip|kips)\b", text, flags=re.I)
    if non_si_matches:
        ambiguities.append(
            f"Non-SI unit(s) detected ({', '.join(sorted(set(m.lower() for m in non_si_matches)))}); "
            "Midusa requires strict SI metric (mm, m, MPa, kN, kPa)."
        )

    # For pad footings, extract column stub dimensions first so they don't collide with pad plan dimensions
    scan_text = text
    if target_template == "rc_pad_footing":
        col_pair = re.search(
            r"(?:column|col\.?|stub)\s*(?:of|size|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(mm|m)\b",
            scan_text,
            flags=re.I,
        )
        if not col_pair:
            col_pair = re.search(
                r"(\d+(?:\.\d+)?)\s*(mm|m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(mm|m)\s*(?:column|col\.?|stub)\b",
                scan_text,
                flags=re.I,
            )
        if col_pair:
            cv1, cu1, cv2, cu2 = col_pair.groups()
            explicit_dims.setdefault("col_width_mm", _to_mm(float(cv1), cu1 or cu2))
            explicit_dims.setdefault("col_length_mm", _to_mm(float(cv2), cu2))
            scan_text = scan_text[: col_pair.start()] + " " + scan_text[col_pair.end() :]

    # Extract 3-axis dimensions like 2400x2400x600mm or 2.4m x 2.4m x 0.6m
    triple_re = re.search(
        r"(\d+(?:\.\d+)?)\s*(mm|m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(mm|m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(mm|m)\b",
        scan_text,
        flags=re.I,
    )
    if triple_re:
        v1, u1, v2, u2, v3, u3 = triple_re.groups()
        u_def = u3 or "mm"
        d1 = _to_mm(float(v1), u1 or u_def)
        d2 = _to_mm(float(v2), u2 or u_def)
        d3 = _to_mm(float(v3), u3)
        if target_template in {"rc_pad_footing", "rc_combined_footing"}:
            explicit_dims.setdefault("pad_width_mm", d1)
            explicit_dims.setdefault("pad_length_mm", d2)
            explicit_dims.setdefault("pad_depth_mm", d3)
        elif target_template == "rc_strip_footing":
            explicit_dims.setdefault("footing_width_mm", d1)
            explicit_dims.setdefault("footing_depth_mm", d2)
            explicit_dims.setdefault("run_length_mm", d3)
        elif target_template == "steel_base_plate":
            explicit_dims.setdefault("plate_width_mm", d1)
            explicit_dims.setdefault("plate_length_mm", d2)
            explicit_dims.setdefault("plate_thick_mm", d3)
        elif target_template == "rc_slab":
            explicit_dims.setdefault("length_x_mm", d1)
            explicit_dims.setdefault("length_y_mm", d2)
            explicit_dims.setdefault("thickness_mm", d3)
        else:
            explicit_dims.setdefault("width_mm", d1)
            explicit_dims.setdefault("depth_mm", d2)
            explicit_dims.setdefault("length_mm", d3)

    # Extract 2-axis dimensions like 300x300mm or 250 x 500 mm
    if not triple_re:
        pair_re = re.search(
            r"(\d+(?:\.\d+)?)\s*(mm|m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(mm|m)\b",
            scan_text,
            flags=re.I,
        )
        if pair_re:
            v1, u1, v2, u2 = pair_re.groups()
            d1 = _to_mm(float(v1), u1 or u2)
            d2 = _to_mm(float(v2), u2)
            if target_template in {"rc_pad_footing", "rc_combined_footing"}:
                explicit_dims.setdefault("pad_width_mm", d1)
                explicit_dims.setdefault("pad_length_mm", d2)
            elif target_template == "rc_strip_footing":
                explicit_dims.setdefault("footing_width_mm", d1)
                explicit_dims.setdefault("footing_depth_mm", d2)
            elif target_template == "steel_base_plate":
                explicit_dims.setdefault("plate_width_mm", d1)
                explicit_dims.setdefault("plate_length_mm", d2)
            elif target_template == "rc_slab":
                explicit_dims.setdefault("length_x_mm", d1)
                explicit_dims.setdefault("length_y_mm", d2)
            else:
                explicit_dims.setdefault("width_mm", d1)
                explicit_dims.setdefault("depth_mm", d2)

    # Named scalar dimensions (span, height, depth, width, cover, thickness, blinding)
    named_patterns = [
        (r"(?:clear\s*span|span)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "clear_span_mm"),
        (r"(?:clear\s*height|story\s*height|stem\s*height|height)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "height_mm"),
        (r"(?:cover)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "cover_mm"),
        (r"(\d+(?:\.\d+)?)\s*(mm|m)\s*(?:cover)\b", "cover_mm"),
        (r"(?:width)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "width_mm"),
        (r"(\d+(?:\.\d+)?)\s*(mm|m)\s*wide\b", "width_mm"),
        (r"(?:depth|thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "depth_mm"),
        (r"(\d+(?:\.\d+)?)\s*(mm|m)\s*(?:deep|thick)\b", "depth_mm"),
    ]
    for pat, key in named_patterns:
        m = re.search(pat, scan_text, flags=re.I)
        if m:
            val = _to_mm(float(m.group(1)), m.group(2))
            if key == "height_mm":
                if target_template == "rc_column":
                    explicit_dims.setdefault("clear_height_mm", val)
                elif target_template == "retaining_wall":
                    explicit_dims.setdefault("stem_height_mm", val)
                elif target_template == "layout_roof_spec":
                    explicit_dims.setdefault("story_height_mm", val)
            elif key == "cover_mm":
                if target_template == "rc_pad_footing":
                    explicit_dims.setdefault("pad_cover_mm", val)
                elif target_template == "rc_slab":
                    explicit_dims.setdefault("cover_bot_mm", val)
                else:
                    explicit_dims.setdefault("cover_mm", val)
            elif key == "width_mm":
                if target_template in {"rc_pad_footing", "rc_combined_footing"}:
                    explicit_dims.setdefault("pad_width_mm", val)
                elif target_template == "rc_strip_footing":
                    explicit_dims.setdefault("footing_width_mm", val)
                elif target_template == "rc_staircase":
                    explicit_dims.setdefault("flight_width_mm", val)
                elif target_template == "steel_base_plate":
                    explicit_dims.setdefault("plate_width_mm", val)
                elif target_template == "rc_slab":
                    explicit_dims.setdefault("length_x_mm", val)
                else:
                    explicit_dims.setdefault("width_mm", val)
            elif key == "depth_mm":
                if target_template in {"rc_pad_footing", "rc_combined_footing"}:
                    explicit_dims.setdefault("pad_depth_mm", val)
                elif target_template == "rc_strip_footing":
                    explicit_dims.setdefault("footing_depth_mm", val)
                elif target_template == "rc_staircase":
                    explicit_dims.setdefault("waist_thick_mm", val)
                elif target_template == "steel_base_plate":
                    explicit_dims.setdefault("plate_thick_mm", val)
                elif target_template == "rc_slab":
                    explicit_dims.setdefault("thickness_mm", val)
                elif target_template == "retaining_wall":
                    explicit_dims.setdefault("base_thick_mm", val)
                else:
                    explicit_dims.setdefault("depth_mm", val)
            else:
                explicit_dims.setdefault(key, val)

    # Blinding thickness
    bl_m = re.search(r"(\d+(?:\.\d+)?)\s*(mm|m)\s*blinding\b", text, flags=re.I) or re.search(
        r"blinding\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", text, flags=re.I
    )
    if bl_m and target_template in {"rc_pad_footing", "retaining_wall"}:
        bval = _to_mm(float(bl_m.group(1)), bl_m.group(2))
        if target_template == "rc_pad_footing":
            explicit_dims.setdefault("blinding_thickness_mm", bval)
        else:
            explicit_dims.setdefault("blinding_thick_mm", bval)

    # Retaining wall & layout roof specific SI scalars
    if target_template == "retaining_wall":
        for pat, rkey in [
            (r"(?:wall\s*length|length)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "wall_length_mm"),
            (r"(?:toe(?:\s*width)?)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "toe_width_mm"),
            (r"(?:heel(?:\s*width)?)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "heel_width_mm"),
            (r"(?:stem\s*base(?:\s*thick(?:ness)?)?)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "stem_base_thick_mm"),
        ]:
            rm = re.search(pat, text, flags=re.I)
            if rm:
                explicit_dims.setdefault(rkey, _to_mm(float(rm.group(1)), rm.group(2)))
        phi_m = re.search(r"(?:phi|friction\s*angle)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:deg|degree|degrees|°)\b", text, flags=re.I)
        if phi_m:
            explicit_dims.setdefault("phi_deg", float(phi_m.group(1)))
        gam_m = re.search(r"(?:gamma|unit\s*weight)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN/m[3³]\b", text, flags=re.I)
        if gam_m:
            explicit_dims.setdefault("gamma_soil_kn_m3", float(gam_m.group(1)))

    if target_template == "layout_roof_spec":
        pm = re.search(r"pitch\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:deg|degree|degrees|°)\b", text, flags=re.I)
        if pm:
            explicit_dims.setdefault("pitch_deg", float(pm.group(1)))
        for pat, lkey in [
            (r"(?:eaves?\s*overhang)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "eaves_overhang_mm"),
            (r"(?:truss\s*spacing)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "truss_spacing_mm"),
            (r"(?:purlin\s*spacing)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "purlin_spacing_mm"),
        ]:
            lm = re.search(pat, text, flags=re.I)
            if lm:
                explicit_dims.setdefault(lkey, _to_mm(float(lm.group(1)), lm.group(2)))

    q_m = re.search(r"(?:allowable\s*bearing(?:\s*pressure)?|bearing(?:\s*pressure)?|q_allow)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kPa\b", text, flags=re.I)
    if q_m and target_template in {"rc_pad_footing", "rc_strip_footing", "rc_combined_footing", "retaining_wall"}:
        explicit_dims.setdefault("q_allow_kpa", float(q_m.group(1)))

    # Staircase & Baseplate specific scalars
    if target_template == "rc_staircase":
        for pat, skey in [
            (r"going\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "going_mm"),
            (r"riser\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "riser_mm"),
            (r"waist\s*(?:thick(?:ness)?)?\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "waist_thick_mm"),
            (r"landing\s*(?:length)?\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", "landing_length_mm"),
        ]:
            sm = re.search(pat, text, flags=re.I)
            if sm:
                explicit_dims.setdefault(skey, _to_mm(float(sm.group(1)), sm.group(2)))
        nr_m = re.search(r"(\d+)\s*risers\b", text, flags=re.I)
        if nr_m:
            explicit_dims.setdefault("num_risers", float(nr_m.group(1)))
    if target_template == "steel_base_plate":
        bm = re.search(r"\bM(\d{2})\b", text)
        if bm:
            explicit_dims.setdefault("bolt_dia_mm", float(bm.group(1)))
        am = re.search(r"(?:axial\s*load|axial|load)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN\b", text, flags=re.I)
        if am:
            explicit_dims.setdefault("axial_kn", float(am.group(1)))
    if target_template == "rc_strip_footing":
        llm = re.search(r"(?:line\s*load|load)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN/m\b", text, flags=re.I)
        if llm:
            explicit_dims.setdefault("line_load_kn_m", float(llm.group(1)))
        rlm = re.search(r"(?:run\s*length|length)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mm|m)\b", text, flags=re.I)
        if rlm:
            explicit_dims.setdefault("run_length_mm", _to_mm(float(rlm.group(1)), rlm.group(2)))

    # Loads (kN)
    dl_m = re.search(r"dead\s*load\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN\b", text, flags=re.I)
    if dl_m and target_template == "rc_pad_footing":
        explicit_dims.setdefault("P_dead_kn", float(dl_m.group(1)))
    ll_m = re.search(r"live\s*load\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN\b", text, flags=re.I)
    if ll_m and target_template == "rc_pad_footing":
        explicit_dims.setdefault("P_live_kn", float(ll_m.group(1)))
    ax_m = re.search(r"axial\s*load\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*kN\b", text, flags=re.I)
    if ax_m and target_template == "rc_pad_footing" and "P_dead_kn" not in explicit_dims:
        ax_val = float(ax_m.group(1))
        explicit_dims["P_dead_kn"] = ax_val
        explicit_dims.setdefault("P_live_kn", 0.0)
        inferred.append(
            {
                "constraint": f"P_dead_kn={ax_val}, P_live_kn=0.0",
                "reason": f"mapped single axial load {ax_val} kN to P_dead_kn (P_live_kn=0)",
                "confidence": 0.95,
            }
        )

    # Material strengths (MPa)
    fc_m = re.search(r"f'?c[k]?\s*(?:=|of|:)?\s*(\d+(?:\.\d+)?)\s*MPa", text, flags=re.I)
    if fc_m:
        fc_val = float(fc_m.group(1))
        if target_template == "rc_pad_footing":
            explicit_dims.setdefault("fc_pad_mpa", fc_val)
        else:
            explicit_dims.setdefault("fc_mpa", fc_val)
    fy_m = re.search(r"fy[k]?\s*(?:=|of|:)?\s*(\d+(?:\.\d+)?)\s*MPa", text, flags=re.I)
    if fy_m:
        explicit_dims.setdefault("fy_mpa", float(fy_m.group(1)))

    # Rebar callouts: T16@150, T16 at 150 mm, R8 shear links at 150 mm, links R8 at 150 mm
    at_pat = r"\b(?:(?:shear\s+)?(?:links?|stirrups?|ties?)\s+)?([TR])(\d{1,2})\s*(?:(?:shear\s+)?(?:links?|stirrups?|ties?|bars?|distribution\s+bars?)\s*)?(?:@|\bat\b)\s*(\d+(?:\.\d+)?)\s*(mm)?"
    for at_m in re.finditer(at_pat, text, flags=re.I):
        grade, dia, spc = at_m.group(1).upper(), float(at_m.group(2)), float(at_m.group(3))
        if target_template == "rc_pad_footing":
            if grade == "R":
                explicit_dims.setdefault("link_dia_mm", dia)
                explicit_dims.setdefault("link_spacing_mm", spc)
            else:
                explicit_dims.setdefault("mat_bar_dia_mm", dia)
                explicit_dims.setdefault("mat_spacing_mm", spc)
        elif target_template in {"rc_slab", "rc_staircase"}:
            if target_template == "rc_staircase":
                if "main_bar_dia_mm" not in explicit_dims:
                    explicit_dims["main_bar_dia_mm"] = dia
                    explicit_dims["main_spacing_mm"] = spc
                else:
                    explicit_dims.setdefault("dist_bar_dia_mm", dia)
                    explicit_dims.setdefault("dist_spacing_mm", spc)
            elif "b1_dia_mm" not in explicit_dims:
                explicit_dims["b1_dia_mm"] = dia
                explicit_dims["b1_spacing_mm"] = spc
            else:
                explicit_dims.setdefault("b2_dia_mm", dia)
                explicit_dims.setdefault("b2_spacing_mm", spc)
        elif target_template == "rc_strip_footing":
            explicit_dims.setdefault("trans_bar_dia_mm", dia)
            explicit_dims.setdefault("trans_bar_spacing_mm", spc)
        elif target_template == "rc_combined_footing":
            if "bot_bar_dia_mm" not in explicit_dims:
                explicit_dims["bot_bar_dia_mm"] = dia
                explicit_dims["bot_spacing_mm"] = spc
            else:
                explicit_dims.setdefault("top_bar_dia_mm", dia)
                explicit_dims.setdefault("top_spacing_mm", spc)
        elif target_template == "retaining_wall":
            explicit_dims.setdefault("s1_dia_mm", dia)
            explicit_dims.setdefault("s1_spacing_mm", spc)
        elif grade == "R":
            if target_template == "rc_column":
                explicit_dims.setdefault("tie_dia_mm", dia)
                explicit_dims.setdefault("tie_mid_spacing_mm", spc)
                explicit_dims.setdefault("tie_conf_spacing_mm", spc)
            elif target_template == "rc_beam":
                explicit_dims.setdefault("link_dia_mm", dia)
                explicit_dims.setdefault("link_mid_spacing_mm", spc)
                explicit_dims.setdefault("link_end_spacing_mm", spc)

    # Discrete bar callouts: 4xT20, 3xT16 bottom bars, 3 T16 bottom bars, 2xT12 top bars
    cnt_pat = r"\b(\d+)\s*(?:[x×]|\s)\s*([TR])(\d{1,2})(?:\s+(bottom|bot|top|hanger|main|dowel|vert|vertical))?"
    for cnt_m in re.finditer(cnt_pat, text, flags=re.I):
        cnt, dia = float(cnt_m.group(1)), float(cnt_m.group(3))
        role = (cnt_m.group(4) or "").lower()
        if target_template == "rc_column":
            explicit_dims.setdefault("vert_bar_count", cnt)
            explicit_dims.setdefault("vert_bar_dia_mm", dia)
        elif target_template == "rc_beam":
            if role in {"top", "hanger"}:
                explicit_dims.setdefault("top_bar_count", cnt)
                explicit_dims.setdefault("top_bar_dia_mm", dia)
            elif role in {"bottom", "bot", "main"} or "bot_bar_count" not in explicit_dims:
                explicit_dims.setdefault("bot_bar_count", cnt)
                explicit_dims.setdefault("bot_bar_dia_mm", dia)
            else:
                explicit_dims.setdefault("top_bar_count", cnt)
                explicit_dims.setdefault("top_bar_dia_mm", dia)
        elif target_template == "rc_pad_footing":
            explicit_dims.setdefault("dowel_count", cnt)
            explicit_dims.setdefault("dowel_dia_mm", dia)

    # Merge explicit metadata overrides if provided
    for k, v in meta.items():
        if isinstance(v, (int, float)):
            explicit_dims[str(k)] = float(v)

    required = TEMPLATE_REQUIRED_PARAMS.get(target_template or "", [])
    missing = [p for p in required if p not in explicit_dims]
    if target_template is None:
        ambiguities.append("Unable to determine target_template from brief.")

    questions = [f"Please confirm SI metric value for '{p}'." for p in missing]
    questions.extend(f"Resolve ambiguity: {a}" for a in ambiguities)

    ir = SketchIR(
        target_template=target_template,
        explicit_dimensions_mm=explicit_dims,
        explicit_params=explicit_params,
        inferred_constraints=inferred,
        missing_params=missing,
        ambiguities=ambiguities,
        needs_confirmation=bool(missing or ambiguities),
        confirmation_questions=questions,
        source_image=source_image,
    )
    return ir.model_dump()


def compile_ir_to_params(
    ir_payload: dict[str, Any],
    confirmed_updates: dict[str, Any] | None = None,
    fill_defaults: bool = False,
) -> dict[str, Any]:
    """Compile a SketchIR payload + confirmed updates into a recipe parameter dictionary."""
    target = ir_payload.get("target_template")
    params: dict[str, Any] = {}

    if fill_defaults and target:
        default_path = RECIPES_DIR / target / "params.json"
        if default_path.is_file():
            params.update(json.loads(default_path.read_text(encoding="utf-8")))

    for k, v in (ir_payload.get("explicit_params") or {}).items():
        params[k] = v

    for k, v in (ir_payload.get("explicit_dimensions_mm") or {}).items():
        if k in {"vert_bar_count", "bot_bar_count", "top_bar_count", "dowel_count"} or k.endswith("_dia_mm"):
            params[k] = int(round(float(v)))
        else:
            params[k] = float(v)

    if confirmed_updates:
        params.update(confirmed_updates)

    return params
