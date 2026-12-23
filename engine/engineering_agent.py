"""Dynamic Eurocode Inquiry, Uniclass Resolution & Locked FidelityContract Engine (100% SI Metric)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from engine.code_registry import get_kenya_code_status
from engine.eurocode_rag import query_eurocodes, retrieve_multi_facet
from engine.llm_provider import call_llm_json
from engine.primitives.ifc_schema import validate_ifc_entity
from engine.primitives.uniclass_index import search_uniclass


# ---------------------------------------------------------------------------
# Structured Fidelity Contract (Wave 2 -> Wave 1 Gate 2 Critic)
# ---------------------------------------------------------------------------


class FidelityContract(BaseModel):
    """Locked dimensional, material, foundation, role, and link contract passed to Gate 2 critic."""

    expected_levels_min: int | None = None
    min_levels: int | None = None
    expected_storeys: int | None = None
    min_storeys: int | None = None
    expected_height_range_mm: list[float] | None = None
    z_bounds_mm: list[float] | None = None
    expected_plan_x_range_mm: list[float] | None = None
    x_bounds_mm: list[float] | None = None
    expected_plan_y_range_mm: list[float] | None = None
    y_bounds_mm: list[float] | None = None
    required_materials: list[str] = Field(default_factory=list)
    required_foundation_type: str | None = None
    required_foundation_types: list[str] = Field(default_factory=list)
    required_roles: list[str] = Field(default_factory=list)
    required_surface_roles: list[str] = Field(default_factory=list)
    min_openings: int | None = None
    required_link_types: list[str] = Field(default_factory=list)
    required_actions: list[str] = Field(default_factory=list)
    require_3d_extents: bool = False
    required_ifc_facility: str | None = None
    must_honor_answers: dict[str, Any] = Field(default_factory=dict)


# Canonical SI parameter alias map (prevents duplicate q_allow + q_allow_kpa, fck + fc_mpa, etc.)
_CANONICAL_PARAM_ALIASES: dict[str, str] = {
    "q_allow": "q_allow_kpa",
    "soil_bearing": "q_allow_kpa",
    "bearing_capacity": "q_allow_kpa",
    "allowable_bearing": "q_allow_kpa",
    "allowable_bearing_kpa": "q_allow_kpa",
    "fck": "fc_mpa",
    "f_ck": "fc_mpa",
    "fc": "fc_mpa",
    "concrete_strength": "fc_mpa",
    "concrete_grade_mpa": "fc_mpa",
    "fy": "fy_mpa",
    "fyk": "fy_mpa",
    "f_y": "fy_mpa",
    "steel_yield_mpa": "fy_mpa",
    "vb0": "vb0_m_s",
    "v_b0": "vb0_m_s",
    "wind_speed": "vb0_m_s",
    "wind_velocity": "vb0_m_s",
    "live_load": "live_load_kpa",
    "imposed_load": "live_load_kpa",
    "qk": "live_load_kpa",
    "storey_height": "clear_height_mm",
    "storey_height_mm": "clear_height_mm",
    "floor_height_mm": "clear_height_mm",
    "storeys": "num_storeys",
    "storey_count": "num_storeys",
    "floors": "num_storeys",
    "foundation": "foundation_type",
    "foundation_system": "foundation_type",
    "subgrade_ks": "subgrade_ks_kn_m3",
    "ks_kn_m3": "subgrade_ks_kn_m3",
    "cover": "cover_mm",
    "c_nom": "cover_mm",
    "span": "clear_span_mm",
    "span_mm": "clear_span_mm",
}

_VALID_SI_NUMBER_UNITS = {
    "mm", "m", "mpa", "kn", "kpa", "kn/m", "kn/m²", "kn/m³", "kn/m3",
    "kg", "kg/m", "kg/m³", "m²", "m2", "m³", "m3", "m/s", "deg", "%", "ratio",
}


def canonicalize_param_key(key: str) -> str:
    raw_orig = re.sub(r"[^A-Za-z0-9_]+", "_", (key or "").strip()).strip("_")
    raw = raw_orig.lower()
    return _CANONICAL_PARAM_ALIASES.get(raw, raw_orig)


def _is_numeric_like(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return True
    if val is None:
        return False
    s = str(val).strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def _infer_input_type_and_unit(
    raw_input_type: str | None,
    raw_unit: str | None,
    default_val: Any,
    options: list[str],
) -> tuple[str, str]:
    """Enforce clean separation between `input_type` and numeric SI `unit` (prevents '4+ storeys mm')."""
    u_raw = str(raw_unit or "").strip()
    u_low = u_raw.lower()
    it_raw = str(raw_input_type or "").strip().lower()

    if it_raw in {"choice", "multi_choice", "boolean", "text"}:
        # Choice/enum/boolean/text NEVER attach a dimensional unit suffix unless all options are strictly numeric
        if it_raw == "choice" and options and all(_is_numeric_like(o) for o in options) and u_low in _VALID_SI_NUMBER_UNITS:
            return "choice", u_raw
        return it_raw, ""

    if u_low in {"enum", "choice", "multi_choice", "boolean", "bool", "text", "val", "none", ""}:
        if isinstance(default_val, bool):
            return "boolean", ""
        if options and all(_is_numeric_like(o) for o in options):
            return "number", ""
        return ("choice" if options else "text"), ""

    # Default or options are non-numeric strings (e.g. "4+ storeys", "R60", "C30/37, B500B", "Piled foundation")
    has_non_numeric_opt = bool(options) and any(not _is_numeric_like(o) for o in options)
    if (default_val is not None and not _is_numeric_like(default_val)) or has_non_numeric_opt:
        return ("choice" if options else "text"), ""

    if u_low in _VALID_SI_NUMBER_UNITS or any(sym in u_raw for sym in ("mm", "MPa", "kN", "kPa", "m³", "m/s", "deg")):
        return "number", u_raw
    return ("choice" if options else "text"), ""


SYSTEM_PROMPT = """You are Midusa's Principal Structural & Civil Engineer operating strictly under Eurocodes (EN 1990–EN 1998, KS EN 1992-1-1:2004/NA:2025), Kenya National Building Code 2024 (LN 47), Kenya Roads Design Manual, BS 8666:2020, IFC4X3_ADD2, and Uniclass 2015.

RULES:
1. Use 100% SI metric units ONLY (mm, m, MPa, kN, kPa, kg, m³, deg). NEVER use imperial units or ACI/ASCE/AISC references.
2. Base your inquiry on the user's brief, Uniclass 2015 candidates, IFC4X3_ADD2 facility context, prior answers, and the multi-facet Eurocode RAG excerpts provided.
3. Generate 6–10 structure-specific engineering questions covering:
   (a) geometry, footprint, spans, levels/storeys,
   (b) primary material grades & cross-section families,
   (c) lateral / roof / wall system & openings,
   (d) connections / bearings / supports / soil bearing / scour / anchorage,
   (e) site actions (wind, seismic, traffic, imposed, fire, porosity),
   (f) CAD/BBS/IFC detailing deliverables.
4. Separate `input_type` ("number" | "choice" | "multi_choice" | "boolean" | "text") from `unit`! Set `unit` to "" whenever `input_type` is "choice", "multi_choice", "boolean", or "text" (NEVER emit `"4+ storeys mm"` or `"R60 enum"`). Use SI units ONLY when `input_type` is `"number"`.
5. Every question MUST include `maps_to_param` pointing to ONE canonical snake_case SI parameter key (never duplicate aliases like `q_allow` + `q_allow_kpa` or `fck` + `fc_mpa`).
6. If PRIOR QUESTIONS are provided with `refresh_questions=False`, preserve their exact `id` and question list.
7. Return ONLY a single valid JSON object matching:
{
  "project_summary": "concise technical summary of the structure and site context",
  "ifc_facility_type": "IfcBuilding | IfcBridge | IfcRoad | IfcFacility",
  "governing_codes": ["EN 1990:2002", "..."],
  "recommended_recipe": null,
  "questions": [
    {
      "id": "snake_case_id",
      "maps_to_param": "canonical_si_key",
      "question": "Clear engineering question for the user",
      "eurocode_basis": "e.g. EN 1991-1-4 §7.3",
      "why_it_matters": "Why this parameter governs member sizing, stability, or durability",
      "input_type": "number | choice | multi_choice | boolean | text",
      "suggested_si_default": 3000,
      "unit": "mm | m | MPa | kN | kPa | kN/m³ | kg | m³ | m/s | deg | ''",
      "options": ["optional", "choices"]
    }
  ],
  "si_parameters": [
    {
      "key": "canonical_si_key",
      "label": "Human-readable SI label",
      "unit": "mm | m | MPa | kN | kPa | kN/m³ | kg | m³ | m/s | deg | ''",
      "value": 3000,
      "source": "brief | user_answer | eurocode_default",
      "rationale": "Eurocode/engineering justification"
    }
  ]
}"""


def _recommend_ifc_facility(brief: str, uniclass_hits: list[dict[str, Any]]) -> str:
    low = (brief or "").lower()
    if any(re.search(rf"\b{w}\b", low) for w in ("bridge", "culvert", "viaduct", "footbridge")):
        fac = "IfcBridge"
    elif any(re.search(rf"\b{w}\b", low) for w in ("road", "footpath", "sidewalk", "pavement", "highway", "walkway")):
        fac = "IfcRoad"
    elif any(re.search(rf"\b{w}\b", low) for w in ("gate", "gazebo", "canopy", "mast", "tower", "tank", "silo", "fence")):
        fac = "IfcFacility" if any(w in low for w in ("gate", "fence", "mast")) else "IfcBuilding"
    else:
        u_txt = " ".join(str(u.get("title", "")).lower() for u in uniclass_hits)
        if "bridge" in u_txt:
            fac = "IfcBridge"
        elif "road" in u_txt or "paving" in u_txt:
            fac = "IfcRoad"
        else:
            fac = "IfcBuilding"
    ok, _ = validate_ifc_entity(fac)
    return fac if ok else "IfcBuilding"


def _extract_si_hints(brief: str) -> dict[str, Any]:
    hints: dict[str, Any] = {}
    low = (brief or "").lower()

    m_people = re.search(r"\b(\d+|six|four|five|eight|ten)\s*[-\s]*person\b", brief, re.IGNORECASE)
    word_map = {"four": 4, "five": 5, "six": 6, "eight": 8, "ten": 10}
    if m_people:
        raw_p = m_people.group(1).lower()
        hints["occupants"] = word_map.get(raw_p, int(raw_p) if raw_p.isdigit() else 6)

    m_litres = re.search(r"(\d+(?:\.\d+)?)\s*(?:l|litres|liters)\b", brief, re.IGNORECASE)
    if m_litres:
        hints["tank_volume_m3"] = round(float(m_litres.group(1)) / 1000.0, 2)
    m_m3 = re.search(r"(\d+(?:\.\d+)?)\s*(?:m3|m³|cubic\s*met(?:er|re)s?)\b", brief, re.IGNORECASE)
    if m_m3:
        hints["tank_volume_m3"] = float(m_m3.group(1))

    m_storeys = re.search(r"\b(\d+)\s*[-\s]*(?:storey|storeys|story|stories|floor|floors|level|levels)\b", brief, re.IGNORECASE)
    if m_storeys:
        hints["num_storeys"] = max(1, int(m_storeys.group(1)))

    # Match W x H in mm (e.g. 4000 x 2100 mm or 3000 x 3000 mm)
    m_dim_mm = re.search(r"(\d{3,5})\s*(?:mm)?\s*[x×]\s*(\d{3,5})\s*mm", brief, re.IGNORECASE)
    if m_dim_mm:
        hints["plan_x_mm"] = float(m_dim_mm.group(1))
        hints["plan_y_mm"] = float(m_dim_mm.group(2))

    m_span_m = re.search(r"(\d+(?:\.\d+)?)\s*m\b(?:\s*(?:clear\s*)?(?:span|wide|width|stream|bridge|culvert|crossing))?", brief, re.IGNORECASE)
    if m_span_m and "m³" not in m_span_m.group(0) and "m3" not in m_span_m.group(0):
        val = float(m_span_m.group(1))
        if 1.0 <= val <= 120.0:
            hints["height_m"] = val
            hints["span_mm"] = int(round(val * 1000.0))

    m_scour = re.search(r"(\d{3,4})\s*mm\s*(?:deep\s*)?scour|scour(?:\s*depth)?\s*(?:of\s*)?(\d{3,4})\s*mm", brief, re.IGNORECASE)
    if m_scour:
        hints["scour_depth_mm"] = float(m_scour.group(1) or m_scour.group(2))

    m_fc = re.search(r"(?:c(\d{2})/\d{2}|(?:fck|f'?c)\s*[-:]?\s*(\d{2}))\b", brief, re.IGNORECASE)
    if m_fc:
        hints["fc_mpa"] = float(m_fc.group(1) or m_fc.group(2))

    m_fy = re.search(r"\bs(235|275|355|460)\b", low)
    if m_fy:
        hints["fy_mpa"] = float(m_fy.group(1))

    m_wind = re.search(r"(\d+(?:\.\d+)?)\s*m/s", low)
    if m_wind:
        hints["vb0_m_s"] = float(m_wind.group(1))

    m_q = re.search(r"(\d+(?:\.\d+)?)\s*kpa\s*(?:soil|bearing|allowable)?", low)
    if m_q and "wind" not in low[max(0, m_q.start() - 12):m_q.start()]:
        hints["q_allow_kpa"] = float(m_q.group(1))

    return hints


def _detect_inquiry_focus(brief: str) -> str:
    low = (brief or "").lower()
    if any(w in low for w in ("canopy", "petrol", "fuel", "forecourt", "filling station", "service station", "awning", "carport")):
        return "steel_canopy"
    if any(w in low for w in ("gazebo", "tent", "marquee", "pop-up", "popup")):
        return "gazebo_canopy"
    if any(w in low for w in ("gate", "sliding gate", "swing gate", "palisade", "fence")):
        return "steel_gate"
    if any(w in low for w in ("container", "iso 668", "modular box", "shipping container")):
        return "container_modular"
    if any(w in low for w in ("tank", "water", "tower", "cistern", "reservoir", "silo")):
        return "water_tank_tower"
    if any(w in low for w in ("footpath", "sidewalk", "pavement", "walkway", "slab on grade", "winkler")):
        return "footpath_civil"
    if any(w in low for w in ("culvert", "bridge", "drainage", "crossing", "footbridge")):
        return "culvert_bridge"
    if any(w in low for w in ("warehouse", "portal", "shed", "hangar", "factory", "workshop")):
        return "warehouse_steel"
    if any(w in low for w in ("storey", "storeys", "story", "apartment", "block", "building", "house", "office")):
        return "multistorey_building"
    return "general_structural"


def _build_rag_query(brief: str, answers: dict[str, Any]) -> str:
    terms = [brief.strip()]
    if answers:
        terms.append(" ".join(f"{k} {v}" for k, v in answers.items() if v not in (None, "")))
    return " ".join(t for t in terms if t)


def _deterministic_inquiry(
    brief: str,
    answers: dict[str, Any],
    citations: list[dict[str, Any]],
    uniclass_matches: list[dict[str, Any]],
    ifc_facility_type: str,
) -> dict[str, Any]:
    focus = _detect_inquiry_focus(brief)
    hints = _extract_si_hints(brief)
    ke_status = get_kenya_code_status()
    governing_codes = list(ke_status.get("active_codes", []))

    def _ans(key: str, default: Any) -> tuple[Any, str]:
        canon = canonicalize_param_key(key)
        for cand in (key, canon):
            if cand in answers and answers[cand] not in (None, ""):
                return answers[cand], "user_answer"
        return default, "eurocode_default"

    questions: list[dict[str, Any]] = []
    si_parameters: list[dict[str, Any]] = []
    recommended_recipe: str | None = None

    def _q(
        qid: str,
        question: str,
        basis: str,
        why: str,
        default_val: Any,
        unit: str = "",
        options: list[str] | None = None,
        input_type: str | None = None,
        maps_to: str | None = None,
    ) -> dict[str, Any]:
        opts = list(options or [])
        it, clean_u = _infer_input_type_and_unit(input_type, unit, default_val, opts)
        return {
            "id": qid,
            "maps_to_param": canonicalize_param_key(maps_to or qid),
            "question": question,
            "eurocode_basis": basis,
            "why_it_matters": why,
            "input_type": it,
            "suggested_si_default": default_val,
            "unit": clean_u,
            "options": opts,
        }

    def _p(key: str, label: str, unit: str, value: Any, source: str, rationale: str) -> dict[str, Any]:
        return {
            "key": canonicalize_param_key(key),
            "label": label,
            "unit": unit,
            "value": value,
            "source": source,
            "rationale": rationale,
        }

    if focus == "steel_canopy":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Canopy Roofs §7.3)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1993-1-2:2005 (Structural Fire Design)",
            "EN 1993-1-8:2005 (Moment Connections & Base Plates)",
        ])
        col_sp_val, col_sp_src = _ans("column_spacing_mm", hints.get("span_mm", 12000))
        clear_h_val, clear_h_src = _ans("clear_height_mm", 5500)
        wid_val, wid_src = _ans("canopy_width_mm", 8000)
        cant_val, cant_src = _ans("cantilever_mm", 2500)
        fy_val, fy_src = _ans("fy_mpa", hints.get("fy_mpa", 355))
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 300))
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 30))
        fire_val, fire_src = _ans("fire_rating", "R60")
        slope_val, slope_src = _ans("roof_slope_deg", 3.0)
        try:
            qb_kpa = round(0.5 * 1.25 * (float(wind_val) ** 2) / 1000.0, 3)
        except (TypeError, ValueError):
            qb_kpa = 0.563
        project_summary = (
            f"Structural steel forecourt canopy ({col_sp_val} mm column spacing, {clear_h_val} mm clear height, "
            f"{wid_val} mm main width + {cant_val} mm eaves cantilevers, Grade S{fy_val}, {fire_val} fire protection, "
            f"v_b,0 = {wind_val} m/s, q_allow = {soil_val} kPa) designed under EN 1993-1-1, EN 1991-1-4, and EN 1993-1-2."
        )
        questions = [
            _q("column_spacing_mm", "What longitudinal column spacing (mm) is required along the pump islands?", "EN 1993-1-1 §6.2 & §7.2", "Governs primary longitudinal girder depth, purlin spacing, and foundation reaction.", 12000, "mm", ["8000", "10000", "12000", "15000"], "number"),
            _q("clear_height_mm", "What minimum clear headroom (mm) is required from forecourt slab to canopy soffit?", "Kenya Building Code 2024 & EN 1993-1-1 §6.3", "Sets tanker clearance and effective buckling length of columns.", 5500, "mm", ["4800", "5200", "5500", "6000"], "number"),
            _q("canopy_width_mm", "What is the main transverse bay width (mm) between column lines?", "EN 1993-1-1 §6.2", "Determines rafter section size and transverse wind moment.", 8000, "mm", ["6000", "8000", "10000", "12000"], "number"),
            _q("cantilever_mm", "What eaves cantilever overhang (mm) is required beyond the outer columns?", "EN 1991-1-4 §7.3", "Cantilever overhangs experience peak wind uplift and tip deflection.", 2500, "mm", ["1500", "2500", "3000", "4000"], "number"),
            _q("fy_mpa", "Confirm structural steel grade yield strength f_y (MPa)?", "EN 1993-1-1 Table 3.1", "Higher-strength S355 reduces member weight on long spans.", 355, "MPa", ["275", "355"], "number"),
            _q("vb0_m_s", "What is the site basic wind velocity v_b,0 (m/s)?", "EN 1991-1-4 §4.2 & §7.3", "Governs net uplift reversal on roof purlins, rafters, and anchors.", 30, "m/s", ["24", "26", "30", "34"], "number"),
            _q("q_allow_kpa", "What is the allowable soil bearing capacity q_allow (kPa) at founding level?", "EN 1997-1 §6.5", "Sets pad footing dimensions under combined wind overturning and axial load.", 300, "kPa", ["150", "200", "250", "300"], "number"),
            _q("fire_rating", "What structural fire resistance rating is required for the canopy?", "EN 1993-1-2 §4.2 & Kenya Building Code 2024", "Determines intumescent coating or critical steel temperature check.", "R60", "", ["R30", "R60", "R90"], "choice"),
        ]
        si_parameters = [
            _p("column_spacing_mm", "Column Spacing", "mm", col_sp_val, col_sp_src, "Longitudinal bay spacing."),
            _p("clear_height_mm", "Clear Headroom", "mm", clear_h_val, clear_h_src, "Tanker clearance above forecourt slab."),
            _p("canopy_width_mm", "Main Canopy Width", "mm", wid_val, wid_src, "Transverse frame span."),
            _p("cantilever_mm", "Eaves Cantilever", "mm", cant_val, cant_src, "EN 1991-1-4 §7.3 overhang uplift zone."),
            _p("roof_slope_deg", "Roof Drainage Slope", "deg", slope_val, slope_src, "Minimum fall for rainwater runoff."),
            _p("fy_mpa", "Steel Yield Strength (fy)", "MPa", fy_val, fy_src, "EN 1993-1-1 Table 3.1 steel grade."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2 wind action basis."),
            _p("wind_pressure_kpa", "Basic Wind Pressure (qb)", "kPa", qb_kpa, "derived_si", "EN 1991-1-4 §4.5: qb = 0.5 × 1.25 × vb,0²."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 pad footing bearing."),
            _p("fire_rating", "Fire Resistance Rating", "", fire_val, fire_src, "EN 1993-1-2 forecourt fire protection."),
        ]

    elif focus == "water_tank_tower":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Structures)",
            "EN 1991-4:2006 (Actions on Silos and Tanks)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1998-1:2004 / EN 1998-6 (Seismic Design of Towers & Tanks)",
        ])
        recommended_recipe = "rc_pad_footing"
        occ = hints.get("occupants", 6)
        default_vol = hints.get("tank_volume_m3", round(max(2.0, occ * 0.5), 1))
        vol_val, vol_src = _ans("tank_volume_m3", default_vol)
        elev_val, elev_src = _ans("tower_height_mm", int(round(hints.get("height_m", 6.0) * 1000)))
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 150))
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 24))
        frame_val, frame_src = _ans("tower_frame_material", "Braced Structural Steel (S275)")
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 25))
        try:
            water_kn = round(float(vol_val) * 9.81, 2)
        except (TypeError, ValueError):
            water_kn = 29.43
        try:
            qb_kpa = round(0.5 * 1.25 * (float(wind_val) ** 2) / 1000.0, 3)
        except (TypeError, ValueError):
            qb_kpa = 0.36
        project_summary = (
            f"Elevated domestic water tank tower ({vol_val} m³ / {water_kn} kN water load, "
            f"{elev_val} mm clear height, q_allow = {soil_val} kPa, v_b,0 = {wind_val} m/s) "
            f"for {occ}-person residence ({frame_val}). Designed under EN 1991-4, EN 1991-1-4 wind, "
            f"EN 1998-1/6 seismic, and EN 1997-1 foundation bearing."
        )
        questions = [
            _q("tank_volume_m3", f"What total storage capacity (m³) should the elevated tank hold for the {occ}-person household?", "EN 1991-4 §2 / EN 1990 §4.1.2", "Determines characteristic water weight (9.81 kN/m³) and seismic mass.", default_vol, "m³", ["2.0", "3.0", "5.0", "10.0"], "number"),
            _q("tower_height_mm", "What clear elevation (mm) is required from ground level to the tank soffit?", "EN 1991-1-4 §7.3 & EN 1998-6", "Controls overturning moment arm and leg buckling slenderness.", 6000, "mm", ["4500", "6000", "7500", "9000"], "number"),
            _q("q_allow_kpa", "What is the site allowable soil bearing pressure (kPa)?", "EN 1997-1 §6.5 & Kenya Building Code 2024", "Governs pad footing sizing and settlement control.", 150, "kPa", ["100", "150", "200", "250"], "number"),
            _q("tower_frame_material", "Which structural framing system will support the tank?", "EN 1993-1-1 vs. KS EN 1992-1-1", "Governs self-weight, lateral bracing details, and anchorage.", "Braced Structural Steel (S275)", "", ["Braced Structural Steel (S275)", "Reinforced Concrete Frame (C25/30)"], "choice"),
            _q("vb0_m_s", "Confirm fundamental basic wind velocity v_b,0 (m/s)?", "EN 1991-1-4 §4.2", "Sets wind pressure acting on tank and staging tower.", 24, "m/s", ["22", "24", "26", "28"], "number"),
            _q("fc_mpa", "What characteristic concrete strength f_ck (MPa) should be used for the pad footings?", "KS EN 1992-1-1 Table 3.1 / NA:2025", "Governs foundation punching shear and durability in soil.", 25, "MPa", ["25", "30", "35"], "number"),
        ]
        si_parameters = [
            _p("tank_volume_m3", "Tank Storage Volume", "m³", vol_val, "brief" if "tank_volume_m3" in hints else vol_src, "EN 1991-4 characteristic liquid storage volume."),
            _p("P_live_kn", "Characteristic Water Load (Qk)", "kN", water_kn, "derived_si", "EN 1991-1-1 Annex A: 9.81 kN/m³ × tank volume."),
            _p("tower_height_mm", "Tower Clear Height", "mm", elev_val, "brief" if "height_m" in hints else elev_src, "Gravity head elevation above ground."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 presumed bearing resistance."),
            _p("fc_mpa", "Foundation Concrete (fck)", "MPa", fc_val, fc_src, "KS EN 1992-1-1 Table 3.1 minimum structural grade."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2 wind action basis."),
            _p("wind_pressure_kpa", "Basic Wind Pressure (qb)", "kPa", qb_kpa, "derived_si", "EN 1991-1-4 §4.5: qb = 0.5 × 1.25 × vb,0²."),
            _p("tower_frame_material", "Tower Framing System", "", frame_val, frame_src, "Governs EN 1993-1-1 vs. EN 1992-1-1 checks."),
        ]

    elif focus == "culvert_bridge":
        governing_codes.extend([
            "EN 1991-2:2003 (Traffic Loads on Bridges)",
            "EN 1992-2:2005 (Concrete Bridges — Design and Detailing)",
            "Kenya Roads Design Manual",
        ])
        is_stream_bridge = "bridge" in brief.lower() or "stream" in brief.lower()
        default_span = hints.get("span_mm", 4000 if is_stream_bridge else 3000)
        span_val, span_src = _ans("clear_span_mm", default_span)
        width_val, width_src = _ans("carriageway_width_mm", 4500 if is_stream_bridge else 6000)
        h_val, h_src = _ans("clear_height_mm", 2200 if is_stream_bridge else 2000)
        freeboard_val, freeboard_src = _ans("freeboard_mm", 1000)
        scour_val, scour_src = _ans("scour_depth_mm", hints.get("scour_depth_mm", 1500))
        traffic_val, traffic_src = _ans("traffic_load_model", "EN 1991-2 LM1 (300 kN Tandem + 9.0 kPa)")
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 180))
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 30))
        bearing_val, bearing_src = _ans("bearing_type", "elastomeric_bearing")
        project_summary = (
            f"{'Stream road bridge' if is_stream_bridge else 'RC box culvert'} "
            f"({span_val} mm clear span × {width_val} mm carriageway width × {h_val} mm clearance, "
            f"{scour_val} mm scour protection, {freeboard_val} mm flood freeboard, q_allow = {soil_val} kPa) "
            f"designed for {traffic_val} under EN 1991-2, EN 1992-2, and EN 1997-1."
        )
        questions = [
            _q("clear_span_mm", "What clear hydraulic span (mm) is required between abutment faces?", "EN 1992-2 & EN 1991-2 §4.3", "Controls deck slab bending, shear, and abutment spacing.", default_span, "mm", ["3000", "4000", "6000", "9000"], "number"),
            _q("carriageway_width_mm", "What overall carriageway / deck width (mm) is required?", "EN 1991-2 §4.2.3 & Kenya Roads Design Manual", "Sets notional traffic lanes and transverse deck distribution.", 4500 if is_stream_bridge else 6000, "mm", ["3500", "4500", "6000", "7000"], "number"),
            _q("clear_height_mm", "What vertical waterway clearance (mm) is required from stream bed to soffit?", "EN 1997-1 §9", "Determines abutment stem height and flood capacity.", 2200, "mm", ["1500", "2200", "3000", "3500"], "number"),
            _q("scour_depth_mm", "What founding depth below stream bed (mm) is required for scour protection?", "Kenya Roads Design Manual & EN 1997-1 §6.5", "Prevents undermining of abutment footings during peak seasonal floods.", 1500, "mm", ["1000", "1200", "1500", "2000"], "number"),
            _q("q_allow_kpa", "What is the stream-bed founding allowable soil bearing pressure (kPa)?", "EN 1997-1 §6.5", "Verifies abutment footing bearing under dead, LM1, and earth pressure.", 180, "kPa", ["120", "150", "180", "250"], "number"),
            _q("bearing_type", "Which deck-to-abutment support bearing system is proposed?", "EN 1337-3 & EN 1992-2", "Controls thermal movement and horizontal reaction transfer to abutments.", "elastomeric_bearing", "", ["elastomeric_bearing", "pot_bearing", "monolithic_integral"], "choice"),
            _q("fc_mpa", "Confirm concrete strength grade f_ck (MPa) for the bridge deck and abutments?", "EN 1992-2 & KS EN 1992-1-1 (XC4/XS1)", "Controls deck capacity and reinforcement durability.", 30, "MPa", ["25", "30", "35", "40"], "number"),
        ]
        si_parameters = [
            _p("clear_span_mm", "Clear Bridge Span", "mm", span_val, "brief" if "span_mm" in hints else span_src, "EN 1992-2 deck design span."),
            _p("carriageway_width_mm", "Carriageway Width", "mm", width_val, width_src, "EN 1991-2 §4.2.3 notional lane width."),
            _p("clear_height_mm", "Waterway Clearance", "mm", h_val, h_src, "Hydraulic opening height above stream bed."),
            _p("scour_depth_mm", "Design Scour Depth", "mm", scour_val, scour_src, "Kenya Roads Design Manual scour embedment."),
            _p("freeboard_mm", "Flood Freeboard", "mm", freeboard_val, freeboard_src, "Clearance above design flood level."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 abutment bearing check."),
            _p("fc_mpa", "Concrete Strength (fck)", "MPa", fc_val, fc_src, "KS EN 1992-1-1 / EN 1992-2 XC4/XS1 grade."),
            _p("bearing_type", "Deck Bearing Type", "", bearing_val, bearing_src, "EN 1337 deck-to-abutment bearing link."),
            _p("traffic_load_model", "Traffic Load Model", "", traffic_val, traffic_src, "EN 1991-2 Load Model 1 (LM1) traffic loading."),
        ]

    elif focus == "steel_gate":
        governing_codes.extend([
            "EN 1991-1-4:2005 (§7.4 Freestanding Walls, Fences & Gates)",
            "EN 1993-1-1:2005 (Steel Hollow Sections)",
            "EN 1997-1:2004 (Plinth & Post Foundations)",
        ])
        w_val, w_src = _ans("clear_span_mm", hints.get("plan_x_mm", 4000))
        h_val, h_src = _ans("clear_height_mm", hints.get("plan_y_mm", 2100))
        p_sp, p_sp_src = _ans("picket_spacing_mm", 120)
        fy_val, fy_src = _ans("fy_mpa", hints.get("fy_mpa", 275))
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 26))
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 150))
        gate_op, gate_op_src = _ans("gate_operation", "sliding_roller_guide")
        project_summary = (
            f"Steel perimeter gate ({w_val} mm wide × {h_val} mm high, {p_sp} mm picket spacing, {gate_op}, "
            f"Grade S{fy_val}, v_b,0 = {wind_val} m/s) designed under EN 1991-1-4 §7.4 solidity/wind and EN 1993-1-1."
        )
        questions = [
            _q("clear_span_mm", "What clear gate leaf width (mm) is required?", "EN 1993-1-1 §6.2 & §7.2", "Governs top/bottom rail bending and cantilever sag.", 4000, "mm", ["3000", "4000", "5000", "6000"], "number"),
            _q("clear_height_mm", "What gate leaf height (mm) above finished paving is specified?", "EN 1991-1-4 §7.4", "Sets wind lever arm and post overturning moment.", 2100, "mm", ["1800", "2100", "2400"], "number"),
            _q("picket_spacing_mm", "What vertical picket center-to-center spacing (mm) is required?", "EN 1991-1-4 §7.4 (Solidity ratio phi)", "Determines wind porosity reduction factor and picket count.", 120, "mm", ["100", "120", "150"], "number"),
            _q("gate_operation", "Select gate support and movement mechanism?", "EN 1993-1-8 & Tier 2 Port Contracts", "Determines roller_guide / pinned_hinge link restraints.", "sliding_roller_guide", "", ["sliding_roller_guide", "double_swing_hinged"], "choice"),
            _q("fy_mpa", "Confirm hollow-section steel grade yield strength f_y (MPa)?", "EN 10219 / EN 1993-1-1", "Sets SHS/RHS picket and frame capacity.", 275, "MPa", ["235", "275", "355"], "number"),
            _q("vb0_m_s", "What is the site basic wind velocity v_b,0 (m/s)?", "EN 1991-1-4 §4.2 & §7.4", "Governs lateral wind drag on porous gate panel.", 26, "m/s", ["22", "26", "30"], "number"),
            _q("q_allow_kpa", "What is the allowable bearing pressure q_allow (kPa) under the guide/post plinths?", "EN 1997-1 §6.5", "Sizes the concrete plinth footings against overturning.", 150, "kPa", ["100", "150", "200"], "number"),
        ]
        si_parameters = [
            _p("clear_span_mm", "Gate Clear Width", "mm", w_val, w_src, "Gate leaf span."),
            _p("clear_height_mm", "Gate Leaf Height", "mm", h_val, h_src, "EN 1991-1-4 §7.4 reference height."),
            _p("picket_spacing_mm", "Picket Spacing", "mm", p_sp, p_sp_src, "Controls solidity ratio phi and wind drag."),
            _p("gate_operation", "Gate Mechanism", "", gate_op, gate_op_src, "Defines roller_guide / pinned_hinge links."),
            _p("fy_mpa", "Steel Yield Strength (fy)", "MPa", fy_val, fy_src, "EN 1993-1-1 steel grade."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 plinth bearing."),
        ]

    elif focus == "container_modular":
        governing_codes.extend([
            "ISO 668 / ISO 1161 (Freight Container Dimensions & Corner Castings)",
            "EN 1993-1-1:2005 (Steel Frames & Orthotropic Panels)",
            "EN 1991-1-4:2005 (Wind Actions on Modular Buildings)",
            "EN 1997-1:2004 (Pedestal / Pad Foundations)",
        ])
        mod_type, mod_src = _ans("container_module", "20ft_standard (6058 x 2438 x 2591 mm)")
        st_val, st_src = _ans("num_storeys", hints.get("num_storeys", 2))
        fnd_val, fnd_src = _ans("foundation_type", "pad_footing")
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 26))
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 150))
        live_val, live_src = _ans("live_load_kpa", 2.0)
        project_summary = (
            f"Stacked ISO 668 modular container structure ({st_val} storeys, {mod_type}, twist-lock inter-module links, "
            f"{fnd_val}, q_allow = {soil_val} kPa) designed under EN 1993-1-1, EN 1991-1-4, and EN 1997-1."
        )
        questions = [
            _q("container_module", "Which ISO 668 container module size is used?", "ISO 668 & EN 1993-1-1", "Defines corner post grid, rail profiles, and corrugated panel dimensions.", "20ft_standard (6058 x 2438 x 2591 mm)", "", ["20ft_standard (6058 x 2438 x 2591 mm)", "20ft_high_cube (6058 x 2438 x 2896 mm)", "40ft_high_cube (12192 x 2438 x 2896 mm)"], "choice"),
            _q("num_storeys", "How many stacked container levels are planned?", "EN 1991-1-4 & EN 1993-1-1 §6.3", "Controls corner post axial demand and twist-lock uplift tension.", st_val, "", ["1", "2", "3", "4"], "choice"),
            _q("foundation_type", "What foundation support system carries the container corner castings?", "EN 1997-1 §6.5", "Sizes concrete pedestals/pads or piles under corner point loads.", "pad_footing", "", ["pad_footing", "strip_footing", "pile_group"], "choice"),
            _q("live_load_kpa", "What floor imposed load q_k (kPa) applies to residential/office modules?", "EN 1991-1-1 Table 6.2", "Sets floor cross-bearer and corrugated deck load.", 2.0, "kPa", ["1.5", "2.0", "3.0"], "number"),
            _q("vb0_m_s", "What is the site basic wind velocity v_b,0 (m/s)?", "EN 1991-1-4 §4.2", "Governs lateral sway and inter-module twist-lock shear/uplift.", 26, "m/s", ["22", "26", "30"], "number"),
            _q("q_allow_kpa", "What is the allowable soil bearing pressure q_allow (kPa)?", "EN 1997-1 §6.5", "Sizes the RC corner pedestals.", 150, "kPa", ["100", "150", "200", "250"], "number"),
        ]
        si_parameters = [
            _p("container_module", "ISO 668 Module", "", mod_type, mod_src, "ISO 668 standard module dimensions."),
            _p("num_storeys", "Stacked Storeys", "", st_val, st_src, "Number of vertical container tiers."),
            _p("foundation_type", "Foundation System", "", fnd_val, fnd_src, "EN 1997-1 support system."),
            _p("live_load_kpa", "Floor Imposed Load (qk)", "kPa", live_val, live_src, "EN 1991-1-1 Table 6.2."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5."),
        ]

    elif focus == "gazebo_canopy":
        governing_codes.extend([
            "EN 1991-1-4:2005 (§7.3 Canopy Roofs & Wind Uplift)",
            "EN 1993-1-1:2005 / EN 1999-1-1:2007 (Slender Hollow Frames & Trusses)",
            "EN 1990:2002 (EQU Uplift & Overturning Anchorage)",
        ])
        w_val, w_src = _ans("clear_span_mm", hints.get("plan_x_mm", 3000))
        eave_val, eave_src = _ans("clear_height_mm", 2100)
        apex_val, apex_src = _ans("apex_height_mm", 3200)
        mat_val, mat_src = _ans("frame_material", "S275")
        anch_val, anch_src = _ans("foundation_type", "ballast_block")
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 24))
        side_val, side_src = _ans("enclosure_configuration", "3 sidewalls + open front")
        project_summary = (
            f"Pop-up gazebo canopy ({w_val} x {w_val} mm, eave {eave_val} mm, apex {apex_val} mm, {side_val}, "
            f"{mat_val} frame, {anch_val} anchorage, v_b,0 = {wind_val} m/s) designed under EN 1991-1-4 §7.3 and EN 1990 EQU."
        )
        questions = [
            _q("clear_span_mm", "What plan footprint width (mm) is the gazebo canopy?", "EN 1991-1-4 §7.3", "Controls eaves scissor truss span and tributary wind uplift area.", 3000, "mm", ["3000", "4000", "6000"], "number"),
            _q("clear_height_mm", "What minimum eaves clearance height (mm) is required?", "EN 1993-1-1 §6.3", "Sets leg buckling length and wind overturning lever arm.", 2100, "mm", ["2000", "2100", "2400"], "number"),
            _q("apex_height_mm", "What roof apex height (mm) is specified above ground?", "EN 1991-1-4 §7.3", "Controls hip rafter slope and peak strut geometry.", 3200, "mm", ["2900", "3200", "3500"], "number"),
            _q("enclosure_configuration", "Which sidewall enclosure layout applies (governs internal wind pressure)?", "EN 1991-1-4 §7.3 Table 7.6", "Blockage ratio / 3-wall enclosure increases net roof uplift significantly.", "3 sidewalls + open front", "", ["Open all 4 sides", "3 sidewalls + open front", "Fully enclosed"], "choice"),
            _q("frame_material", "Which frame material and slender section family is used?", "EN 1993-1-1 / EN 1999-1-1", "Determines E-modulus, yield strength, and self-weight.", "S275", "", ["S275", "EN AW-6082-T6"], "choice"),
            _q("foundation_type", "Which temporary/permanent anchorage system resists wind uplift & sliding?", "EN 1990 EQU §6.4.2", "Verifies ballast mass or anchor peg pullout capacity.", "ballast_block", "", ["ballast_block", "anchor_peg", "pad_footing"], "choice"),
            _q("vb0_m_s", "What design basic wind velocity v_b,0 (m/s) applies?", "EN 1991-1-4 §4.2", "Directly scales wind uplift and ballast requirement.", 24, "m/s", ["20", "24", "28"], "number"),
        ]
        si_parameters = [
            _p("clear_span_mm", "Gazebo Footprint Width", "mm", w_val, w_src, "Plan span between corner legs."),
            _p("clear_height_mm", "Eaves Height", "mm", eave_val, eave_src, "Leg height to scissor-truss eaves."),
            _p("apex_height_mm", "Apex Height", "mm", apex_val, apex_src, "Hip roof ridge height."),
            _p("enclosure_configuration", "Sidewall Enclosure", "", side_val, side_src, "EN 1991-1-4 §7.3 blockage factor."),
            _p("frame_material", "Frame Material", "", mat_val, mat_src, "Steel S275 or Aluminium 6082-T6."),
            _p("foundation_type", "Anchorage Type", "", anch_val, anch_src, "Ballast block or ground anchor peg."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2."),
        ]

    elif focus == "footpath_civil":
        governing_codes.extend([
            "EN 1991-2:2003 (Pedestrian & Light Maintenance Loads)",
            "EN 1997-1:2004 (Geotechnical Subgrade & Bearing)",
            "Kenya Roads Design Manual Part III (Pavement & Footpath)",
        ])
        len_val, len_src = _ans("footpath_length_mm", hints.get("span_mm", 12000))
        wid_val, wid_src = _ans("footpath_width_mm", 2000)
        t_val, t_src = _ans("slab_thickness_mm", 150)
        ks_val, ks_src = _ans("subgrade_ks_kn_m3", 20000)
        q_val, q_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 100))
        ped_val, ped_src = _ans("live_load_kpa", 5.0)
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 25))
        project_summary = (
            f"Concrete pedestrian footpath slab-on-grade ({len_val} mm × {wid_val} mm × {t_val} mm thick) "
            f"on Winkler subgrade (k_s = {ks_val} kN/m³, q_allow = {q_val} kPa) with {ped_val} kPa pedestrian loading."
        )
        questions = [
            _q("footpath_width_mm", "What clear footpath width (mm) is required between precast kerbs?", "Kenya Roads Design Manual / EN 1991-2 §5.3.2", "Governs transverse slab bending and kerb spacing.", 2000, "mm", ["1500", "2000", "2500", "3000"], "number"),
            _q("slab_thickness_mm", "What concrete footpath slab thickness (mm) is proposed?", "KS EN 1992-1-1:2004/NA:2025 §6.1 & §7.3", "Controls flexural capacity and shrinkage crack control.", 150, "mm", ["125", "150", "175", "200"], "number"),
            _q("subgrade_ks_kn_m3", "What is the compacted subgrade modulus k_s (kN/m³)?", "EN 1997-1 §6.5", "Determines elastic settlement and Westergaard moments.", 20000, "kN/m³", ["12000", "20000", "30000", "45000"], "number"),
            _q("q_allow_kpa", "What is the allowable subgrade bearing pressure q_allow (kPa)?", "EN 1997-1 §6.5", "Verifies subgrade contact pressure under pedestrian/wheel loads.", 100, "kPa", ["80", "100", "150", "200"], "number"),
            _q("live_load_kpa", "Confirm pedestrian / maintenance vehicle load q_k (kPa)?", "EN 1991-2 §5.3.2", "Sets characteristic variable load on the footpath.", 5.0, "kPa", ["4.0", "5.0", "7.5"], "number"),
            _q("fc_mpa", "What concrete strength f_ck (MPa) is required for external exposure?", "KS EN 1992-1-1 Table 3.1", "Ensures durability under XC4 exposure.", 25, "MPa", ["20", "25", "30"], "number"),
        ]
        si_parameters = [
            _p("footpath_length_mm", "Footpath Segment Length", "mm", len_val, len_src, "Expansion joint spacing."),
            _p("footpath_width_mm", "Footpath Clear Width", "mm", wid_val, wid_src, "Pedestrian corridor width."),
            _p("slab_thickness_mm", "Concrete Slab Thickness", "mm", t_val, t_src, "KS EN 1992-1-1 slab-on-grade thickness."),
            _p("subgrade_ks_kn_m3", "Winkler Subgrade Modulus (ks)", "kN/m³", ks_val, ks_src, "EN 1997-1 subgrade spring stiffness."),
            _p("q_allow_kpa", "Allowable Subgrade Bearing", "kPa", q_val, q_src, "EN 1997-1 §6.5 soil bearing limit."),
            _p("live_load_kpa", "Pedestrian / Maintenance Load", "kPa", ped_val, ped_src, "EN 1991-2 §5.3.2 footway loading."),
            _p("fc_mpa", "Concrete Strength (fck)", "MPa", fc_val, fc_src, "C25/30 concrete for XC4 exposure."),
        ]

    elif focus == "warehouse_steel":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Structures)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1993-1-8:2005 (Design of Joints & Base Plates)",
        ])
        recommended_recipe = "steel_base_plate"
        span_val, span_src = _ans("clear_span_mm", hints.get("span_mm", 15000))
        eaves_val, eaves_src = _ans("eaves_height_mm", 6000)
        bay_val, bay_src = _ans("truss_spacing_mm", 6000)
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 180))
        fy_val, fy_src = _ans("fy_plate_mpa", hints.get("fy_mpa", 275))
        wind_val, wind_src = _ans("vb0_m_s", hints.get("vb0_m_s", 26))
        project_summary = (
            f"Single-storey steel portal/truss warehouse ({span_val} mm span, {eaves_val} mm eaves) "
            f"governed by EN 1991-1-4 wind uplift, EN 1993-1-1 member stability, and EN 1993-1-8 base plates."
        )
        questions = [
            _q("clear_span_mm", "What is the clear portal frame / roof truss span (mm)?", "EN 1993-1-1 §6.3", "Controls rafter depth and SLS deflection.", 15000, "mm", ["12000", "15000", "18000", "24000"], "number"),
            _q("eaves_height_mm", "What clear eaves height (mm) is required?", "EN 1991-1-4 §7.2", "Drives column slenderness and wind overturning.", 6000, "mm", ["4500", "6000", "7500", "9000"], "number"),
            _q("truss_spacing_mm", "What bay spacing (mm) between primary frames is preferred?", "EN 1991-1-1 & EN 1993-1-1", "Sets tributary area for purlins and columns.", 6000, "mm", ["4500", "5000", "6000", "7500"], "number"),
            _q("fy_plate_mpa", "Confirm structural steel yield strength f_y (MPa)?", "EN 1993-1-1 Table 3.1", "Determines portal rafter and column section efficiency.", 275, "MPa", ["275", "355"], "number"),
            _q("vb0_m_s", "What is the site basic wind velocity v_b,0 (m/s)?", "EN 1991-1-4 §4.2", "Governs wind uplift and portal lateral drift.", 26, "m/s", ["22", "26", "30"], "number"),
            _q("q_allow_kpa", "What is the geotechnical allowable soil bearing pressure (kPa)?", "EN 1997-1 §6.5", "Sizes the RC pad footings supporting steel base plates.", 180, "kPa", ["120", "150", "180", "250"], "number"),
        ]
        si_parameters = [
            _p("clear_span_mm", "Portal Clear Span", "mm", span_val, span_src, "EN 1993-1-1 primary frame span."),
            _p("eaves_height_mm", "Eaves Height", "mm", eaves_val, eaves_src, "EN 1991-1-4 reference height z_e."),
            _p("truss_spacing_mm", "Frame Bay Spacing", "mm", bay_val, bay_src, "Tributary spacing for purlins and columns."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 pad foundation check."),
            _p("fy_plate_mpa", "Steel Yield Strength (fy)", "MPa", fy_val, fy_src, "EN 1993-1-1 Table 3.1 structural steel."),
            _p("vb0_m_s", "Basic Wind Velocity (vb,0)", "m/s", wind_val, wind_src, "EN 1991-1-4 §4.2."),
        ]

    elif focus == "multistorey_building":
        governing_codes.extend([
            "EN 1991-1-1:2002 (Imposed Loads on Buildings)",
            "EN 1998-1:2004 (Seismic Design of Concrete Buildings)",
            "EN 1997-1:2004 (Spread & Piled Foundations)",
        ])
        recommended_recipe = "rc_column"
        st_val, st_src = _ans("num_storeys", hints.get("num_storeys", 4))
        live_val, live_src = _ans("live_load_kpa", 2.0)
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 30))
        h_val, h_src = _ans("clear_height_mm", 3000)
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 200))
        fnd_val, fnd_src = _ans("foundation_type", "pile_group" if ("pile" in brief.lower() or int(str(st_val).rstrip("+") or 4) >= 5) else "pad_footing")
        core_val, core_src = _ans("lateral_system", "RC shear core + moment frame")
        project_summary = (
            f"{st_val}-storey reinforced concrete building ({h_val} mm storey height, {core_val}, C{int(float(fc_val))}/..., "
            f"{fnd_val}, q_allow = {soil_val} kPa) governed by EN 1990, EN 1991-1-1, KS EN 1992-1-1, and EN 1998-1."
        )
        questions = [
            _q("num_storeys", "How many storeys above ground datum are required?", "EN 1990 & EN 1998-1 §4.2", "Sets total building height, gravity column accumulation, and seismic base shear.", st_val, "", ["2", "4", "6", "8"], "choice"),
            _q("clear_height_mm", "What is the typical floor-to-floor storey height (mm)?", "EN 1992-1-1 §5.8 & EN 1998-1 §5.4.3.2", "Determines column buckling slenderness and confinement zones.", 3000, "mm", ["2800", "3000", "3200", "3600"], "number"),
            _q("live_load_kpa", "What occupancy floor imposed load q_k (kPa) applies?", "EN 1991-1-1 Table 6.1 & 6.2", "Directly scales ULS gravity load (1.50 Q_k) on slabs, beams, and columns.", 2.0, "kPa", ["1.5", "2.0", "3.0", "4.0"], "number"),
            _q("fc_mpa", "What characteristic concrete cylinder strength f_ck (MPa) is specified?", "KS EN 1992-1-1 Table 3.1 / NA:2025", "Controls axial column capacity, slab stiffness, and durability.", 30, "MPa", ["25", "30", "35", "40"], "number"),
            _q("lateral_system", "Which lateral stability & core system resists wind/seismic drift?", "EN 1998-1 §5.2.2", "Determines shear walls/cores around lift/stairwell openings.", "RC shear core + moment frame", "", ["RC moment frame only", "RC shear core + moment frame", "Dual wall-frame with bracing"], "choice"),
            _q("foundation_type", "Which foundation system is specified for the site strata?", "EN 1997-1 §6 & §7", "Selects isolated pads, raft, or piled foundation group.", fnd_val, "", ["pad_footing", "raft_foundation", "pile_group"], "choice"),
            _q("q_allow_kpa", "What allowable bearing pressure (kPa) was established by the site geotech?", "EN 1997-1 §6.5", "Sizes foundation pads or pile cap bearing.", 200, "kPa", ["150", "200", "250", "300"], "number"),
        ]
        si_parameters = [
            _p("num_storeys", "Number of Storeys", "", st_val, st_src, "EN 1998-1 building elevation count."),
            _p("clear_height_mm", "Storey Height", "mm", h_val, h_src, "EN 1992-1-1 §5.8 slenderness check."),
            _p("live_load_kpa", "Floor Imposed Load (qk)", "kPa", live_val, live_src, "EN 1991-1-1 Table 6.2 imposed floor action."),
            _p("fc_mpa", "Concrete Strength (fck)", "MPa", fc_val, fc_src, "KS EN 1992-1-1 cylinder strength (gamma_c = 1.50)."),
            _p("fy_mpa", "Rebar Yield Strength (fyk)", "MPa", 500, "eurocode_default", "KS EN 1992-1-1 Class B500B ribbed reinforcement."),
            _p("lateral_system", "Lateral Stability System", "", core_val, core_src, "EN 1998-1 lateral resistance."),
            _p("foundation_type", "Foundation System", "", fnd_val, fnd_src, "EN 1997-1 foundation typology."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 foundation sizing."),
        ]

    else:
        recommended_recipe = "retaining_wall" if "retaining" in brief.lower() else "rc_pad_footing"
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 25))
        soil_val, soil_src = _ans("q_allow_kpa", hints.get("q_allow_kpa", 150))
        cover_val, cover_src = _ans("cover_mm", 40)
        span_val, span_src = _ans("clear_span_mm", hints.get("span_mm", 5000))
        h_val, h_src = _ans("clear_height_mm", 3000)
        fnd_val, fnd_src = _ans("foundation_type", "pad_footing")
        project_summary = (
            "Eurocode-aligned SI metric structural design basis under EN 1990, KS EN 1992-1-1:2004/NA:2025, "
            "EN 1997-1, and Kenya National Building Code 2024."
        )
        questions = [
            _q("clear_span_mm", "What primary clear span or length (mm) applies?", "EN 1990 & EN 1992-1-1", "Sets primary structural geometry.", 5000, "mm", ["3000", "5000", "6000", "9000"], "number"),
            _q("clear_height_mm", "What clear structural height (mm) applies?", "EN 1992-1-1 / EN 1993-1-1", "Governs slenderness and lateral actions.", 3000, "mm", ["2500", "3000", "4000", "5000"], "number"),
            _q("q_allow_kpa", "What is the site allowable soil bearing pressure q_allow (kPa)?", "EN 1997-1 §6.5", "Governs footing plan area and settlement control.", 150, "kPa", ["100", "150", "200", "250"], "number"),
            _q("foundation_type", "Which foundation support system applies?", "EN 1997-1 §6", "Sets support boundary condition.", "pad_footing", "", ["pad_footing", "strip_footing", "raft_foundation", "pile_group"], "choice"),
            _q("fc_mpa", "What characteristic concrete strength f_ck (MPa) is required?", "KS EN 1992-1-1 Table 3.1 / NA:2025", "Sets flexural/shear capacity and durability grade.", 25, "MPa", ["25", "30", "35", "40"], "number"),
            _q("cover_mm", "Confirm nominal concrete cover c_nom (mm) for the site exposure class?", "KS EN 1992-1-1 §4.4.1", "Protects reinforcement against carbonation and moisture.", 40, "mm", ["25", "40", "50", "75"], "number"),
        ]
        si_parameters = [
            _p("clear_span_mm", "Primary Span", "mm", span_val, span_src, "Primary structural span."),
            _p("clear_height_mm", "Clear Height", "mm", h_val, h_src, "Primary structural height."),
            _p("fc_mpa", "Concrete Strength (fck)", "MPa", fc_val, fc_src, "KS EN 1992-1-1 cylinder strength."),
            _p("fy_mpa", "Steel Yield Strength (fyk)", "MPa", 500, "eurocode_default", "BS 8666 / KS EN 1992-1-1 Grade B500B."),
            _p("foundation_type", "Foundation Type", "", fnd_val, fnd_src, "EN 1997-1 support system."),
            _p("q_allow_kpa", "Allowable Bearing Pressure", "kPa", soil_val, soil_src, "EN 1997-1 §6.5 bearing check."),
            _p("cover_mm", "Nominal Cover (cnom)", "mm", cover_val, cover_src, "EN 1992-1-1 §4.4.1 durability cover."),
        ]

    seen_codes: set[str] = set()
    unique_codes: list[str] = []
    for c in governing_codes:
        if c not in seen_codes:
            seen_codes.add(c)
            unique_codes.append(c)

    open_questions = [
        q["id"] for q in questions
        if q["id"] not in answers or answers.get(q["id"]) in (None, "")
    ]

    next_steps = (
        [
            f"Answer or accept defaults for {len(open_questions)} remaining engineering parameter(s).",
            "Generate Design, Calculations & CAD to synthesize the compositional AssemblyPlan and run 3-Gate Critic verification.",
        ]
        if open_questions
        else [
            "All primary Eurocode inquiry parameters are confirmed.",
            "Generate Design, Calculations & CAD to run OpenSeesPy analysis, IFC4X3 export, and BS 8666 reporting.",
        ]
    )

    return {
        "project_summary": project_summary,
        "ifc_facility_type": ifc_facility_type,
        "uniclass_matches": uniclass_matches,
        "governing_codes": unique_codes,
        "recommended_recipe": recommended_recipe,
        "questions": questions,
        "si_parameters": si_parameters,
        "open_questions": open_questions,
        "next_steps": next_steps,
        "retrieved_clauses": citations,
    }


def _normalize_llm_payload(
    raw: dict[str, Any],
    answers: dict[str, Any],
    citations: list[dict[str, Any]],
    uniclass_matches: list[dict[str, Any]],
    default_facility: str,
) -> dict[str, Any]:
    ke_status = get_kenya_code_status()
    governing = raw.get("governing_codes")
    if not isinstance(governing, list) or not governing:
        governing = list(ke_status.get("active_codes", []))
    else:
        governing = [str(c) for c in governing if str(c).strip()]

    questions: list[dict[str, Any]] = []
    seen_q_ids: set[str] = set()
    for idx, q in enumerate(raw.get("questions") or []):
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or f"q_{idx + 1}").strip()
        if qid in seen_q_ids:
            continue
        seen_q_ids.add(qid)
        opts_raw = q.get("options")
        opts = [str(o) for o in opts_raw] if isinstance(opts_raw, list) else []
        default_val = q.get("suggested_si_default")
        input_type, clean_unit = _infer_input_type_and_unit(
            q.get("input_type"),
            q.get("unit"),
            default_val,
            opts,
        )
        maps_to = canonicalize_param_key(str(q.get("maps_to_param") or qid))
        questions.append(
            {
                "id": qid,
                "maps_to_param": maps_to,
                "question": str(q.get("question") or "").strip(),
                "eurocode_basis": str(q.get("eurocode_basis") or "EN 1990 / KS EN 1992-1-1").strip(),
                "why_it_matters": str(q.get("why_it_matters") or "").strip(),
                "input_type": input_type,
                "suggested_si_default": default_val,
                "unit": clean_unit,
                "options": opts,
            }
        )

    # Deduplicate si_parameters by canonical key
    si_by_key: dict[str, dict[str, Any]] = {}
    for p in raw.get("si_parameters") or []:
        if not isinstance(p, dict) or not p.get("key"):
            continue
        ckey = canonicalize_param_key(str(p["key"]))
        raw_u = str(p.get("unit") or "").strip()
        if raw_u.lower() in {"enum", "val", "none"}:
            raw_u = ""
        val = p.get("value")
        if val is not None and not _is_numeric_like(val) and raw_u.lower() in {"mm", "mpa", "kpa", "kn", "m"}:
            raw_u = ""
        entry = {
            "key": ckey,
            "label": str(p.get("label") or ckey).strip(),
            "unit": raw_u,
            "value": val,
            "source": str(p.get("source") or "eurocode_default").strip(),
            "rationale": str(p.get("rationale") or "").strip(),
        }
        if ckey not in si_by_key or entry["source"] == "user_answer":
            si_by_key[ckey] = entry

    si_parameters = list(si_by_key.values())

    open_questions = [
        q["id"] for q in questions
        if q["id"] not in answers or answers.get(q["id"]) in (None, "")
    ]

    next_steps = raw.get("next_steps")
    if not isinstance(next_steps, list) or not next_steps:
        next_steps = [
            "Review synthesized SI parameters, Uniclass codes, and multi-facet Eurocode clauses.",
            "Click 'Generate Design, Calculations & CAD' to build and verify the 3D structural assembly.",
        ]

    fac = str(raw.get("ifc_facility_type") or default_facility).strip()
    ok_f, _ = validate_ifc_entity(fac)
    if not ok_f:
        fac = default_facility

    return {
        "project_summary": str(raw.get("project_summary") or "").strip(),
        "ifc_facility_type": fac,
        "uniclass_matches": uniclass_matches,
        "governing_codes": governing,
        "recommended_recipe": raw.get("recommended_recipe"),
        "questions": questions,
        "si_parameters": si_parameters,
        "open_questions": open_questions,
        "next_steps": [str(s) for s in next_steps],
        "retrieved_clauses": citations,
    }


def _build_answered_questions_list(
    questions: list[dict[str, Any]],
    answers: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q.get("id") or "")
        if not qid:
            continue
        default_val = q.get("suggested_si_default")
        has_ans = qid in answers and answers.get(qid) not in (None, "")
        ans_val = answers[qid] if has_ans else default_val
        user_modified = bool(has_ans and str(answers[qid]) != str(default_val))
        opts = [str(o) for o in (q.get("options") or [])]
        it, clean_unit = _infer_input_type_and_unit(
            q.get("input_type"),
            q.get("unit"),
            ans_val if ans_val is not None else default_val,
            opts,
        )
        out.append(
            {
                "id": qid,
                "maps_to_param": canonicalize_param_key(str(q.get("maps_to_param") or qid)),
                "question": q.get("question", ""),
                "eurocode_basis": q.get("eurocode_basis", ""),
                "input_type": it,
                "unit": clean_unit,
                "answer": ans_val,
                "default_value": default_val,
                "user_modified": user_modified,
                "answered": has_ans,
            }
        )
    return out


def _apply_answers_to_si_parameters(
    si_parameters: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    answers: dict[str, Any],
) -> list[dict[str, Any]]:
    q_map: dict[str, dict[str, Any]] = {}
    for q in questions:
        if q.get("id"):
            q_map[str(q["id"])] = q
            mp = canonicalize_param_key(str(q.get("maps_to_param") or q["id"]))
            q_map[mp] = q

    by_key: dict[str, dict[str, Any]] = {}
    for p in si_parameters:
        k = canonicalize_param_key(str(p.get("key") or ""))
        if not k:
            continue
        item = dict(p)
        item["key"] = k
        if str(item.get("unit") or "").lower() in {"enum", "val", "none"}:
            item["unit"] = ""
        by_key[k] = item

    for raw_k, v in answers.items():
        if v in (None, ""):
            continue
        q = q_map.get(raw_k, {})
        ck = canonicalize_param_key(str(q.get("maps_to_param") or raw_k))
        _, clean_u = _infer_input_type_and_unit(q.get("input_type"), q.get("unit"), v, q.get("options") or [])
        if ck in by_key:
            by_key[ck]["value"] = v
            by_key[ck]["source"] = "user_answer"
            if by_key[ck]["unit"] and not clean_u:
                by_key[ck]["unit"] = ""
        else:
            by_key[ck] = {
                "key": ck,
                "label": ck.replace("_", " ").title(),
                "unit": clean_u,
                "value": v,
                "source": "user_answer",
                "rationale": q.get("eurocode_basis", "Confirmed by engineer"),
            }
    return list(by_key.values())


# ---------------------------------------------------------------------------
# Deterministic FidelityContract Builder
# ---------------------------------------------------------------------------


def _parse_first_float(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)", text or "")
    return float(m.group(1)) if m else None


def build_fidelity_contract(
    brief: str,
    answered_questions: list[dict[str, Any]] | None = None,
    si_parameters: list[dict[str, Any]] | None = None,
    ifc_facility_type: str | None = None,
) -> FidelityContract:
    """Deterministically parse brief + answered questions + SI parameters into a locked FidelityContract."""
    ans_list = answered_questions or []
    params_list = si_parameters or []

    param_map: dict[str, Any] = {}
    for p in params_list:
        if isinstance(p, dict) and p.get("key") and p.get("value") not in (None, ""):
            param_map[canonicalize_param_key(str(p["key"]))] = p["value"]

    must_honor: dict[str, Any] = {}
    answer_texts: list[str] = [brief or ""]
    for aq in ans_list:
        if not isinstance(aq, dict):
            continue
        ans = aq.get("answer")
        if ans in (None, ""):
            continue
        key = canonicalize_param_key(str(aq.get("maps_to_param") or aq.get("id") or ""))
        if key:
            param_map[key] = ans
            if aq.get("user_modified") or aq.get("answered"):
                must_honor[key] = ans
        answer_texts.append(f"{key} {ans}")

    combined = " ; ".join(answer_texts)
    low = combined.lower()

    # 1. Storeys & height bounds
    storeys: int | None = None
    if "num_storeys" in param_map:
        s_num = _parse_first_float(str(param_map["num_storeys"]))
        if s_num and s_num >= 1:
            storeys = int(s_num)
    if storeys is None:
        m_st = re.search(r"(\d+)\s*\+?[\s-]*(?:storey|storeys|story|stories|floor|floors)", low)
        if m_st:
            storeys = int(m_st.group(1))

    storey_h_mm = _parse_first_float(str(param_map.get("clear_height_mm") or param_map.get("eaves_height_mm") or "")) or 3000.0
    expected_levels_min: int | None = None
    expected_height_range_mm: list[float] | None = None

    if storeys is not None and storeys >= 1:
        expected_levels_min = storeys + 1
        # If container module height is known (~2591 or ~2896 mm), adjust storey_h
        if "container" in low:
            storey_h_mm = 2896.0 if "high_cube" in low or "2896" in low else 2591.0
        nom_h = storeys * storey_h_mm
        expected_height_range_mm = [round(nom_h * 0.85, 1), round(nom_h * 1.25, 1)]
    elif "apex_height_mm" in param_map:
        ah = _parse_first_float(str(param_map["apex_height_mm"]))
        if ah and ah > 500:
            expected_height_range_mm = [round(ah * 0.85, 1), round(ah * 1.15, 1)]
    elif "tower_height_mm" in param_map:
        th = _parse_first_float(str(param_map["tower_height_mm"]))
        if th and th > 1000:
            expected_height_range_mm = [round(th * 0.85, 1), round(th * 1.35, 1)]
    elif "clear_height_mm" in param_map:
        ch = _parse_first_float(str(param_map["clear_height_mm"]))
        if ch and ch > 500:
            expected_height_range_mm = [round(ch * 0.85, 1), round(ch * 1.60, 1)]

    # 2. Plan X / Y ranges (tight tolerance on explicit overall/track/footprint dimensions, wider on clear span)
    plan_x_range: list[float] | None = None
    plan_y_range: list[float] | None = None
    span_val = _parse_first_float(str(param_map.get("clear_span_mm") or param_map.get("footpath_length_mm") or ""))
    width_val = _parse_first_float(str(param_map.get("carriageway_width_mm") or param_map.get("canopy_width_mm") or param_map.get("footpath_width_mm") or param_map.get("deck_width_mm") or ""))
    if span_val and span_val >= 1000:
        plan_x_range = [round(span_val * 0.85, 1), round(span_val * 2.5, 1)]
    if width_val and width_val >= 1000:
        plan_y_range = [round(width_val * 0.85, 1), round(width_val * 2.0, 1)]

    # Explicit track / overall length / plan footprint overrides
    track_val = _parse_first_float(str(param_map.get("track_length_mm") or ""))
    if track_val is None:
        m_trk = re.search(
            r"(?:straight\s+ground\s+track|ground\s+track|track\s+length)\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\s*mm"
            r"|(\d+(?:\.\d+)?)\s*mm\s*(?:straight\s+)?(?:ground\s+)?track",
            low,
        )
        if m_trk:
            track_val = float(m_trk.group(1) or m_trk.group(2))
    if track_val and track_val >= 1000:
        plan_x_range = [round(track_val * 0.985, 1), round(track_val * 1.015, 1)]

    m_fp = re.search(
        r"(?:footprint|plan)\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*mm"
        r"|(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*mm\s*(?:plan|footprint)",
        low,
    )
    if m_fp:
        fx_v = float(m_fp.group(1) or m_fp.group(3))
        fy_v = float(m_fp.group(2) or m_fp.group(4))
        if fx_v >= 1000:
            plan_x_range = [round(fx_v * 0.95, 1), round(fx_v * 1.05, 1)]
        if fy_v >= 1000:
            plan_y_range = [round(fy_v * 0.95, 1), round(fy_v * 1.05, 1)]

    if plan_y_range is None:
        m_dw = re.search(r"deck\s+width\s*(\d+(?:\.\d+)?)\s*mm", low)
        if m_dw:
            dw = float(m_dw.group(1))
            if dw >= 1000:
                plan_y_range = [round(dw * 0.85, 1), round(dw * 2.0, 1)]

    # 3. Materials (ignore foundation-only parentheticals when checking superstructure grades, and avoid requiring both sides of "S355/S275")
    super_mat_text = re.sub(
        r"(?:concrete\s+(?:pad|plinth|ballast|pedestal|footing|foundation|pier)|(?:pad|strip|pedestal|plinth|footing)s?)[^.;\n]*",
        " ",
        combined,
        flags=re.IGNORECASE,
    )
    # Collapse slash alternatives like "S355/S275" to the primary grade "S355"
    super_mat_text = re.sub(
        r"\b(S\d{3}|C\d{2}/\d{2})\s*/\s*(?:S\d{3}|C\d{2}/\d{2})\b",
        r"\1",
        super_mat_text,
        flags=re.IGNORECASE,
    )
    req_mats: list[str] = []
    for token in re.findall(r"\b(C\d{2}/\d{2}|B500[A-C]|S235|S275|S355|S460|C16|C24|GL24h|6082-T6|6061-T6)\b", super_mat_text, re.IGNORECASE):
        up = token.upper()
        if up.startswith("B500"):
            continue
        if up not in req_mats:
            req_mats.append(up)
    if not req_mats:
        super_text = re.sub(
            r"concrete\s+(?:pad|plinth|ballast|pedestal|footing|foundation|pier)[a-z_\s]*",
            " ",
            low,
        )
        has_steel = (
            "steel" in super_text
            or "fy_mpa" in param_map
            or "fy_plate_mpa" in param_map
            or any(w in low for w in ("gazebo", "canopy", "gate", "container"))
        )
        has_concrete = (
            "concrete" in super_text
            or "rc " in super_text
            or ("fc_mpa" in param_map and not has_steel)
        )
        if has_concrete:
            req_mats.append("concrete")
        if has_steel:
            req_mats.append("steel")
        if not req_mats:
            if "timber" in low or "glulam" in low:
                req_mats.append("timber")
            elif "aluminium" in low or "aluminum" in low:
                req_mats.append("aluminium")

    # 4. Foundation type (explicit user answer takes precedence; ignore elastomeric/plain bearing pads)
    def _infer_fnd(txt: str) -> str | None:
        t = re.sub(r"(?:plain|elastomeric|neoprene|bearing)\s+pad[s]?", " ", (txt or "").lower())
        if "pile" in t:
            return "pile_group"
        if "ballast" in t:
            return "ballast_block"
        if "winkler" in t:
            return "winkler_bed"
        if "raft" in t:
            return "raft_foundation"
        if re.search(r"\b(?:pad[\s_-]*(?:footing|pedestal|plinth|foundation)s?|isolated[\s_-]+(?:rc\s+)?pad)\b", t) or "pedestal" in t:
            return "pad_footing"
        if re.search(r"\bstrip[\s_-]*(?:footing|foundation|beam)\b", t) or "strip" in t:
            return "strip_footing"
        if "pad" in t:
            return "pad_footing"
        if "anchor_peg" in t or "ground peg" in t:
            return "anchor_peg"
        return None

    fnd_raw = str(param_map.get("foundation_type") or param_map.get("foundation_system_type") or "").lower()
    req_fnd: str | None = _infer_fnd(fnd_raw) or _infer_fnd(low)

    # 5. Required link types
    req_links: list[str] = []
    if "twist-lock" in low or "twist_lock" in low or "twist lock" in low or ("container" in low and (storeys or 1) >= 2):
        req_links.append("twist_lock")
    if "sliding" in low and "gate" in low:
        req_links.append("roller_guide")
    if "elastomeric" in low or ("bridge" in low and "bearing" in low):
        req_links.append("elastomeric_bearing")

    # 6. Required structural roles & surface roles
    req_roles: list[str] = []
    if storeys and storeys >= 2 and "container" not in low:
        req_roles.extend(["column", "beam"])
    if "bridge" in low:
        req_roles.append("deck")

    req_surface_roles: list[str] = []
    if re.search(r"\b(?:shear[\s_-]*core|core[\s_-]*wall|shear[\s_-]*wall|lift[\s_-]*core|stair[\s_-]*core)\b", low):
        req_surface_roles.append("shear_wall")
    if re.search(r"\bretaining[\s_-]*wall\b", low):
        req_surface_roles.append("retaining_wall")
    if re.search(r"\babutment[\s_-]*wall\b", low):
        req_surface_roles.append("abutment_wall")
    if re.search(r"\b(?:wall[\s_-]*panel|corrugated[\s_-]*wall|wall/roof\s*panel|cladding\s*wall)\b", low):
        req_surface_roles.append("wall")
    if re.search(r"\b(?:beam[- ]and[- ]slab|shellmitc4\s+slabs?|floor\s+slabs?|rc\s+slabs?|typical\s+floor\s+slabs?|roof\s+terrace)\b", low):
        req_surface_roles.append("slab")
    if re.search(r"\b(?:roof\s+slab|roof\s+panel|roof\s+deck|wall/roof\s*panel)\b", low):
        req_surface_roles.append("roof")
    if re.search(r"\b(?:bridge\s+deck|rc\s+deck|deck\s+slab|carriageway\s+deck)\b", low) or ("bridge" in low and "deck" in low):
        req_surface_roles.append("deck")
    if re.search(r"\btank\s+wall\b", low):
        req_surface_roles.append("tank_wall")
    if re.search(r"\btank\s+base\b", low):
        req_surface_roles.append("tank_base")

    # 7. Minimum opening cutouts
    min_openings: int | None = None
    has_opening_req = bool(
        re.search(
            r"\b(?:opening\s*cutouts?|cutouts?|stairwell\s+opening|lift\s+(?:shaft|core)\s+opening|window\s+opening|door\s+opening)\b",
            low,
        )
    )
    if has_opening_req:
        if re.search(r"\bdoor\b", low) and re.search(r"\bwindow\b", low):
            min_openings = 2
        else:
            min_openings = 1

    # 8. Required actions / load categories
    req_actions: list[str] = []
    wind_disabled = (param_map.get("wind_required") is False) or bool(re.search(r"\b(?:no\s+wind|wind\s*(?:action|load)?\s*[:=]?\s*(?:not\s+required|false|none))\b", low))
    if not wind_disabled and re.search(r"\b(?:wind|v_?b|vb0|en\s*1991-1-4)\b", low):
        req_actions.append("wind")

    seismic_disabled = (
        param_map.get("seismic_design_required") is False
        or param_map.get("seismic_design") is False
        or str(param_map.get("seismic_design_required")).lower() == "false"
        or str(param_map.get("seismic_design")).lower() == "false"
        or bool(re.search(r"seismic[^.;\n]*(?:not\s+required|screening\s+only|false|none)", low))
    )
    if not seismic_disabled and (
        re.search(r"\b(?:seismic|earthquake|en\s*1998|dcm|dch)\b", low)
        or ((_parse_first_float(str(param_map.get("seismic_agr") or "")) or 0.0) > 0.0)
    ):
        req_actions.append("seismic")

    if re.search(r"\b(?:lm1|lm2|traffic\s+load|axle\s+load|vehicle\s+load|en\s*1991-2)\b", low):
        req_actions.append("traffic")
    if re.search(r"\b(?:horizontal\s+push|lateral\s+push|kerb\s+collision|collision\s+(?:force|load))\b", low):
        req_actions.append("lateral_push")
    if re.search(r"\b(?:hydrostatic|liquid\s+pressure|water\s+pressure)\b", low):
        req_actions.append("hydrostatic")

    # 9. Non-planar 3D extent guard
    require_3d_extents = bool(
        (plan_y_range and plan_y_range[0] > 0)
        or re.search(
            r"\b(?:multi-bay|footprint|3x2|2x2|bays?\s+in\s+y|y\s+bays?|deck\s+width|shear\s+core|roof\s+terrace|side-by-side)\b",
            low,
        )
    )

    return FidelityContract(
        expected_levels_min=expected_levels_min,
        min_levels=expected_levels_min,
        min_storeys=storeys,
        expected_height_range_mm=expected_height_range_mm,
        z_bounds_mm=expected_height_range_mm,
        expected_plan_x_range_mm=plan_x_range,
        x_bounds_mm=plan_x_range,
        expected_plan_y_range_mm=plan_y_range,
        y_bounds_mm=plan_y_range,
        required_materials=req_mats,
        required_foundation_type=req_fnd,
        required_foundation_types=[req_fnd] if req_fnd else [],
        required_roles=req_roles,
        required_surface_roles=req_surface_roles,
        min_openings=min_openings,
        required_link_types=req_links,
        required_actions=req_actions,
        require_3d_extents=require_3d_extents,
        required_ifc_facility=ifc_facility_type,
        must_honor_answers=must_honor,
    )


def run_eurocode_inquiry(
    brief: str,
    answers: dict[str, Any] | None = None,
    *,
    existing_questions: list[dict[str, Any]] | None = None,
    refresh_questions: bool = False,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    top_k: int = 6,
    corpus_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Run multi-facet Eurocode RAG + Uniclass 2015 + BYOK LLM inquiry and emit a locked FidelityContract."""
    clean_brief = (brief or "").strip()
    clean_answers = dict(answers or {})

    # 1. Multi-facet Eurocode RAG retrieval (with domain-aware boosts/penalties)
    rag_query = _build_rag_query(clean_brief or "structural concrete steel foundation", clean_answers)
    citations = retrieve_multi_facet(
        rag_query,
        facets=("system", "material", "actions", "foundation", "exposure_fire"),
        top_k_per_facet=2,
        top_k_total=max(4, top_k),
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        auto_index=True,
    )
    if not citations:
        citations = query_eurocodes(
            rag_query,
            top_k=max(4, top_k),
            corpus_dir=corpus_dir,
            index_dir=index_dir,
            auto_index=True,
        )

    # 2. Uniclass 2015 & IFC4X3_ADD2 facility resolution
    uniclass_matches = search_uniclass(clean_brief or "structural frame", tables=("EF", "Ss", "Pr"), top_k=6)
    recommended_facility = _recommend_ifc_facility(clean_brief, uniclass_matches)

    if citations:
        lines: list[str] = []
        total_chars = 0
        for c in citations:
            snippet = str(c.get("excerpt", "")).strip()
            if len(snippet) > 480:
                snippet = snippet[:477].rstrip() + "..."
            line = f"- [{c['doc_name']} | {c['clause_hint']} | p.{c['page']}]: {snippet}"
            if total_chars + len(line) > 2400:
                break
            lines.append(line)
            total_chars += len(line) + 1
        citations_block = "\n".join(lines)
    else:
        citations_block = "No local Eurocode PDFs/docs indexed yet; rely on EN 1990–EN 1998 and Kenya National Building Code 2024."

    uniclass_block = "; ".join(f"{u['code']} ({u['title']})" for u in uniclass_matches[:5]) or "EF_20 Structural elements"

    prior_q_block = ""
    if existing_questions and not refresh_questions:
        prior_q_block = (
            "\nPRIOR QUESTIONS (PRESERVE EXACT IDS & ORDER):\n"
            + json.dumps(
                [{"id": q.get("id"), "question": q.get("question")} for q in existing_questions if isinstance(q, dict)],
                ensure_ascii=False,
            )
            + "\n"
        )

    user_prompt = (
        f"USER BRIEF:\n{clean_brief or '(No brief provided)'}\n\n"
        f"RECOMMENDED IFC4X3 FACILITY: {recommended_facility}\n"
        f"TOP UNICLASS 2015 CANDIDATES: {uniclass_block}\n\n"
        f"PRIOR ENGINEER ANSWERS:\n{json.dumps(clean_answers, ensure_ascii=False, indent=2)}\n"
        f"{prior_q_block}\n"
        f"RETRIEVED EUROCODE EXCERPTS:\n{citations_block}\n"
    )

    llm_res = call_llm_json(
        SYSTEM_PROMPT,
        user_prompt,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        http_post=http_post,
    )

    if llm_res["ok"] and isinstance(llm_res.get("data"), dict):
        synthesized = _normalize_llm_payload(
            llm_res["data"],
            clean_answers,
            citations,
            uniclass_matches,
            recommended_facility,
        )
        mode = "llm"
        fallback_reason = None
    else:
        synthesized = _deterministic_inquiry(
            clean_brief,
            clean_answers,
            citations,
            uniclass_matches,
            recommended_facility,
        )
        mode = "deterministic_fallback"
        fallback_reason = llm_res.get("error")

    # Lock existing question list on refinement unless user explicitly requested refresh
    if existing_questions and not refresh_questions:
        questions = []
        for eq in existing_questions:
            if not isinstance(eq, dict):
                continue
            q_copy = dict(eq)
            opts = [str(o) for o in (q_copy.get("options") or [])]
            it, cu = _infer_input_type_and_unit(q_copy.get("input_type"), q_copy.get("unit"), q_copy.get("suggested_si_default"), opts)
            q_copy["input_type"] = it
            q_copy["unit"] = cu
            q_copy["maps_to_param"] = canonicalize_param_key(str(q_copy.get("maps_to_param") or q_copy.get("id") or ""))
            questions.append(q_copy)
    else:
        questions = synthesized["questions"]

    si_parameters = _apply_answers_to_si_parameters(synthesized["si_parameters"], questions, clean_answers)
    answered_questions = _build_answered_questions_list(questions, clean_answers)
    open_questions = [
        q["id"] for q in questions
        if q.get("id") not in clean_answers or clean_answers.get(q.get("id")) in (None, "")
    ]

    fidelity_contract = build_fidelity_contract(
        clean_brief,
        answered_questions=answered_questions,
        si_parameters=si_parameters,
        ifc_facility_type=synthesized.get("ifc_facility_type", recommended_facility),
    )

    design_basis = {
        "project_summary": synthesized["project_summary"],
        "ifc_facility_type": synthesized.get("ifc_facility_type", recommended_facility),
        "uniclass_matches": uniclass_matches,
        "governing_codes": synthesized["governing_codes"],
        "retrieved_clauses": synthesized["retrieved_clauses"],
        "si_parameters": si_parameters,
        "answered_questions": answered_questions,
        "open_questions": open_questions,
        "next_steps": synthesized.get("next_steps", []),
        "recommended_recipe": synthesized.get("recommended_recipe"),
        "fidelity_contract": fidelity_contract.model_dump(exclude_none=True),
    }

    return {
        "mode": mode,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "fallback_reason": fallback_reason,
        "questions": questions,
        "answered_questions": answered_questions,
        "fidelity_contract": fidelity_contract.model_dump(exclude_none=True),
        "design_basis": design_basis,
        "citations": citations,
    }


synthesize_design_basis = run_eurocode_inquiry
