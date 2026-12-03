"""Dynamic Eurocode Inquiry & Design Basis Synthesis Engine (RAG + BYOK LLM + Deterministic Fallback)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable

from engine.code_registry import get_kenya_code_status
from engine.eurocode_rag import query_eurocodes
from engine.llm_provider import call_llm_json

SYSTEM_PROMPT = """You are Midusa's Principal Structural & Civil Engineer operating strictly under Eurocodes (EN 1990, EN 1991, EN 1992, EN 1993, EN 1997, EN 1998) and the Kenya National Building Code 2024 / KS EN 1992-1-1:2004/NA:2025.

RULES:
1. Use 100% SI metric units ONLY (mm, m, MPa, kN, kPa, kg, m³, deg). NEVER use imperial units or ACI/ASCE/AISC references.
2. Base your inquiry on the user's brief, prior answers, and the retrieved Eurocode excerpts provided.
3. Ask 6–9 thorough, high-value, domain-specific engineering questions covering: (a) structural geometry/grid & spans, (b) member types & material grades, (c) connections/supports & soil/scour/wind/fire actions, and (d) CAD detailing/layout features. Keep all strings concise (1–2 sentences max) so the JSON response is compact and fast.
4. If PRIOR QUESTIONS are provided in the prompt, preserve their exact `id` and question list unless fresh questions are explicitly requested.
5. Return a single valid JSON object matching this exact schema:
{
  "project_summary": "concise technical summary of the structure and site context",
  "governing_codes": ["EN 1990:2002", "..."],
  "recommended_recipe": "rc_pad_footing | rc_column | rc_beam | rc_slab | steel_base_plate | retaining_wall | layout_roof_spec | null",
  "questions": [
    {
      "id": "snake_case_id",
      "question": "Clear engineering question for the user",
      "eurocode_basis": "e.g. EN 1991-4 §3.1 / EN 1997-1 §6.5",
      "why_it_matters": "Why this parameter governs member sizing, stability, or durability",
      "suggested_si_default": 3000,
      "unit": "mm | m | MPa | kN | kPa | kg | m³ | deg | enum",
      "options": ["optional", "choices", "or empty list"]
    }
  ],
  "si_parameters": [
    {
      "key": "snake_case_param_key",
      "label": "Human-readable SI label",
      "unit": "mm | m | MPa | kN | kPa | kg | m³ | deg",
      "value": 30,
      "source": "brief | user_answer | eurocode_default",
      "rationale": "Eurocode/engineering justification"
    }
  ]
}"""


def _build_rag_query(brief: str, answers: dict[str, Any]) -> str:
    low = f"{brief} {' '.join(f'{k} {v}' for k, v in answers.items())}".lower()
    terms = [brief.strip()]
    if any(w in low for w in ("tank", "water", "tower", "elevated", "reservoir")):
        terms.append("EN 1991-4 silos tanks EN 1998-4 EN 1998-6 towers wind EN 1991-1-4 concrete EN 1992-1-1 steel EN 1993-1-1")
    elif any(w in low for w in ("warehouse", "shed", "portal", "truss", "industrial", "factory")):
        terms.append("EN 1993-1-1 steel EN 1991-1-4 wind EN 1991-1-1 imposed roof EN 1997-1 pad foundation")
    elif any(w in low for w in ("storey", "story", "building", "apartment", "house", "office", "floor")):
        terms.append("EN 1990 combinations EN 1991-1-1 imposed loads EN 1992-1-1 column beam slab EN 1998-1 seismic")
    elif any(w in low for w in ("retaining", "basement", "earth", "slope")):
        terms.append("EN 1997-1 geotechnical retaining earth pressure sliding overturning EN 1992-1-1 cover")
    elif any(w in low for w in ("footpath", "sidewalk", "pavement", "walkway", "slab on grade", "winkler")):
        terms.append("EN 1991-2 pedestrian footpath EN 1992-1-1 concrete slab EN 1997-1 subgrade Winkler Kenya Roads")
    elif any(w in low for w in ("culvert", "bridge", "drainage", "crossing")):
        terms.append("EN 1991-2 traffic loads bridges EN 1992-2 concrete bridges EN 1997-1 geotechnical")
    else:
        terms.append("EN 1990 basis of design EN 1992-1-1 concrete EN 1997-1 foundations")
    return " ".join(terms)


def _detect_typology(brief: str) -> str:
    low = brief.lower()
    if any(w in low for w in ("canopy", "petrol", "fuel", "forecourt", "filling station", "service station", "awning", "carport")):
        return "steel_canopy"
    if any(w in low for w in ("tank", "water", "tower", "cistern", "reservoir")):
        return "water_tank_tower"
    if any(w in low for w in ("footpath", "sidewalk", "pavement", "walkway", "slab on grade", "winkler")):
        return "footpath_civil"
    if any(w in low for w in ("culvert", "bridge", "drainage", "crossing")):
        return "culvert_bridge"
    if any(w in low for w in ("warehouse", "portal", "shed", "hangar", "factory", "workshop")):
        return "warehouse_steel"
    if any(w in low for w in ("storey", "story", "multi-storey", "multistorey", "apartment", "block", "building")):
        return "multistorey_rc"
    if any(w in low for w in ("retaining", "basement", "wall")):
        return "retaining_structure"
    return "general_structural"


def _extract_si_hints(brief: str) -> dict[str, Any]:
    hints: dict[str, Any] = {}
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

    m_height = re.search(r"(\d+(?:\.\d+)?)\s*m\s*(?:high|tall|height|elevation|tower)?", brief, re.IGNORECASE)
    if m_height:
        val = float(m_height.group(1))
        if 1.0 <= val <= 60.0:
            hints["height_m"] = val
            hints["span_mm"] = int(round(val * 1000.0))

    m_fc = re.search(r"(?:c|fck|f'?c)\s*[-:]?\s*(\d{2})\b", brief, re.IGNORECASE)
    if m_fc:
        hints["fc_mpa"] = float(m_fc.group(1))
    return hints


def _deterministic_inquiry(
    brief: str,
    answers: dict[str, Any],
    citations: list[dict[str, Any]],
) -> dict[str, Any]:
    typology = _detect_typology(brief)
    hints = _extract_si_hints(brief)
    ke_status = get_kenya_code_status()
    governing_codes = list(ke_status.get("active_codes", []))

    def _ans(key: str, default: Any) -> tuple[Any, str]:
        if key in answers and answers[key] not in (None, ""):
            return answers[key], "user_answer"
        return default, "eurocode_default"

    questions: list[dict[str, Any]] = []
    si_parameters: list[dict[str, Any]] = []
    recommended_recipe: str | None = None

    if typology == "steel_canopy":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Canopy Roofs §7.3)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1993-1-2:2005 (Structural Fire Design)",
            "EN 1993-1-8:2005 (Moment Connections & Base Plates)",
        ])
        recommended_recipe = None
        col_sp_val, col_sp_src = _ans("column_spacing_mm", hints.get("span_mm", 12000))
        clear_h_val, clear_h_src = _ans("clear_height_mm", 5500)
        wid_val, wid_src = _ans("canopy_width_mm", 8000)
        cant_val, cant_src = _ans("cantilever_mm", 2500)
        fy_val, fy_src = _ans("fy_mpa", 355)
        soil_val, soil_src = _ans("q_allow_kpa", 300)
        wind_val, wind_src = _ans("vb0_m_s", 30)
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
            {
                "id": "column_spacing_mm",
                "question": "What longitudinal column spacing (mm) is required along the pump islands?",
                "eurocode_basis": "EN 1993-1-1 §6.2 & §7.2 (Longitudinal spine girder bending & L/250 deflection)",
                "why_it_matters": "Governs primary longitudinal girder depth, purlin spacing, and foundation reaction.",
                "suggested_si_default": 12000,
                "unit": "mm",
                "options": ["8000", "10000", "12000", "15000"],
            },
            {
                "id": "clear_height_mm",
                "question": "What minimum clear headroom (mm) is required from forecourt slab to canopy soffit?",
                "eurocode_basis": "Kenya National Building Code 2024 & EN 1993-1-1 §6.3 (Column buckling length)",
                "why_it_matters": "Sets tanker clearance and effective buckling length of cantilever/portal columns.",
                "suggested_si_default": 5500,
                "unit": "mm",
                "options": ["4800", "5200", "5500", "6000"],
            },
            {
                "id": "canopy_width_mm",
                "question": "What is the main transverse bay width (mm) between column lines (or spine width)?",
                "eurocode_basis": "EN 1993-1-1 §6.2 (Transverse rafter span & portal action)",
                "why_it_matters": "Determines rafter section size and transverse wind moment.",
                "suggested_si_default": 8000,
                "unit": "mm",
                "options": ["6000", "8000", "10000", "12000"],
            },
            {
                "id": "cantilever_mm",
                "question": "What eaves cantilever overhang (mm) is required beyond the outer columns?",
                "eurocode_basis": "EN 1991-1-4 §7.3 (Canopy roof net pressure & uplift coefficients)",
                "why_it_matters": "Cantilever overhangs experience high peak wind uplift and tip deflection (L/180).",
                "suggested_si_default": 2500,
                "unit": "mm",
                "options": ["1500", "2500", "3000", "4000"],
            },
            {
                "id": "fy_mpa",
                "question": "Confirm structural steel grade yield strength f_y (MPa)?",
                "eurocode_basis": "EN 1993-1-1 Table 3.1 (S275 = 275 MPa, S355 = 355 MPa)",
                "why_it_matters": "Higher-strength S355 reduces member weight on long 12 m spans and cantilevers.",
                "suggested_si_default": 355,
                "unit": "MPa",
                "options": ["275", "355"],
            },
            {
                "id": "vb0_m_s",
                "question": "What is the site basic wind velocity v_b,0 (m/s)?",
                "eurocode_basis": "EN 1991-1-4 §4.2 & §7.3 (Free-standing canopy uplift & drag)",
                "why_it_matters": "Governs net uplift reversal on roof purlins, rafters, and holding-down bolts.",
                "suggested_si_default": 30,
                "unit": "m/s",
                "options": ["24", "26", "30", "34"],
            },
            {
                "id": "q_allow_kpa",
                "question": "What is the allowable soil bearing capacity q_allow (kPa) at founding level?",
                "eurocode_basis": "EN 1997-1 §6.5 (Pad footing bearing & overturning stability)",
                "why_it_matters": "Sets pad footing dimensions under combined wind overturning and axial load.",
                "suggested_si_default": 300,
                "unit": "kPa",
                "options": ["150", "200", "250", "300"],
            },
            {
                "id": "fire_rating",
                "question": "What structural fire resistance rating is required for the fuel forecourt canopy?",
                "eurocode_basis": "EN 1993-1-2 §4.2 & Kenya Building Code 2024 Fire Safety",
                "why_it_matters": "Determines intumescent coating thickness or critical steel temperature check.",
                "suggested_si_default": "R60",
                "unit": "enum",
                "options": ["R30", "R60", "R90"],
            },
        ]
        si_parameters = [
            {"key": "column_spacing_mm", "label": "Column Spacing", "unit": "mm", "value": col_sp_val, "source": col_sp_src, "rationale": "Longitudinal bay spacing along pump islands."},
            {"key": "clear_height_mm", "label": "Clear Headroom", "unit": "mm", "value": clear_h_val, "source": clear_h_src, "rationale": "Tanker clearance above forecourt slab."},
            {"key": "canopy_width_mm", "label": "Main Canopy Width", "unit": "mm", "value": wid_val, "source": wid_src, "rationale": "Transverse frame span."},
            {"key": "cantilever_mm", "label": "Eaves Cantilever", "unit": "mm", "value": cant_val, "source": cant_src, "rationale": "EN 1991-1-4 §7.3 overhang uplift zone."},
            {"key": "roof_slope_deg", "label": "Roof Drainage Slope", "unit": "deg", "value": slope_val, "source": slope_src, "rationale": "Minimum fall for rainwater runoff."},
            {"key": "fy_mpa", "label": "Steel Yield Strength (fy)", "unit": "MPa", "value": fy_val, "source": fy_src, "rationale": "EN 1993-1-1 Table 3.1 steel grade."},
            {"key": "vb0_m_s", "label": "Basic Wind Velocity (vb,0)", "unit": "m/s", "value": wind_val, "source": wind_src, "rationale": "EN 1991-1-4 §4.2 wind action basis."},
            {"key": "wind_pressure_kpa", "label": "Basic Wind Pressure (qb)", "unit": "kPa", "value": qb_kpa, "source": "derived_si", "rationale": "EN 1991-1-4 §4.5: qb = 0.5 × 1.25 × vb,0²."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 pad footing bearing."},
            {"key": "fire_rating", "label": "Fire Resistance Rating", "unit": "enum", "value": fire_val, "source": fire_src, "rationale": "EN 1993-1-2 forecourt fire protection."},
        ]

    elif typology == "water_tank_tower":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Structures)",
            "EN 1991-4:2006 (Actions on Silos and Tanks)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1998-1:2004 / EN 1998-6 (Seismic Design of Towers & Tanks)",
        ])
        recommended_recipe = "rc_pad_footing"
        occ = hints.get("occupants", 6)
        default_vol = hints.get("tank_volume_m3", round(max(2.0, occ * 0.5), 1))  # 500 L/person buffer
        vol_val, vol_src = _ans("tank_volume_m3", default_vol)
        elev_val, elev_src = _ans("tower_height_mm", int(round(hints.get("height_m", 6.0) * 1000)))
        soil_val, soil_src = _ans("q_allow_kpa", 150)
        wind_val, wind_src = _ans("vb0_m_s", 24)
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
            {
                "id": "tank_volume_m3",
                "question": f"What total storage capacity (m³) should the elevated tank hold for the {occ}-person household?",
                "eurocode_basis": "EN 1991-4 §2 / EN 1990 §4.1.2 (Variable liquid action Q_k)",
                "why_it_matters": "Determines characteristic water weight (9.81 kN/m³) and seismic mass at the tower head.",
                "suggested_si_default": default_vol,
                "unit": "m³",
                "options": ["2.0", "3.0", "5.0", "10.0"],
            },
            {
                "id": "tower_height_mm",
                "question": "What clear elevation (mm) is required from ground level to the tank soffit for gravity head?",
                "eurocode_basis": "EN 1991-1-4 §7.3 & EN 1998-6 (Slender tower wind & seismic overturning)",
                "why_it_matters": "Controls overturning moment arm at the base, leg buckling slenderness, and foundation uplift.",
                "suggested_si_default": 6000,
                "unit": "mm",
                "options": ["4500", "6000", "7500", "9000"],
            },
            {
                "id": "q_allow_kpa",
                "question": "What is the site allowable soil bearing pressure (kPa) — e.g. Isinya red/volcanic soil vs. expansive black cotton clay?",
                "eurocode_basis": "EN 1997-1 §6.5 & Kenya Building Code 2024 Part VI",
                "why_it_matters": "Expansive black cotton soils require deeper founding or pad/pile replacement to prevent differential settlement.",
                "suggested_si_default": 150,
                "unit": "kPa",
                "options": ["100", "150", "200", "250"],
            },
            {
                "id": "tower_frame_material",
                "question": "Which structural framing system will support the tank?",
                "eurocode_basis": "EN 1993-1-1 (Steel) vs. KS EN 1992-1-1 (Reinforced Concrete)",
                "why_it_matters": "Governs self-weight, lateral bracing details, and base-plate vs. RC stub anchorage.",
                "suggested_si_default": "Braced Structural Steel (S275)",
                "unit": "enum",
                "options": ["Braced Structural Steel (S275)", "Reinforced Concrete Frame (C25/30)"],
            },
            {
                "id": "vb0_m_s",
                "question": "Confirm fundamental basic wind velocity v_b,0 (m/s) for the open plateau exposure?",
                "eurocode_basis": "EN 1991-1-4 §4.2 (Peak velocity pressure q_p(z))",
                "why_it_matters": "Exposed plains experience unobstructed wind gusts acting on the tank and tower.",
                "suggested_si_default": 24,
                "unit": "m/s",
                "options": ["22", "24", "26", "28"],
            },
            {
                "id": "fc_mpa",
                "question": "What characteristic concrete strength f_ck (MPa) should be used for the pad footings?",
                "eurocode_basis": "KS EN 1992-1-1 Table 3.1 / NA:2025 (Ground contact durability)",
                "why_it_matters": "Governs foundation punching shear, anchor bolt pullout, and durability in soil.",
                "suggested_si_default": 25,
                "unit": "MPa",
                "options": ["25", "30", "35"],
            },
        ]

        si_parameters = [
            {"key": "tank_volume_m3", "label": "Tank Storage Volume", "unit": "m³", "value": vol_val, "source": "brief" if "tank_volume_m3" in hints else vol_src, "rationale": "EN 1991-4 characteristic liquid storage volume (1 m³ = 1,000 L)."},
            {"key": "P_live_kn", "label": "Characteristic Water Load (Qk)", "unit": "kN", "value": water_kn, "source": "derived_si", "rationale": "EN 1991-1-1 Annex A: unit weight of water = 9.81 kN/m³ × tank volume."},
            {"key": "tower_height_mm", "label": "Tower Clear Height", "unit": "mm", "value": elev_val, "source": "brief" if "height_m" in hints else elev_src, "rationale": "Gravity head elevation above finished ground level."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 presumed bearing resistance for pad sizing."},
            {"key": "fc_mpa", "label": "Foundation Concrete (fck)", "unit": "MPa", "value": fc_val, "source": fc_src, "rationale": "KS EN 1992-1-1 Table 3.1 / NA:2025 minimum structural grade C25/30."},
            {"key": "vb0_m_s", "label": "Basic Wind Velocity (vb,0)", "unit": "m/s", "value": wind_val, "source": wind_src, "rationale": "EN 1991-1-4 §4.2 open-terrain wind action basis."},
            {"key": "wind_pressure_kpa", "label": "Basic Wind Pressure (qb)", "unit": "kPa", "value": qb_kpa, "source": "derived_si", "rationale": "EN 1991-1-4 §4.5: qb = 0.5 × 1.25 kg/m³ × vb,0²."},
            {"key": "tower_frame_material", "label": "Tower Framing System", "unit": "enum", "value": frame_val, "source": frame_src, "rationale": "Governs EN 1993-1-1 steel vs. EN 1992-1-1 RC member checks."},
        ]

    elif typology == "footpath_civil":
        governing_codes.extend([
            "EN 1991-2:2003 (Pedestrian & Light Maintenance Loads)",
            "EN 1997-1:2004 (Geotechnical Subgrade & Bearing)",
            "Kenya Roads Design Manual Part III (Pavement & Footpath)",
        ])
        recommended_recipe = None
        len_val, len_src = _ans("footpath_length_mm", hints.get("span_mm", 12000))
        wid_val, wid_src = _ans("footpath_width_mm", 2000)
        t_val, t_src = _ans("slab_thickness_mm", 150)
        ks_val, ks_src = _ans("subgrade_ks_kn_m3", 20000)
        q_val, q_src = _ans("q_allow_kpa", 100)
        ped_val, ped_src = _ans("live_load_kpa", 5.0)
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 25))
        project_summary = (
            f"Concrete pedestrian footpath slab-on-grade ({len_val} mm × {wid_val} mm × {t_val} mm thick) "
            f"on Winkler subgrade (k_s = {ks_val} kN/m³, q_allow = {q_val} kPa) with {ped_val} kPa pedestrian loading."
        )
        questions = [
            {
                "id": "footpath_width_mm",
                "question": "What clear footpath width (mm) is required between precast kerbs?",
                "eurocode_basis": "Kenya Roads Design Manual / EN 1991-2 §5.3.2",
                "why_it_matters": "Governs transverse slab bending, kerb spacing, and pedestrian capacity.",
                "suggested_si_default": 2000,
                "unit": "mm",
                "options": ["1500", "2000", "2500", "3000"],
            },
            {
                "id": "slab_thickness_mm",
                "question": "What concrete footpath slab thickness (mm) is proposed?",
                "eurocode_basis": "KS EN 1992-1-1:2004/NA:2025 §6.1 & §7.3 (Crack control)",
                "why_it_matters": "Controls flexural capacity under wheel/pedestrian loads and shrinkage cracking.",
                "suggested_si_default": 150,
                "unit": "mm",
                "options": ["125", "150", "175", "200"],
            },
            {
                "id": "subgrade_ks_kn_m3",
                "question": "What is the compacted subgrade modulus k_s (kN/m³) — e.g. 15,000 for stiff clay, 30,000 for murram/granular sub-base?",
                "eurocode_basis": "EN 1997-1 §6.5 (Winkler elastic subgrade reaction)",
                "why_it_matters": "Determines elastic slab settlement and Westergaard flexural moments.",
                "suggested_si_default": 20000,
                "unit": "kN/m³",
                "options": ["12000", "20000", "30000", "45000"],
            },
        ]
        si_parameters = [
            {"key": "footpath_length_mm", "label": "Footpath Segment Length", "unit": "mm", "value": len_val, "source": len_src, "rationale": "Expansion joint spacing / panel length."},
            {"key": "footpath_width_mm", "label": "Footpath Clear Width", "unit": "mm", "value": wid_val, "source": wid_src, "rationale": "Pedestrian corridor width between kerbs."},
            {"key": "slab_thickness_mm", "label": "Concrete Slab Thickness", "unit": "mm", "value": t_val, "source": t_src, "rationale": "KS EN 1992-1-1 slab-on-grade thickness."},
            {"key": "subgrade_ks_kn_m3", "label": "Winkler Subgrade Modulus (ks)", "unit": "kN/m³", "value": ks_val, "source": ks_src, "rationale": "EN 1997-1 subgrade spring stiffness."},
            {"key": "q_allow_kpa", "label": "Allowable Subgrade Bearing", "unit": "kPa", "value": q_val, "source": q_src, "rationale": "EN 1997-1 §6.5 soil bearing limit."},
            {"key": "live_load_kpa", "label": "Pedestrian / Maintenance Load", "unit": "kPa", "value": ped_val, "source": ped_src, "rationale": "EN 1991-2 §5.3.2 footway loading."},
            {"key": "fc_mpa", "label": "Concrete Strength (fck)", "unit": "MPa", "value": fc_val, "source": fc_src, "rationale": "C25/30 concrete for external XC4 exposure."},
        ]

    elif typology == "culvert_bridge":
        governing_codes.extend([
            "EN 1991-2:2003 (Traffic Loads on Bridges)",
            "EN 1992-2:2005 (Concrete Bridges — Design and Detailing)",
        ])
        is_stream_bridge = "bridge" in brief.lower() or "stream" in brief.lower()
        recommended_recipe = None
        default_span = hints.get("span_mm", 3000)
        span_val, span_src = _ans("clear_span_mm", default_span)
        width_val, width_src = _ans("carriageway_width_mm", 4500 if is_stream_bridge else 6000)
        h_val, h_src = _ans("clear_height_mm", 2200 if is_stream_bridge else 2000)
        freeboard_val, freeboard_src = _ans("freeboard_mm", 600)
        traffic_val, traffic_src = _ans("traffic_load_model", "EN 1991-2 LM1 (300 kN Tandem + 9.0 kPa)")
        soil_val, soil_src = _ans("q_allow_kpa", 180)
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 30))
        project_summary = (
            f"{'Stream road bridge' if is_stream_bridge else 'RC box culvert'} "
            f"({span_val} mm clear span × {width_val} mm carriageway width × {h_val} mm clearance, "
            f"{freeboard_val} mm flood freeboard, q_allow = {soil_val} kPa) designed for {traffic_val}, "
            f"EN 1997-1 abutment bearing/scour, and KS EN 1992-1-1 / EN 1992-2 durability."
        )
        questions = [
            {
                "id": "clear_span_mm",
                "question": "What clear hydraulic span (mm) is required between abutment faces?",
                "eurocode_basis": "EN 1992-2 & EN 1991-2 §4.3 (LM1 axle load distribution)",
                "why_it_matters": "Controls deck slab/girder bending moment, shear, and abutment spacing.",
                "suggested_si_default": default_span,
                "unit": "mm",
                "options": ["3000", "4500", "6000", "9000"],
            },
            {
                "id": "carriageway_width_mm",
                "question": "What overall carriageway / deck width (mm) is required (single-lane 4500 mm vs. two-lane 7000 mm)?",
                "eurocode_basis": "EN 1991-2 §4.2.3 (Notional traffic lanes) & Kenya Roads Design Manual",
                "why_it_matters": "Sets the number of notional LM1 traffic lanes and transverse deck distribution.",
                "suggested_si_default": 4500 if is_stream_bridge else 6000,
                "unit": "mm",
                "options": ["3500", "4500", "6000", "7000"],
            },
            {
                "id": "clear_height_mm",
                "question": "What vertical waterway clearance (mm) is required from stream bed to soffit?",
                "eurocode_basis": "EN 1997-1 §9 (Abutment wall lateral earth pressure & hydraulic opening)",
                "why_it_matters": "Determines abutment stem height, overturning moment, and flood capacity.",
                "suggested_si_default": 2200 if is_stream_bridge else 2000,
                "unit": "mm",
                "options": ["1500", "2200", "3000", "3500"],
            },
            {
                "id": "q_allow_kpa",
                "question": "What is the stream-bed founding allowable soil bearing pressure (kPa)?",
                "eurocode_basis": "EN 1997-1 §6.5 (Abutment footing bearing & scour protection)",
                "why_it_matters": "Verifies abutment footing bearing under combined dead, LM1 traffic, and earth pressure.",
                "suggested_si_default": 180,
                "unit": "kPa",
                "options": ["120", "150", "180", "250"],
            },
            {
                "id": "scour_depth_mm",
                "question": "What founding depth below stream bed (mm) is required for scour protection?",
                "eurocode_basis": "Kenya Roads Design Manual & EN 1997-1 §6.5 (Hydraulic scour)",
                "why_it_matters": "Prevents undermining of abutment footings during peak seasonal floods.",
                "suggested_si_default": 1200,
                "unit": "mm",
                "options": ["800", "1000", "1200", "1500"],
            },
            {
                "id": "fc_mpa",
                "question": "Confirm concrete strength grade f_ck (MPa) for the bridge deck and abutments?",
                "eurocode_basis": "EN 1992-2 & KS EN 1992-1-1 Table 3.1 (XC4/XS1 exposure)",
                "why_it_matters": "Controls deck flexural/shear capacity and reinforcement corrosion durability.",
                "suggested_si_default": 30,
                "unit": "MPa",
                "options": ["25", "30", "35", "40"],
            },
        ]
        si_parameters = [
            {"key": "clear_span_mm", "label": "Clear Bridge Span", "unit": "mm", "value": span_val, "source": "brief" if "span_mm" in hints else span_src, "rationale": "EN 1992-2 deck design span."},
            {"key": "carriageway_width_mm", "label": "Carriageway Width", "unit": "mm", "value": width_val, "source": width_src, "rationale": "EN 1991-2 §4.2.3 notional lane width."},
            {"key": "clear_height_mm", "label": "Waterway Clearance", "unit": "mm", "value": h_val, "source": h_src, "rationale": "Hydraulic opening height above stream bed."},
            {"key": "freeboard_mm", "label": "Flood Freeboard", "unit": "mm", "value": freeboard_val, "source": freeboard_src, "rationale": "Clearance above design flood level."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 abutment bearing check."},
            {"key": "fc_mpa", "label": "Concrete Strength (fck)", "unit": "MPa", "value": fc_val, "source": fc_src, "rationale": "KS EN 1992-1-1 / EN 1992-2 minimum C30/37 for XC4/XS1 exposure."},
            {"key": "traffic_load_model", "label": "Traffic Load Model", "unit": "enum", "value": traffic_val, "source": traffic_src, "rationale": "EN 1991-2 Load Model 1 (LM1) highway/rural bridge loading."},
        ]

    elif typology == "warehouse_steel":
        governing_codes.extend([
            "EN 1991-1-4:2005 (Wind Actions on Structures)",
            "EN 1993-1-1:2005 (Design of Steel Structures)",
            "EN 1993-1-8:2005 (Design of Joints & Base Plates)",
        ])
        recommended_recipe = "steel_base_plate"
        span_val, span_src = _ans("clear_span_mm", 15000)
        eaves_val, eaves_src = _ans("eaves_height_mm", 6000)
        bay_val, bay_src = _ans("truss_spacing_mm", 6000)
        soil_val, soil_src = _ans("q_allow_kpa", 180)
        project_summary = (
            f"Single-storey steel portal/truss warehouse ({span_val} mm span, {eaves_val} mm eaves) "
            f"governed by EN 1991-1-4 wind uplift, EN 1993-1-1 member stability, and EN 1993-1-8 base plates."
        )
        questions = [
            {
                "id": "clear_span_mm",
                "question": "What is the clear portal frame / roof truss span (mm) between column centerlines?",
                "eurocode_basis": "EN 1993-1-1 §6.3 (Lateral-torsional buckling & deflection limits)",
                "why_it_matters": "Controls rafter section depth, SLS deflection (L/200–L/360), and foundation horizontal thrust.",
                "suggested_si_default": 15000,
                "unit": "mm",
                "options": ["12000", "15000", "18000", "24000"],
            },
            {
                "id": "eaves_height_mm",
                "question": "What clear eaves height (mm) is required for racking/forklift clearance?",
                "eurocode_basis": "EN 1991-1-4 §7.2 (External wind pressure coefficients on walls/roofs)",
                "why_it_matters": "Drives column slenderness, wind overturning moment, and anchor bolt tension.",
                "suggested_si_default": 6000,
                "unit": "mm",
                "options": ["4500", "6000", "7500", "9000"],
            },
            {
                "id": "truss_spacing_mm",
                "question": "What bay spacing (mm) between primary portal frames is preferred?",
                "eurocode_basis": "EN 1991-1-1 & EN 1993-1-1 (Tributary roof area & purlin span)",
                "why_it_matters": "Sets tributary wind/dead load per frame and cold-formed purlin sizing.",
                "suggested_si_default": 6000,
                "unit": "mm",
                "options": ["4500", "5000", "6000", "7500"],
            },
            {
                "id": "q_allow_kpa",
                "question": "What is the geotechnical allowable soil bearing pressure (kPa)?",
                "eurocode_basis": "EN 1997-1 §6.5 (Spread foundations)",
                "why_it_matters": "Sizes the RC pad footings supporting the steel base plates.",
                "suggested_si_default": 180,
                "unit": "kPa",
                "options": ["120", "150", "180", "250"],
            },
        ]
        si_parameters = [
            {"key": "clear_span_mm", "label": "Portal Clear Span", "unit": "mm", "value": span_val, "source": span_src, "rationale": "EN 1993-1-1 primary frame span."},
            {"key": "eaves_height_mm", "label": "Eaves Height", "unit": "mm", "value": eaves_val, "source": eaves_src, "rationale": "EN 1991-1-4 reference height z_e."},
            {"key": "truss_spacing_mm", "label": "Frame Bay Spacing", "unit": "mm", "value": bay_val, "source": bay_src, "rationale": "Tributary spacing for purlins and columns."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 pad foundation check."},
            {"key": "fy_plate_mpa", "label": "Steel Yield Strength (fy)", "unit": "MPa", "value": 275, "source": "eurocode_default", "rationale": "EN 1993-1-1 Table 3.1 Grade S275 structural steel."},
        ]

    elif typology == "multistorey_rc":
        governing_codes.extend([
            "EN 1991-1-1:2002 (Imposed Loads on Buildings)",
            "EN 1998-1:2004 (Seismic Design of Concrete Buildings)",
        ])
        recommended_recipe = "rc_column"
        live_val, live_src = _ans("live_load_kpa", 2.0)
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 30))
        h_val, h_src = _ans("clear_height_mm", 3000)
        soil_val, soil_src = _ans("q_allow_kpa", 200)
        project_summary = (
            "Multi-storey reinforced concrete frame governed by EN 1990 ULS/SLS combinations, "
            "EN 1991-1-1 floor imposed loads, KS EN 1992-1-1 detailing, and EN 1998-1 seismic confinement."
        )
        questions = [
            {
                "id": "live_load_kpa",
                "question": "What building occupancy category / floor imposed load q_k (kPa) applies?",
                "eurocode_basis": "EN 1991-1-1 Table 6.1 & 6.2 (Category A: 1.5–2.0 kPa; Category B Office: 2.5–3.0 kPa)",
                "why_it_matters": "Directly scales ULS factored gravity load (1.50 Q_k) on slabs, beams, and columns.",
                "suggested_si_default": 2.0,
                "unit": "kPa",
                "options": ["1.5", "2.0", "3.0", "4.0"],
            },
            {
                "id": "fc_mpa",
                "question": "What characteristic concrete cylinder strength f_ck (MPa) is specified for columns?",
                "eurocode_basis": "KS EN 1992-1-1 Table 3.1 / NA:2025 (C25/30 or C30/37)",
                "why_it_matters": "Controls axial column capacity, bond/lap lengths, and durability cover.",
                "suggested_si_default": 30,
                "unit": "MPa",
                "options": ["25", "30", "35", "40"],
            },
            {
                "id": "clear_height_mm",
                "question": "What is the typical clear storey height (mm) from floor slab to beam soffit?",
                "eurocode_basis": "EN 1992-1-1 §5.8 (Column slenderness) & EN 1998-1 §5.4.3.2 (Confinement zones)",
                "why_it_matters": "Determines column buckling slenderness and end confinement zone length l_o.",
                "suggested_si_default": 3000,
                "unit": "mm",
                "options": ["2800", "3000", "3200", "3600"],
            },
            {
                "id": "q_allow_kpa",
                "question": "What allowable bearing pressure (kPa) was established by the geotechnical investigation?",
                "eurocode_basis": "EN 1997-1 §6.5 (Spread & combined foundations)",
                "why_it_matters": "Determines whether isolated pad footings suffice or combined/raft footings are required.",
                "suggested_si_default": 200,
                "unit": "kPa",
                "options": ["150", "200", "250", "300"],
            },
        ]
        si_parameters = [
            {"key": "live_load_kpa", "label": "Floor Imposed Load (qk)", "unit": "kPa", "value": live_val, "source": live_src, "rationale": "EN 1991-1-1 Table 6.2 imposed floor action."},
            {"key": "fc_mpa", "label": "Concrete Strength (fck)", "unit": "MPa", "value": fc_val, "source": fc_src, "rationale": "KS EN 1992-1-1 cylinder strength (gamma_c = 1.50)."},
            {"key": "fy_mpa", "label": "Steel Yield Strength (fyk)", "unit": "MPa", "value": 500, "source": "eurocode_default", "rationale": "KS EN 1992-1-1 Class B500B ribbed reinforcement (gamma_s = 1.15)."},
            {"key": "clear_height_mm", "label": "Clear Storey Height", "unit": "mm", "value": h_val, "source": h_src, "rationale": "EN 1992-1-1 §5.8 slenderness check."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 foundation sizing."},
        ]

    else:
        recommended_recipe = "retaining_wall" if typology == "retaining_structure" else "rc_pad_footing"
        fc_val, fc_src = _ans("fc_mpa", hints.get("fc_mpa", 25))
        soil_val, soil_src = _ans("q_allow_kpa", 150)
        cover_val, cover_src = _ans("cover_mm", 40)
        project_summary = (
            "Eurocode-aligned SI metric structural design basis under EN 1990, KS EN 1992-1-1:2004/NA:2025, "
            "EN 1997-1, and Kenya National Building Code 2024."
        )
        questions = [
            {
                "id": "q_allow_kpa",
                "question": "What is the site allowable soil bearing pressure q_allow (kPa)?",
                "eurocode_basis": "EN 1997-1 §6.5 (Geotechnical bearing resistance)",
                "why_it_matters": "Governs footing plan area and settlement control.",
                "suggested_si_default": 150,
                "unit": "kPa",
                "options": ["100", "150", "200", "250"],
            },
            {
                "id": "fc_mpa",
                "question": "What characteristic concrete strength f_ck (MPa) is required?",
                "eurocode_basis": "KS EN 1992-1-1 Table 3.1 / NA:2025",
                "why_it_matters": "Sets flexural/shear capacity and minimum durability exposure grade.",
                "suggested_si_default": 25,
                "unit": "MPa",
                "options": ["25", "30", "35", "40"],
            },
            {
                "id": "cover_mm",
                "question": "Confirm nominal concrete cover c_nom (mm) for the site exposure class?",
                "eurocode_basis": "KS EN 1992-1-1 §4.4.1 (XC3/XC4 exposed = 40 mm; against earth = 75 mm)",
                "why_it_matters": "Protects reinforcement against carbonation and moisture ingress.",
                "suggested_si_default": 40,
                "unit": "mm",
                "options": ["25", "40", "50", "75"],
            },
        ]
        si_parameters = [
            {"key": "fc_mpa", "label": "Concrete Strength (fck)", "unit": "MPa", "value": fc_val, "source": fc_src, "rationale": "KS EN 1992-1-1 characteristic cylinder strength."},
            {"key": "fy_mpa", "label": "Steel Yield Strength (fyk)", "unit": "MPa", "value": 500, "source": "eurocode_default", "rationale": "BS 8666 / KS EN 1992-1-1 Grade B500B."},
            {"key": "q_allow_kpa", "label": "Allowable Bearing Pressure", "unit": "kPa", "value": soil_val, "source": soil_src, "rationale": "EN 1997-1 §6.5 bearing check."},
            {"key": "cover_mm", "label": "Nominal Cover (cnom)", "unit": "mm", "value": cover_val, "source": cover_src, "rationale": "EN 1992-1-1 §4.4.1 durability cover."},
        ]

    # Deduplicate governing codes preserving order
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
            "Click 'Promote SI Params -> Workbench' to populate the CAD parameter grid, then run 'Build & Self-Repair'.",
        ]
        if open_questions
        else [
            "All primary Eurocode inquiry parameters are confirmed.",
            "Click 'Promote SI Params -> Workbench' and run 'Build & Self-Repair' to generate 3D B-Rep, 2D DXF, and BBS.",
        ]
    )

    return {
        "project_summary": project_summary,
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
) -> dict[str, Any]:
    ke_status = get_kenya_code_status()
    governing = raw.get("governing_codes")
    if not isinstance(governing, list) or not governing:
        governing = list(ke_status.get("active_codes", []))
    else:
        governing = [str(c) for c in governing if str(c).strip()]

    questions: list[dict[str, Any]] = []
    for idx, q in enumerate(raw.get("questions") or []):
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or f"q_{idx + 1}").strip()
        opts = q.get("options")
        questions.append(
            {
                "id": qid,
                "question": str(q.get("question") or "").strip(),
                "eurocode_basis": str(q.get("eurocode_basis") or "EN 1990 / KS EN 1992-1-1").strip(),
                "why_it_matters": str(q.get("why_it_matters") or "").strip(),
                "suggested_si_default": q.get("suggested_si_default"),
                "unit": str(q.get("unit") or "val").strip(),
                "options": [str(o) for o in opts] if isinstance(opts, list) else [],
            }
        )

    si_parameters: list[dict[str, Any]] = []
    for p in raw.get("si_parameters") or []:
        if not isinstance(p, dict) or not p.get("key"):
            continue
        si_parameters.append(
            {
                "key": str(p["key"]).strip(),
                "label": str(p.get("label") or p["key"]).strip(),
                "unit": str(p.get("unit") or "val").strip(),
                "value": p.get("value"),
                "source": str(p.get("source") or "eurocode_default").strip(),
                "rationale": str(p.get("rationale") or "").strip(),
            }
        )

    open_questions = [
        q["id"] for q in questions
        if q["id"] not in answers or answers.get(q["id"]) in (None, "")
    ]

    next_steps = raw.get("next_steps")
    if not isinstance(next_steps, list) or not next_steps:
        next_steps = [
            "Review synthesized SI parameters and retrieved Eurocode clauses.",
            "Click 'Promote SI Params -> Workbench' to apply parameters and run 'Build & Self-Repair'.",
        ]

    return {
        "project_summary": str(raw.get("project_summary") or "").strip(),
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
        out.append(
            {
                "id": qid,
                "question": q.get("question", ""),
                "eurocode_basis": q.get("eurocode_basis", ""),
                "unit": q.get("unit", "val"),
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
    q_map = {str(q.get("id")): q for q in questions if q.get("id")}
    seen: set[str] = set()
    updated: list[dict[str, Any]] = []
    for p in si_parameters:
        k = str(p.get("key") or "")
        if not k:
            continue
        seen.add(k)
        item = dict(p)
        if k in answers and answers[k] not in (None, ""):
            item["value"] = answers[k]
            item["source"] = "user_answer"
        updated.append(item)
    for k, v in answers.items():
        if v not in (None, "") and k not in seen:
            q = q_map.get(k, {})
            updated.append(
                {
                    "key": k,
                    "label": k.replace("_", " ").title(),
                    "unit": q.get("unit", "val"),
                    "value": v,
                    "source": "user_answer",
                    "rationale": q.get("eurocode_basis", "Confirmed by engineer"),
                }
            )
    return updated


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
    top_k: int = 4,
    corpus_dir: Path | str | None = None,
    index_dir: Path | str | None = None,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Run dynamic Eurocode RAG + BYOK LLM inquiry (with deterministic Eurocode fallback)."""
    clean_brief = (brief or "").strip()
    clean_answers = dict(answers or {})

    rag_query = _build_rag_query(clean_brief or "structural concrete steel foundation", clean_answers)
    citations = query_eurocodes(
        rag_query,
        top_k=top_k,
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        auto_index=True,
    )

    if citations:
        lines: list[str] = []
        total_chars = 0
        for c in citations:
            snippet = str(c.get("excerpt", "")).strip()
            if len(snippet) > 500:
                snippet = snippet[:497].rstrip() + "..."
            line = f"- [{c['doc_name']} | {c['clause_hint']} | p.{c['page']}]: {snippet}"
            if total_chars + len(line) > 2200:
                break
            lines.append(line)
            total_chars += len(line) + 1
        citations_block = "\n".join(lines)
    else:
        citations_block = "No local Eurocode PDFs/docs indexed yet; rely on EN 1990–EN 1998 and Kenya National Building Code 2024."

    prior_q_block = ""
    if existing_questions and not refresh_questions:
        prior_q_block = f"\nPRIOR QUESTIONS (PRESERVE EXACT IDS & ORDER):\n{json.dumps([{'id': q.get('id'), 'question': q.get('question')} for q in existing_questions if isinstance(q, dict)], ensure_ascii=False)}\n"

    user_prompt = (
        f"USER BRIEF:\n{clean_brief or '(No brief provided)'}\n\n"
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
        synthesized = _normalize_llm_payload(llm_res["data"], clean_answers, citations)
        mode = "llm"
        fallback_reason = None
    else:
        synthesized = _deterministic_inquiry(clean_brief, clean_answers, citations)
        mode = "deterministic_fallback"
        fallback_reason = llm_res.get("error")

    # Preserve existing question list on refinement unless user explicitly requested refresh
    questions = (
        list(existing_questions)
        if (existing_questions and not refresh_questions)
        else synthesized["questions"]
    )
    si_parameters = _apply_answers_to_si_parameters(synthesized["si_parameters"], questions, clean_answers)
    answered_questions = _build_answered_questions_list(questions, clean_answers)
    open_questions = [
        q["id"] for q in questions
        if q.get("id") not in clean_answers or clean_answers.get(q.get("id")) in (None, "")
    ]

    design_basis = {
        "project_summary": synthesized["project_summary"],
        "governing_codes": synthesized["governing_codes"],
        "retrieved_clauses": synthesized["retrieved_clauses"],
        "si_parameters": si_parameters,
        "answered_questions": answered_questions,
        "open_questions": open_questions,
        "next_steps": synthesized.get("next_steps", []),
        "recommended_recipe": synthesized.get("recommended_recipe"),
    }

    return {
        "mode": mode,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "fallback_reason": fallback_reason,
        "questions": questions,
        "answered_questions": answered_questions,
        "design_basis": design_basis,
        "citations": citations,
    }


synthesize_design_basis = run_eurocode_inquiry
