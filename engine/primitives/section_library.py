"""Pure-SI Cross-Section Library (EN 10025/10365/10219/10210, EN 1992, EN 338/1995, EN 1999, ISO 668)."""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field

from engine.member_profiles import solve_rect_profile


class SectionProps(BaseModel):
    """Canonical cross-section & material properties in pure SI (mm, mm^2, mm^4, mm^3, MPa, kg/m)."""

    name: str
    family: str
    section_type: str  # rect, circ, chs, rhs, i_section, channel, angle, tee, box
    material: str = "S275"
    width_mm: float
    depth_mm: float
    wall_thick_mm: float = 0.0
    flange_thick_mm: float = 0.0
    area_mm2: float
    iy_mm4: float
    iz_mm4: float
    j_mm4: float
    wy_el_mm3: float
    wz_el_mm3: float
    wy_pl_mm3: float
    wz_pl_mm3: float
    mass_kg_m: float
    e_mpa: float
    g_mpa: float
    nu: float
    fy_mpa: float
    is_steel: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---- Material Properties (MPa, kg/m^3) ----

def resolve_material_props(material: str | None) -> dict[str, Any]:
    mat_raw = (material or "S275").strip()
    mat = mat_raw.upper()
    if any(k in mat for k in ("6082", "6061", "ALUM", "EN AW")):
        fy = 250.0 if "6082" in mat else 240.0
        return {"name": mat_raw, "e_mpa": 70000.0, "nu": 0.33, "fy_mpa": fy, "density_kg_m3": 2700.0, "is_steel": False, "kind": "aluminium"}
    if any(k in mat for k in ("GL24", "GL28", "C16", "C24", "TIMBER", "WOOD")):
        if "GL28" in mat:
            e_mpa, fm_mpa, rho = 12600.0, 28.0, 420.0
        elif "GL24" in mat:
            e_mpa, fm_mpa, rho = 11500.0, 24.0, 385.0
        elif "C16" in mat:
            e_mpa, fm_mpa, rho = 8000.0, 16.0, 370.0
        else:
            e_mpa, fm_mpa, rho = 11000.0, 24.0, 420.0
        return {"name": mat_raw, "e_mpa": e_mpa, "nu": 0.30, "fy_mpa": fm_mpa, "density_kg_m3": rho, "is_steel": False, "kind": "timber"}
    if any(k in mat for k in ("C40", "C35", "C30", "C25", "C20", "C15", "RC", "CONC")):
        if "C40" in mat:
            e_mpa, fck = 35000.0, 40.0
        elif "C35" in mat:
            e_mpa, fck = 34000.0, 35.0
        elif "C30" in mat:
            e_mpa, fck = 33000.0, 30.0
        elif "C20" in mat:
            e_mpa, fck = 30000.0, 20.0
        else:
            e_mpa, fck = 31000.0, 25.0
        return {"name": mat_raw, "e_mpa": e_mpa, "nu": 0.20, "fy_mpa": fck, "density_kg_m3": 2548.0, "is_steel": False, "kind": "concrete"}
    if "S460" in mat:
        fy = 460.0
    elif "S355" in mat or "CORTEN" in mat:
        fy = 355.0
    elif "S235" in mat:
        fy = 235.0
    else:
        fy = 275.0
    return {"name": mat_raw, "e_mpa": 210000.0, "nu": 0.30, "fy_mpa": fy, "density_kg_m3": 7850.0, "is_steel": True, "kind": "steel"}


# ---- Tabulated European Steel Sections (EN 10365 / EN 10025 / EN 10219 / EN 10056) ----
# Tuple format for I/H/PFC: (h_mm, b_mm, tw_mm, tf_mm, A_mm2, Iy_mm4, Iz_mm4, Wy_pl_mm3, Wz_pl_mm3, J_mm4, mass_kg_m)

_IPE_TABLE: dict[str, tuple[float, ...]] = {
    "IPE 80": (80, 46, 3.8, 5.2, 764, 801400, 84900, 23200, 5820, 7000, 6.0),
    "IPE 100": (100, 55, 4.1, 5.7, 1032, 1710000, 159000, 39400, 9150, 12000, 8.1),
    "IPE 120": (120, 64, 4.4, 6.3, 1321, 3178000, 277000, 60700, 13600, 17400, 10.4),
    "IPE 140": (140, 73, 4.7, 6.9, 1643, 5412000, 449000, 88300, 19200, 24500, 12.9),
    "IPE 160": (160, 82, 5.0, 7.4, 2009, 8693000, 683000, 123900, 26100, 36000, 15.8),
    "IPE 180": (180, 91, 5.3, 8.0, 2395, 13170000, 1009000, 166400, 34600, 47900, 18.8),
    "IPE 200": (200, 100, 5.6, 8.5, 2848, 19430000, 1424000, 220600, 44600, 69800, 22.4),
    "IPE 220": (220, 110, 5.9, 9.2, 3337, 27720000, 2049000, 285400, 58100, 90700, 26.2),
    "IPE 240": (240, 120, 6.2, 9.8, 3912, 38920000, 2836000, 366600, 73900, 128800, 30.7),
    "IPE 270": (270, 135, 6.6, 10.2, 4594, 57900000, 4199000, 484000, 96900, 159400, 36.1),
    "IPE 300": (300, 150, 7.1, 10.7, 5381, 83560000, 6038000, 628400, 125200, 201200, 42.2),
    "IPE 330": (330, 160, 7.5, 11.5, 6261, 117700000, 7881000, 804300, 153700, 281500, 49.1),
    "IPE 360": (360, 170, 8.0, 12.7, 7273, 162700000, 10430000, 1019000, 191100, 373200, 57.1),
    "IPE 400": (400, 180, 8.6, 13.5, 8446, 231300000, 13180000, 1307000, 229000, 510800, 66.3),
    "IPE 450": (450, 190, 9.4, 14.6, 9882, 337400000, 16760000, 1702000, 276400, 668700, 77.6),
    "IPE 500": (500, 200, 10.2, 16.0, 11550, 482000000, 21420000, 2194000, 335900, 892900, 90.7),
    "IPE 550": (550, 210, 11.1, 17.2, 13440, 671200000, 26680000, 2787000, 400500, 1232000, 106.0),
    "IPE 600": (600, 220, 12.0, 19.0, 15600, 920800000, 33870000, 3512000, 485600, 1654000, 122.0),
}

_HEA_TABLE: dict[str, tuple[float, ...]] = {
    "HEA 100": (96, 100, 5.0, 8.0, 2124, 3492000, 1338000, 83010, 41140, 52400, 16.7),
    "HEA 120": (114, 120, 5.0, 8.0, 2534, 6062000, 2309000, 119500, 58850, 59900, 19.9),
    "HEA 140": (133, 140, 5.5, 8.5, 3142, 10330000, 3893000, 173500, 84850, 81300, 24.7),
    "HEA 160": (152, 160, 6.0, 9.0, 3877, 16730000, 6156000, 245100, 117600, 121900, 30.4),
    "HEA 180": (171, 180, 6.0, 9.5, 4525, 25100000, 9246000, 324900, 156500, 148000, 35.5),
    "HEA 200": (190, 200, 6.5, 10.0, 5383, 36920000, 13360000, 429500, 203800, 209800, 42.3),
    "HEA 220": (210, 220, 7.0, 11.0, 6434, 54100000, 19550000, 568500, 270600, 284600, 50.5),
    "HEA 240": (230, 240, 7.5, 12.0, 7684, 77630000, 27690000, 744600, 351700, 415500, 60.3),
    "HEA 260": (250, 260, 7.5, 12.5, 8682, 104500000, 36680000, 919800, 430200, 523700, 68.2),
    "HEA 280": (270, 280, 8.0, 13.0, 9726, 136700000, 47630000, 1112000, 518100, 621000, 76.4),
    "HEA 300": (290, 300, 8.5, 14.0, 11250, 182600000, 63100000, 1383000, 641200, 851700, 88.3),
    "HEA 320": (310, 300, 9.0, 15.5, 12440, 229300000, 69850000, 1628000, 709700, 1080000, 97.6),
    "HEA 360": (350, 300, 10.0, 17.5, 14280, 330900000, 78870000, 2088000, 802300, 1488000, 112.0),
    "HEA 400": (390, 300, 11.0, 19.0, 15900, 450700000, 85640000, 2562000, 872900, 1890000, 125.0),
    "HEA 450": (440, 300, 11.5, 21.0, 17800, 637200000, 94650000, 3216000, 965500, 2438000, 140.0),
    "HEA 500": (490, 300, 12.0, 23.0, 19750, 869700000, 103700000, 3949000, 1059000, 3093000, 155.0),
}

_HEB_TABLE: dict[str, tuple[float, ...]] = {
    "HEB 100": (100, 100, 6.0, 10.0, 2604, 4495000, 1673000, 104200, 51420, 92500, 20.4),
    "HEB 120": (120, 120, 6.5, 11.0, 3401, 8644000, 3175000, 165200, 80970, 138400, 26.7),
    "HEB 140": (140, 140, 7.0, 12.0, 4296, 15090000, 5497000, 245400, 119800, 200600, 33.7),
    "HEB 160": (160, 160, 8.0, 13.0, 5425, 24920000, 8892000, 354000, 170000, 312400, 42.6),
    "HEB 180": (180, 180, 8.5, 14.0, 6525, 38310000, 13630000, 481400, 231000, 421600, 51.2),
    "HEB 200": (200, 200, 9.0, 15.0, 7808, 56960000, 20030000, 642500, 305800, 592800, 61.3),
    "HEB 220": (220, 220, 9.5, 16.0, 9104, 80910000, 28430000, 827000, 393900, 765700, 71.5),
    "HEB 240": (240, 240, 10.0, 17.0, 10600, 112600000, 39230000, 1053000, 498400, 1027000, 83.2),
    "HEB 260": (260, 260, 10.0, 17.5, 11840, 149200000, 51350000, 1283000, 602200, 1238000, 93.0),
    "HEB 280": (280, 280, 10.5, 18.0, 13140, 192700000, 65950000, 1534000, 717600, 1437000, 103.0),
    "HEB 300": (300, 300, 11.0, 19.0, 14910, 251700000, 85630000, 1869000, 870100, 1850000, 117.0),
    "HEB 320": (320, 300, 11.5, 20.5, 16130, 308200000, 92390000, 2149000, 939100, 2251000, 127.0),
    "HEB 360": (360, 300, 12.5, 22.5, 18060, 431900000, 101400000, 2683000, 1032000, 2925000, 142.0),
    "HEB 400": (400, 300, 13.5, 24.0, 19780, 576800000, 108200000, 3232000, 1104000, 3557000, 155.0),
    "HEB 450": (450, 300, 14.0, 26.0, 21800, 798900000, 117200000, 3982000, 1198000, 4405000, 171.0),
    "HEB 500": (500, 300, 14.5, 28.0, 23860, 1072000000, 126200000, 4815000, 1292000, 5384000, 187.0),
}

_PFC_TABLE: dict[str, tuple[float, ...]] = {
    "PFC 100x50": (100, 50, 5.0, 8.5, 1300, 2080000, 323000, 48900, 16500, 25300, 10.2),
    "PFC 125x65": (125, 65, 5.5, 9.5, 1880, 4830000, 800000, 89900, 31000, 47200, 14.8),
    "PFC 150x75": (150, 75, 6.0, 10.0, 2280, 8610000, 1310000, 134000, 43800, 61000, 17.9),
    "PFC 180x75": (180, 75, 6.0, 10.5, 2590, 13700000, 1460000, 179000, 48400, 73400, 20.3),
    "PFC 200x75": (200, 75, 6.0, 12.5, 2980, 19600000, 1700000, 230000, 57100, 111000, 23.4),
    "PFC 230x75": (230, 75, 6.5, 12.5, 3270, 27500000, 1810000, 283000, 60700, 126000, 25.7),
    "PFC 260x75": (260, 75, 7.0, 12.0, 3510, 36200000, 1850000, 333000, 62000, 133000, 27.6),
    "PFC 300x90": (300, 90, 9.0, 15.5, 5270, 72200000, 4040000, 578000, 114000, 344000, 41.4),
    "PFC 380x100": (380, 100, 9.5, 17.5, 6870, 152000000, 6480000, 956000, 161000, 534000, 54.0),
}

# Equal angles: (leg_mm, t_mm, A_mm2, Iy_mm4, Iz_mm4, mass_kg_m)
_ANGLE_TABLE: dict[str, tuple[float, float, float, float, float, float]] = {
    "L 25x25x3": (25, 3.0, 142, 8000, 8000, 1.12),
    "L 30x30x3": (30, 3.0, 174, 14000, 14000, 1.36),
    "L 40x40x4": (40, 4.0, 308, 44700, 44700, 2.42),
    "L 50x50x5": (50, 5.0, 480, 110000, 110000, 3.77),
    "L 60x60x6": (60, 6.0, 691, 228000, 228000, 5.42),
    "L 70x70x7": (70, 7.0, 940, 423000, 423000, 7.38),
    "L 75x75x6": (75, 6.0, 873, 462000, 462000, 6.85),
    "L 80x80x8": (80, 8.0, 1227, 723000, 723000, 9.63),
    "L 90x90x8": (90, 8.0, 1387, 1044000, 1044000, 10.9),
    "L 100x100x10": (100, 10.0, 1915, 1767000, 1767000, 15.0),
    "L 120x120x12": (120, 12.0, 2750, 3680000, 3680000, 21.6),
    "L 150x150x12": (150, 12.0, 3480, 7370000, 7370000, 27.3),
}

# SHS (b_mm, t_mm)
_SHS_CATALOG: list[tuple[float, float]] = [
    (25, 1.5), (30, 1.5), (40, 2.0), (50, 2.5), (60, 3.0), (70, 3.0),
    (80, 4.0), (90, 4.0), (100, 5.0), (120, 5.0), (140, 6.3), (150, 6.3),
    (160, 8.0), (180, 8.0), (200, 8.0), (200, 10.0), (250, 10.0), (300, 12.0),
]

# RHS (h_mm, b_mm, t_mm)
_RHS_CATALOG: list[tuple[float, float, float]] = [
    (50, 30, 2.5), (60, 40, 3.0), (80, 40, 3.0), (100, 50, 4.0),
    (120, 60, 4.0), (140, 80, 5.0), (150, 100, 5.0), (160, 80, 6.0),
    (200, 100, 6.3), (200, 120, 8.0), (250, 150, 8.0), (300, 200, 10.0),
]

# CHS (d_mm, t_mm)
_CHS_CATALOG: list[tuple[float, float]] = [
    (26.9, 2.3), (33.7, 2.6), (42.4, 2.6), (48.3, 3.2), (60.3, 3.6),
    (76.1, 4.0), (88.9, 5.0), (114.3, 5.0), (139.7, 6.3), (168.3, 6.3),
    (193.7, 8.0), (219.1, 8.0), (273.0, 10.0), (323.9, 10.0), (406.4, 12.5),
]

ISO668_CONTAINER_SPECS: dict[str, dict[str, Any]] = {
    "20ft_standard": {
        "length_mm": 6058.0,
        "width_mm": 2438.0,
        "height_mm": 2591.0,
        "corner_post_section": "SHS 175x175x6.0",
        "top_rail_section": "SHS 60x60x4.0",
        "bottom_rail_section": "PFC 150x75",
        "cross_bearer_section": "PFC 125x65",
        "wall_corrugated_profile": {"sheet_thick_mm": 1.6, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
        "roof_corrugated_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 20.0, "rib_pitch_mm": 209.0, "rib_crest_mm": 90.0},
        "tare_kg": 2250.0,
        "max_gross_kg": 30480.0,
    },
    "20ft_high_cube": {
        "length_mm": 6058.0,
        "width_mm": 2438.0,
        "height_mm": 2896.0,
        "corner_post_section": "SHS 175x175x6.0",
        "top_rail_section": "SHS 60x60x4.0",
        "bottom_rail_section": "PFC 150x75",
        "cross_bearer_section": "PFC 125x65",
        "wall_corrugated_profile": {"sheet_thick_mm": 1.6, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
        "roof_corrugated_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 20.0, "rib_pitch_mm": 209.0, "rib_crest_mm": 90.0},
        "tare_kg": 2380.0,
        "max_gross_kg": 30480.0,
    },
    "40ft_standard": {
        "length_mm": 12192.0,
        "width_mm": 2438.0,
        "height_mm": 2591.0,
        "corner_post_section": "SHS 175x175x6.0",
        "top_rail_section": "SHS 60x60x4.0",
        "bottom_rail_section": "PFC 180x75",
        "cross_bearer_section": "PFC 125x65",
        "wall_corrugated_profile": {"sheet_thick_mm": 1.6, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
        "roof_corrugated_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 20.0, "rib_pitch_mm": 209.0, "rib_crest_mm": 90.0},
        "tare_kg": 3750.0,
        "max_gross_kg": 30480.0,
    },
    "40ft_high_cube": {
        "length_mm": 12192.0,
        "width_mm": 2438.0,
        "height_mm": 2896.0,
        "corner_post_section": "SHS 175x175x6.0",
        "top_rail_section": "SHS 60x60x4.0",
        "bottom_rail_section": "PFC 180x75",
        "cross_bearer_section": "PFC 125x65",
        "wall_corrugated_profile": {"sheet_thick_mm": 1.6, "rib_depth_mm": 36.0, "rib_pitch_mm": 278.0, "rib_crest_mm": 70.0},
        "roof_corrugated_profile": {"sheet_thick_mm": 2.0, "rib_depth_mm": 20.0, "rib_pitch_mm": 209.0, "rib_crest_mm": 90.0},
        "tare_kg": 3940.0,
        "max_gross_kg": 30480.0,
    },
}


def compute_orthotropic_panel_properties(
    sheet_thick_mm: float = 1.6,
    rib_depth_mm: float = 36.0,
    rib_pitch_mm: float = 278.0,
    rib_crest_mm: float = 70.0,
    material: str = "S355",
) -> dict[str, float]:
    """Compute homogenized orthotropic ShellMITC4 properties for a corrugated steel or ribbed panel."""
    t = max(0.5, float(sheet_thick_mm))
    h = max(t, float(rib_depth_mm))
    p = max(10.0, float(rib_pitch_mm))
    crest = max(5.0, min(p * 0.45, float(rib_crest_mm)))
    mat = resolve_material_props(material)
    e_base = float(mat["e_mpa"])
    nu = float(mat["nu"])
    rho_kg_m3 = float(mat["density_kg_m3"])

    # Trapezoidal corrugation geometry per pitch p: two crests (width=crest) + two inclined webs
    flat_valley = max(5.0, p - 2.0 * crest - 2.0 * (h * 0.35))
    web_len = math.sqrt(h ** 2 + (h * 0.35) ** 2)
    developed_len = 2.0 * crest + flat_valley + 2.0 * web_len
    dev_ratio = developed_len / p

    # Strong-axis moment of inertia per mm width (parallel-axis theorem around mid-depth h/2)
    y_bar = h / 2.0
    i_crests = 2.0 * ((crest * (t ** 3)) / 12.0 + crest * t * (y_bar ** 2))
    i_valley = (flat_valley * (t ** 3)) / 12.0 + flat_valley * t * (y_bar ** 2)
    i_webs = 2.0 * ((t * (h ** 3)) / 12.0)
    i_per_mm = (i_crests + i_valley + i_webs) / p

    # Equivalent homogeneous plate thickness matching strong-axis flexural stiffness I_per_mm
    t_eq_mm = max(t, (12.0 * i_per_mm) ** (1.0 / 3.0))
    # Membrane thickness matching developed steel cross-section area per mm width
    t_membrane_mm = t * dev_ratio

    # Effective homogenized Young's moduli relative to t_eq_mm for isotropic ShellMITC4 approximation
    ex_mpa = e_base * (t_membrane_mm / t_eq_mm)
    ey_mpa = e_base * ((t / t_eq_mm) ** 3)  # weak transverse bending stiffness
    g_mpa = (e_base / (2.0 * (1.0 + nu))) * (t_membrane_mm / t_eq_mm) * 0.85
    self_weight_kpa = round((t_membrane_mm / 1000.0) * (rho_kg_m3 * 9.81 / 1000.0), 4)

    return {
        "t_eq_mm": round(t_eq_mm, 3),
        "t_membrane_mm": round(t_membrane_mm, 3),
        "i_eff_mm4_per_mm": round(i_per_mm, 2),
        "Ex_mpa": round(ex_mpa, 2),
        "Ey_mpa": round(ey_mpa, 2),
        "G_mpa": round(g_mpa, 2),
        "e_iso_equiv_mpa": round(0.5 * (ex_mpa + e_base * 0.35), 2),
        "self_weight_kpa": self_weight_kpa,
        "developed_ratio": round(dev_ratio, 3),
    }


def _hollow_rect_props(
    name: str,
    family: str,
    b_mm: float,
    h_mm: float,
    t_mm: float,
    material: str,
) -> SectionProps:
    b = max(10.0, float(b_mm))
    h = max(10.0, float(h_mm))
    t = max(1.0, min(min(b, h) * 0.45, float(t_mm)))
    bi = max(1.0, b - 2.0 * t)
    hi = max(1.0, h - 2.0 * t)
    area = b * h - bi * hi
    iy = (b * (h ** 3) - bi * (hi ** 3)) / 12.0
    iz = (h * (b ** 3) - hi * (bi ** 3)) / 12.0
    # Bredt torsion constant for closed thin-walled box
    bm = max(1.0, b - t)
    hm = max(1.0, h - t)
    j = (2.0 * t * (bm ** 2) * (hm ** 2)) / max(1.0, bm + hm)
    wy_el = iy / (h / 2.0)
    wz_el = iz / (b / 2.0)
    wy_pl = (b * (h ** 2) - bi * (hi ** 2)) / 4.0
    wz_pl = (h * (b ** 2) - hi * (bi ** 2)) / 4.0
    mat = resolve_material_props(material)
    g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
    mass_kg_m = (area / 1e6) * mat["density_kg_m3"]
    return SectionProps(
        name=name,
        family=family,
        section_type="rhs",
        material=mat["name"],
        width_mm=b,
        depth_mm=h,
        wall_thick_mm=t,
        flange_thick_mm=t,
        area_mm2=round(area, 2),
        iy_mm4=round(iy, 2),
        iz_mm4=round(iz, 2),
        j_mm4=round(j, 2),
        wy_el_mm3=round(wy_el, 2),
        wz_el_mm3=round(wz_el, 2),
        wy_pl_mm3=round(wy_pl, 2),
        wz_pl_mm3=round(wz_pl, 2),
        mass_kg_m=round(mass_kg_m, 3),
        e_mpa=mat["e_mpa"],
        g_mpa=round(g_mpa, 2),
        nu=mat["nu"],
        fy_mpa=mat["fy_mpa"],
        is_steel=mat["is_steel"],
    )


def _chs_props(name: str, d_mm: float, t_mm: float, material: str) -> SectionProps:
    d = max(10.0, float(d_mm))
    t = max(1.0, min(d * 0.45, float(t_mm)))
    ro = d / 2.0
    ri = max(0.5, ro - t)
    area = math.pi * (ro ** 2 - ri ** 2)
    iy = iz = (math.pi * (ro ** 4 - ri ** 4)) / 4.0
    j = 2.0 * iy
    w_el = iy / ro
    w_pl = (d ** 3 - (d - 2.0 * t) ** 3) / 6.0
    mat = resolve_material_props(material)
    g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
    mass_kg_m = (area / 1e6) * mat["density_kg_m3"]
    return SectionProps(
        name=name,
        family="CHS",
        section_type="chs",
        material=mat["name"],
        width_mm=d,
        depth_mm=d,
        wall_thick_mm=t,
        flange_thick_mm=t,
        area_mm2=round(area, 2),
        iy_mm4=round(iy, 2),
        iz_mm4=round(iz, 2),
        j_mm4=round(j, 2),
        wy_el_mm3=round(w_el, 2),
        wz_el_mm3=round(w_el, 2),
        wy_pl_mm3=round(w_pl, 2),
        wz_pl_mm3=round(w_pl, 2),
        mass_kg_m=round(mass_kg_m, 3),
        e_mpa=mat["e_mpa"],
        g_mpa=round(g_mpa, 2),
        nu=mat["nu"],
        fy_mpa=mat["fy_mpa"],
        is_steel=mat["is_steel"],
    )


def _rect_props(name: str, family: str, b_mm: float, h_mm: float, material: str, verify_sketch: bool = False) -> SectionProps:
    b = max(10.0, float(b_mm))
    h = max(10.0, float(h_mm))
    area = b * h
    iy = (b * (h ** 3)) / 12.0
    iz = (h * (b ** 3)) / 12.0
    a_max, b_min = max(b, h), min(b, h)
    j = a_max * (b_min ** 3) * (1.0 / 3.0 - 0.21 * (b_min / a_max) * (1.0 - ((b_min / a_max) ** 4) / 12.0))
    wy_el = iy / (h / 2.0)
    wz_el = iz / (b / 2.0)
    wy_pl = (b * (h ** 2)) / 4.0
    wz_pl = (h * (b ** 2)) / 4.0
    mat = resolve_material_props(material)
    g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
    mass_kg_m = (area / 1e6) * mat["density_kg_m3"]
    meta: dict[str, Any] = {}
    if verify_sketch:
        prof = solve_rect_profile(b, h, 1000.0)
        meta["sketch_dof"] = prof["dof"]
    return SectionProps(
        name=name,
        family=family,
        section_type="rect",
        material=mat["name"],
        width_mm=b,
        depth_mm=h,
        wall_thick_mm=0.0,
        flange_thick_mm=0.0,
        area_mm2=round(area, 2),
        iy_mm4=round(iy, 2),
        iz_mm4=round(iz, 2),
        j_mm4=round(j, 2),
        wy_el_mm3=round(wy_el, 2),
        wz_el_mm3=round(wz_el, 2),
        wy_pl_mm3=round(wy_pl, 2),
        wz_pl_mm3=round(wz_pl, 2),
        mass_kg_m=round(mass_kg_m, 3),
        e_mpa=mat["e_mpa"],
        g_mpa=round(g_mpa, 2),
        nu=mat["nu"],
        fy_mpa=mat["fy_mpa"],
        is_steel=mat["is_steel"],
        metadata=meta,
    )


def _circ_props(name: str, d_mm: float, material: str) -> SectionProps:
    d = max(10.0, float(d_mm))
    r = d / 2.0
    area = math.pi * (r ** 2)
    iy = iz = (math.pi * (r ** 4)) / 4.0
    j = 2.0 * iy
    w_el = iy / r
    w_pl = (d ** 3) / 6.0
    mat = resolve_material_props(material)
    g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
    mass_kg_m = (area / 1e6) * mat["density_kg_m3"]
    return SectionProps(
        name=name,
        family="CIRC",
        section_type="circ",
        material=mat["name"],
        width_mm=d,
        depth_mm=d,
        wall_thick_mm=0.0,
        flange_thick_mm=0.0,
        area_mm2=round(area, 2),
        iy_mm4=round(iy, 2),
        iz_mm4=round(iz, 2),
        j_mm4=round(j, 2),
        wy_el_mm3=round(w_el, 2),
        wz_el_mm3=round(w_el, 2),
        wy_pl_mm3=round(w_pl, 2),
        wz_pl_mm3=round(w_pl, 2),
        mass_kg_m=round(mass_kg_m, 3),
        e_mpa=mat["e_mpa"],
        g_mpa=round(g_mpa, 2),
        nu=mat["nu"],
        fy_mpa=mat["fy_mpa"],
        is_steel=mat["is_steel"],
    )


def _tabulated_i_or_pfc_props(name: str, family: str, sec_type: str, row: tuple[float, ...], material: str) -> SectionProps:
    h, b, tw, tf, area, iy, iz, wy_pl, wz_pl, j, mass = row
    mat = resolve_material_props(material)
    g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
    return SectionProps(
        name=name,
        family=family,
        section_type=sec_type,
        material=mat["name"],
        width_mm=float(b),
        depth_mm=float(h),
        wall_thick_mm=float(tw),
        flange_thick_mm=float(tf),
        area_mm2=float(area),
        iy_mm4=float(iy),
        iz_mm4=float(iz),
        j_mm4=float(j),
        wy_el_mm3=round(iy / (h / 2.0), 2),
        wz_el_mm3=round(iz / (b / 2.0), 2),
        wy_pl_mm3=float(wy_pl),
        wz_pl_mm3=float(wz_pl),
        mass_kg_m=float(mass),
        e_mpa=mat["e_mpa"],
        g_mpa=round(g_mpa, 2),
        nu=mat["nu"],
        fy_mpa=mat["fy_mpa"],
        is_steel=mat["is_steel"],
    )


def _normalize_designation(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip().upper())
    s = s.replace("×", "X").replace("*", "X")
    return s


def resolve_section(spec: str | dict[str, Any], material: str | None = None) -> SectionProps:
    """Resolve any European SI section designation or parametric dict to SectionProps."""
    if isinstance(spec, dict):
        if spec.get("section_ref"):
            return resolve_section(str(spec["section_ref"]), material=material or spec.get("material"))
        stype = str(spec.get("section_type") or "rhs").lower()
        mat = material or str(spec.get("material") or ("C25/30" if stype in {"rect", "circ", "tee", "box"} else "S275"))
        w = float(spec.get("width_mm") or 150.0)
        d = float(spec.get("depth_mm") or w)
        t = float(spec.get("wall_thick_mm") or 6.0)
        if stype == "rect":
            return _rect_props(f"RECT {int(w)}x{int(d)}", "RECT", w, d, mat)
        if stype == "circ":
            return _circ_props(f"CIRC {int(w)}", w, mat)
        if stype == "chs":
            return _chs_props(f"CHS {w}x{t}", w, t, mat)
        if stype == "i_section":
            # Match closest IPE by depth
            best_k = min(_IPE_TABLE, key=lambda k: abs(_IPE_TABLE[k][0] - d))
            return _tabulated_i_or_pfc_props(best_k, "IPE", "i_section", _IPE_TABLE[best_k], mat)
        return _hollow_rect_props(f"RHS {int(d)}x{int(w)}x{t}", "RHS", w, d, t, mat)

    raw = (spec or "").strip()
    norm = _normalize_designation(raw)
    if not norm:
        return _hollow_rect_props("SHS 100x100x5.0", "SHS", 100.0, 100.0, 5.0, material or "S275")

    # Aluminium prefix handling: e.g. "ALU SHS 50x50x3"
    mat_override = material
    if norm.startswith("ALU ") or norm.startswith("ALUMINIUM "):
        mat_override = mat_override or "EN AW-6082-T6"
        norm = re.sub(r"^(ALU|ALUMINIUM)\s+", "", norm).strip()
    elif norm.startswith("TIMBER ") or norm.startswith("GLULAM "):
        mat_override = mat_override or "C24"
        norm = re.sub(r"^(TIMBER|GLULAM)\s+", "", norm).strip()

    # Tabulated IPE / HEA / HEB
    for tbl, fam in ((_IPE_TABLE, "IPE"), (_HEA_TABLE, "HEA"), (_HEB_TABLE, "HEB")):
        m = re.match(rf"^{fam}\s*(\d+)$", norm)
        if m:
            key = f"{fam} {int(m.group(1))}"
            if key in tbl:
                return _tabulated_i_or_pfc_props(key, fam, "i_section", tbl[key], mat_override or "S275")
            target_h = float(m.group(1))
            best_k = min(tbl, key=lambda k: abs(tbl[k][0] - target_h))
            return _tabulated_i_or_pfc_props(best_k, fam, "i_section", tbl[best_k], mat_override or "S275")

    # PFC channel
    if norm.startswith("PFC") or norm.startswith("UPE") or norm.startswith("CHANNEL"):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm)]
        if nums:
            h_target = nums[0]
            best_k = min(_PFC_TABLE, key=lambda k: abs(_PFC_TABLE[k][0] - h_target))
            return _tabulated_i_or_pfc_props(best_k, "PFC", "channel", _PFC_TABLE[best_k], mat_override or "S275")

    # Equal / Unequal Angle L
    m_ang = re.match(r"^L\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)(?:\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_ang:
        leg1 = float(m_ang.group(1))
        leg2 = float(m_ang.group(2))
        t = float(m_ang.group(3) or max(3.0, round(leg1 / 10.0, 1)))
        key = f"L {int(leg1)}x{int(leg2)}x{int(t) if t.is_integer() else t}"
        if key in _ANGLE_TABLE:
            leg, tt, area, iy, iz, mass = _ANGLE_TABLE[key]
            mat = resolve_material_props(mat_override or "S275")
            g_mpa = mat["e_mpa"] / (2.0 * (1.0 + mat["nu"]))
            j = (2.0 * leg - tt) * (tt ** 3) / 3.0
            return SectionProps(
                name=key, family="L", section_type="angle", material=mat["name"],
                width_mm=leg, depth_mm=leg, wall_thick_mm=tt, flange_thick_mm=tt,
                area_mm2=area, iy_mm4=iy, iz_mm4=iz, j_mm4=round(j, 1),
                wy_el_mm3=round(iy / (0.7 * leg), 2), wz_el_mm3=round(iz / (0.7 * leg), 2),
                wy_pl_mm3=round(1.5 * iy / (0.7 * leg), 2), wz_pl_mm3=round(1.5 * iz / (0.7 * leg), 2),
                mass_kg_m=mass, e_mpa=mat["e_mpa"], g_mpa=round(g_mpa, 2), nu=mat["nu"], fy_mpa=mat["fy_mpa"], is_steel=mat["is_steel"],
            )
        # Parametric angle
        area = (leg1 + leg2 - t) * t
        iy = (t * (leg1 ** 3) + (leg2 - t) * (t ** 3)) / 12.0
        iz = (t * (leg2 ** 3) + (leg1 - t) * (t ** 3)) / 12.0
        j = (leg1 + leg2 - t) * (t ** 3) / 3.0
        mat = resolve_material_props(mat_override or "S275")
        return SectionProps(
            name=f"L {leg1:g}x{leg2:g}x{t:g}", family="L", section_type="angle", material=mat["name"],
            width_mm=leg2, depth_mm=leg1, wall_thick_mm=t, flange_thick_mm=t,
            area_mm2=round(area, 2), iy_mm4=round(iy, 2), iz_mm4=round(iz, 2), j_mm4=round(j, 2),
            wy_el_mm3=round(iy / (0.7 * leg1), 2), wz_el_mm3=round(iz / (0.7 * leg2), 2),
            wy_pl_mm3=round(1.5 * iy / (0.7 * leg1), 2), wz_pl_mm3=round(1.5 * iz / (0.7 * leg2), 2),
            mass_kg_m=round((area / 1e6) * mat["density_kg_m3"], 3),
            e_mpa=mat["e_mpa"], g_mpa=round(mat["e_mpa"] / (2.0 * (1.0 + mat["nu"])), 2),
            nu=mat["nu"], fy_mpa=mat["fy_mpa"], is_steel=mat["is_steel"],
        )

    # SHS (2 or 3 numbers: SHS 30x30x1.5 or SHS 30x1.5)
    m_shs = re.match(r"^SHS\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)(?:\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_shs:
        b = float(m_shs.group(1))
        if m_shs.group(3):
            t = float(m_shs.group(3))
        else:
            t = float(m_shs.group(2))
        label = f"SHS {int(b) if b.is_integer() else b}x{int(b) if b.is_integer() else b}x{t:g}"
        return _hollow_rect_props(label, "SHS", b, b, t, mat_override or "S275")

    # RHS (3 numbers: RHS 200x100x6.3 or 2 numbers: RHS 200x100)
    m_rhs = re.match(r"^RHS\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)(?:\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_rhs:
        d = float(m_rhs.group(1))
        b = float(m_rhs.group(2))
        t = float(m_rhs.group(3) or max(2.5, round(min(b, d) / 16.0, 1)))
        label = f"RHS {int(d) if d.is_integer() else d}x{int(b) if b.is_integer() else b}x{t:g}"
        return _hollow_rect_props(label, "RHS", b, d, t, mat_override or "S275")

    # CHS (CHS 60.3x3.6)
    m_chs = re.match(r"^CHS\s*(\d+(?:\.\d+)?)(?:\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_chs:
        d = float(m_chs.group(1))
        t = float(m_chs.group(2) or max(2.0, round(d / 16.0, 1)))
        return _chs_props(f"CHS {d:g}x{t:g}", d, t, mat_override or "S275")

    # Concrete / Timber RECT bxh
    m_rect = re.match(r"^(?:RECT|RC|CONC)\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)$", norm)
    if m_rect:
        b = float(m_rect.group(1))
        h = float(m_rect.group(2))
        return _rect_props(f"RECT {int(b)}x{int(h)}", "RECT", b, h, mat_override or "C25/30")

    # CIRC d
    m_circ = re.match(r"^CIRC\s*(\d+(?:\.\d+)?)$", norm)
    if m_circ:
        d = float(m_circ.group(1))
        return _circ_props(f"CIRC {int(d)}", d, mat_override or "C25/30")

    # TEE bwxh/bfxhf or TEE bwxh
    m_tee = re.match(r"^TEE\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_tee:
        bw = float(m_tee.group(1))
        h = float(m_tee.group(2))
        bf = float(m_tee.group(3) or bw * 2.5)
        hf = float(m_tee.group(4) or max(100.0, h * 0.25))
        area = bw * (h - hf) + bf * hf
        mat = resolve_material_props(mat_override or "C30/37")
        iy = (bf * (hf ** 3)) / 12.0 + (bw * ((h - hf) ** 3)) / 12.0 + area * ((h * 0.22) ** 2)
        iz = (hf * (bf ** 3) + (h - hf) * (bw ** 3)) / 12.0
        j = (bf * (hf ** 3) + (h - hf) * (bw ** 3)) / 3.0
        return SectionProps(
            name=f"TEE {int(bw)}x{int(h)}/{int(bf)}x{int(hf)}", family="TEE", section_type="tee",
            material=mat["name"], width_mm=bf, depth_mm=h, wall_thick_mm=bw, flange_thick_mm=hf,
            area_mm2=round(area, 2), iy_mm4=round(iy, 2), iz_mm4=round(iz, 2), j_mm4=round(j, 2),
            wy_el_mm3=round(iy / (h * 0.6), 2), wz_el_mm3=round(iz / (bf / 2.0), 2),
            wy_pl_mm3=round(1.2 * iy / (h * 0.6), 2), wz_pl_mm3=round(1.2 * iz / (bf / 2.0), 2),
            mass_kg_m=round((area / 1e6) * mat["density_kg_m3"], 3),
            e_mpa=mat["e_mpa"], g_mpa=round(mat["e_mpa"] / (2.0 * (1.0 + mat["nu"])), 2),
            nu=mat["nu"], fy_mpa=mat["fy_mpa"], is_steel=mat["is_steel"],
        )

    # BOX bxhxt
    m_box = re.match(r"^BOX\s*(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)(?:\s*X\s*(\d+(?:\.\d+)?))?$", norm)
    if m_box:
        b = float(m_box.group(1))
        h = float(m_box.group(2))
        t = float(m_box.group(3) or max(120.0, min(b, h) * 0.18))
        return _hollow_rect_props(f"BOX {int(b)}x{int(h)}x{int(t)}", "BOX", b, h, t, mat_override or "C30/37")

    # ISO 668 helper profiles
    if "ISO668_CORNER_POST" in norm:
        return _hollow_rect_props("SHS 175x175x6.0", "SHS", 175.0, 175.0, 6.0, mat_override or "S355")
    if "ISO668_TOP_RAIL" in norm:
        return _hollow_rect_props("SHS 60x60x4.0", "SHS", 60.0, 60.0, 4.0, mat_override or "S355")
    if "ISO668_BOTTOM_RAIL" in norm:
        return _tabulated_i_or_pfc_props("PFC 150x75", "PFC", "channel", _PFC_TABLE["PFC 150x75"], mat_override or "S355")
    if "ISO668_CROSS_BEARER" in norm:
        return _tabulated_i_or_pfc_props("PFC 125x65", "PFC", "channel", _PFC_TABLE["PFC 125x65"], mat_override or "S355")

    # Fallback numeric parse (e.g. "300x500")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm)]
    if len(nums) >= 2:
        default_mat = mat_override or ("C25/30" if nums[0] >= 200 and len(nums) == 2 else "S275")
        if len(nums) >= 3:
            return _hollow_rect_props(f"RHS {int(nums[0])}x{int(nums[1])}x{nums[2]:g}", "RHS", nums[1], nums[0], nums[2], default_mat)
        return _rect_props(f"RECT {int(nums[0])}x{int(nums[1])}", "RECT", nums[0], nums[1], default_mat)

    return _hollow_rect_props("SHS 100x100x5.0", "SHS", 100.0, 100.0, 5.0, mat_override or "S275")


def next_larger_section(spec: str | dict[str, Any], axis: str = "bending") -> str:
    """Return the next larger standard SI section designation in the same family."""
    cur = resolve_section(spec)
    fam = cur.family.upper()
    metric = (lambda p: p.area_mm2) if axis == "axial" else (lambda p: p.iy_mm4)
    cur_val = metric(cur)

    if fam in {"IPE", "HEA", "HEB", "PFC"}:
        tbl = {"IPE": _IPE_TABLE, "HEA": _HEA_TABLE, "HEB": _HEB_TABLE, "PFC": _PFC_TABLE}[fam]
        candidates = [_tabulated_i_or_pfc_props(k, fam, cur.section_type, v, cur.material) for k, v in tbl.items()]
        larger = [c for c in candidates if metric(c) > cur_val * 1.02]
        if larger:
            larger.sort(key=metric)
            return larger[0].name
        return cur.name

    if fam == "L":
        candidates = []
        for k, (leg, tt, area, iy, iz, mass) in _ANGLE_TABLE.items():
            if (area if axis == "axial" else iy) > cur_val * 1.02:
                candidates.append((area if axis == "axial" else iy, k))
        if candidates:
            candidates.sort()
            return candidates[0][1]
        return f"L {int(cur.depth_mm + 20)}x{int(cur.width_mm + 20)}x{int(max(4, cur.wall_thick_mm + 2))}"

    if fam == "SHS":
        for b, t in _SHS_CATALOG:
            p = _hollow_rect_props(f"SHS {b:g}x{b:g}x{t:g}", "SHS", b, b, t, cur.material)
            if metric(p) > cur_val * 1.05:
                return p.name
        return f"SHS {int(cur.width_mm + 50)}x{int(cur.width_mm + 50)}x{cur.wall_thick_mm + 2:g}"

    if fam == "RHS":
        for h, b, t in _RHS_CATALOG:
            p = _hollow_rect_props(f"RHS {h:g}x{b:g}x{t:g}", "RHS", b, h, t, cur.material)
            if metric(p) > cur_val * 1.05:
                return p.name
        return f"RHS {int(cur.depth_mm + 50)}x{int(cur.width_mm + 25)}x{cur.wall_thick_mm + 2:g}"

    if fam == "CHS":
        for d, t in _CHS_CATALOG:
            p = _chs_props(f"CHS {d:g}x{t:g}", d, t, cur.material)
            if metric(p) > cur_val * 1.05:
                return p.name
        return f"CHS {round(cur.width_mm * 1.2, 1)}x{round(cur.wall_thick_mm + 2.0, 1)}"

    if fam == "CIRC":
        return f"CIRC {int(math.ceil((cur.width_mm + 50.0) / 50.0) * 50)}"

    if fam == "BOX":
        return f"BOX {int(cur.width_mm + 100)}x{int(cur.depth_mm + 100)}x{int(max(100, cur.wall_thick_mm + 25))}"

    # Default RECT concrete / timber step by +50 mm depth (or width + depth for axial)
    new_w = int(math.ceil((cur.width_mm + (50.0 if axis == "axial" else 0.0)) / 25.0) * 25)
    new_d = int(math.ceil((cur.depth_mm + 50.0) / 25.0) * 25)
    return f"RECT {new_w}x{new_d}"


def list_section_families_summary() -> str:
    """Return a concise SI section library summary for LLM assembly prompts."""
    return (
        "SI CROSS-SECTION FAMILIES (use `section_ref` string in `span_member` / `populate_frame_grid` / `generate_truss`):\n"
        "- Steel I/H (EN 10365): IPE 80..600 (e.g. IPE 200, IPE 300, IPE 400), HEA 100..500, HEB 100..500\n"
        "- Steel Channels & Angles: PFC 100x50..380x100, L 25x25x3..150x150x12\n"
        "- Steel Hollow Sections (EN 10219): SHS 25x25x1.5, SHS 30x30x1.5, SHS 40x40x2.0, SHS 50x50x2.5 .. SHS 300x300x12; "
        "RHS 50x30x2.5 .. RHS 300x200x10; CHS 26.9x2.3 .. CHS 406.4x12.5\n"
        "- Reinforced Concrete (EN 1992): RECT bxh (e.g. RECT 300x500, RECT 300x300), CIRC d (e.g. CIRC 450), TEE bwxh/bfxhf, BOX bxhxt\n"
        "- Timber (EN 338 C16/C24/GL24h) & Aluminium (EN AW-6082-T6/6061-T6): TIMBER RECT 75x150, ALU SHS 50x50x3\n"
        "- ISO 668 Containers (20ft: 6058x2438x2591 mm, HC 2896 mm; 40ft: 12192 mm): ISO668_CORNER_POST, ISO668_TOP_RAIL, ISO668_BOTTOM_RAIL, ISO668_CROSS_BEARER"
    )
