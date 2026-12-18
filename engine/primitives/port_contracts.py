"""Tier 2 Typed Attachment Ports, End-Release DOF Masks & Link Compatibility Rules."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PortType(str, Enum):
    BASE_BEARING = "BASE_BEARING"
    TOP_SEAT = "TOP_SEAT"
    END_AXIAL = "END_AXIAL"
    END_MOMENT = "END_MOMENT"
    EDGE_LINE = "EDGE_LINE"
    CORNER_TWIST_LOCK = "CORNER_TWIST_LOCK"
    HINGE_PIN = "HINGE_PIN"
    ROLLER_TRACK = "ROLLER_TRACK"
    SOIL_CONTACT = "SOIL_CONTACT"
    PANEL_BOUNDARY = "PANEL_BOUNDARY"


class EndReleasePreset(str, Enum):
    RIGID = "rigid"
    PINNED = "pinned"
    AXIAL_ONLY = "axial_only"
    TENSION_ONLY = "tension_only"
    COMPRESSION_ONLY = "compression_only"


class EndRelease(BaseModel):
    """6-DOF end release specification (1 = coupled/restrained, 0 = released/free)."""

    preset: str = "rigid"
    dof_mask: tuple[int, int, int, int, int, int] = (1, 1, 1, 1, 1, 1)  # (ux, uy, uz, rx, ry, rz)
    tension_only: bool = False
    compression_only: bool = False


_PRESET_MASKS: dict[str, tuple[int, int, int, int, int, int]] = {
    "rigid": (1, 1, 1, 1, 1, 1),
    "pinned": (1, 1, 1, 0, 0, 0),
    "pinned_ends": (1, 1, 1, 0, 0, 0),
    "axial_only": (1, 0, 0, 0, 0, 0),
    "tension_only": (1, 0, 0, 0, 0, 0),
    "compression_only": (1, 0, 0, 0, 0, 0),
}


def resolve_end_release(spec: str | dict[str, Any] | EndRelease | None) -> EndRelease:
    """Resolve preset name, dict, or EndRelease into a canonical 6-DOF EndRelease."""
    if isinstance(spec, EndRelease):
        return spec
    if isinstance(spec, dict):
        preset = str(spec.get("preset") or "rigid").strip().lower()
        mask = spec.get("dof_mask")
        if isinstance(mask, (list, tuple)) and len(mask) == 6:
            dof_t = tuple(1 if int(v) else 0 for v in mask)  # type: ignore[assignment]
        else:
            dof_t = _PRESET_MASKS.get(preset, (1, 1, 1, 1, 1, 1))
        return EndRelease(
            preset=preset,
            dof_mask=dof_t,  # type: ignore[arg-type]
            tension_only=bool(spec.get("tension_only") or preset == "tension_only"),
            compression_only=bool(spec.get("compression_only") or preset == "compression_only"),
        )
    s = str(spec or "rigid").strip().lower()
    if s in {"pinned_ends", "pin"}:
        s = "pinned"
    mask = _PRESET_MASKS.get(s, (1, 1, 1, 1, 1, 1))
    return EndRelease(
        preset=s if s in _PRESET_MASKS else "rigid",
        dof_mask=mask,
        tension_only=(s == "tension_only"),
        compression_only=(s == "compression_only"),
    )


# Compatibility rules keyed by link_type
PORT_COMPATIBILITY_MATRIX: dict[str, dict[str, Any]] = {
    "pinned_hinge": {
        "valid_ports": {PortType.HINGE_PIN, PortType.END_AXIAL, PortType.END_MOMENT, PortType.BASE_BEARING, PortType.TOP_SEAT},
        "free_dofs": ("rx", "ry", "rz"),
        "coupled_dofs": ("ux", "uy", "uz"),
        "requires_axis": False,
        "description": "Translational tie (ux,uy,uz coupled) with rotational hinge release.",
    },
    "roller_guide": {
        "valid_ports": {PortType.ROLLER_TRACK, PortType.TOP_SEAT, PortType.BASE_BEARING, PortType.END_AXIAL, PortType.EDGE_LINE},
        "free_dofs": ("u_axis", "rx", "ry", "rz"),
        "coupled_dofs": ("u_perp", "uz"),
        "requires_axis": True,
        "description": "Permits translation along declared `axis` while restraining lateral out-of-plane translation.",
    },
    "elastomeric_bearing": {
        "valid_ports": {PortType.TOP_SEAT, PortType.BASE_BEARING, PortType.PANEL_BOUNDARY},
        "free_dofs": (),
        "coupled_dofs": ("ux", "uy", "uz"),
        "requires_axis": False,
        "description": "Shear-flexible vertical compression pad between bridge deck and abutment/pier seat.",
    },
    "pot_bearing": {
        "valid_ports": {PortType.TOP_SEAT, PortType.BASE_BEARING},
        "free_dofs": ("rx", "ry"),
        "coupled_dofs": ("uz",),
        "requires_axis": False,
        "description": "High-load bridge bearing supporting vertical load and rotations (guided or fixed).",
    },
    "twist_lock": {
        "valid_ports": {PortType.CORNER_TWIST_LOCK},
        "free_dofs": (),
        "coupled_dofs": ("ux", "uy", "uz"),
        "requires_axis": False,
        "description": "ISO 1161 container corner casting twist-lock coupling compression, uplift tension, and shear.",
    },
    "expansion_joint": {
        "valid_ports": {PortType.ROLLER_TRACK, PortType.EDGE_LINE, PortType.PANEL_BOUNDARY, PortType.TOP_SEAT},
        "free_dofs": ("u_axis",),
        "coupled_dofs": ("uz",),
        "requires_axis": True,
        "description": "Thermal/movement joint allowing controlled longitudinal displacement along `axis`.",
    },
    "bolted_shear_tab": {
        "valid_ports": {PortType.END_AXIAL, PortType.END_MOMENT, PortType.TOP_SEAT},
        "free_dofs": ("rx", "ry", "rz"),
        "coupled_dofs": ("ux", "uy", "uz"),
        "requires_axis": False,
        "description": "Simple pinned shear connection transferring shear and axial load without moment.",
    },
    "compression_only_contact": {
        "valid_ports": {PortType.SOIL_CONTACT, PortType.BASE_BEARING, PortType.TOP_SEAT, PortType.PANEL_BOUNDARY},
        "free_dofs": (),
        "coupled_dofs": ("uz",),
        "requires_axis": False,
        "description": "Unilateral compression-only contact / bearing gap element.",
    },
    "tension_only_anchor": {
        "valid_ports": {PortType.BASE_BEARING, PortType.SOIL_CONTACT, PortType.END_AXIAL},
        "free_dofs": (),
        "coupled_dofs": ("ux", "uy", "uz"),
        "requires_axis": False,
        "description": "Uplift hold-down anchor / tie-down resisting tension only.",
    },
    "base_plate_anchor": {
        "valid_ports": {PortType.BASE_BEARING, PortType.SOIL_CONTACT, PortType.END_MOMENT},
        "free_dofs": (),
        "coupled_dofs": ("ux", "uy", "uz", "rx", "ry", "rz"),
        "requires_axis": False,
        "description": "Steel baseplate with anchor bolts connecting column/post to footing.",
    },
}


class PortSpec(BaseModel):
    node_id: str
    port_type: PortType = PortType.END_MOMENT
    axis: str | None = None


class LinkContract(BaseModel):
    id: str
    node_a: str
    node_b: str
    link_type: str
    port_a: PortType | None = None
    port_b: PortType | None = None
    axis: str | None = None
    kx_kn_mm: float = 100.0
    ky_kn_mm: float = 100.0
    kz_kn_mm: float = 1000.0
    krx_knm_rad: float = 0.0
    kry_knm_rad: float = 0.0
    krz_knm_rad: float = 0.0
    nonlinearity: str = "linear"
    cap_tension_kn: float | None = None
    cap_compression_kn: float | None = None
    cap_shear_kn: float | None = None
    cap_moment_knm: float | None = None


def _coerce_port(p: PortType | str | None) -> PortType | None:
    if p is None or p == "":
        return None
    if isinstance(p, PortType):
        return p
    s = str(p).strip().upper()
    return PortType(s)


def validate_link_port_compatibility(
    link_type: str,
    port_a: PortType | str | None = None,
    port_b: PortType | str | None = None,
    axis: str | None = None,
) -> tuple[bool, str]:
    """Validate that a connection_link's link_type, ports, and axis obey Tier 2 port contracts."""
    ltype = (link_type or "").strip().lower()
    rule = PORT_COMPATIBILITY_MATRIX.get(ltype)
    if rule is None:
        return False, f"Unknown link_type '{link_type}'. Allowed: {', '.join(sorted(PORT_COMPATIBILITY_MATRIX))}."

    if rule.get("requires_axis") and not (axis and str(axis).strip().lower() in {"x", "y", "z", "+x", "-x", "+y", "-y", "+z", "-z"}):
        return False, f"Link type '{ltype}' requires an explicit movement `axis` ('x', 'y', or 'z')."

    try:
        pa = _coerce_port(port_a)
        pb = _coerce_port(port_b)
    except ValueError as exc:
        return False, f"Invalid PortType: {exc}"

    valid_ports = rule["valid_ports"]
    if pa is not None and pa not in valid_ports:
        return False, f"Port '{pa.value}' is incompatible with link_type '{ltype}' (allowed: {[p.value for p in valid_ports]})."
    if pb is not None and pb not in valid_ports:
        return False, f"Port '{pb.value}' is incompatible with link_type '{ltype}' (allowed: {[p.value for p in valid_ports]})."

    # Strict corner twist-lock rule: twist_lock must join CORNER_TWIST_LOCK ports when ports are specified
    if ltype == "twist_lock" and ((pa is not None and pa != PortType.CORNER_TWIST_LOCK) or (pb is not None and pb != PortType.CORNER_TWIST_LOCK)):
        return False, "twist_lock requires CORNER_TWIST_LOCK ports."

    return True, "ok"


def validate_member_release_for_role(
    role: str,
    end_release: str | dict[str, Any] | EndRelease | None,
) -> tuple[bool, str]:
    """Check physical compatibility between a member's structural role and its end release."""
    rel = resolve_end_release(end_release)
    r = (role or "beam").strip().lower()
    if r == "truss_web" and rel.preset == "rigid" and rel.dof_mask[3:] == (1, 1, 1):
        return False, "truss_web members should use pinned / axial_only / tension_only end releases, not fully rigid moment connections."
    if r in {"column", "cantilever"} and rel.preset in {"axial_only", "tension_only"}:
        return False, f"Structural role '{r}' cannot use '{rel.preset}' end release (requires bending/compression stability)."
    return True, "ok"


def get_prompt_port_contracts() -> str:
    """Return a compact summary of Tier 2 port types and connection_link rules for LLM prompts."""
    lines = ["TIER 2 PORT & CONNECTION_LINK CONTRACTS:"]
    for ltype, info in PORT_COMPATIBILITY_MATRIX.items():
        ports = ", ".join(p.value for p in sorted(info["valid_ports"], key=lambda x: x.value))
        ax = " [requires `axis`]" if info["requires_axis"] else ""
        lines.append(f"- {ltype}{ax}: ports=({ports}) — {info['description']}")
    lines.append("End-release presets: rigid, pinned, axial_only, tension_only, compression_only (or explicit 6-DOF mask [ux,uy,uz,rx,ry,rz]).")
    return "\n".join(lines)
