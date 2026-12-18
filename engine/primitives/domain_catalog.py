"""Tier 3: Dynamic Domain Catalog & Prompt Context Resolver (Uniclass 2015 + IFC4X3_ADD2 + Seed Hints)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from engine.primitives.ifc_schema import get_analytical_counterpart, validate_ifc_entity
from engine.primitives.uniclass_index import resolve_codes_for_component, search_uniclass

CATALOG_DIR = Path(__file__).resolve().parent / "catalog"


def load_domain_catalog(domain: str | None = None) -> dict[str, dict[str, Any]]:
    """Load declarative Tier 3 seed JSON catalogs (starter hints, not a closed domain whitelist)."""
    items: dict[str, dict[str, Any]] = {}
    if not CATALOG_DIR.is_dir():
        return items
    for fpath in sorted(CATALOG_DIR.glob("*.json")):
        if domain and fpath.stem != domain:
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            for comp in data.get("components", []):
                if isinstance(comp, dict) and comp.get("id"):
                    items[comp["id"]] = comp
        except Exception:
            continue
    return items


def list_domain_components(domain: str) -> list[dict[str, Any]]:
    return list(load_domain_catalog(domain=domain).values())


def resolve_domain_component(
    description: str,
    role: str = "",
    material: str | None = None,
    ifc_entity: str | None = None,
) -> dict[str, Any]:
    """Dynamically resolve IFC4X3_ADD2 + Uniclass EF/Ss/Pr + seed hint metadata for any component."""
    resolved_codes = resolve_codes_for_component(description=description, role=role or description, material=material)
    ent = (ifc_entity or "").strip()
    if not ent:
        rlow = (role or description).lower()
        if any(re.search(rf"\b{k}\b", rlow) for k in ("col", "column", "pier", "post", "stanchion")):
            ent = "IfcColumn"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("beam", "girder", "rafter", "joist", "cantilever", "tie_beam")):
            ent = "IfcBeam"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("slab", "deck", "floor")):
            ent = "IfcSlab"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("roof", "canopy", "cladding")):
            ent = "IfcRoof"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("wall", "abutment", "retaining")):
            ent = "IfcWall"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("footing", "foundation", "raft", "ballast")):
            ent = "IfcFooting"
        elif re.search(r"\bpile\b", rlow):
            ent = "IfcPile"
        elif re.search(r"\bbearing\b", rlow):
            ent = "IfcBearing"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("brace", "bracing", "truss", "picket", "rail", "purlin", "chord")):
            ent = "IfcMember"
        elif re.search(r"\bkerb\b", rlow):
            ent = "IfcKerb"
        elif any(re.search(rf"\b{k}\b", rlow) for k in ("pavement", "footpath", "road")):
            ent = "IfcPavement"
        else:
            ent = "IfcBeam"

    ok, _ = validate_ifc_entity(ent)
    if not ok:
        ent = "IfcMember"

    return {
        "description": description,
        "role": role,
        "material": material,
        "ifc_physical_entity": ent,
        "ifc_analytical_entity": get_analytical_counterpart(ent),
        "uniclass_ef": resolved_codes["uniclass_ef"],
        "uniclass_ss": resolved_codes["uniclass_ss"],
        "uniclass_pr": resolved_codes["uniclass_pr"],
        "uniclass_candidates": resolved_codes["candidates"],
    }


def get_prompt_catalog_context(brief: str, max_chars: int = 3000) -> str:
    """Build dynamic Uniclass 2015 + seed catalog context tailored to `brief` for LLM synthesis."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", (brief or "").lower()) if len(t) > 2]
    clean_q = " ".join(tokens[:16]) or "structural frame slab foundation"

    ef_hits = search_uniclass(clean_q, tables=("EF",), top_k=6)
    ss_hits = search_uniclass(clean_q, tables=("Ss",), top_k=8)
    pr_hits = search_uniclass(clean_q, tables=("Pr",), top_k=8)

    lines = [
        "ACTIVE UNICLASS 2015 CANDIDATES (resolved dynamically from docs/uniclass-all-2026-10):",
        "EF (Elements/Functions): " + "; ".join(f"{x['code']} ({x['title']})" for x in ef_hits[:5]),
        "Ss (Systems): " + "; ".join(f"{x['code']} ({x['title']})" for x in ss_hits[:6]),
        "Pr (Products): " + "; ".join(f"{x['code']} ({x['title']})" for x in pr_hits[:6]),
    ]

    # Add relevant seed hints (never a closed whitelist)
    catalog = load_domain_catalog()
    scored_seeds: list[tuple[int, dict[str, Any]]] = []
    for cid, comp in catalog.items():
        hay = f"{cid} {comp.get('display_name', '')} {comp.get('domain', '')} {comp.get('ifc_physical_entity', '')}".lower()
        hits = sum(1 for t in tokens if t in hay)
        scored_seeds.append((hits, comp))
    scored_seeds.sort(key=lambda x: (-x[0], x[1]["id"]))

    lines.append("STARTER SEED COMPONENT HINTS (optional reference examples — compose ANY custom structure via the 11 operators):")
    for _, comp in scored_seeds[:6]:
        lines.append(
            f"- {comp['id']}: {comp.get('display_name')} | IFC={comp.get('ifc_physical_entity')}->{comp.get('ifc_analytical_entity')} | "
            f"FEM={comp.get('tier1_fem_type')} | Uniclass={comp.get('uniclass_ss')}/{comp.get('uniclass_pr')}"
        )

    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[: max_chars - 3] + "..."
    return out
