"""Tier 3: Declarative Domain Component Catalog Loader & Resolver."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CATALOG_DIR = Path(__file__).resolve().parent / "catalog"


def load_domain_catalog(domain: str | None = None) -> dict[str, dict[str, Any]]:
    """Load declarative Tier 3 JSON catalogs (bridge, water_tower, building, footpath_civil)."""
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
