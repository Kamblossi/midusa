"""Local Uniclass 2015 (EF, Ss, Pr, SL, En) Indexer, Validator & Active Code Resolver."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import openpyxl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_UNICLASS_DIR = REPO_ROOT / "docs" / "uniclass-all-2026-10"
DEFAULT_INDEX_PATH = REPO_ROOT / "workspaces" / ".primitives_index" / "uniclass_index.json"

TARGET_TABLES = ("EF", "Ss", "Pr", "SL", "En")

_MEMORY_INDEX: dict[str, dict[str, Any]] = {}
_SEARCH_CACHE: dict[str, list[dict[str, Any]]] = {}
_RESOLVE_CACHE: dict[tuple[str, str, str, str], dict[str, Any]] = {}

_SYNONYMS: dict[str, list[str]] = {
    "footing": ["foundation", "pad", "strip"],
    "pile": ["piling", "bored", "driven", "foundation"],
    "slab": ["floor", "deck", "slab"],
    "deck": ["bridge", "deck", "slab"],
    "beam": ["beam", "girder", "lintel"],
    "girder": ["beam", "girder", "bridge"],
    "column": ["column", "pier", "stanchion", "post"],
    "truss": ["truss", "frame", "lattice"],
    "bracing": ["bracing", "tie", "strut"],
    "bearing": ["bearing", "elastomeric", "bridge"],
    "wall": ["wall", "retaining", "masonry", "partition"],
    "roof": ["roof", "canopy", "cladding", "sheeting"],
    "canopy": ["canopy", "roof", "shelter"],
    "gate": ["gate", "barrier", "fence", "steel"],
    "picket": ["balustrade", "railing", "fence", "bar"],
    "container": ["modular", "portable", "unit", "steel", "frame"],
    "corrugated": ["profiled", "metal", "sheet", "cladding"],
    "footpath": ["paving", "pedestrian", "walkway", "pavement"],
    "kerb": ["kerb", "edging", "drainage"],
    "rebar": ["reinforcing", "reinforcement", "bar"],
    "anchor": ["anchor", "bolt", "fastener", "fixing"],
    "steel": ["steel", "metal", "structural"],
    "concrete": ["concrete", "reinforced", "precast"],
    "timber": ["timber", "wood", "glulam"],
    "aluminium": ["aluminium", "metal"],
}


def _extract_version_and_date(fpath: Path, header_line: str) -> tuple[str, str]:
    ver_m = re.search(r"_(v\d+_\d+)", fpath.stem, re.IGNORECASE)
    version = ver_m.group(1).replace("_", ".") if ver_m else "unknown"
    date_m = re.search(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}", header_line, re.IGNORECASE)
    if date_m:
        edition = date_m.group(0)
    else:
        dir_m = re.search(r"(20\d{2}-\d{2})", str(fpath.parent.name))
        edition = dir_m.group(1) if dir_m else "2026-10"
    return version, edition


def build_uniclass_index(
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Parse local Uniclass 2015 .xlsx spreadsheets into a fast JSON + in-memory lookup index."""
    udir = Path(uniclass_dir) if uniclass_dir is not None else DEFAULT_UNICLASS_DIR
    ipath = Path(index_path) if index_path is not None else DEFAULT_INDEX_PATH
    cache_key = str(ipath.resolve())

    if not force and cache_key in _MEMORY_INDEX:
        return _MEMORY_INDEX[cache_key]

    if not force and ipath.is_file():
        try:
            cached = json.loads(ipath.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("codes") and cached.get("table_versions"):
                _MEMORY_INDEX[cache_key] = cached
                return cached
        except Exception:
            pass

    codes: dict[str, dict[str, Any]] = {}
    table_counts: dict[str, int] = {}
    table_versions: dict[str, dict[str, Any]] = {}

    if udir.is_dir():
        for fpath in sorted(udir.glob("Uniclass2015_*_v*.xlsx")):
            parts = fpath.stem.split("_")
            tbl = parts[1] if len(parts) >= 2 else ""
            if tbl not in TARGET_TABLES:
                continue
            wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
            ws = wb.active
            header_rows = list(ws.iter_rows(min_row=1, max_row=1, values_only=True))
            header_line = str(header_rows[0][0]) if header_rows and header_rows[0] and header_rows[0][0] else ""
            version, edition = _extract_version_and_date(fpath, header_line)
            count = 0
            for row in ws.iter_rows(min_row=4, values_only=True):
                if not row or len(row) < 7:
                    continue
                code = str(row[0] or "").strip()
                title = str(row[6] or "").strip()
                if not code or not title:
                    continue
                ifc4x3 = str(row[12]).strip() if len(row) > 12 and row[12] else ""
                codes[code] = {
                    "code": code,
                    "table": tbl,
                    "title": title,
                    "ifc4x3": ifc4x3,
                }
                count += 1
            wb.close()
            table_counts[tbl] = count
            table_versions[tbl] = {
                "filename": fpath.name,
                "version": version,
                "edition": edition,
                "count": count,
            }

    payload = {
        "source_dir": str(udir),
        "edition": "2026-10",
        "table_counts": table_counts,
        "table_versions": table_versions,
        "total_codes": len(codes),
        "codes": codes,
    }
    ipath.parent.mkdir(parents=True, exist_ok=True)
    ipath.write_text(json.dumps(payload), encoding="utf-8")
    _MEMORY_INDEX[cache_key] = payload
    return payload


def get_uniclass_code(
    code: str,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> dict[str, Any] | None:
    idx = build_uniclass_index(uniclass_dir=uniclass_dir, index_path=index_path)
    return idx.get("codes", {}).get((code or "").strip())


def validate_uniclass_code(
    code: str,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> bool:
    """Return True if `code` is an active Uniclass 2015 code in the local index."""
    cleaned = (code or "").strip()
    if not cleaned:
        return False
    return get_uniclass_code(cleaned, uniclass_dir=uniclass_dir, index_path=index_path) is not None


def _build_fast_lookup(payload: dict[str, Any]) -> None:
    """Attach transient lowercased title + word-token list in memory for sub-millisecond search."""
    if "_prepared" in payload:
        return
    by_table: dict[str, list[tuple[dict[str, Any], str, set[str]]]] = {}
    for entry in payload.get("codes", {}).values():
        tbl = entry.get("table", "")
        title_l = entry.get("title", "").lower()
        words = set(re.findall(r"[a-z0-9]+", f"{entry.get('code', '').lower()} {title_l}"))
        by_table.setdefault(tbl, []).append((entry, title_l, words))
    payload["_prepared"] = by_table


def _expand_query_tokens(query: str) -> list[str]:
    base = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 1]
    expanded = list(base)
    for t in base:
        for syn in _SYNONYMS.get(t, []):
            if syn not in expanded:
                expanded.append(syn)
    return expanded


def search_uniclass(
    query: str,
    tables: tuple[str, ...] = ("EF", "Ss", "Pr"),
    top_k: int = 10,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    idx = build_uniclass_index(uniclass_dir=uniclass_dir, index_path=index_path)
    _build_fast_lookup(idx)
    raw_tokens = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 1]
    if not raw_tokens:
        return []
    exp_tokens = _expand_query_tokens(query)
    scored: list[tuple[float, dict[str, Any]]] = []
    by_table = idx["_prepared"]
    for tbl in tables:
        for entry, title_l, words in by_table.get(tbl, ()):
            score = 0.0
            for t in raw_tokens:
                if t in words:
                    score += 3.0
                elif t in title_l:
                    score += 1.5
            for t in exp_tokens:
                if t not in raw_tokens and t in words:
                    score += 0.8
            if score > 0.0:
                depth_penalty = entry.get("code", "").count("_") * 0.05
                scored.append((score - depth_penalty, entry))
    scored.sort(key=lambda x: (-x[0], len(x[1].get("code", ""))))
    return [item[1] for item in scored[: max(1, top_k)]]


_ROLE_DEFAULT_QUERIES: dict[str, dict[str, str]] = {
    "column": {"EF": "columns structural frame", "Ss": "column frame structural", "Pr": "structural steel concrete column"},
    "beam": {"EF": "beams structural frame", "Ss": "beam structural frame", "Pr": "structural beam girder"},
    "girder": {"EF": "bridge deck beams", "Ss": "bridge deck beam girder", "Pr": "bridge girder beam"},
    "bracing": {"EF": "structural frame bracing", "Ss": "bracing structural frame", "Pr": "steel bracing tie"},
    "chord": {"EF": "truss roof bridge", "Ss": "truss structural frame", "Pr": "hollow section steel"},
    "truss_web": {"EF": "truss roof bridge", "Ss": "truss structural frame", "Pr": "hollow section steel"},
    "slab": {"EF": "floors slabs decks", "Ss": "floor slab concrete deck", "Pr": "concrete slab flooring"},
    "deck": {"EF": "bridge decks slabs", "Ss": "bridge deck slab", "Pr": "bridge deck concrete steel"},
    "wall": {"EF": "walls retaining structural", "Ss": "wall structural retaining", "Pr": "concrete wall blockwork"},
    "roof": {"EF": "roofs canopies", "Ss": "roof cladding decking", "Pr": "profiled metal roof sheeting"},
    "footpath": {"EF": "pavements footpaths", "Ss": "paving footpath slab", "Pr": "concrete paving kerb"},
    "footing": {"EF": "foundations substructure", "Ss": "pad strip foundation", "Pr": "foundation concrete footing"},
    "pile": {"EF": "piled foundations", "Ss": "pile foundation", "Pr": "concrete pile"},
    "bearing": {"EF": "bridge bearings", "Ss": "bridge bearing", "Pr": "structural bearing elastomeric"},
    "link": {"EF": "structural connections", "Ss": "structural joints connections", "Pr": "mechanical fastener bolt"},
}


def resolve_codes_for_component(
    description: str,
    role: str,
    material: str | None = None,
    *,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve verified Uniclass 2015 EF, Ss, and Pr candidate codes for any structural component."""
    ipath_key = str(Path(index_path).resolve()) if index_path is not None else str(DEFAULT_INDEX_PATH.resolve())
    cache_key = (description.strip().lower(), (role or "").strip().lower(), (material or "").strip().lower(), ipath_key)
    if cache_key in _RESOLVE_CACHE:
        return _RESOLVE_CACHE[cache_key]

    role_key = (role or "").strip().lower()
    mat_str = (material or "").strip()
    base_q = f"{description} {role_key} {mat_str}".strip()
    defaults = _ROLE_DEFAULT_QUERIES.get(role_key, {})

    candidates: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, str] = {}

    for tbl, field_name in (("EF", "uniclass_ef"), ("Ss", "uniclass_ss"), ("Pr", "uniclass_pr")):
        q = f"{base_q} {defaults.get(tbl, '')}".strip()
        hits = search_uniclass(q, tables=(tbl,), top_k=5, uniclass_dir=uniclass_dir, index_path=index_path)
        if not hits and defaults.get(tbl):
            hits = search_uniclass(defaults[tbl], tables=(tbl,), top_k=5, uniclass_dir=uniclass_dir, index_path=index_path)
        if not hits:
            hits = search_uniclass("structural", tables=(tbl,), top_k=3, uniclass_dir=uniclass_dir, index_path=index_path)
        candidates[tbl] = hits
        selected[field_name] = hits[0]["code"] if hits else ""

    res = {
        "uniclass_ef": selected["uniclass_ef"],
        "uniclass_ss": selected["uniclass_ss"],
        "uniclass_pr": selected["uniclass_pr"],
        "candidates": candidates,
    }
    _RESOLVE_CACHE[cache_key] = res
    return res
