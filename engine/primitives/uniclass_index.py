"""Local Uniclass 2015 (EF, Ss, Pr, SL, En) Indexer & Query Helper."""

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


def build_uniclass_index(
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Parse local Uniclass 2015 .xlsx spreadsheets into a fast JSON lookup index."""
    udir = Path(uniclass_dir) if uniclass_dir is not None else DEFAULT_UNICLASS_DIR
    ipath = Path(index_path) if index_path is not None else DEFAULT_INDEX_PATH

    if not force and ipath.is_file():
        try:
            cached = json.loads(ipath.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("codes"):
                return cached
        except Exception:
            pass

    codes: dict[str, dict[str, Any]] = {}
    table_counts: dict[str, int] = {}

    if udir.is_dir():
        for fpath in sorted(udir.glob("Uniclass2015_*_v*.xlsx")):
            parts = fpath.stem.split("_")
            tbl = parts[1] if len(parts) >= 2 else ""
            if tbl not in TARGET_TABLES:
                continue
            wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
            ws = wb.active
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

    payload = {
        "source_dir": str(udir),
        "table_counts": table_counts,
        "total_codes": len(codes),
        "codes": codes,
    }
    ipath.parent.mkdir(parents=True, exist_ok=True)
    ipath.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def get_uniclass_code(
    code: str,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> dict[str, Any] | None:
    idx = build_uniclass_index(uniclass_dir=uniclass_dir, index_path=index_path)
    return idx.get("codes", {}).get(code.strip())


def search_uniclass(
    query: str,
    tables: tuple[str, ...] = ("EF", "Ss", "Pr"),
    top_k: int = 10,
    uniclass_dir: Path | str | None = None,
    index_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    idx = build_uniclass_index(uniclass_dir=uniclass_dir, index_path=index_path)
    tokens = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 1]
    if not tokens:
        return []
    allowed = set(tables)
    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in idx.get("codes", {}).values():
        if entry.get("table") not in allowed:
            continue
        hay = f"{entry.get('code', '')} {entry.get('title', '')}".lower()
        hits = sum(1 for t in tokens if t in hay)
        if hits > 0:
            scored.append((hits, entry))
    scored.sort(key=lambda x: (-x[0], len(x[1].get("code", ""))))
    return [item[1] for item in scored[: max(1, top_k)]]
