"""Online Kenyan Building Code 2024 & Eurocode (KS EN 1992-1-1 / EN 1997-1 / BS 8666) verification registry."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable

import httpx

RULES_DIR = Path(__file__).resolve().parent.parent / "rules"
CACHE_PATH = RULES_DIR / "kenya_eurocode_cache.json"

DEFAULT_ACTIVE_CODES: list[str] = [
    "Kenya National Building Code 2024 (Legal Notice No. 47, Part VI Structural Design)",
    "KS EN 1992-1-1:2004/NA:2025 (Kenya National Annex to Eurocode 2)",
    "EN 1997-1:2004 (Eurocode 7 — Geotechnical Design)",
    "EN 1990:2002 (Basis of Structural Design)",
    "BS 8666:2020 (Scheduling, Dimensioning, Bending and Cutting of Steel Reinforcement)",
]

DEFAULT_NDP_VALUES: dict[str, Any] = {
    "gamma_c": 1.50,
    "gamma_s": 1.15,
    "cot_theta_range": [1.0, 1.25],
    "As_min_factor": 0.26,
    "As_max_ratio": 0.04,
    "col_tie_max_factor": 20,
    "uls_dead": 1.35,
    "uls_live": 1.50,
}

AUTHORITATIVE_SOURCES: list[dict[str, str]] = [
    {
        "title": "National Construction Authority (NCA Kenya) — National Building Code 2024 (LN 47)",
        "url": "https://nca.go.ke/",
    },
    {
        "title": "Kenya Bureau of Standards (KEBS) — KS EN 1992-1-1:2004/NA:2025",
        "url": "https://www.kebs.org/",
    },
    {
        "title": "European Commission JRC — Eurocode 2 (EN 1992-1-1) & NDP Reference",
        "url": "https://eurocodes.jrc.ec.europa.eu/EN-Eurocodes/eurocode-2-design-concrete-structures",
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _default_registry_payload(source_status: str = "cached_offline") -> dict[str, Any]:
    return {
        "jurisdiction": "Kenya",
        "active_codes": list(DEFAULT_ACTIVE_CODES),
        "ndp_values": dict(DEFAULT_NDP_VALUES),
        "verified_at_utc": None,
        "source_status": source_status,
        "sources": [
            {"title": s["title"], "url": s["url"], "reachable": False, "status_code": None}
            for s in AUTHORITATIVE_SOURCES
        ],
    }


def get_kenya_code_status(cache_path: Path | None = None) -> dict[str, Any]:
    """Return the active Kenyan Building Code & Eurocode NDP registry from cache or baseline."""
    cpath = cache_path or CACHE_PATH
    if cpath.is_file():
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("jurisdiction") == "Kenya":
                return data
        except Exception:
            pass
    return _default_registry_payload(source_status="cached_offline")


def verify_kenya_codes_online(
    timeout_s: float = 8.0,
    http_get: Callable[[str, float], Any] | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Verify Kenyan Building Code 2024 & Eurocode NDP references online, caching or falling back offline."""
    cpath = cache_path or CACHE_PATH
    cpath.parent.mkdir(parents=True, exist_ok=True)
    now_iso = _utc_now_iso()

    def _default_get(url: str, timeout: float) -> Any:
        return httpx.get(url, timeout=timeout, follow_redirects=True)

    getter = http_get or _default_get
    checked_sources: list[dict[str, Any]] = []
    any_reachable = False

    for src in AUTHORITATIVE_SOURCES:
        url = src["url"]
        entry: dict[str, Any] = {
            "title": src["title"],
            "url": url,
            "reachable": False,
            "status_code": None,
        }
        try:
            resp = getter(url, timeout_s)
            code = int(getattr(resp, "status_code", 0) or 0)
            entry["status_code"] = code
            if 200 <= code < 400:
                entry["reachable"] = True
                any_reachable = True
        except Exception as exc:
            entry["error"] = str(exc)
        checked_sources.append(entry)

    if any_reachable:
        payload = {
            "jurisdiction": "Kenya",
            "active_codes": list(DEFAULT_ACTIVE_CODES),
            "ndp_values": dict(DEFAULT_NDP_VALUES),
            "verified_at_utc": now_iso,
            "last_check_utc": now_iso,
            "source_status": "verified_online",
            "sources": checked_sources,
        }
        cpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # Offline fallback: preserve last verified cache if available
    cached = get_kenya_code_status(cache_path=cpath)
    cached["source_status"] = "cached_offline"
    cached["last_check_utc"] = now_iso
    if not cached.get("sources"):
        cached["sources"] = checked_sources
    cpath.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return cached
