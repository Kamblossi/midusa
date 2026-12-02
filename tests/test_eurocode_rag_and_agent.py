"""Tests for Phase 2: Local Eurocode RAG Indexer, BYOK Multi-Provider LLM Client, and Dynamic Eurocode Inquiry."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.engineering_agent import run_eurocode_inquiry
from engine.eurocode_rag import get_corpus_status, index_eurocodes, query_eurocodes
from engine.llm_provider import call_llm_json


class _MockResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def test_eurocode_rag_handles_missing_and_empty_corpus(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    idx_dir = tmp_path / "idx"

    res_missing = index_eurocodes(corpus_dir=missing_dir, index_dir=idx_dir)
    assert res_missing["status"] == "empty"
    assert res_missing["corpus_exists"] is False
    assert res_missing["indexed_files"] == 0
    assert res_missing["total_chunks"] == 0
    assert query_eurocodes("water tank wind", corpus_dir=missing_dir, index_dir=idx_dir) == []

    empty_dir = tmp_path / "empty_eurocodes"
    empty_dir.mkdir()
    res_empty = index_eurocodes(corpus_dir=empty_dir, index_dir=idx_dir)
    assert res_empty["status"] == "empty"
    assert res_empty["corpus_exists"] is True
    assert res_empty["indexed_files"] == 0


def test_eurocode_rag_indexes_md_txt_json_incrementally_and_queries(tmp_path: Path) -> None:
    cdir = tmp_path / "Eurocodes"
    idir = tmp_path / ".eurocode_index"
    cdir.mkdir()

    (cdir / "EN 1991-4 Silos and tanks.md").write_text(
        "# EN 1991-4 Actions on Silos and Tanks\n"
        "Clause 2.1 General: Characteristic liquid unit weight for water is 9.81 kN/m3.\n"
        "Elevated water tank towers shall consider wind overturning and seismic sloshing.\n",
        encoding="utf-8",
    )
    (cdir / "EN 1997-1 Geotechnical.txt").write_text(
        "Section 6.5 Spread foundations: Bearing resistance q_allow in kPa shall be verified under SLS.\n",
        encoding="utf-8",
    )
    (cdir / "kenya_na.json").write_text(
        json.dumps({"standard": "KS EN 1992-1-1:2004/NA:2025", "gamma_c": 1.50, "gamma_s": 1.15}),
        encoding="utf-8",
    )

    first = index_eurocodes(corpus_dir=cdir, index_dir=idir)
    assert first["status"] == "ok"
    assert first["indexed_files"] == 3
    assert first["updated_files"] == 3
    assert first["total_chunks"] >= 3

    # Incremental re-index should skip unchanged files
    second = index_eurocodes(corpus_dir=cdir, index_dir=idir)
    assert second["skipped_files"] == 3
    assert second["updated_files"] == 0

    status = get_corpus_status(corpus_dir=cdir, index_dir=idir)
    assert status["indexed_files"] == 3
    assert status["needs_reindex"] is False

    hits = query_eurocodes("elevated water tank EN 1991-4", top_k=3, corpus_dir=cdir, index_dir=idir)
    assert hits
    assert hits[0]["doc_name"] == "EN 1991-4 Silos and tanks.md"
    assert "EN 1991-4" in hits[0]["clause_hint"]
    assert hits[0]["page"] == 1
    assert hits[0]["score"] > 0
    assert "9.81" in hits[0]["excerpt"]


def test_byok_llm_provider_routing_and_fallback() -> None:
    # 1. No API key -> deterministic_fallback
    no_key = call_llm_json("sys", "user", provider="openai", api_key="")
    assert no_key["ok"] is False
    assert no_key["mode"] == "deterministic_fallback"

    # 2. OpenAI / Qwen / OpenAI-compatible routing with mocked HTTP
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def mock_openai_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        captured.append((url, headers, payload))
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": json.dumps({"project_summary": "OK", "questions": [], "si_parameters": []})}}]},
        )

    res_qwen = call_llm_json(
        "sys",
        "user",
        provider="qwen",
        model="qwen-plus",
        api_key="sk-qwen-test",
        http_post=mock_openai_post,
    )
    assert res_qwen["ok"] is True
    assert res_qwen["mode"] == "llm"
    assert res_qwen["provider"] == "qwen"
    assert "dashscope" in captured[-1][0]
    assert captured[-1][1]["Authorization"] == "Bearer sk-qwen-test"

    res_local = call_llm_json(
        "sys",
        "user",
        provider="openai_compatible",
        model="llama3.1:8b",
        base_url="http://127.0.0.1:11434/v1",
        http_post=mock_openai_post,
    )
    assert res_local["ok"] is True
    assert res_local["mode"] == "llm"
    assert captured[-1][0] == "http://127.0.0.1:11434/v1/chat/completions"

    # 3. Gemini routing with mocked HTTP
    def mock_gemini_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        captured.append((url, headers, payload))
        return _MockResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": json.dumps({"project_summary": "Gemini OK", "questions": [], "si_parameters": []})}]}}]},
        )

    res_gem = call_llm_json(
        "sys",
        "user",
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="gem-test-key",
        http_post=mock_gemini_post,
    )
    assert res_gem["ok"] is True
    assert res_gem["mode"] == "llm"
    assert "generativelanguage.googleapis.com" in captured[-1][0]
    assert "key=gem-test-key" in captured[-1][0]


def test_dynamic_eurocode_inquiry_water_tank_tower_fallback_and_llm(tmp_path: Path) -> None:
    cdir = tmp_path / "Eurocodes"
    idir = tmp_path / ".eurocode_index"
    cdir.mkdir()
    (cdir / "EN 1991-4 Tanks.txt").write_text(
        "EN 1991-4 Clause 2.1: Water tank structures require hydrostatic action and wind overturning checks.",
        encoding="utf-8",
    )

    brief = "design a water tank tower for our six-person house in Isinya"
    fb = run_eurocode_inquiry(
        brief=brief,
        answers={"q_allow_kpa": 180},
        corpus_dir=cdir,
        index_dir=idir,
    )
    assert fb["mode"] == "deterministic_fallback"
    assert len(fb["questions"]) >= 4
    q_ids = {q["id"] for q in fb["questions"]}
    assert "tank_volume_m3" in q_ids
    assert "tower_height_mm" in q_ids
    assert "q_allow_kpa" in q_ids

    basis = fb["design_basis"]
    assert "Isinya" in basis["project_summary"] or "6-person" in basis["project_summary"]
    assert any("EN 1991-4" in c for c in basis["governing_codes"])
    assert fb["citations"]
    si_map = {p["key"]: p for p in basis["si_parameters"]}
    assert si_map["q_allow_kpa"]["value"] == 180
    assert si_map["q_allow_kpa"]["source"] == "user_answer"
    # Zero ACI references anywhere in output
    assert not re.search(r"\bACI\b", json.dumps(fb), re.IGNORECASE)

    # Now test LLM mode with mocked OpenAI response
    def mock_llm(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        return _MockResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "project_summary": "3 m3 elevated steel water tank tower in Isinya (EN 1991-4 / EN 1993-1-1).",
                                    "governing_codes": ["EN 1990:2002", "EN 1991-4:2006", "EN 1993-1-1:2005"],
                                    "recommended_recipe": "rc_pad_footing",
                                    "questions": [
                                        {
                                            "id": "tank_volume_m3",
                                            "question": "Confirm tank capacity in m3?",
                                            "eurocode_basis": "EN 1991-4 §2",
                                            "why_it_matters": "Sets hydrostatic load.",
                                            "suggested_si_default": 3.0,
                                            "unit": "m³",
                                            "options": ["2.0", "3.0", "5.0"],
                                        }
                                    ],
                                    "si_parameters": [
                                        {
                                            "key": "q_allow_kpa",
                                            "label": "Allowable Bearing Pressure",
                                            "unit": "kPa",
                                            "value": 180,
                                            "source": "user_answer",
                                            "rationale": "EN 1997-1 §6.5",
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ]
            },
        )

    llm_out = run_eurocode_inquiry(
        brief=brief,
        answers={"q_allow_kpa": 180},
        provider="openai",
        api_key="sk-test",
        corpus_dir=cdir,
        index_dir=idir,
        http_post=mock_llm,
    )
    assert llm_out["mode"] == "llm"
    assert llm_out["design_basis"]["recommended_recipe"] == "rc_pad_footing"
    assert llm_out["questions"][0]["unit"] == "m³"
