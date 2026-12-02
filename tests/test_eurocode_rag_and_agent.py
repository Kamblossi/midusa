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
from engine.llm_provider import (
    DEFAULT_LLM_TIMEOUT_S,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEST_TIMEOUT_S,
    _build_chat_completions_url,
    _parse_chat_completion_stream,
    call_llm_json,
    get_configured_llm_timeout_s,
    test_llm_connection as check_llm_connection,
)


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
    assert status["chunk_count"] == first["chunk_count"]
    assert status["is_indexed"] is True
    assert status["last_indexed_at"] is not None
    assert status["needs_reindex"] is False

    # Force re-index must persist manifest & chunks and handle corrupt PDF safely
    (cdir / "corrupt.pdf").write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-stream")
    forced = index_eurocodes(corpus_dir=cdir, index_dir=idir, force=True)
    assert forced["status"] == "ok"
    assert forced["indexed_files"] == 4
    assert forced["is_indexed"] is True
    assert "corrupt.pdf" in forced["unreadable_pdfs"]
    assert (idir / "manifest.json").is_file()
    assert (idir / "chunks.json").is_file()

    status_after_force = get_corpus_status(corpus_dir=cdir, index_dir=idir)
    assert status_after_force["indexed_files"] == 4
    assert status_after_force["chunk_count"] == forced["chunk_count"]
    assert status_after_force["is_indexed"] is True
    assert status_after_force["last_indexed_at"] == forced["last_indexed_at"]

    hits = query_eurocodes("elevated water tank EN 1991-4", top_k=3, corpus_dir=cdir, index_dir=idir)
    assert hits
    assert hits[0]["doc_name"] == "EN 1991-4 Silos and tanks.md"
    assert "EN 1991-4" in hits[0]["clause_hint"]
    assert hits[0]["page"] == 1
    assert hits[0]["score"] > 0
    assert "9.81" in hits[0]["excerpt"]


def test_llm_stream_accumulates_content_without_reasoning() -> None:
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"private reasoning","content":""},"finish_reason":null}]}',
        "",
        'data: {"choices":[{"delta":{"content":"{\\"ok\\":"},"finish_reason":null}]}',
        "",
        'data: {"choices":[{"delta":{"content":" true}"},"finish_reason":"stop"}]}',
        "",
        "data: [DONE]",
        "",
    ]

    body = _parse_chat_completion_stream(lines)

    assert body["choices"][0]["message"]["content"] == '{"ok": true}'
    assert body["choices"][0]["finish_reason"] == "stop"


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
    assert captured[-1][2]["stream"] is True
    assert captured[-1][2]["max_tokens"] == DEFAULT_MAX_TOKENS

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

    # 4. QwenCloud (ap-southeast-1 / qwencloud.com) + deepseek-v4.1-flash + 400 retry + HTTP error detail
    def mock_qwencloud_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        captured.append((url, headers, payload))
        if "response_format" in payload:
            return _MockResponse(400, {"error": {"message": "response_format not supported"}})
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": json.dumps({"project_summary": "QwenCloud OK", "questions": [], "si_parameters": []})}}]},
        )

    res_qc = call_llm_json(
        "sys",
        "user",
        provider="qwencloud",
        model="deepseek-v4.1-flash",
        api_key="sk-qc-test",
        base_url="https://ap-southeast-1.qwencloud.com/v1",
        http_post=mock_qwencloud_post,
    )
    assert res_qc["ok"] is True
    assert res_qc["mode"] == "llm"
    assert res_qc["provider"] == "qwen"
    assert res_qc["model"] == "deepseek-v4.1-flash"
    assert captured[-1][0] == "https://ap-southeast-1.qwencloud.com/v1/chat/completions"

    def mock_401_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        return _MockResponse(401, {"error": {"message": "Invalid API-key provided"}})

    res_err = call_llm_json(
        "sys",
        "user",
        provider="qwen",
        model="qwen3.8-flash",
        api_key="bad-key",
        http_post=mock_401_post,
    )
    assert res_err["ok"] is False
    assert res_err["mode"] == "deterministic_fallback"
    assert "401" in (res_err["error"] or "")
    assert "Invalid API-key provided" in (res_err["error"] or "")

    # 5. QwenCloud / DashScope URL normalization + test_llm_connection
    assert _build_chat_completions_url("https://ap-southeast-1.qwencloudapi.com") == "https://ap-southeast-1.qwencloudapi.com/v1/chat/completions"
    assert _build_chat_completions_url("https://dashscope-intl.aliyuncs.com") == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert _build_chat_completions_url("https://dashscope-intl.aliyuncs.com/compatible-mode") == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert _build_chat_completions_url("https://api.qwencloud.com/v1/chat/completions") == "https://api.qwencloud.com/v1/chat/completions"

    keyless_test = check_llm_connection(provider="qwen", api_key="")
    assert keyless_test["ok"] is False
    assert keyless_test["mode"] == "deterministic_fallback"
    assert "No API key" in keyless_test["message"]

    live_test = check_llm_connection(
        provider="qwen",
        model="qwen3.8-flash",
        api_key="sk-live-test",
        base_url="https://ap-southeast-1.qwencloudapi.com",
        http_post=mock_openai_post,
    )
    assert live_test["ok"] is True
    assert live_test["mode"] == "llm"
    assert live_test["endpoint_url"] == "https://ap-southeast-1.qwencloudapi.com/v1/chat/completions"
    assert "Confirmed: Live LLM Ready" in live_test["message"]

    # 6. Unbounded read timeout (None) by default, configured override, reasoning token budget, and transient ReadTimeout retry
    import os
    import httpx

    assert DEFAULT_LLM_TIMEOUT_S is None
    assert DEFAULT_TEST_TIMEOUT_S is None
    assert DEFAULT_MAX_TOKENS == 16384
    assert get_configured_llm_timeout_s() is None

    os.environ["MIDUSA_LLM_READ_TIMEOUT_S"] = "240"
    try:
        assert get_configured_llm_timeout_s() == 240.0
    finally:
        os.environ.pop("MIDUSA_LLM_READ_TIMEOUT_S", None)

    retry_calls = {"n": 0}

    def mock_retry_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float | None) -> _MockResponse:
        retry_calls["n"] += 1
        assert payload["max_tokens"] == DEFAULT_MAX_TOKENS
        assert timeout_s is None
        if retry_calls["n"] == 1:
            raise httpx.ReadTimeout("simulated read timeout")
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": "<think>reasoning</think>```json\n{\"project_summary\": \"Recovered\", \"questions\": [], \"si_parameters\": []}\n```"}}]},
        )

    retried = call_llm_json(
        "sys",
        "user",
        provider="qwen",
        model="deepseek-v4.1-flash",
        api_key="sk-retry",
        retry_delay_s=0.0,
        http_post=mock_retry_post,
    )
    assert retry_calls["n"] == 2
    assert retried["ok"] is True
    assert retried["mode"] == "llm"
    assert retried["data"]["project_summary"] == "Recovered"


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

    # Decisive SI update when user changes tank_volume_m3 and vb0_m_s
    updated = run_eurocode_inquiry(
        brief=brief,
        answers={"tank_volume_m3": 5.0, "vb0_m_s": 26, "q_allow_kpa": 180},
        corpus_dir=cdir,
        index_dir=idir,
    )
    u_si = {p["key"]: p for p in updated["design_basis"]["si_parameters"]}
    assert u_si["P_live_kn"]["value"] == 49.05
    assert u_si["wind_pressure_kpa"]["value"] == 0.422
    assert "5.0 m³" in updated["design_basis"]["project_summary"]
    assert updated["design_basis"]["next_steps"]

    # Culvert typology check
    culv = run_eurocode_inquiry(
        brief="Design a 3m x 2m box culvert crossing in Kisumu",
        corpus_dir=cdir,
        index_dir=idir,
    )
    assert any("EN 1991-2" in c for c in culv["design_basis"]["governing_codes"])
    assert not re.search(r"\bACI\b", json.dumps(culv), re.IGNORECASE)

    # Compact excerpt formatting in prompt sent to LLM
    long_doc = cdir / "EN 1990 Long.txt"
    long_doc.write_text("EN 1990 Clause 6.4.3.2: " + ("load combination " * 60), encoding="utf-8")
    index_eurocodes(corpus_dir=cdir, index_dir=idir, force=True)

    captured_prompt: dict[str, str] = {}

    def mock_capture_prompt(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> _MockResponse:
        captured_prompt["user"] = payload["messages"][1]["content"]
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": json.dumps({"project_summary": "OK", "questions": [], "si_parameters": []})}}]},
        )

    run_eurocode_inquiry(
        brief="EN 1990 load combination check",
        provider="openai",
        api_key="sk-cap",
        corpus_dir=cdir,
        index_dir=idir,
        http_post=mock_capture_prompt,
    )
    excerpt_lines = [ln for ln in captured_prompt["user"].splitlines() if ln.startswith("- [")]
    assert excerpt_lines
    assert all(len(ln) <= 620 for ln in excerpt_lines)
