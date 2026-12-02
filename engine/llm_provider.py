"""BYOK Multi-Provider LLM Client (OpenAI, Qwen/DashScope, Gemini, OpenAI-Compatible) with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

DEFAULT_LLM_TIMEOUT_S: float | None = None
DEFAULT_CONNECT_TIMEOUT_S = 30.0
DEFAULT_TEST_TIMEOUT_S: float | None = None
DEFAULT_MAX_TOKENS = 2048
TRANSIENT_HTTP_STATUSES = {502, 503, 504}


def get_configured_llm_timeout_s() -> float | None:
    for env_key in ("MIDUSA_LLM_READ_TIMEOUT_S", "MIDUSA_LLM_TIMEOUT_S"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    return DEFAULT_LLM_TIMEOUT_S

SUPPORTED_PROVIDERS = ("openai", "qwen", "gemini", "openai_compatible")

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "qwen": "qwen-plus",
    "gemini": "gemini-2.5-flash",
    "openai_compatible": "llama3.1:8b",
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai_compatible": "http://127.0.0.1:11434/v1",
}


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    timeout_s: float | None = DEFAULT_LLM_TIMEOUT_S
    max_tokens: int = DEFAULT_MAX_TOKENS


def normalize_provider(provider: str | None) -> str:
    raw = (provider or "openai").strip().lower().replace("-", "_")
    if raw in {"dashscope", "alibaba", "qwen_dashscope", "qwencloud", "qwen_cloud"}:
        return "qwen"
    if raw in {"local", "ollama", "llama_cpp", "vllm", "custom"}:
        return "openai_compatible"
    if raw in SUPPORTED_PROVIDERS:
        return raw
    return "openai"


def _build_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return "/v1/chat/completions"
    if cleaned.endswith("/chat/completions"):
        return cleaned
    parts = urlsplit(cleaned)
    path = parts.path.rstrip("/")
    host = (parts.netloc or "").lower()
    if not path:
        if "aliyuncs.com" in host:
            return f"{cleaned}/compatible-mode/v1/chat/completions"
        return f"{cleaned}/v1/chat/completions"
    if path.endswith("/compatible-mode"):
        return f"{cleaned}/v1/chat/completions"
    return f"{cleaned}/chat/completions"


def _extract_http_error_detail(resp: Any) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:220]
            if body.get("message"):
                return str(body["message"])[:220]
            if body.get("detail"):
                return str(body["detail"])[:220]
    except Exception:
        pass
    text = str(getattr(resp, "text", "") or "").strip()
    return text[:220] if text else ""


def _extract_json_from_text(text: str) -> dict[str, Any] | None:
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not stripped:
        return None
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(stripped[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _default_http_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float | None) -> Any:
    connect_t = min(DEFAULT_CONNECT_TIMEOUT_S, timeout_s) if timeout_s is not None else DEFAULT_CONNECT_TIMEOUT_S
    timeout = httpx.Timeout(connect=connect_t, read=timeout_s, write=30.0, pool=30.0)
    return httpx.post(url, headers=headers, json=payload, timeout=timeout)


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    retry_delay_s: float = 1.5,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Invoke a BYOK LLM provider expecting a JSON object response.

    Never persists API keys to disk. Retries once on transient timeout or 502/503/504.
    """
    prov = normalize_provider(provider)
    resolved_model = (model or "").strip() or DEFAULT_MODELS[prov]
    resolved_key = (api_key or "").strip()
    resolved_base = (base_url or "").strip().rstrip("/") or DEFAULT_BASE_URLS[prov]
    resolved_timeout = float(timeout_s) if timeout_s is not None else get_configured_llm_timeout_s()

    # Require API key for cloud providers; allow local openai_compatible if a custom base_url is provided
    has_credentials = bool(resolved_key) or (prov == "openai_compatible" and bool((base_url or "").strip()))
    if not has_credentials:
        return {
            "ok": False,
            "mode": "deterministic_fallback",
            "provider": prov,
            "model": resolved_model,
            "data": None,
            "error": "No BYOK API key supplied; using deterministic Eurocode fallback.",
        }

    poster = http_post or _default_http_post

    def _post_with_retry(url: str, headers: dict[str, str], payload: dict[str, Any]) -> Any:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = poster(url, headers, payload, resolved_timeout)
                code = int(getattr(resp, "status_code", 0) or 0)
                if code in TRANSIENT_HTTP_STATUSES and attempt == 0:
                    if retry_delay_s > 0:
                        time.sleep(retry_delay_s)
                    continue
                return resp
            except (httpx.TimeoutException, TimeoutError) as exc:
                last_exc = exc
                if attempt == 0:
                    if retry_delay_s > 0:
                        time.sleep(retry_delay_s)
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unexpected retry exit")

    try:
        if prov == "gemini":
            url = f"{resolved_base}/models/{resolved_model}:generateContent?key={resolved_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": max_tokens,
                    "responseMimeType": "application/json",
                },
            }
            resp = _post_with_retry(url, headers, payload)
            status = int(getattr(resp, "status_code", 0) or 0)
            if status < 200 or status >= 300:
                detail = _extract_http_error_detail(resp)
                return {
                    "ok": False,
                    "mode": "deterministic_fallback",
                    "provider": prov,
                    "model": resolved_model,
                    "data": None,
                    "error": f"Gemini HTTP {status}" + (f": {detail}" if detail else ""),
                }
            body = resp.json()
            candidates = body.get("candidates") or []
            parts = (((candidates[0] if candidates else {}).get("content") or {}).get("parts")) or []
            raw_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        else:
            # OpenAI, Qwen (QwenCloud / DashScope compatible-mode), and OpenAI-Compatible (Ollama / llama.cpp)
            url = _build_chat_completions_url(resolved_base)
            headers = {"Content-Type": "application/json"}
            if resolved_key:
                headers["Authorization"] = f"Bearer {resolved_key}"
            payload = {
                "model": resolved_model,
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            resp = _post_with_retry(url, headers, payload)
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 400:
                # Some QwenCloud / DeepSeek / local endpoints reject response_format=json_object
                payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
                resp = _post_with_retry(url, headers, payload_no_rf)
                status = int(getattr(resp, "status_code", 0) or 0)
            if status < 200 or status >= 300:
                detail = _extract_http_error_detail(resp)
                return {
                    "ok": False,
                    "mode": "deterministic_fallback",
                    "provider": prov,
                    "model": resolved_model,
                    "endpoint_url": url,
                    "data": None,
                    "error": f"{prov} HTTP {status} ({url})" + (f": {detail}" if detail else ""),
                }
            body = resp.json()
            choices = body.get("choices") or []
            msg = (choices[0] if choices else {}).get("message") or {}
            raw_text = str(msg.get("content", ""))

        parsed = _extract_json_from_text(raw_text)
        if parsed is None:
            return {
                "ok": False,
                "mode": "deterministic_fallback",
                "provider": prov,
                "model": resolved_model,
                "data": None,
                "error": "LLM response was not valid JSON; using deterministic fallback.",
            }

        return {
            "ok": True,
            "mode": "llm",
            "provider": prov,
            "model": resolved_model,
            "data": parsed,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "deterministic_fallback",
            "provider": prov,
            "model": resolved_model,
            "data": None,
            "error": f"LLM request failed ({type(exc).__name__}): {exc}",
        }


def test_llm_connection(
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = DEFAULT_TEST_TIMEOUT_S,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float | None], Any] | None = None,
) -> dict[str, Any]:
    """Verify BYOK LLM provider connectivity without persisting or returning raw API keys."""
    t0 = time.perf_counter()
    prov = normalize_provider(provider)
    resolved_model = (model or "").strip() or DEFAULT_MODELS[prov]
    resolved_key = (api_key or "").strip()
    resolved_base = (base_url or "").strip().rstrip("/") or DEFAULT_BASE_URLS[prov]

    if prov == "gemini":
        safe_url = f"{resolved_base}/models/{resolved_model}:generateContent"
        request_url = f"{safe_url}?key={resolved_key}"
    else:
        request_url = _build_chat_completions_url(resolved_base)
        safe_url = request_url

    has_credentials = bool(resolved_key) or (prov == "openai_compatible" and bool((base_url or "").strip()))
    if not has_credentials:
        return {
            "ok": False,
            "mode": "deterministic_fallback",
            "provider": prov,
            "model": resolved_model,
            "endpoint_url": safe_url,
            "status_code": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "message": "No API key provided — Deterministic Eurocode Mode active.",
            "detail": "Add a BYOK API key (or local Base URL for OpenAI-Compatible) to enable live LLM synthesis.",
        }

    poster = http_post or _default_http_post
    try:
        if prov == "gemini":
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"role": "user", "parts": [{"text": 'Reply with JSON: {"ok": true}'}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 24},
            }
        else:
            headers = {"Content-Type": "application/json"}
            if resolved_key:
                headers["Authorization"] = f"Bearer {resolved_key}"
            payload = {
                "model": resolved_model,
                "temperature": 0.0,
                "max_tokens": 24,
                "messages": [{"role": "user", "content": "Reply with JSON: {\"ok\": true}"}],
            }

        resp = poster(request_url, headers, payload, timeout_s)
        status = int(getattr(resp, "status_code", 0) or 0)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if 200 <= status < 300:
            return {
                "ok": True,
                "mode": "llm",
                "provider": prov,
                "model": resolved_model,
                "endpoint_url": safe_url,
                "status_code": status,
                "latency_ms": latency_ms,
                "message": f"Confirmed: Live LLM Ready ({prov} · {resolved_model}, {latency_ms} ms)",
                "detail": f"Connected to {safe_url}",
            }

        detail = _extract_http_error_detail(resp)
        return {
            "ok": False,
            "mode": "deterministic_fallback",
            "provider": prov,
            "model": resolved_model,
            "endpoint_url": safe_url,
            "status_code": status,
            "latency_ms": latency_ms,
            "message": f"Connection failed (HTTP {status}) at {safe_url}",
            "detail": detail or f"Provider returned HTTP {status} for model '{resolved_model}'.",
        }
    except Exception as exc:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "mode": "deterministic_fallback",
            "provider": prov,
            "model": resolved_model,
            "endpoint_url": safe_url,
            "status_code": None,
            "latency_ms": latency_ms,
            "message": f"Connection error ({type(exc).__name__}) at {safe_url}",
            "detail": str(exc)[:220],
        }
