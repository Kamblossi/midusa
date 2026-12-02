"""BYOK Multi-Provider LLM Client (OpenAI, Qwen/DashScope, Gemini, OpenAI-Compatible) with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Callable

import httpx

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
    timeout_s: float = 35.0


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
    if cleaned.endswith("/chat/completions"):
        return cleaned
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
    stripped = text.strip()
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


def _default_http_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> Any:
    return httpx.post(url, headers=headers, json=payload, timeout=timeout_s)


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 35.0,
    http_post: Callable[[str, dict[str, str], dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Invoke a BYOK LLM provider expecting a JSON object response.

    Never persists API keys to disk. Returns a dict with:
      - ok: bool
      - mode: "llm" | "deterministic_fallback"
      - provider: normalized provider id
      - model: resolved model name
      - data: parsed JSON dict (when ok=True)
      - error: optional error reason (when ok=False)
    """
    prov = normalize_provider(provider)
    resolved_model = (model or "").strip() or DEFAULT_MODELS[prov]
    resolved_key = (api_key or "").strip()
    resolved_base = (base_url or "").strip().rstrip("/") or DEFAULT_BASE_URLS[prov]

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

    try:
        if prov == "gemini":
            url = f"{resolved_base}/models/{resolved_model}:generateContent?key={resolved_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            }
            resp = poster(url, headers, payload, timeout_s)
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
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            resp = poster(url, headers, payload, timeout_s)
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 400:
                # Some QwenCloud / DeepSeek / local endpoints reject response_format=json_object
                payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
                resp = poster(url, headers, payload_no_rf, timeout_s)
                status = int(getattr(resp, "status_code", 0) or 0)
            if status < 200 or status >= 300:
                detail = _extract_http_error_detail(resp)
                return {
                    "ok": False,
                    "mode": "deterministic_fallback",
                    "provider": prov,
                    "model": resolved_model,
                    "data": None,
                    "error": f"{prov} HTTP {status}" + (f": {detail}" if detail else ""),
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
            "error": f"LLM request failed ({type(exc).__name__}); using deterministic fallback.",
        }
