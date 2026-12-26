"""Small, provider-aware text completion client for the SOL Telegram bot.

Supports OpenAI Responses and FreeAI's OpenAI-compatible Chat Completions API.
API credentials are read only from environment variables and are never logged.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Mapping

import requests


logger = logging.getLogger(__name__)

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
FREEAI_DEFAULT_BASE_URL = "https://www.freeai.com/api/v1"
FREEAI_DEFAULT_MODEL = "auto/chat:free"


def get_provider_config(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the selected provider settings without exposing credentials."""
    env = os.environ if environ is None else environ
    provider = str(env.get("AI_PROVIDER", "openai")).strip().lower()

    if provider in {"freeai", "freeai.com"}:
        base_url = str(env.get("FREEAI_BASE_URL", FREEAI_DEFAULT_BASE_URL)).strip().rstrip("/")
        endpoint = (
            base_url
            if base_url.endswith("/chat/completions")
            else f"{base_url}/chat/completions"
        )
        return {
            "provider": "freeai",
            "display_name": "FreeAI",
            "key_env": "FREEAI_API_KEY",
            "api_key": str(env.get("FREEAI_API_KEY", "")).strip(),
            "endpoint": endpoint,
            "model": str(env.get("FREEAI_MODEL", FREEAI_DEFAULT_MODEL)).strip(),
            "api_format": "chat_completions",
        }

    if provider in {"openai", "openai-responses", "responses"}:
        return {
            "provider": "openai",
            "display_name": "OpenAI",
            "key_env": "OPENAI_API_KEY",
            "api_key": str(env.get("OPENAI_API_KEY", "")).strip(),
            "endpoint": str(env.get("OPENAI_API_URL", OPENAI_RESPONSES_URL)).strip(),
            "model": str(env.get("OPENAI_MODEL", "gpt-6.2-astra")).strip(),
            "api_format": "responses",
        }

    raise ValueError("AI_PROVIDER_UNSUPPORTED")


def is_configured(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the selected provider has a non-empty API key configured."""
    try:
        return bool(get_provider_config(environ)["api_key"])
    except (TypeError, ValueError):
        return False


def _response_error_code(response: requests.Response) -> str:
    try:
        payload = response.json()
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        if isinstance(error, dict):
            value = error.get("code") or error.get("type") or error.get("message")
        else:
            value = error
        value = str(value or "api_error")
    except (ValueError, TypeError, AttributeError):
        value = "api_error"
    safe = "".join(char if char.isalnum() or char in "_-" else "_" for char in value)
    return safe[:80] or "api_error"


def _extract_chat_completion_text(payload: Mapping[str, Any]) -> str:
    """Extract only user-visible assistant text from Chat Completions responses."""
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""

    message = first.get("message", {})
    if isinstance(message, dict):
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            return refusal.strip()

        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            fragments = []
            for part in content:
                if isinstance(part, str) and part.strip():
                    fragments.append(part.strip())
                elif isinstance(part, dict):
                    value = part.get("text")
                    if not isinstance(value, str):
                        value = part.get("content")
                    if isinstance(value, str) and value.strip():
                        fragments.append(value.strip())
            return "\n".join(fragments).strip()

    # Some OpenAI-compatible gateways still return the legacy text-completion
    # shape. Do not treat hidden reasoning fields as user-visible answer text.
    legacy_text = first.get("text")
    return legacy_text.strip() if isinstance(legacy_text, str) else ""


def _chat_completion_diagnostics(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return safe response-shape metadata; never include generated text."""
    choices = payload.get("choices")
    choice_count = len(choices) if isinstance(choices, list) else 0
    first = choices[0] if choice_count and isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first, dict) else {}
    if not isinstance(message, dict):
        message = {}

    content = message.get("content")
    if isinstance(content, str):
        content_type, content_chars = "string", len(content)
    elif isinstance(content, list):
        content_type = "list"
        content_chars = sum(
            len(part.get("text", "")) if isinstance(part, dict)
            and isinstance(part.get("text"), str) else 0
            for part in content
        )
    elif content is None:
        content_type, content_chars = "null", 0
    else:
        content_type, content_chars = type(content).__name__, 0

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    completion_tokens = usage.get("completion_tokens")
    return {
        "returned_model": str(payload.get("model") or "unknown")[:80],
        "finish_reason": str(first.get("finish_reason") or "unknown")[:40],
        "choice_count": choice_count,
        "message_keys": ",".join(sorted(str(key) for key in message.keys()))[:160],
        "content_type": content_type,
        "content_chars": content_chars,
        "completion_tokens": completion_tokens if isinstance(completion_tokens, int) else "unknown",
        "tool_call_count": len(message.get("tool_calls", []))
        if isinstance(message.get("tool_calls"), list) else 0,
        "reasoning_present": bool(message.get("reasoning") or message.get("reasoning_content")),
    }


def _extract_responses_text(payload: Mapping[str, Any]) -> str:
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    fragments = []
    output = payload.get("output")
    for item in output if isinstance(output, list) else []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                value = part.get("text")
                if isinstance(value, str) and value.strip():
                    fragments.append(value.strip())
    return "\n".join(fragments).strip()


def complete_text(
    instructions: str,
    messages: list[dict[str, str]],
    *,
    max_output_tokens: int = 550,
    timeout: int = 25,
    reasoning_effort: str = "low",
    use_web_search: bool = False,
) -> str:
    """Request a text completion from the provider selected in Environment."""
    config = get_provider_config()
    if not config["api_key"]:
        raise RuntimeError("AI_API_KEY_MISSING")

    headers = {
        "Authorization": "Bearer " + config["api_key"],
        "Content-Type": "application/json",
    }

    if config["api_format"] == "chat_completions":
        effective_instructions = instructions
        if use_web_search:
            effective_instructions += (
                "\n\nابزار جست‌وجوی وب در این اتصال فعال نیست؛ ادعا نکن که وب را جست‌وجو کرده‌ای "
                "و اطلاعات لحظه‌ای یا لینک تأییدنشده نساز."
            )
        payload = {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": effective_instructions},
                *messages,
            ],
            "max_tokens": max(1, int(max_output_tokens)),
            "stream": False,
        }
        # FreeAI documents reasoning_effort for its reasoning auto route. The
        # requested output budget includes reasoning tokens, so callers should
        # reserve enough headroom for a visible final answer.
        if config["model"].startswith("auto/reasoning"):
            effort = reasoning_effort if reasoning_effort in {"low", "medium", "high"} else "low"
            payload["reasoning_effort"] = effort
    else:
        payload = {
            "model": config["model"],
            "instructions": instructions,
            "input": messages,
            "max_output_tokens": max(1, int(max_output_tokens)),
            "reasoning": {"effort": reasoning_effort},
            "store": False,
        }
        if use_web_search:
            payload["tools"] = [{"type": "web_search", "search_context_size": "low"}]

    response = requests.post(
        config["endpoint"],
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"AI_HTTP_{response.status_code}_{_response_error_code(response)}"
        )

    result = response.json()
    if not isinstance(result, dict):
        raise RuntimeError("AI_INVALID_RESPONSE")
    if config["api_format"] == "chat_completions":
        answer = _extract_chat_completion_text(result)
        if not answer:
            diagnostics = _chat_completion_diagnostics(result)
            logger.warning(
                "freeai_empty_response model=%s finish_reason=%s choices=%d "
                "message_keys=%s content_type=%s content_chars=%d completion_tokens=%s "
                "tool_calls=%d reasoning_present=%s",
                diagnostics["returned_model"],
                diagnostics["finish_reason"],
                diagnostics["choice_count"],
                diagnostics["message_keys"] or "none",
                diagnostics["content_type"],
                diagnostics["content_chars"],
                diagnostics["completion_tokens"],
                diagnostics["tool_call_count"],
                diagnostics["reasoning_present"],
            )
            if diagnostics["finish_reason"] == "length":
                raise RuntimeError("AI_OUTPUT_TRUNCATED")
            if diagnostics["tool_call_count"]:
                raise RuntimeError("AI_TOOL_CALL_UNSUPPORTED")
            if diagnostics["choice_count"] == 0:
                raise RuntimeError("AI_EMPTY_CHOICES")
            raise RuntimeError("AI_EMPTY_RESPONSE")
    else:
        answer = _extract_responses_text(result)
        if not answer:
            raise RuntimeError("AI_EMPTY_RESPONSE")
    return answer
