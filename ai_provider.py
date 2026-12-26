"""Small, provider-aware text completion client for the SOL Telegram bot.

Supports OpenAI Responses and FreeAI's OpenAI-compatible Chat Completions API.
API credentials are read only from environment variables and are never logged.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

import requests


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
FREEAI_DEFAULT_BASE_URL = "https://www.freeai.com/api/v1"
FREEAI_DEFAULT_MODEL = "auto/coding:free"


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
    """Extract assistant text from standard Chat Completions response shapes."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message", {})
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        fragments = []
        for part in content:
            if isinstance(part, dict):
                value = part.get("text")
                if isinstance(value, str) and value.strip():
                    fragments.append(value.strip())
        return "\n".join(fragments).strip()
    return ""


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
    else:
        answer = _extract_responses_text(result)
    if not answer:
        raise RuntimeError("AI_EMPTY_RESPONSE")
    return answer
