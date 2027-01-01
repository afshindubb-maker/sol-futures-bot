"""Small, provider-aware text completion client for the SOL Telegram bot.

Supports OpenAI Responses and FreeAI's OpenAI-compatible Chat Completions API.
API credentials are read only from environment variables and are never logged.
"""
from __future__ import annotations

import json
import logging
import os
import time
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


def _extract_streamed_chat_completion_text(
    response: requests.Response,
    requested_max_tokens: int | None = None,
    max_elapsed_seconds: float | None = None,
) -> str:
    """Read FreeAI SSE output and retain safe diagnostics for truncated streams."""
    started_at = time.monotonic()
    first_event_ms = None
    first_content_ms = None
    fragments: list[str] = []
    finish_reason = None
    received_done = False
    returned_model = "unknown"
    usage: dict[str, Any] = {}
    response_headers = getattr(response, "headers", {}) or {}
    request_id = (
        response_headers.get("x-request-id")
        or response_headers.get("X-Request-ID")
        or "unknown"
    )

    try:
        # Keep SSE bytes intact here. Requests may guess a non-UTF-8 charset
        # from the provider's Content-Type and corrupt Persian text before we
        # get a chance to decode it. Decode each complete line explicitly as UTF-8.
        for raw_line in response.iter_lines(decode_unicode=False):
            if isinstance(raw_line, bytes):
                line = raw_line.decode("utf-8", errors="replace").strip()
            elif isinstance(raw_line, str):
                line = raw_line.strip()
            else:
                continue

            elapsed_seconds = time.monotonic() - started_at
            if (
                max_elapsed_seconds is not None
                and elapsed_seconds >= max_elapsed_seconds
            ):
                logger.warning(
                    "freeai_stream_total_timeout elapsed_ms=%d limit_ms=%d "
                    "first_content_ms=%s request_id=%s output_chars=%d",
                    int(elapsed_seconds * 1000),
                    int(max_elapsed_seconds * 1000),
                    first_content_ms if first_content_ms is not None else "none",
                    request_id,
                    sum(len(part) for part in fragments),
                )
                raise RuntimeError("AI_STREAM_TOTAL_TIMEOUT")

            # FreeAI sends SSE comment heartbeats while waiting for a model.
            # Check the wall-clock budget above even on those comment lines.
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data and first_event_ms is None:
                first_event_ms = int((time.monotonic() - started_at) * 1000)
            if data == "[DONE]":
                received_done = True
                break

            try:
                event = json.loads(data)
            except (TypeError, ValueError):
                logger.warning("freeai_stream_invalid_event")
                continue
            if not isinstance(event, dict):
                continue

            error = event.get("error")
            if isinstance(error, dict):
                code = str(error.get("code") or error.get("type") or "stream_error")
                safe_code = "".join(
                    char if char.isalnum() or char in "_-" else "_"
                    for char in code
                )[:80] or "stream_error"
                if code == "upstream_timeout":
                    raise RuntimeError("AI_HTTP_504_upstream_timeout")
                if code in {"upstream_error", "no_free_candidates", "models_on_cooldown"}:
                    raise RuntimeError("AI_HTTP_503_" + safe_code)
                if code == "task_limit":
                    raise RuntimeError("AI_HTTP_429_" + safe_code)
                raise RuntimeError("AI_STREAM_ERROR_" + safe_code)

            model = event.get("model")
            if isinstance(model, str) and model:
                returned_model = model[:120]

            # FreeAI may send a final usage-only SSE event after finish_reason.
            event_usage = event.get("usage")
            if isinstance(event_usage, dict):
                usage = event_usage

            choices = event.get("choices")
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                reason = choice.get("finish_reason")
                if reason:
                    finish_reason = str(reason)

                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    continue
                if delta.get("tool_calls"):
                    raise RuntimeError("AI_TOOL_CALL_UNSUPPORTED")

                content = delta.get("content")
                if isinstance(content, str) and content:
                    if first_content_ms is None:
                        first_content_ms = int((time.monotonic() - started_at) * 1000)
                    fragments.append(content)
                elif isinstance(content, list):
                    piece = _extract_chat_completion_text({
                        "choices": [{"message": {"content": content}}]
                    })
                    if piece:
                        if first_content_ms is None:
                            first_content_ms = int((time.monotonic() - started_at) * 1000)
                        fragments.append(piece)
                refusal = delta.get("refusal")
                if isinstance(refusal, str) and refusal:
                    if first_content_ms is None:
                        first_content_ms = int((time.monotonic() - started_at) * 1000)
                    fragments.append(refusal)
    finally:
        try:
            response.close()
        except Exception:
            pass

    if finish_reason == "length":
        completion_details = usage.get("completion_tokens_details")
        reasoning_tokens = (
            completion_details.get("reasoning_tokens")
            if isinstance(completion_details, dict)
            else "unknown"
        )
        logger.warning(
            "freeai_stream_truncated model=%s finish_reason=%s "
            "requested_max_tokens=%s prompt_tokens=%s completion_tokens=%s "
            "total_tokens=%s reasoning_tokens=%s output_chars=%d "
            "elapsed_ms=%d first_event_ms=%s first_content_ms=%s "
            "request_id=%s received_done=%s",
            returned_model,
            finish_reason,
            requested_max_tokens if requested_max_tokens is not None else "provider_default",
            usage.get("prompt_tokens", "unknown"),
            usage.get("completion_tokens", "unknown"),
            usage.get("total_tokens", "unknown"),
            reasoning_tokens,
            sum(len(part) for part in fragments),
            int((time.monotonic() - started_at) * 1000),
            first_event_ms if first_event_ms is not None else "none",
            first_content_ms if first_content_ms is not None else "none",
            request_id,
            received_done,
        )
        raise RuntimeError("AI_OUTPUT_TRUNCATED")

    if not received_done:
        raise RuntimeError("AI_STREAM_INCOMPLETE")
    answer = "".join(fragments).strip()
    if not answer:
        raise RuntimeError("AI_EMPTY_RESPONSE")
    logger.info(
        "freeai_stream_completed model=%s finish_reason=%s output_chars=%d "
        "elapsed_ms=%d first_event_ms=%s first_content_ms=%s request_id=%s",
        returned_model,
        finish_reason or "unknown",
        len(answer),
        int((time.monotonic() - started_at) * 1000),
        first_event_ms if first_event_ms is not None else "none",
        first_content_ms if first_content_ms is not None else "none",
        request_id,
    )
    return answer


def complete_text(
    instructions: str,
    messages: list[dict[str, str]],
    *,
    max_output_tokens: int | None = 550,
    timeout: int = 25,
    reasoning_effort: str = "low",
    reasoning_enabled: bool | None = None,
    freeai_reasoning_effort: str | None = None,
    use_web_search: bool = False,
    model_override: str | None = None,
) -> str:
    """Request a text completion from the provider selected in Environment."""
    config = get_provider_config()
    if not config["api_key"]:
        raise RuntimeError("AI_API_KEY_MISSING")
    if model_override is not None:
        if config["api_format"] != "chat_completions":
            raise RuntimeError("AI_MODEL_OVERRIDE_UNSUPPORTED")
        config = {**config, "model": str(model_override).strip()}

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
            "stream": True,
            # Ask FreeAI to include a final usage-only SSE chunk so we can
            # diagnose the actual serving model and token consumption.
            "stream_options": {"include_usage": True},
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max(1, int(max_output_tokens))
        if reasoning_enabled is not None and freeai_reasoning_effort is not None:
            raise ValueError("AI_REASONING_CONTROLS_CONFLICT")
        if freeai_reasoning_effort is not None:
            effort = str(freeai_reasoning_effort).strip().lower()
            if effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
                raise ValueError("AI_FREEAI_REASONING_EFFORT_INVALID")
            payload["reasoning"] = {"effort": effort}
        elif reasoning_enabled is not None:
            payload["reasoning"] = {"enabled": bool(reasoning_enabled)}
        # FreeAI's Auto Reasoning route uses its top-level effort control.
        # Direct model routes use the portable reasoning object above.
        if config["model"].startswith("auto/reasoning") and freeai_reasoning_effort is None:
            effort = reasoning_effort if reasoning_effort in {"low", "medium", "high"} else "low"
            payload["reasoning_effort"] = effort
    else:
        payload = {
            "model": config["model"],
            "instructions": instructions,
            "input": messages,
            "reasoning": {"effort": reasoning_effort},
            "store": False,
        }
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max(1, int(max_output_tokens))
        if use_web_search:
            payload["tools"] = [{"type": "web_search", "search_context_size": "low"}]

    request_started = time.monotonic()
    response = requests.post(
        config["endpoint"],
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=(config["api_format"] == "chat_completions"),
    )
    header_elapsed = time.monotonic() - request_started
    total_budget = max(5.0, float(timeout) * 1.5)
    stream_budget = max(0.0, total_budget - header_elapsed)
    if response.status_code >= 400:
        raise RuntimeError(
            f"AI_HTTP_{response.status_code}_{_response_error_code(response)}"
        )

    if config["api_format"] == "chat_completions":
        if stream_budget <= 0:
            try:
                response.close()
            finally:
                raise RuntimeError("AI_STREAM_TOTAL_TIMEOUT")
        answer = _extract_streamed_chat_completion_text(
            response,
            requested_max_tokens=max_output_tokens,
            max_elapsed_seconds=stream_budget,
        )
    else:
        result = response.json()
        if not isinstance(result, dict):
            raise RuntimeError("AI_INVALID_RESPONSE")
        answer = _extract_responses_text(result)
        if not answer:
            raise RuntimeError("AI_EMPTY_RESPONSE")
    return answer
