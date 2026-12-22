"""Utilities for safely splitting long Telegram text reports."""

from __future__ import annotations


def split_telegram_message(message: str, max_chars: int = 3500) -> list[str]:
    """Split text into bounded chunks while preserving every original character.

    Newline boundaries are preferred. A single overlong line is hard-split.
    The returned chunks can be sent sequentially through Telegram's text API.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if not message:
        return []

    chunks: list[str] = []
    current = ""

    for line in message.splitlines(keepends=True):
        if len(line) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            while len(line) > max_chars:
                chunks.append(line[:max_chars])
                line = line[max_chars:]

        if len(current) + len(line) > max_chars:
            if current:
                chunks.append(current)
            current = line
        else:
            current += line

    if current:
        chunks.append(current)

    return chunks
