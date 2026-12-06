"""UTF-8 and IRC line splitting helpers."""

from __future__ import annotations


def utf8_prefix(text: str, max_bytes: int) -> str:
    """Return the longest prefix of ``text`` that fits in ``max_bytes``.

    The result never splits a code point. At least one character is returned
    when ``text`` is non-empty, even if that character alone exceeds the limit.
    """
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    prefix = encoded[:max_bytes].decode("utf-8", "ignore")
    if not prefix and text:
        return text[0]
    return prefix


def split_text(text: str, max_bytes: int) -> list[str]:
    """Split text into UTF-8-safe chunks, preferring word boundaries."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be greater than zero")

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining.encode("utf-8")) <= max_bytes:
            chunks.append(remaining)
            break
        prefix = utf8_prefix(remaining, max_bytes)
        if not prefix:
            break
        if len(prefix) < len(remaining):
            space = prefix.rfind(" ")
            if space >= max(1, len(prefix) // 2):
                chunks.append(prefix[:space])
                remaining = remaining[space + 1 :]
                continue
        chunks.append(prefix)
        remaining = remaining[len(prefix) :]
    return chunks
