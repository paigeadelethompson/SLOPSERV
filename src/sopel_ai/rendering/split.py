"""UTF-8 aware text helpers."""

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
