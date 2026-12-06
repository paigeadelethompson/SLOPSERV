"""IRC styling primitives built on top of ircstyle."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import ircstyle

MONOSPACE = "\x11"
STRIKETHROUGH = "\x1e"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_IRC_COLOR = re.compile(r"\x03(?:\d{1,2}(?:,\d{1,2})?)?")
_IRC_HEX_COLOR = re.compile(r"\x04[0-9A-Fa-f]{6}(?:,[0-9A-Fa-f]{6})?")


@dataclass(frozen=True)
class IrcStyle:
    """A composable set of IRC formatting attributes."""

    fg: int | None = None
    bg: int | None = None
    bold: bool = False
    italics: bool = False
    underline: bool = False
    monospace: bool = False
    strikethrough: bool = False

    @property
    def is_plain(self) -> bool:
        return not (
            self.fg is not None
            or self.bg is not None
            or self.bold
            or self.italics
            or self.underline
            or self.monospace
            or self.strikethrough
        )


def sanitize(text: str) -> str:
    """Normalize newlines and remove IRC/terminal control characters."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    normalized = _IRC_HEX_COLOR.sub("", normalized)
    normalized = _IRC_COLOR.sub("", normalized)
    return _CONTROL.sub("", normalized)


def merge_styles(*styles: IrcStyle) -> IrcStyle:
    """Combine styles, with later foreground/background colors winning."""
    result = IrcStyle()
    for style in styles:
        result = replace(
            result,
            fg=style.fg if style.fg is not None else result.fg,
            bg=style.bg if style.bg is not None else result.bg,
            bold=result.bold or style.bold,
            italics=result.italics or style.italics,
            underline=result.underline or style.underline,
            monospace=result.monospace or style.monospace,
            strikethrough=result.strikethrough or style.strikethrough,
        )
    return result


def apply_style(text: str, style: IrcStyle) -> str:
    """Apply a style to text with a self-contained reset."""
    if style.is_plain:
        return text

    body = ircstyle.style(
        text,
        fg=style.fg,
        bg=style.bg,
        bold=style.bold,
        italics=style.italics,
        underline=style.underline,
        reset=False,
    )
    prefix = ""
    suffix = ""
    if style.monospace:
        prefix += MONOSPACE
        suffix = MONOSPACE + suffix
    if style.strikethrough:
        prefix += STRIKETHROUGH
        suffix = STRIKETHROUGH + suffix
    return f"{prefix}{body}{suffix}{ircstyle.NORMAL}"
