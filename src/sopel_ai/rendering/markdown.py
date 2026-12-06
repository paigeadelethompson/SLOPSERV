"""Markdown to IRC rendering."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pygments import lex
from pygments.lexers import get_lexer_by_name
from pygments.token import (
    Comment,
    Error,
    Generic,
    Keyword,
    Name,
    Number,
    Operator,
    String,
    Text,
)
from pygments.util import ClassNotFound

from sopel_ai.rendering.irc import IrcStyle, apply_style, merge_styles, sanitize
from sopel_ai.rendering.split import utf8_prefix


@dataclass(frozen=True)
class _Segment:
    text: str
    style: IrcStyle


@dataclass(frozen=True)
class _Line:
    segments: tuple[_Segment, ...]


@dataclass
class _ListState:
    ordered: bool
    index: int = 0
    start: int = 1
    item_has_content: bool = False

    def marker(self) -> str:
        if self.ordered:
            return f"{self.index}. "
        return "• "


@dataclass
class _LinkState:
    href: str
    parts: list[str] = field(default_factory=list)


def _heading_style(level: int) -> IrcStyle:
    if level == 1:
        return IrcStyle(bold=True, underline=True)
    return IrcStyle(bold=True)


def _lexer_for(language: str) -> Any | None:
    name = language.strip().split(maxsplit=1)[0] if language.strip() else ""
    if not name:
        return None
    try:
        return get_lexer_by_name(name, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return None


def _style_for_token(token_type: Any) -> IrcStyle:
    base = IrcStyle(monospace=True)
    if token_type in Comment:
        return merge_styles(base, IrcStyle(fg=8, italics=True))
    if token_type in Keyword:
        return merge_styles(base, IrcStyle(fg=13, bold=True))
    if token_type in String:
        return merge_styles(base, IrcStyle(fg=10))
    if token_type in Number:
        return merge_styles(base, IrcStyle(fg=7))
    if token_type in Name.Function:
        return merge_styles(base, IrcStyle(fg=12))
    if token_type in Name.Class:
        return merge_styles(base, IrcStyle(fg=11, bold=True))
    if token_type in Name.Builtin:
        return merge_styles(base, IrcStyle(fg=6))
    if token_type in Operator:
        return merge_styles(base, IrcStyle(fg=14))
    if token_type in Error:
        return merge_styles(base, IrcStyle(fg=4, bold=True))
    if token_type in Generic.Heading or token_type in Generic.Subheading:
        return merge_styles(base, IrcStyle(fg=15, bold=True, underline=True))
    if token_type in Generic.Inserted:
        return merge_styles(base, IrcStyle(fg=10))
    if token_type in Generic.Deleted:
        return merge_styles(base, IrcStyle(fg=4))
    if token_type in Text:
        return merge_styles(base, IrcStyle(fg=14))
    return merge_styles(base, IrcStyle(fg=14))


def _highlight_lines(content: str, language: str) -> list[list[tuple[IrcStyle, str]]]:
    lexer = _lexer_for(language)
    tokens = lex(content, lexer) if lexer is not None else [(Text, content)]
    lines: list[list[tuple[IrcStyle, str]]] = [[]]
    for token_type, value in tokens:
        style = _style_for_token(token_type)
        parts = value.split("\n")
        for index, part in enumerate(parts):
            if part:
                lines[-1].append((style, part))
            if index < len(parts) - 1:
                lines.append([])
    if len(lines) > 1 and not lines[-1]:
        lines.pop()
    return lines


class _MarkdownRenderer:
    def __init__(self) -> None:
        self._lines: list[_Line] = []
        self._current: list[_Segment] = []
        self._pending_prefix = ""
        self._continuation = ""
        self._styles: list[IrcStyle] = []
        self._lists: list[_ListState] = []
        self._links: list[_LinkState] = []
        self._quote_depth = 0
        self._table_rows: list[list[list[_Segment]]] = []
        self._table_row: list[list[_Segment]] = []
        self._table_aligns: list[str] = []
        self._table_prefix = ""

    def render(self, text: str) -> list[_Line]:
        parser = MarkdownIt("commonmark").enable(["table", "strikethrough"])
        for token in parser.parse(text):
            self._block(token)
        self._end_block()
        return self._lines

    def _base_prefix(self) -> str:
        prefix = "> " * self._quote_depth
        for depth, state in enumerate(self._lists):
            if depth == len(self._lists) - 1:
                marker = state.marker()
                if state.item_has_content:
                    marker = " " * len(marker)
                prefix += "  " * depth + marker
            else:
                prefix += "  " * (depth + 1)
        return prefix

    def _continuation_prefix(self) -> str:
        return "> " * self._quote_depth + "  " * len(self._lists)

    def _current_style(self) -> IrcStyle:
        return merge_styles(*self._styles)

    def _begin_block(self) -> None:
        self._flush_line()
        self._pending_prefix = self._base_prefix()
        self._continuation = self._continuation_prefix()

    def _end_block(self) -> None:
        self._flush_line()
        self._pending_prefix = ""
        self._continuation = ""

    def _flush_line(self) -> None:
        if self._current:
            self._lines.append(_Line(tuple(self._current)))
            self._current = []

    def _ensure_prefix(self) -> None:
        if not self._current and self._pending_prefix:
            self._current.append(_Segment(self._pending_prefix, IrcStyle()))
            self._pending_prefix = ""

    def _write(self, text: str, style: IrcStyle | None = None) -> None:
        if not text:
            return
        chosen = style or self._current_style()
        parts = text.split("\n")
        for index, part in enumerate(parts):
            if part:
                self._ensure_prefix()
                self._current.append(_Segment(part, chosen))
                if self._lists:
                    self._lists[-1].item_has_content = True
                if self._links:
                    self._links[-1].parts.append(part)
            if index < len(parts) - 1:
                self._flush_line()
                self._pending_prefix = self._continuation

    def _inline(self, token: Token) -> None:
        for child in token.children or []:
            kind = child.type
            if kind in {"text", "text_special"}:
                self._write(child.content)
            elif kind == "code_inline":
                self._write(
                    child.content,
                    self._current_style_with(IrcStyle(fg=12, monospace=True)),
                )
            elif kind == "strong_open":
                self._styles.append(IrcStyle(bold=True))
            elif kind == "strong_close":
                self._styles.pop()
            elif kind == "em_open":
                self._styles.append(IrcStyle(italics=True))
            elif kind == "em_close":
                self._styles.pop()
            elif kind == "s_open":
                self._styles.append(IrcStyle(strikethrough=True))
            elif kind == "s_close":
                self._styles.pop()
            elif kind == "link_open":
                href = dict(child.attrs).get("href", "")
                self._links.append(_LinkState(href=str(href)))
                self._styles.append(IrcStyle(underline=True))
            elif kind == "link_close":
                self._styles.pop()
                link = self._links.pop()
                visible = "".join(link.parts)
                if link.href and link.href not in visible:
                    self._write(f" ({link.href})", IrcStyle())
            elif kind == "image":
                attributes = dict(child.attrs)
                source = str(attributes.get("src", ""))
                alt = child.content or ""
                self._write(f"{alt} ({source})" if alt else source)
            elif kind == "softbreak":
                self._write(" ")
            elif kind == "hardbreak":
                self._write("\n")
            elif kind == "html_inline":
                self._write(child.content)
            elif kind == "entity":
                self._write(html.unescape(child.content))
            elif child.content:
                self._write(child.content)

    def _current_style_with(self, extra: IrcStyle) -> IrcStyle:
        return merge_styles(self._current_style(), extra)

    def _code_block(self, content: str, language: str = "") -> None:
        prefix = f"{self._base_prefix()}│ "
        continuation = f"{self._continuation_prefix()}│ "
        for segments in _highlight_lines(content, language):
            self._pending_prefix = prefix
            self._continuation = continuation
            if not segments:
                self._write(" ", IrcStyle(fg=14, monospace=True))
            else:
                for style, part in segments:
                    self._write(part, style)
            self._flush_line()
        self._pending_prefix = ""
        self._continuation = ""

    def _emit_table(self) -> None:
        rows = self._table_rows
        self._table_rows = []
        if not rows:
            return
        columns = max(len(row) for row in rows)
        widths = [0] * columns
        for row in rows:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], _width(cell))
        for row in rows:
            segments: list[_Segment] = []
            if self._table_prefix:
                segments.append(_Segment(self._table_prefix, IrcStyle()))
            for index in range(columns):
                cell = row[index] if index < len(row) else []
                padding = widths[index] - _width(cell)
                align = self._table_aligns[index] if index < len(self._table_aligns) else ""
                if "right" in align:
                    left, right = padding, 0
                elif "center" in align:
                    left = padding // 2
                    right = padding - left
                else:
                    left, right = 0, padding
                if left:
                    segments.append(_Segment(" " * left, IrcStyle()))
                segments.extend(cell)
                if right and index < columns - 1:
                    segments.append(_Segment(" " * right, IrcStyle()))
                if index < columns - 1:
                    segments.append(_Segment(" │ ", IrcStyle()))
            self._lines.append(_Line(tuple(segments)))
        self._table_prefix = ""
        self._table_aligns = []

    def _block(self, token: Token) -> None:
        kind = token.type
        if kind == "inline":
            self._inline(token)
        elif kind == "paragraph_open":
            if not token.hidden:
                self._begin_block()
        elif kind == "paragraph_close":
            if not token.hidden:
                self._end_block()
        elif kind == "heading_open":
            level = int(token.tag[1])
            style = _heading_style(level)
            self._styles.append(style)
            self._begin_block()
        elif kind == "heading_close":
            self._end_block()
            self._styles.pop()
        elif kind == "bullet_list_open":
            self._lists.append(_ListState(ordered=False))
        elif kind == "ordered_list_open":
            start = int(dict(token.attrs).get("start", 1))
            self._lists.append(_ListState(ordered=True, index=start - 1, start=start))
        elif kind == "list_item_open":
            if self._lists:
                state = self._lists[-1]
                state.index += 1
                state.item_has_content = False
            self._begin_block()
        elif kind == "list_item_close":
            self._end_block()
        elif kind in {"bullet_list_close", "ordered_list_close"}:
            if self._lists:
                self._lists.pop()
        elif kind == "blockquote_open":
            self._quote_depth += 1
            self._begin_block()
        elif kind == "blockquote_close":
            self._end_block()
            self._quote_depth = max(0, self._quote_depth - 1)
        elif kind == "fence":
            self._code_block(token.content, token.info)
        elif kind == "code_block":
            self._code_block(token.content)
        elif kind == "hr":
            self._begin_block()
            self._write("─" * 40, IrcStyle(fg=14))
            self._end_block()
        elif kind == "html_block":
            self._begin_block()
            self._write(token.content)
            self._end_block()
        elif kind == "table_open":
            self._begin_block()
            self._table_prefix = self._pending_prefix
            self._pending_prefix = ""
            self._table_rows = []
            self._table_aligns = []
        elif kind == "tr_open":
            self._table_row = []
        elif kind in {"th_open", "td_open"}:
            if kind == "th_open":
                self._styles.append(IrcStyle(bold=True))
                if len(self._table_aligns) < len(self._table_row) + 1:
                    self._table_aligns.append(str(dict(token.attrs).get("style", "")))
        elif kind in {"th_close", "td_close"}:
            if kind == "th_close":
                self._styles.pop()
            self._table_row.append(self._current)
            self._current = []
        elif kind == "tr_close":
            self._table_rows.append(self._table_row)
        elif kind == "table_close":
            self._emit_table()
            self._end_block()


def _width(segments: list[_Segment]) -> int:
    return sum(len(segment.text) for segment in segments)


def _take_text(text: str, limit: int) -> str:
    prefix = utf8_prefix(text, limit)
    if prefix and len(prefix) < len(text):
        space = prefix.rfind(" ")
        if space >= max(1, len(prefix) // 2):
            return prefix[:space]
    return prefix


def _pack_segments(segments: tuple[_Segment, ...], line_length: int) -> list[str]:
    output: list[str] = []
    parts: list[str] = []
    used = 0

    def flush() -> None:
        nonlocal parts, used
        if parts:
            rendered = "".join(parts)
            if rendered.strip():
                output.append(rendered)
        parts = []
        used = 0

    for segment in segments:
        text = segment.text
        overhead = len(apply_style("", segment.style).encode("utf-8"))
        while text:
            available = line_length - used - overhead
            if available <= 0:
                if parts:
                    flush()
                    continue
                available = max(1, line_length - used)
            chunk = _take_text(text, available)
            if not chunk:
                chunk = text[0]
            styled = apply_style(chunk, segment.style)
            if used + len(styled.encode("utf-8")) > line_length and parts:
                flush()
                continue
            parts.append(styled)
            used += len(styled.encode("utf-8"))
            text = text[len(chunk) :]
            if text.startswith(" ") and not chunk.endswith(" "):
                text = text[1:]
            if text:
                flush()
    flush()
    return output


def _join_lines(lines: list[_Line], line_length: int | None) -> list[str]:
    output: list[str] = []
    for line in lines:
        if line_length is None:
            rendered = "".join(
                apply_style(segment.text, segment.style) for segment in line.segments
            )
            if rendered.strip():
                output.append(rendered)
        else:
            output.extend(_pack_segments(line.segments, line_length))
    return output


def render_markdown(text: str, *, line_length: int | None = None) -> list[str]:
    """Render Markdown into IRC-styled messages."""
    clean = sanitize(text)
    if not clean.strip():
        return []
    return _join_lines(_MarkdownRenderer().render(clean), line_length)


def render_reasoning(
    text: str,
    *,
    line_length: int | None = None,
    color: int = 14,
    prefix: str = "∴ ",
) -> list[str]:
    """Render reasoning as gray italic lines."""
    clean = sanitize(text)
    if not clean.strip():
        return []
    style = IrcStyle(fg=color, italics=True)
    label = prefix if prefix.endswith(" ") else f"{prefix} "
    continuation = " " * len(label)
    parts = [raw for raw in clean.split("\n") if raw.strip()]
    lines = [
        _Line(
            (_Segment(f"{label if index == 0 else continuation}{raw}", style),),
        )
        for index, raw in enumerate(parts)
    ]
    return _join_lines(lines, line_length)


def render_plain(
    text: str,
    *,
    line_length: int | None = None,
    style: IrcStyle | None = None,
) -> list[str]:
    """Render unstyled text with the same sanitizing rules."""
    clean = sanitize(text)
    if not clean:
        return []
    chosen = style or IrcStyle()
    lines = [_Line((_Segment(raw, chosen),)) for raw in clean.split("\n") if raw.strip()]
    return _join_lines(lines, line_length)
