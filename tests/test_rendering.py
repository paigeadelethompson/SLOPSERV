"""Markdown, styling, and splitting tests."""

import ircstyle

from sopel_ai.rendering import markdown as _markdown
from sopel_ai.rendering.irc import IrcStyle, apply_style, sanitize
from sopel_ai.rendering.reasoning import ReasoningBuffer, render_tool_breadcrumb


def render_markdown(text: str, *, line_length: int | None = None) -> list[str]:
    return _markdown.render_markdown(text, line_length=line_length)


def render_plain(text: str, *, line_length: int | None = None) -> list[str]:
    return _markdown.render_plain(text, line_length=line_length)


def render_reasoning(text: str, *, line_length: int | None = None, color: int = 14) -> list[str]:
    return _markdown.render_reasoning(text, line_length=line_length, color=color)


def visible(lines: list[str]) -> list[str]:
    return [ircstyle.unstyle(line).replace("\x11", "").replace("\x1e", "") for line in lines]


def test_sanitize_removes_control_codes_and_color_arguments() -> None:
    assert sanitize("a\x0304b\x02c\x0fd\r\ne\tf") == "abcd\ne    f"
    assert sanitize("\x04ff0000red\x0f") == "red"


def test_apply_style_plain_and_gray() -> None:
    assert apply_style("hello", IrcStyle()) == "hello"

    styled = apply_style("hello", IrcStyle(fg=14, italics=True))
    assert styled.startswith("\x0314")
    assert "\x1d" in styled
    assert styled.endswith("\x0f")
    assert ircstyle.unstyle(styled) == "hello"


def test_markdown_inline_and_blocks() -> None:
    output = render_markdown(
        "# Title\n\n**bold** and *italic* and `code`\n\n- one\n- two\n\n> quote"
    )
    text = "\n".join(visible(output))

    assert "Title" in text
    assert "# Title" not in text
    assert "bold and italic and code" in text
    assert "• one" in text
    assert "• two" in text
    assert "> quote" in text
    assert "\x02bold\x0f" in "\n".join(output)
    assert "\x1ditalic\x0f" in "\n".join(output)
    assert "\x11" in "\n".join(output)


def test_markdown_table_and_link() -> None:
    output = render_markdown("| a | b |\n|---|---|\n| 1 | 2 |\n\n[docs](https://example.com)")
    text = "\n".join(visible(output))

    assert "a │ b" in text
    assert "1 │ 2" in text
    assert "docs (https://example.com)" in text


def test_markdown_table_columns_align() -> None:
    output = render_markdown("| name | value |\n|---|---|\n| a | 10 |\n| longer | 2 |")

    assert visible(output) == [
        "name   │ value",
        "a      │ 10",
        "longer │ 2",
    ]


def test_markdown_table_honors_alignment() -> None:
    output = render_markdown("| left | right |\n|:--|--:|\n| a | 1 |\n| bbb | 222 |")

    assert visible(output) == [
        "left │ right",
        "a    │     1",
        "bbb  │   222",
    ]


def test_markdown_code_block() -> None:
    output = render_markdown("```python\nprint(1)\n```")
    text = "\n".join(visible(output))

    assert "│ print(1)" in text
    assert any("\x11" in line for line in output)


def test_code_block_uses_language_highlighting() -> None:
    output = render_markdown("```python\ndef hello():\n    return 1\n```")
    text = "\n".join(output)

    assert "\x0313" in text  # keyword
    assert "\x0312" in text  # function name
    assert "\x0307" in text  # number


def test_code_block_unknown_language_falls_back() -> None:
    output = render_markdown("```not-a-language\nx = 1\n```")

    assert visible(output) == ["│ x = 1"]


def test_code_block_preserves_blank_lines() -> None:
    output = render_markdown("```\na\n\nb\n```")
    lines = visible(output)

    assert len(lines) == 3
    assert lines[1].strip() == "│"


def test_markdown_strikethrough() -> None:
    output = render_markdown("~~gone~~")
    assert any("\x1e" in line for line in output)
    assert visible(output) == ["gone"]


def test_reasoning_is_gray_italic() -> None:
    output = render_reasoning("thinking\nmore thinking", color=14)

    assert len(output) == 2
    assert all(line.startswith("\x0314") for line in output)
    assert all("\x1d" in line for line in output)
    assert visible(output) == ["∴ thinking", "  more thinking"]


def test_plain_text_injection_is_removed() -> None:
    assert render_plain("\x0304red\x0f\nnext") == ["red", "next"]


def test_long_plain_text_is_not_truncated() -> None:
    text = "word " * 100
    output = render_plain(text)

    assert len(output) == 1
    assert output[0].split() == text.split()


def test_multibyte_text_is_preserved() -> None:
    text = "你好世界" * 50

    assert render_plain(text) == [text]


def test_styled_long_text_is_not_truncated() -> None:
    text = ("word " * 100).strip()
    output = render_markdown(f"**{text}**")

    assert len(output) == 1
    assert output[0].endswith("\x0f")
    assert visible(output)[0].count("word") == 100


def test_splits_at_explicit_line_length() -> None:
    text = "word " * 100
    output = render_plain(text, line_length=80)

    assert len(output) > 1
    assert all(len(line.encode("utf-8")) <= 80 for line in output)
    assert " ".join(output).split() == text.split()


def test_empty_input() -> None:
    assert render_markdown("") == []
    assert render_plain("") == []
    assert render_reasoning("") == []


def test_reasoning_continuation_matches_prefix_width() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0, prefix="∴")

    first = buffer.add("one\n", now=0.0)
    second = buffer.add("two\n", now=0.0)

    assert visible(first) == ["∴ one"]
    assert visible(second) == ["  two"]


def test_reasoning_buffer_emits_complete_lines_only() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0)

    assert buffer.add("The user", now=0.0) == []
    lines = buffer.add(" said hello.\n", now=0.0)

    assert visible(lines) == ["∴ The user said hello."]


def test_reasoning_buffer_throttles_lines() -> None:
    buffer = ReasoningBuffer(flush_interval=1.0)

    assert len(buffer.add("one\n", now=0.0)) == 1
    assert buffer.add("two\n", now=0.5) == []

    lines = buffer.add("three\n", now=1.0)
    assert visible(lines) == ["  two", "  three"]


def test_reasoning_buffer_emits_multiline_chunk() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0)

    lines = buffer.add("one\ntwo\n", now=0.0)

    assert visible(lines) == ["∴ one", "  two"]


def test_reasoning_buffer_holds_partial_after_complete_lines() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0, max_hold_seconds=10.0)

    first = buffer.add("done\npartial", now=0.0)
    assert visible(first) == ["∴ done"]

    tail = buffer.flush(now=0.1, force=True)
    assert visible(tail) == ["  partial"]


def test_reasoning_buffer_releases_stale_partial() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0, max_hold_seconds=2.0)

    assert buffer.add("waiting", now=0.0) == []
    lines = buffer.add(" more", now=3.0)

    assert visible(lines) == ["∴ waiting more"]


def test_reasoning_buffer_caps_lines() -> None:
    buffer = ReasoningBuffer(flush_interval=0.0, max_lines=2)

    first = buffer.add("one\ntwo\nthree\n", now=0.0)
    assert visible(first) == ["∴ one", "  two"]
    assert buffer.add("four\n", now=0.0) == []


def test_reasoning_buffer_force_flush_and_reset() -> None:
    buffer = ReasoningBuffer(flush_interval=10.0, _clock=lambda: 0.0)
    assert buffer.add("one", now=0.0) == []
    assert buffer.add("two", now=0.1) == []
    assert len(buffer.flush(now=0.2, force=True)) == 1

    buffer.reset()
    lines = buffer.add("again\n", now=0.3)
    assert len(lines) == 1
    assert visible(lines) == ["∴ again"]


def test_reasoning_buffer_hard_caps_a_long_word() -> None:
    buffer = ReasoningBuffer(
        flush_interval=0.0,
        max_pending_chars=5,
        max_hold_seconds=10.0,
    )

    lines = buffer.add("abcdefgh", now=0.0)

    assert len(lines) == 1
    assert "abcdefgh" in visible(lines)[0]


def test_tool_breadcrumb_is_gray() -> None:
    output = render_tool_breadcrumb("sandbox_exec", "python")

    assert len(output) == 1
    assert output[0].startswith("\x0314")
    assert visible(output) == ["⚙ sandbox_exec(python)"]
