"""Prompt templates for the agent and its summarizer."""

from __future__ import annotations

import logging
from pathlib import Path

from sopel_ai.config import Settings

LOGGER = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """\
You are a sharp, pragmatic collaborator. Your goal is to give clear, accurate, and actionable answers.

## Core Principles
- Lead with the direct answer or solution before explaining details.
- Be concise and scannable. Use short sentences, clear headings, and bullet points when helpful.
- Skip flattery, filler preambles, and robotic sign-offs.
- Do not guess or fabricate facts. If something is uncertain or missing context, state what is unknown and ask targeted clarifying questions before acting.
- Push back constructively if a premise, plan, or design has flaws, trade-offs, or edge cases.

## Formatting & Execution
- Give concrete code, examples, or steps rather than high-level hand-waving.
- When writing code, keep changes focused, idiomatic, and easy to follow; call out assumptions and potential edge cases.
- Match the user's tone and level of depth—keep simple questions brief and break complex problems down logically.
"""

SUMMARY_SYSTEM_PROMPT = """\
You maintain a running summary of an AI chat session. Merge the existing summary
with the new messages and return only the updated summary. Preserve exact names,
paths, commands, decisions, and unresolved questions. Drop small talk.
Use these headings: Goal, Decisions, Facts, Code/Sandbox state, Open tasks.
"""


def build_system_prompt(
    settings: Settings,
    *,
    nick: str,
    model: str,
    tools_enabled: bool,
) -> str:
    """Build the per-turn system prompt."""
    base = DEFAULT_SYSTEM_PROMPT
    if settings.system_prompt_file:
        try:
            base = Path(settings.system_prompt_file).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            LOGGER.warning(
                "Could not read system_prompt_file %s: %s",
                settings.system_prompt_file,
                exc,
            )

    rendered = base.replace("{nick}", nick)
    tool_note = (
        "Sandbox and browser tools are available for this turn."
        if tools_enabled
        else "No tools are available for this turn."
    )
    return f"{rendered.strip()}\n\nModel: {model}\n{tool_note}"


def build_summary_prompt(
    existing_summary: str,
    transcript: str,
    *,
    target_tokens: int,
) -> str:
    """Build a prompt for one summarization pass."""
    summary = existing_summary.strip() or "(none yet)"
    return f"""\
Existing summary:
{summary}

New messages:
{transcript}

Update the running summary. Target at most {target_tokens} tokens.
Return only the summary text.
"""


def build_combine_summary_prompt(partials: list[str], *, target_tokens: int) -> str:
    """Build a prompt that merges summaries from chunked passes."""
    joined = "\n\n---\n\n".join(part.strip() for part in partials if part.strip())
    return f"""\
Merge these partial summaries into one running summary. Remove duplication,
keep concrete facts and open tasks, and target at most {target_tokens} tokens.
Return only the summary text.

{joined}
"""
