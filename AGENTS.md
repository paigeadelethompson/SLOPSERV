# AGENTS.md

Instructions for coding agents working on **sopel-ai**, a Sopel IRC plugin that runs an AI agent harness.

Read `TODO.md` first. It is the work tracker and the current source of milestones.

## Project shape

- Python 3.12+ project managed with Poetry (`pyproject.toml`, `poetry.lock`).
- Distributed as a Sopel entry-point plugin: `[project.entry-points."sopel.plugins"] ai = "sopel_ai.plugin"`.
- Source in `src/sopel_ai`, tests in `tests`.
- The model backend is Ollama through `langchain-ollama`. The base URL is configuration, never a hardcoded deployment detail.
- LangChain/LangGraph drive the agent loop and tools; LangSmith is tracing only, not bot state.

## Non-negotiable product constraints

These are decisions from the user. Do not "improve" them away.

- **Channel-only.** Every Sopel rule requires `@plugin.require_chanmsg`. No DM handlers. No private NOTICE output.
- **Public output.** Command replies, listings, reasoning, and answers go to the channel.
- **Prefixes.** `; <prompt>` chats. `;;<command>` runs commands. `;;` has priority over `;`. These are generic Sopel rules, not `core.prefix` commands.
- **Sessions are per user.** Sharing is by nick. Shared sessions are addressed as `owner/name`.
- **Sandbox is per channel.** One persistent RestrictedPython child process per `(network, channel)`, shared by every session in that channel. Do not silently change this to per-session or per-user.
- **Sopel's database is the only database.** Use `bot.db.engine` and prefixed SQLAlchemy tables. Never create a second SQLite file or a Redis/Postgres instance. LangGraph checkpoints also live in Sopel's database.
- **Renderer.** Parse Markdown with `markdown-it-py`; style IRC output with `ircstyle`.
- **Reasoning display.** Keep it live token streaming - never batch it per step - and render it gray, word-safe, and throttled. Do not remove it.
- **Browser.** Selenium, engine selectable between Firefox and Chromium.
- **Context.** The selected model determines the context window. Auto-summarize before overflow.

## Architecture map

```
src/sopel_ai/
  plugin.py              Sopel rules, setup/shutdown, config section
  config.py              Sopel [ai] section + env -> pydantic Settings
  runtime.py             per-bot singletons: runners, sandboxes, browsers
  db/
    schema.py            SQLAlchemy tables on bot.db.engine
    repositories.py      transactions and queries
    migrations.py        idempotent schema versioning
    maintenance.py       retention and pruning
  sessions/
    manager.py           ownership, sharing, active session
  harness/
    graph.py             LangGraph StateGraph
    state.py
    prompts.py
    summarize.py         context compaction
    models.py            Ollama catalog + ChatOllama factory
    embeddings.py        local (model2vec) and Ollama embedding backends
    reasoning.py         reasoning and token extraction
    checkpointer.py      BaseCheckpointSaver over Sopel DB
    executor.py          turn execution and persistence
    runner.py            per-session worker queue and cancellation
    streaming.py         reasoning/tool breadcrumbs to IRC
    tools/
      sandbox.py
      browser.py
      registry.py        tool registration
  sandbox/
    manager.py           parent-side process lifecycle
    child.py             supervisor loop in the child process
    policy.py            RestrictedPython guards and limits
    pool.py              per-channel sandbox lifecycle
  browser/
    worker.py            Selenium command queue
    index.py             in-memory semantic page index
    retriever.py         retriever tool over the session page index
  rendering/
    markdown.py          markdown-it-py -> IRC
    irc.py               ircstyle emitter
    split.py             UTF-8 safe text splitting
    reasoning.py         word-safe live reasoning stream and tool breadcrumbs
```

Data flow:

```
IRC/Sopel -> plugin rules -> EventRouter -> sandbox hooks
                                  |-> LangGraph runner
LangGraph tools -> SandboxManager -> sandbox process
sandbox -> SandboxBridge -> IRC channel
                        |-> runner.prompt()
                        |-> BrowserWorker
```

## Working rules

1. Pick the next unchecked task in `TODO.md`, or the task the user asked for.
2. Keep changes consistent with the surrounding structure, naming, and style.
3. Build vertical slices: a command should work end-to-end with tests before moving on.
4. Update `TODO.md` checkboxes as work lands. Add new tasks when a gap is discovered.
5. Update `README.md` when configuration, commands, or behavior changes.
6. Do not leave a feature half-wired. If something is stubbed, say so in `TODO.md` and in the response.
7. If a design decision is ambiguous, prefer the locked constraints above and note the assumption.

## Build, run, test

Once the scaffold exists:

```bash
poetry install
poetry install --with lint   # optional: ruff + mypy
poetry run pytest
poetry run pytest -m "not browser"
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy src
```

Browser tests are opt-in because they need a real driver. Unit tests must pass offline without an IRC server, model server, or browser.

## Engineering conventions

- Python 3.12, full type hints on public functions. Prefer `from __future__ import annotations`.
- Pydantic models for configuration and boundary validation; dataclasses for internal records.
- Sopel plugin callables only validate and enqueue. Never run an LLM call, Selenium action, or sandbox wait on Sopel's dispatch thread.
- All IRC sends from workers go through the outbox.
- SQLAlchemy 2.x style through `bot.db.engine`. Never import `sqlite3` directly.
- Use LangChain message classes and LangGraph primitives; don't hand-roll a parallel agent loop.
- Tool functions catch their own exceptions, enforce timeouts, and return bounded output.
- Every external call has a timeout and a retry policy where retrying is safe.
- Sanitize and truncate tool output before it enters model context.
- Escape IRC control characters at the rendering boundary. Never trust model output.
- Split messages by bytes, preserve formatting state, and never split UTF-8 code points.
- Log through Sopel's logger. Never log API keys, tokens, passwords, or full message bodies by default.
- Comments are minimal and explain why, not what. Do not add deployment-specific commentary.

## Testing expectations

- Unit tests for rendering, session permissions, config, model catalog parsing, sandbox policy, event protocol, checkpointer CRUD, and summarization.
- Integration tests for the graph with fake chat models and for the sandbox with a real child process.
- Regression test every bug fix.
- Mock network access in unit tests. No test may depend on a live Ollama server, IRC network, or browser unless marked.
- Test the ugly cases: IRC control-code injection, oversized messages, invalid UTF-8 boundaries, revoked session access, sandbox escape attempts, infinite loops, tool errors, cancellation mid-stream, and checkpoint corruption.

## Security notes

- RestrictedPython is a policy layer, not a security boundary. The child process, resource limits, audit hook, and parent watchdog are part of the design. Do not weaken them for convenience.
- Sandboxed code must not get filesystem write, network, subprocess, `ctypes`, or arbitrary import access.
- Browser tools allow HTTP(S) only; `file:`, `javascript:`, and `data:` are blocked. Private-address blocking is configurable.
- Session access checks happen in the parent before any sandbox, browser, or model call.
- Prompt injection from web pages or IRC users is expected. Keep tools least-privilege and output bounded.
- Never commit `.env` files or secrets.

## Documentation

- `README.md`: user-facing install, configuration, commands, architecture, and security caveats.
- `AGENTS.md`: this file, for coding agents.
- `TODO.md`: work tracking and acceptance criteria.

## Definition of done

- Implementation matches the locked constraints.
- Tests cover success and failure paths.
- Offline test suite, ruff, and mypy pass.
- No new database, no DM path, no private command output.
- `TODO.md` and `README.md` are current.
- The final response states what changed, what was tested, and what remains.
