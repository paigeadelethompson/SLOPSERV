# TODO

Work tracker for **sopel-ai**, a Sopel IRC plugin that runs an AI agent harness.

## Locked decisions

- Channel-only: no DM handlers, no private NOTICE output.
- `; <prompt>` chats; `;;<command>` runs bot commands.
- Sessions belong to users; shared by nick; `owner/name` addressing for shared sessions.
- Command output is public in the channel.
- Sandbox is per channel: one persistent RestrictedPython child process per `(network, channel)`, shared namespace.
- All persistence goes through Sopel's database (`bot.db.engine`). No second database, no separate SQLite file, no vector store.
- Markdown is parsed with `markdown-it-py` and styled with `ircstyle`.
- Reasoning is shown in gray, throttled.
- Browser tools use Selenium with a config-selectable Firefox/Chromium engine.
- Model backend is Ollama through `langchain-ollama`; the base URL is configuration, never hardcoded.

## Milestone 0 - Project foundation

- [x] Create `pyproject.toml` with PEP 621 metadata and Poetry 2.x configuration.
- [x] Set `requires-python = ">=3.12,<3.14"` and the `poetry-core` build backend.
- [x] Add runtime dependency groups: Sopel 8, LangChain 1.x, `langchain-ollama`, LangGraph 1.x, LangSmith, `markdown-it-py`, `ircstyle`, `restrictedpython`, Selenium 4, pydantic, pydantic-settings, httpx.
- [x] Add test and optional lint dependency groups: pytest, pytest-cov, ruff, mypy, and any Sopel test helpers.
- [x] Declare the `sopel.plugins` entry point: `ai = "sopel_ai.plugin"`.
- [x] Create the `src/sopel_ai` package skeleton with `__init__.py`, `plugin.py`, and `py.typed`.
- [x] Add plugin `setup()` / `shutdown()` lifecycle hooks.
- [x] Add `.gitignore`, `.editorconfig`, `.env.example`, and `README.md` skeleton.
- [x] Configure ruff (lint + format), mypy, and pytest markers in `pyproject.toml`.
- [x] Run `poetry lock` and `poetry install`; verify the package imports.
- [x] Add an import smoke test for the package version and lifecycle hooks.
- [ ] Add a Sopel fixture-based plugin load test.
- [ ] Add `config.py` and `runtime.py` as their milestones begin.

## Milestone 1 - Configuration

- [x] Define a Sopel `[ai]` `StaticSection` with typed options and defaults.
- [x] Define pydantic `Settings` with `SOPEL_AI_` environment overrides.
- [x] Add an adapter that merges the Sopel section, env overrides, and defaults into validated settings.
- [x] Validate `prompt_prefix` / `command_prefix` (default `;` and `;;`) and reject ambiguous combinations.
- [x] Add options for Ollama base URL, default model, context cap override, summarization thresholds, reasoning display, sandbox limits, browser engine, rate limits, and idle timeouts.
- [x] Support `LANGSMITH_*` environment variables without duplicating secrets in config files.
- [x] Document every option in the README.
- [x] Test defaults, invalid values, and env precedence.

## Milestone 2 - Sopel database schema

- [x] Define SQLAlchemy metadata and tables on `bot.db.engine`:
  - [x] `ai_sessions`
  - [x] `ai_session_members`
  - [x] `ai_messages`
  - [x] `ai_user_state`
  - [x] `ai_checkpoints`
  - [x] `ai_checkpoint_writes`
  - [x] `ai_sandbox_runs`
  - [x] `ai_meta`
- [x] Create tables idempotently in plugin `setup()`.
- [x] Add a schema-version row and idempotent migration runner.
- [x] Add indexes for session, member, channel, nick, and timestamp lookups.
- [x] Implement repositories with explicit transactions.
- [x] Add a retention/cleanup job for sandbox audit rows and stale checkpoint writes.
- [x] Test schema creation twice (idempotency), CRUD, and migrations against SQLite.
- [x] Verify no code path opens a database other than `bot.db.engine`.

## Milestone 3 - Sessions and sharing

- [x] Normalize identities with Sopel `Identifier`; store nick slug and optional services account.
- [x] Implement active-session resolution per `(network, nick)`.
- [x] Implement `new`, `rename`, `delete`, `archive`, and `list` operations.
- [x] Implement ownership checks and member grants.
- [x] Implement sharing by nick: `share_session`, `unshare_session`, roles.
- [x] Resolve session references by name, `owner/name`, or short id.
- [x] Enforce owner-only destructive operations.
- [x] Track message counts, model, summary size, and last activity.
- [x] Test cross-user access, revoked access, deleted sessions, nick casing, and shared active sessions.

## Milestone 4 - Command surface

- [x] Implement the `;;` command dispatcher using generic Sopel rules, not the global command prefix.
- [x] Implement the `;` prompt rule, with `;;` taking priority.
- [x] Add `@plugin.require_chanmsg` to every rule.
- [x] Implement `;;help`.
- [x] Implement `;;status`:
  - [x] Idle: selected model, context window, used tokens, percent, summary size, session.
  - [x] Running: turn id, requester, model, node/tool, elapsed, queue depth, cancel hint.
- [x] Implement `;;stop` with cooperative cancellation and queued-turn removal.
- [x] Implement `;;list_models [filter]`.
- [x] Implement `;;use_model <name>`.
- [x] Implement `;;list_sessions`.
- [x] Implement `;;use_session`.
- [x] Implement `;;delete_session ... confirm`.
- [x] Implement `;;summarize`.
- [x] Implement `;;reset_sandbox`.
- [x] Add `;;new_session`, `;;share_session`, `;;unshare_session`, `;;rename_session`, `;;session_info`.
- [ ] Add per-user/channel rate limits and queue-depth feedback.
- [x] Ensure all output is public channel output.
- [x] Test permissions, malformed arguments, and unknown sessions for implemented commands.
- [ ] Test model errors once the model catalog lands.

## Milestone 5 - Markdown and IRC rendering

- [x] Build the `markdown-it-py` parser with tables, strikethrough, and code blocks enabled.
- [x] Implement a token-tree renderer with a style stack.
- [x] Use `ircstyle` for bold, italic, underline, and color; add IRC monospace/strikethrough codes where `ircstyle` has no API.
- [x] Escape IRC control characters from model output before styling.
- [x] Render headings, lists, blockquotes, tables, links, inline code, and fences.
- [x] Implement byte-aware message splitting on `LINELEN`, preserving open formatting and UTF-8 boundaries.
- [x] Implement gray, throttled reasoning rendering.
- [x] Implement gray tool breadcrumbs.
- [x] Add golden tests for Markdown-to-IRC output, injection attempts, and long multi-line messages.
- [x] Verify formatting state is reopened after every split.

## Milestone 6 - Ollama model catalog

- [x] Implement an HTTP client for `/api/tags`.
- [x] Implement `/api/show` lookups for capabilities, context length, parameter size, and quantization.
- [x] Extract context length robustly from `model_info.*.context_length`.
- [x] Cache catalog responses with a short TTL and parallelize show requests.
- [x] Handle unreachable server, missing models, and partial metadata.
- [x] Implement `ChatOllama` factory with `num_ctx` set from the selected model.
- [x] Recreate the chat model when `;;use_model` changes.
- [x] Reject embedding-only models; warn when tool support is absent.
- [x] Extract reasoning from content blocks, `additional_kwargs`, and inline ` thinking` tags.
- [x] Capture `prompt_eval_count` / `eval_count` for context accounting.
- [x] Test with mocked HTTP responses and representative model metadata.

## Milestone 7 - LangGraph harness

- [x] Define the agent state (`MessagesState` plus session, channel, nick, model, turn, summary, reasoning, and tool event fields).
- [x] Build the graph: `prepare -> compact? -> agent -> tools* -> finalize`.
- [ ] Implement the `prepare` node with permission, rate-limit, cancellation, and context assembly.
- [x] Implement the `compact` node with structured summaries and recent-message retention.
- [x] Implement the `agent` node with tools bound conditionally on model capability.
- [x] Implement the `tools` node with timeouts, truncation, and error-to-tool-message conversion.
- [x] Implement the `finalize` node with transcript persistence and counter updates.
- [x] Implement per-session worker queues, single-flight turns, and cancellation events.
- [ ] Add retry/backoff around model calls.
- [x] Implement streaming of reasoning and tool events while buffering the final answer.
- [x] Implement the tool registry with schemas and permissions.
- [x] Implement automatic summarization at the context threshold with chunked fallback.
- [ ] Implement hard-truncation fallback with a visible notice.
- [x] Implement a `BaseCheckpointSaver` over the Sopel DB engine.
- [ ] Rebuild graph state from the transcript if a checkpoint cannot be deserialized.
- [x] Add LangSmith tracing with turn metadata and redaction.
- [x] Test the graph with fake chat models, summarization, and checkpoint resume.
- [x] Test runner cancellation.
- [ ] Test tool errors.

## Milestone 8 - RestrictedPython sandbox

- [x] Implement the per-channel sandbox manager with spawn-context child processes.
- [x] Implement the child supervisor loop and request/response protocol.
- [x] Implement the RestrictedPython policy: guards, safe builtins, import whitelist.
- [x] Install a child-process audit hook blocking file writes, sockets, subprocesses, and unsafe imports.
- [x] Apply `resource` limits for CPU, address space, file size, core dumps, and descriptors.
- [x] Add a parent watchdog for wall-clock timeouts and unresponsive children.
- [x] Preserve a persistent namespace across executions.
- [x] Serialize executions per channel.
- [x] Expose `say`, `me`, `notice`, `prompt`, `emit`, `spawn`, `every`, and `after` in the sandbox API.
- [x] Add tool RPC from the sandbox to a parent-owned tool handler.
- [ ] Wire sandbox tool RPC into the runtime ToolRegistry with channel/session context.
- [x] Expose `sandbox_exec` as a LangGraph tool.
- [x] Implement inbound event hooks; handlers receive the event name and payload.
- [x] Add built-in channel/regex filters for event hooks.
- [x] Implement background task tracking and cancellation on reset.
- [x] Validate outbound targets, lengths, and rates in the parent.
- [ ] Validate sandbox tool names once tool RPC exists.
- [x] Bind sandbox-originated prompts to the session that created the task.
- [x] Implement `;;reset_sandbox` as process kill and clean respawn.
- [x] Implement idle reaping and a maximum live-sandbox cap.
- [x] Test import denial, persistent namespace, infinite loops, timeout recovery, and reset.
- [x] Test file/network denial and event round-trips.

## Milestone 9 - Selenium browser tool

- [x] Implement a per-session `BrowserWorker` thread with a command queue.
- [x] Support Firefox and Chromium through configuration, including binary/driver path overrides.
- [x] Implement headless mode, page-load timeouts, and idle shutdown.
- [x] Implement tools: `browser_open`, `browser_text`, `browser_click`, `browser_type`, `browser_wait_for`, `browser_back`, `browser_close`.
- [x] Restrict schemes to HTTP(S); block `file:`, `javascript:`, and `data:`.
- [x] Add optional private-address blocking.
- [x] Sanitize and truncate page text before returning it to the model.
- [x] Cap concurrent browser sessions.
- [x] Test with a mocked driver.
- [x] Add opt-in real-browser tests.

## Milestone 10 - Reliability, security, and polish

- [x] Add an outbox with a lock for channel sends from worker threads.
- [x] Add flood protection for reasoning, tool breadcrumbs, and long answers.
- [x] Add output truncation for sandbox and browser results.
- [x] Add retries for transient model/HTTP failures.
- [x] Add structured logging through Sopel's logger, without secrets or message bodies by default.
- [x] Review IRC control-character injection, prompt injection, and sandbox escape surfaces.
- [x] Document that RestrictedPython is not a security boundary.
- [x] Document required privileges for sandbox reset and stop.
- [x] Write the README: install, Sopel config, commands, architecture, security notes.
- [x] Verify packaging with `poetry build`.
- [x] Install the built wheel into a clean environment and verify version, files, and the Sopel entry point (`--no-deps`).
- [x] Run the full offline test suite, lint, and type checks.
- [ ] Run an end-to-end test with a fake IRC server, fake Ollama responses, and a real sandbox child.

## Cross-cutting acceptance checklist

- [ ] No DM handlers exist.
- [ ] No database other than Sopel's is created or opened.
- [ ] The sandbox is per channel and survives across messages until reset/restart/reap.
- [ ] Every command reply is public channel output.
- [ ] Model output cannot inject IRC control codes.
- [ ] Context size comes from the selected model.
- [ ] Auto-summarization triggers before overflow.
- [ ] Reasoning is gray and throttled.
- [ ] `;;status`, `;;stop`, and `;;help` work in both idle and running states.
- [ ] Tool calls have timeouts and bounded output.
- [ ] Secrets never appear in logs or LangSmith metadata.
- [x] Offline tests pass without a browser, IRC server, or model server.

## Spikes / risks

- [ ] Confirm the LangGraph 1.x checkpointer interface and serialization contract before implementing the custom saver.
- [ ] Confirm the `ircstyle` API surface and fill gaps only where it cannot express a style.
- [ ] Confirm Sopel 8 threading and outbound-send safety from worker threads.
- [ ] Confirm Selenium driver discovery on this host (Firefox binary present, no Chromium binary, chromedriver present).
- [ ] Confirm RestrictedPython 9 guards and audit-hook behavior on Python 3.12.
- [x] Make the optional lint group usable on this host: `ruff` 0.17.6 built with Rust 1.98.0, and `mypy` is pinned below 2.x to avoid the 2.4.1 internal error.


## Definition of done

A task is done when:

- [ ] Implementation is complete and consistent with the architecture in `AGENTS.md`.
- [ ] Unit tests cover the happy path and the failure/security edge cases.
- [ ] `poetry run pytest` passes offline.
- [ ] `poetry run ruff check .` and `poetry run ruff format --check .` pass.
- [ ] `poetry run mypy src` passes for the core modules.
- [ ] No new database, no DM path, and no private command output were introduced.
- [ ] `TODO.md` checkboxes and `README.md` are updated.
