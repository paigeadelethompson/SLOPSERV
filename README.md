# sopel-ai

An AI agent harness for Sopel IRC bots.

![SLOPSERV IRC screenshot](img/Screenshot_20261206_191809.png)

## What it is

A Sopel plugin that turns an IRC channel into a persistent AI workspace:

- per-user chat sessions that can be shared by nick
- a persistent RestrictedPython sandbox per channel
- Selenium browser tools
- Ollama-backed chat through LangChain, orchestrated with LangGraph
- Markdown rendered for IRC with `markdown-it-py` and `ircstyle`
- gray, throttled reasoning output

## Requirements

- Python 3.12 or 3.13
- Poetry 2.x
- A Sopel 8 configuration
- An Ollama server (URL is configurable)
- Firefox or Chromium plus a matching WebDriver for browser tools

## Install

```bash
poetry install
```

The package exposes the `sopel.plugins` entry point `ai`, so Sopel can load it
once the project is installed in the same environment.

## Configure

Configuration lives in the `[ai]` section of Sopel's config file. Every
option can be overridden with `SOPEL_AI_<OPTION>` (for example,
`SOPEL_AI_OLLAMA_BASE_URL`). LangSmith uses the standard `LANGSMITH_*`
variables. Precedence is environment, then `[ai]`, then defaults.

A starting config is in [`default.cfg.example`](default.cfg.example): it
enables only the `ai` plugin and sets a 96-line flood burst with a 56
lines/second refill rate.

```ini
[ai]
ollama_base_url = http://127.0.0.1:11434
default_model = qwen2.5-coder:7b
browser_engine = firefox
```

### Model and prompt

| Option | Default | Purpose |
|---|---|---|
| `provider` | `ollama` | Model backend. Only Ollama is supported. |
| `ollama_base_url` | `http://127.0.0.1:11434` | Ollama server URL. |
| `embedding_backend` | `model2vec` | Embeddings for browser page search: `model2vec` (local), `ollama`, or `none`. |
| `embedding_model` | empty | Model name; empty uses the backend default (`minishlab/potion-retrieval-32M` or `nomic-embed-text`). |
| `default_model` | empty | Model used when a session has none selected. |
| `system_prompt_file` | empty | Optional file with the base system prompt. |
| `prompt_prefix` | `;` | Prefix for chat prompts. |
| `command_prefix` | `;;` | Prefix for bot commands. |

### Rendering and reasoning

| Option | Default | Purpose |
|---|---|---|
| `show_reasoning` | `true` | Display model reasoning. |
| `reasoning_color` | `14` | IRC color for reasoning (gray by default). |
| `reasoning_prefix` | `∴` | Prefix for reasoning lines. |
| `reasoning_flush_interval` | `1.5` | Seconds between reasoning flushes. |
| `reasoning_max_lines` | `20` | Maximum reasoning lines per turn. |

### Context management

| Option | Default | Purpose |
|---|---|---|
| `auto_summary_threshold` | `0.8` | Fraction of the model context that triggers summarization. |
| `summary_keep_messages` | `12` | Recent messages kept after summarization. |
| `summary_target_tokens` | `2048` | Target size of the generated summary. |
| `max_context_override` | `0` | Optional context cap; `0` uses the selected model's context length. |
| `context_reserve_tokens` | `-1` | Output token limit passed to Ollama's `num_predict`; `-1` means unlimited. |

### Runtime limits

| Option | Default | Purpose |
|---|---|---|
| `request_timeout` | `120` | Model request timeout in seconds. |
| `max_tool_iterations` | `12` | Maximum tool loops per turn. |
| `turn_queue_depth` | `4` | Queued prompts per session. |
| `tool_output_max_chars` | `6000` | Tool output truncation limit. |

### Sandbox

| Option | Default | Purpose |
|---|---|---|
| `sandbox_enabled` | `true` | Enable the RestrictedPython sandbox. |
| `sandbox_timeout` | `30` | Wall-clock limit per execution. |
| `sandbox_memory_mb` | `512` | Address-space limit for the sandbox process. |
| `sandbox_max_processes` | `4` | Maximum live per-channel sandboxes. |
| `sandbox_idle_timeout` | `1800` | Seconds before an idle sandbox is reaped; `0` disables. |
| `sandbox_audit_retention_days` | `30` | Days to keep sandbox audit rows; `0` keeps them indefinitely. |

### Browser

| Option | Default | Purpose |
|---|---|---|
| `browser_enabled` | `true` | Enable Selenium tools. |
| `browser_engine` | `firefox` | `firefox` or `chromium`. |
| `browser_binary` | empty | Optional browser binary path. |
| `browser_driver` | empty | Optional WebDriver executable path. |
| `browser_block_private` | `true` | Refuse browser URLs that resolve to private/loopback addresses. |
| `browser_headless` | `true` | Run the browser headless. |
| `browser_timeout` | `30` | Page-operation timeout in seconds. |
| `browser_max_sessions` | `2` | Maximum concurrent browser workers. |
| `browser_idle_timeout` | `900` | Seconds before an idle browser is closed; `0` disables. |

When embeddings are enabled, `browser_open` also indexes the full page text
and exposes `browser_search`: the model can semantically search everything
opened in the session instead of only seeing the truncated snapshot. The index
uses LangChain's in-memory vector store and lives as long as the browser
session. `model2vec` runs entirely on the bot host (the model downloads from
Hugging Face on first use); `ollama` uses the configured Ollama server.

### Access

| Option | Default | Purpose |
|---|---|---|
| `allowed_nicks` | empty | Optional allowlist for users who may drive the bot; empty allows everyone. |

See [AGENTS.md](AGENTS.md) for the locked product constraints.


## Commands

Implemented: `; <prompt>`, `;;help`, `;;status`, `;;stop`, `;;list_models`,
`;;use_model`, `;;summarize`, `;;reset_sandbox`, `;;new_session`,
`;;list_sessions`, `;;use_session`, `;;delete_session`, `;;share_session`,
`;;unshare_session`, `;;rename_session`, `;;session_info`.

## Architecture

See [AGENTS.md](AGENTS.md) for the module map and data flow.

### LangChain

- `langchain-ollama.ChatOllama` is the model interface. The catalog and factory
  in `harness/models.py` set the model name, base URL, context window, output
  reserve, temperature, and reasoning support.
- Conversation data uses LangChain message types (`HumanMessage`, `AIMessage`,
  `ToolMessage`, `SystemMessage`) rather than ad-hoc dictionaries.
- Tools are LangChain `BaseTool` objects (`sandbox_exec` and the browser tools),
  bound with `bind_tools()` only when the selected model advertises tool support.
- Summarization uses LangChain's `SummarizationMiddleware` inside a
  `create_agent` loop; the full path is described below.
- Tests use LangChain fake chat models, so the graph is exercised without a live
  Ollama server.

### LangGraph

- `harness/graph.py` builds the agent loop with LangChain's `create_agent`,
  compiled per turn over the `AgentState` typed state.
- `SummarizationMiddleware` compacts the history before a model call when the
  context threshold is reached, and `ToolErrorMiddleware` turns tool exceptions
  into error `ToolMessage`s so the model can recover. `ToolNode` executes model
  tool calls.
- `messages` uses LangGraph's `add_messages` reducer, so each turn appends to the
  checkpointed conversation instead of replacing it.
- `SopelCheckpointSaver` is a `BaseCheckpointSaver` backed by Sopel's existing
  SQL database. The LangGraph `thread_id` is the session id, so a session can
  resume across bot restarts.
- The runner streams LangGraph `messages` and `updates` events: reasoning and
  tool breadcrumbs go to IRC live, while the final answer is buffered and
  rendered once. Per-session queues, cancellation, and status snapshots live in
  `harness/runner.py` and `harness/executor.py`.

### Summarization (LangChain middleware)

Summarization is LangChain's `SummarizationMiddleware`, run by the `create_agent`
loop in `harness/graph.py`:

- Each turn compiles an agent for the selected Ollama model with a
  `SummarizationMiddleware` whose token trigger is
  `context_limit * auto_summary_threshold`, whose retention is
  `summary_keep_messages`, and whose prompt targets `summary_target_tokens`.
- Before a model call, the middleware counts the messages and, when the trigger
  is met, asks the model to extract the most important context. It replaces the
  older messages with that summary and preserves recent messages, keeping
  AI/tool call pairs together.
- The summary arrives as a `HumanMessage` tagged with
  `lc_source="summarization"`. `AgentExecutor` persists its text to
  `ai_sessions.summary` after the turn, so `;;status` can report the size.
- `;;summarize` runs the same middleware on demand through the command worker.

The relevant settings are `auto_summary_threshold`, `summary_keep_messages`,
`summary_target_tokens`, and `max_context_override`.

### LangSmith

- LangSmith is optional observability, not bot storage. It is configured with
  the standard `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT`
  environment variables.
- LangChain and LangGraph runs are traced automatically. The executor adds a
  run name, tags, and metadata: session id, network, channel, nick, model, and
  turn id.
- Trace metadata deliberately excludes message text and secrets. Bot state
  remains in Sopel's database whether tracing is enabled or not.

## Permissions

- `;;reset_sandbox`: bot owner or admin only.
- `;;delete_session`, `;;share_session`, `;;unshare_session`,
  `;;rename_session`: session owner only.
- `;;stop`: stops the running turn in the invoker's active session.
- Shared sessions are editable by everyone they are shared with.
- The sandbox is channel-wide: any session used in a channel shares that
  channel's namespace, background tasks, and event hooks.

## Security

RestrictedPython is a policy layer, not a security boundary. Sandboxed code
runs in a separate process with resource limits and an audit hook, but the bot
should still run as an unprivileged user. See [AGENTS.md](AGENTS.md).
