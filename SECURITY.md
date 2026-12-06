# Security notes

## Trust boundaries

- IRC users, channel messages, web pages, and model output are untrusted.
- The Sopel process is trusted and holds configuration and API keys.
- The sandbox child process is semi-trusted: it is isolated from the bot
  process but is not a security boundary against a determined attacker.
- The LangGraph runner is trusted glue between the two.

## Reviewed surfaces

- **IRC control-code injection**: model and sandbox output is sanitized at the
  rendering boundary. Sandbox-originated messages are split and rate-limited.
- **Prompt injection**: web content and IRC text are treated as data in the
  system prompt. Tools are least-privilege, output is truncated, and the model
  has no access to bot configuration or secrets.
- **Sandbox escape**: RestrictedPython guards, a guarded import whitelist, a
  child process, an audit hook, resource limits, and a parent watchdog are all
  part of the design. RestrictedPython alone is not a security boundary.
- **SSRF**: browser URLs are limited to HTTP(S); private, loopback, link-local,
  reserved, and unspecified addresses are rejected when
  `browser_block_private` is enabled.
- **Resource exhaustion**: sandbox wall-clock and memory limits, tool output
  truncation, turn queues, reasoning caps, and per-channel output rate limits.
- **SQL injection**: all database access goes through SQLAlchemy expressions on
  Sopel's engine.
- **Secrets**: only environment variables are used for credentials; metadata
  sent to LangSmith contains ids and routing fields, not message text or keys.
- **Privilege checks**: destructive session operations are owner-only;
  sandbox reset is owner/admin-only.

## Residual risks

- A sandboxed process shares a namespace across all sessions in a channel.
- The browser can reach anything the bot host can reach unless private-address
  blocking stays enabled; DNS rebinding between validation and navigation is
  still possible.
- The model can be manipulated into sending unwanted channel messages within
  the configured rate limits.
- RestrictedPython should not be relied on for hostile multi-tenant users.
  Run the bot unprivileged and keep the sandbox allowlist tight.
