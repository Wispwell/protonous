# Errors

Errors are raised where they happen and handled in one place.

## The hierarchy

Everything protonous raises is a `ProtonousError` (`protonous.errors`):

| Error | Raised when | Also a |
|---|---|---|
| `ConfigurationError` | an argument makes no sense: bad window size, foreign layer | `ValueError` |
| `LayerError` | a message is added to a layer that refuses it | |
| `ToolPairingError` | the window holds a tool call without its result, or the reverse | |
| `ToolDefinitionError` | duplicate tool names; a tool returning a non-`str` | |
| `ToolError` | raised *by your tools* for a failure the model should see; becomes an `Error: ...` tool result instead of propagating | |
| `ProviderError` | the provider returned an HTTP error, couldn't be reached, or a stream failed or ended early; has `status_code` | |
| `SessionExistsError` | `Session.create` with an id the database already has | `FileExistsError` |
| `NotASessionError` | no trace database at that path, or no session with that id | `FileNotFoundError` |
| `TraceFormatError` | not a protonous trace database, a newer schema, or a step missing an object | `ValueError` |
| `StreamIncompleteError` | a `ReplyStream`'s reply was asked for, but it was closed early or failed | |

`ProviderError` wraps the SDK's exceptions, so code using protonous never imports
`openai`. Its message is the provider's own error message; the SDK's raw rendering
is deliberately dropped (and not chained), because it contains account identifiers
(OpenRouter's `user_id`) that must not end up in traces.

## The one handler

`with tracer.recording():` catches anything that escapes the block, including
`KeyboardInterrupt` and `asyncio.CancelledError`. It records the failure on the run
(its type, message and traceback, see [sessions](sessions.md#what-a-trace-holds)),
then re-raises the exception unchanged. Wrap your
agent loop in it. Nothing is swallowed, and nothing else in protonous catches
exceptions.

## The one deliberate exception

A model that calls a tool wrongly, or a tool that raises `ToolError`, is not an
error of the program: it is information the agent should see. Those become
`Error: ...` tool results (see [tools](tools.md#failures)) and the run continues.
Every other exception a tool raises is a bug and propagates like any other.
