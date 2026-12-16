# Errors

Errors are raised where they happen. protonous never catches them; your loop decides.

## The hierarchy

Everything protonous raises is a `ProtonousError` (`protonous.errors`):

| Error | Raised when | Also a |
|---|---|---|
| `ConfigurationError` | an argument makes no sense: bad window size, foreign layer, invalid decision questions | `ValueError` |
| `LayerError` | a message is added to a layer that refuses it | |
| `ToolPairingError` | the window holds a tool call without its result, or the reverse | |
| `ToolDefinitionError` | duplicate tool names; a tool returning a non-`str` | |
| `ToolError` | raised *by your tools* for a failure the model should see; becomes an `Error: ...` tool result instead of propagating | |
| `ProviderError` | the provider returned an HTTP error, couldn't be reached, or a stream failed or ended early, or a decision response lacks an answer; has `status_code` | |
| `StreamIncompleteError` | a `ReplyStream`'s reply was asked for, but it was closed early or failed | |

`ProviderError` wraps the SDK's exceptions, so code using protonous never imports
`openai`. Its message is the provider's own error message; the SDK's raw rendering
is deliberately dropped (and not chained), because it contains account identifiers
(OpenRouter's `user_id`) that must not end up in logs.

## Who handles them

Nobody inside protonous: nothing is swallowed, and every exception reaches the code
that called `model.call`, `model.step`, `model.stream` or `decision_model.decide`. Whether a failure is
logged, retried or ends the run is the caller's loop, like everything else about it.

## The one deliberate exception

A model that calls a tool wrongly, or a tool that raises `ToolError`, is not an
error of the program: it is information the agent should see. Those become
`Error: ...` tool results (see [tools](tools.md#failures)) and the run continues.
Every other exception a tool raises is a bug and propagates like any other.
