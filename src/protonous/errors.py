"""Every exception protonous raises. Catch `ProtonousError` to catch all of them.

Raised wherever they happen; the one place that handles them is
`Tracer.recording()`, which records the failure in the run's trace and re-raises
it unchanged.
"""
from __future__ import annotations


class ProtonousError(Exception):
    """Base of every protonous exception."""


class ConfigurationError(ProtonousError, ValueError):
    """An argument protonous was given makes no sense (a bad size, a foreign layer,
    an unsafe run name)."""


class ToolError(ProtonousError):
    """Raise inside a tool for a failure the model should see ("no such file",
    "permission denied"): the message becomes the tool result, `Error: <message>`,
    and the run goes on. Any other exception a tool raises is a bug, and propagates."""


class LayerError(ProtonousError):
    """A message was added to a layer that does not accept it."""


class ToolPairingError(ProtonousError):
    """The window holds a tool call without its result, or a result without its call."""


class ToolDefinitionError(ProtonousError):
    """A tool is defined or behaves wrongly: duplicate names, a non-string return."""


class ProviderError(ProtonousError):
    """The model provider failed: an HTTP error status, or no connection at all."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SessionExistsError(ProtonousError, FileExistsError):
    """Session.create with an id the database already has."""


class NotASessionError(ProtonousError, FileNotFoundError):
    """No trace database at that path, or no session with that id in it."""


class TraceFormatError(ProtonousError, ValueError):
    """A file that isn't a protonous trace database, one with a newer schema, or a
    step referring to an object the database doesn't have."""


class StreamIncompleteError(ProtonousError):
    """A ReplyStream's reply was asked for, but the stream wasn't read to the end:
    it was closed early, or it failed (the failure itself was raised while reading)."""
