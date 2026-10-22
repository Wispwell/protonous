"""protonous: a lightweight agent framework over OpenRouter.

Everything an agent is built from is at the top level:

    import protonous

    model = protonous.Model(
        protonous.OpenrouterClient(protonous.get_settings()),
        protonous.OpenrouterConfig(model="..."),
    )

Lower-level pieces stay in their modules: `protonous.tools` (by_name, execute),
`protonous.normalizers` (the provider wire format), `protonous.store` (the trace
database). The `protonous` command lives in `protonous.monitor`, which the core
never imports.
"""
from .client import OpenrouterClient, OpenrouterConfig, collect
from .context import (
    Message,
    MessageChunk,
    ReasoningDetail,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
    check_pairing,
)
from .errors import (
    ConfigurationError,
    LayerError,
    NotASessionError,
    ProtonousError,
    ProviderError,
    SessionExistsError,
    StreamIncompleteError,
    ToolDefinitionError,
    ToolError,
    ToolPairingError,
    TraceFormatError,
)
from .layers import ContextWindow, Layer, SingleMessageLayer, SlidingWindowLayer, StaticLayer
from .model import Model, ReplyStream, Request, Step
from .settings import Settings, get_settings
from .tools import Tool, Toolbox, run_tools, tool
from .trace import (
    ChangeCursor,
    Changes,
    RequestDelta,
    RunError,
    RunInfo,
    RunStatus,
    Session,
    SessionInfo,
    SessionTrace,
    StepSummary,
    Trace,
    Tracer,
    load_run,
    load_session,
    load_sessions,
    read_changes,
    request_delta,
    search_runs,
)

__version__ = "0.2.0"

__all__ = [
    "ChangeCursor",
    "Changes",
    "ConfigurationError",
    "ContextWindow",
    "Layer",
    "LayerError",
    "Message",
    "MessageChunk",
    "Model",
    "NotASessionError",
    "OpenrouterClient",
    "OpenrouterConfig",
    "ProtonousError",
    "ProviderError",
    "ReasoningDetail",
    "ReplyStream",
    "Request",
    "RequestDelta",
    "Role",
    "RunError",
    "RunInfo",
    "RunStatus",
    "Session",
    "SessionExistsError",
    "SessionInfo",
    "SessionTrace",
    "Settings",
    "SingleMessageLayer",
    "SlidingWindowLayer",
    "StaticLayer",
    "Step",
    "StepSummary",
    "StreamIncompleteError",
    "Tool",
    "ToolCall",
    "ToolDefinitionError",
    "ToolError",
    "ToolPairingError",
    "ToolSpec",
    "Toolbox",
    "Trace",
    "TraceFormatError",
    "Tracer",
    "Usage",
    "check_pairing",
    "collect",
    "get_settings",
    "load_run",
    "load_session",
    "load_sessions",
    "read_changes",
    "request_delta",
    "run_tools",
    "search_runs",
    "tool",
]
