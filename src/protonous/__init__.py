"""protonous: a lightweight agent framework over OpenRouter.

Everything an agent is built from is at the top level:

    import protonous

    model = protonous.Model(
        protonous.OpenrouterClient(protonous.get_settings()),
        protonous.OpenrouterConfig(model="..."),
    )

Lower-level pieces stay in their modules: `protonous.tools` (by_name, execute),
`protonous.normalizers` (the provider wire format).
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
    ProtonousError,
    ProviderError,
    StreamIncompleteError,
    ToolDefinitionError,
    ToolError,
    ToolPairingError,
)
from .layers import ContextWindow, Layer, SingleMessageLayer, SlidingWindowLayer, StaticLayer
from .model import Model, ReplyStream, Request, Step
from .settings import Settings, get_settings
from .tools import Tool, Toolbox, run_tools, tool

__version__ = "0.3.0"

__all__ = [
    "ConfigurationError",
    "ContextWindow",
    "Layer",
    "LayerError",
    "Message",
    "MessageChunk",
    "Model",
    "OpenrouterClient",
    "OpenrouterConfig",
    "ProtonousError",
    "ProviderError",
    "ReasoningDetail",
    "ReplyStream",
    "Request",
    "Role",
    "Settings",
    "SingleMessageLayer",
    "SlidingWindowLayer",
    "StaticLayer",
    "Step",
    "StreamIncompleteError",
    "Tool",
    "ToolCall",
    "ToolDefinitionError",
    "ToolError",
    "ToolPairingError",
    "ToolSpec",
    "Toolbox",
    "Usage",
    "check_pairing",
    "collect",
    "get_settings",
    "run_tools",
    "tool",
]
