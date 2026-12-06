"""grok-loop-kit: automatic Grok 4.7 context compaction for xAI Responses API agent loops."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any

from .async_client import AsyncGrokLoopClient
from .client import (
    CompactionEvent,
    CompletionWithMeta,
    GrokLoopClient,
    GrokLoopKitMeta,
    ReasoningEffort,
    build_compacted_transcript,
    extract_assistant_text,
    extract_compaction_text,
)

if TYPE_CHECKING:
    from .langchain import GrokLoopChatModel

__all__ = [
    "GrokLoopClient",
    "AsyncGrokLoopClient",
    "CompletionWithMeta",
    "CompactionEvent",
    "GrokLoopKitMeta",
    "ReasoningEffort",
    "build_compacted_transcript",
    "extract_assistant_text",
    "extract_compaction_text",
]

if importlib.util.find_spec("langchain_core") is not None:
    __all__.append("GrokLoopChatModel")


def __getattr__(name: str) -> Any:
    if name == "GrokLoopChatModel":
        from .langchain import GrokLoopChatModel

        return GrokLoopChatModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.2.0"
