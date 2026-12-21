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
from .policy import (
    PINNED_LEDGER_HEADER,
    CompactionReason,
    CompactionSkipEvent,
    CompactionSkipReason,
    CostPolicy,
    RecallCheckContext,
    RecallCheckMode,
    RecallWarningEvent,
    RecallWarningSource,
    ensure_pinned_ledger,
    estimate_input_tokens,
    normalize_pinned_invariants,
    render_pinned_ledger,
    split_preflight_compaction,
)

if TYPE_CHECKING:
    from .langchain import GrokLoopChatModel

__all__ = [
    "GrokLoopClient",
    "AsyncGrokLoopClient",
    "CompletionWithMeta",
    "CompactionEvent",
    "CompactionReason",
    "CompactionSkipEvent",
    "CompactionSkipReason",
    "CostPolicy",
    "GrokLoopKitMeta",
    "PINNED_LEDGER_HEADER",
    "ReasoningEffort",
    "RecallCheckContext",
    "RecallCheckMode",
    "RecallWarningEvent",
    "RecallWarningSource",
    "build_compacted_transcript",
    "ensure_pinned_ledger",
    "estimate_input_tokens",
    "extract_assistant_text",
    "extract_compaction_text",
    "normalize_pinned_invariants",
    "render_pinned_ledger",
    "split_preflight_compaction",
]

if importlib.util.find_spec("langchain_core") is not None:
    __all__.append("GrokLoopChatModel")


def __getattr__(name: str) -> Any:
    if name == "GrokLoopChatModel":
        from .langchain import GrokLoopChatModel

        return GrokLoopChatModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.3.1"
